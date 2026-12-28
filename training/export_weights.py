"""HRM1 IEEE-754 f16 weight exporter and CRC-32 binary codec."""

from __future__ import annotations

import copy
import os
import struct
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from training.model import (
    OBS_CARD_DIM,
    OBS_GLOBAL_DIM,
    OBS_HEX_DIM,
    OBS_OPP_DIM,
    HarmoniesNet,
)

HRM1_MAGIC = b"HRM1"
HRM1_VERSION = 2
HRM1_QUANT_F16 = 0
HRM1_HEADER_FMT = "<4s15I"
HRM1_HEADER_BYTES = 64


def _append_linear(chunks: list[np.ndarray], lin: nn.Linear) -> None:
    chunks.append(lin.weight.detach().cpu().contiguous().numpy().astype(np.float16).ravel())
    assert lin.bias is not None
    chunks.append(lin.bias.detach().cpu().contiguous().numpy().astype(np.float16).ravel())


def _append_ln(chunks: list[np.ndarray], ln: nn.LayerNorm) -> None:
    chunks.append(ln.weight.detach().cpu().contiguous().numpy().astype(np.float16).ravel())
    chunks.append(ln.bias.detach().cpu().contiguous().numpy().astype(np.float16).ravel())


def _append_tensor(chunks: list[np.ndarray], t: torch.Tensor) -> None:
    chunks.append(t.detach().cpu().contiguous().numpy().astype(np.float16).ravel())


def export_hrm1_bytes(model: HarmoniesNet) -> tuple[bytes, int, int]:
    """Serialize `HarmoniesNet` to the exact 64-byte header + f16 payload HRM1 wire format.

    Returns `(blob_bytes, num_params, payload_crc32)`.
    """
    cfg = model.cfg
    chunks: list[np.ndarray] = []

    with torch.no_grad():
        # 1. FiLM
        _append_linear(chunks, model.film_fc1)
        _append_linear(chunks, model.film_hex)
        _append_linear(chunks, model.film_trunk)

        # 2. Hex-Spatial trunk
        _append_linear(chunks, model.hex_stem)
        for blk in model.hex_blocks:
            _append_ln(chunks, blk.ln)
            _append_tensor(chunks, blk.dw_w)
            _append_linear(chunks, blk.gp_proj)
            _append_linear(chunks, blk.pw1)
            _append_linear(chunks, blk.pw2)
        _append_ln(chunks, model.hex_final_ln)

        # 3. Fused card embedding [73, d_card] (row 0 strictly 0)
        _append_tensor(chunks, model.fused_card_embed())

        # 3a-c. Entity tokenizers
        _append_linear(chunks, model.card_fc1)
        _append_ln(chunks, model.card_ln1)
        _append_linear(chunks, model.card_fc2)
        _append_ln(chunks, model.card_ln2)
        _append_tensor(chunks, model.card_pos)

        _append_linear(chunks, model.hole_fc1)
        _append_ln(chunks, model.hole_ln1)
        _append_linear(chunks, model.hole_fc2)
        _append_ln(chunks, model.hole_ln2)
        _append_tensor(chunks, model.hole_pos)

        _append_linear(chunks, model.opp_fc1)
        _append_ln(chunks, model.opp_ln1)
        _append_linear(chunks, model.opp_fc2)
        _append_ln(chunks, model.opp_ln2)

        # 4. Cross-attention
        ca = model.cross_attn
        _append_ln(chunks, ca.q_ln)
        _append_ln(chunks, ca.kv_ln)
        _append_linear(chunks, ca.q_proj)
        _append_linear(chunks, ca.kv_proj)
        _append_linear(chunks, ca.out_proj)
        _append_ln(chunks, ca.ffn_ln)
        _append_linear(chunks, ca.ffn1)
        _append_linear(chunks, ca.ffn2)

        # 5. Entity self-attention
        for layer in model.self_attn:
            _append_ln(chunks, layer.ln1)
            _append_linear(chunks, layer.qkv_proj)
            _append_linear(chunks, layer.out_proj)
            _append_ln(chunks, layer.ln2)
            _append_linear(chunks, layer.ffn1)
            _append_linear(chunks, layer.ffn2)

        # 5b. Bidirectional Entity-to-Hex Reverse Cross-Attention (HRM1 v2)
        rc = model.rev_cross_attn
        _append_ln(chunks, rc.q_ln)
        _append_ln(chunks, rc.kv_ln)
        _append_linear(chunks, rc.q_proj)
        _append_linear(chunks, rc.kv_proj)
        _append_linear(chunks, rc.out_proj)
        _append_ln(chunks, rc.ffn_ln)
        _append_linear(chunks, rc.ffn1)
        _append_linear(chunks, rc.ffn2)

        # 6. Global trunk
        _append_linear(chunks, model.trunk_in)
        _append_ln(chunks, model.trunk_in_ln)
        for blk in model.trunk_blocks:
            _append_ln(chunks, blk.ln)
            _append_linear(chunks, blk.fc1)
            _append_linear(chunks, blk.fc2)
        _append_ln(chunks, model.trunk_final_ln)

        # 7. Policy heads
        _append_linear(chunks, model.pol_choose_spirit)
        _append_linear(chunks, model.pol_pick_group)
        _append_linear(chunks, model.pol_draft_river)
        _append_linear(chunks, model.pol_draft_sanctuary)
        _append_linear(chunks, model.pol_place_hex)
        _append_linear(chunks, model.pol_place_glob)
        _append_linear(chunks, model.pol_place_out)
        _append_linear(chunks, model.pol_settle_q)
        _append_linear(chunks, model.pol_settle_k)
        _append_tensor(chunks, model.pol_settle_bias)
        _append_linear(chunks, model.pol_store_sanc)
        _append_linear(chunks, model.pol_end_turn)
        _append_linear(chunks, model.pol_solo_discard)

        # 8. Value heads
        _append_linear(chunks, model.val_hero_proj)
        for vh in (model.v_dec, model.v_after):
            _append_linear(chunks, vh.seat_proj)
            _append_linear(chunks, vh.glob_proj)
            _append_linear(chunks, vh.win_out)
            _append_linear(chunks, vh.pmf_out)

    flat_f16 = np.concatenate(chunks).astype("<f2", copy=False)
    num_params = int(flat_f16.size)
    payload = flat_f16.tobytes()
    crc = zlib.crc32(payload) & 0xFFFFFFFF

    header = struct.pack(
        HRM1_HEADER_FMT,
        HRM1_MAGIC,
        HRM1_VERSION,
        HRM1_QUANT_F16,
        cfg.d_hex,
        cfg.hex_blocks,
        cfg.d_card,
        cfg.attn_layers,
        cfg.attn_heads,
        cfg.d_trunk,
        cfg.d_v,
        OBS_HEX_DIM,
        OBS_CARD_DIM,
        OBS_OPP_DIM,
        OBS_GLOBAL_DIM,
        num_params,
        crc,
    )
    assert len(header) == HRM1_HEADER_BYTES
    return header + payload, num_params, crc


def export_hrm1_file(model: HarmoniesNet, path: str | Path) -> tuple[int, int]:
    """Atomically export `HarmoniesNet` to an `.hrm1` file on disk. Returns `(num_params, crc32)`."""
    blob, num_params, crc = export_hrm1_bytes(model)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(blob)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, target)
    return num_params, crc


def make_f16_dequantized_copy(model: HarmoniesNet) -> tuple[HarmoniesNet, torch.Tensor]:
    """Return a deep copy of `model` with all exported weights rounded f32->f16->f32,
    plus the f16-rounded fused `[73, d_card]` card embedding table for exact parity tests."""
    q_model = copy.deepcopy(model).eval()
    with torch.no_grad():
        fused = model.fused_card_embed().half().float()
        for name, param in q_model.named_parameters():
            if name.startswith(("card_id_emb.", "static_prop_proj.", "aux_")):
                continue
            param.copy_(param.half().float())
    return q_model, fused
