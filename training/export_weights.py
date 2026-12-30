"""HRM1 IEEE-754 f16 weight exporter and CRC-32 binary codec."""

from __future__ import annotations

import copy
import os
import struct
import zlib
from pathlib import Path

import numpy as np
import torch

from training.model import (
    OBS_CARD_DIM,
    OBS_GLOBAL_DIM,
    OBS_HEX_DIM,
    OBS_OPP_DIM,
    PRESETS,
    HarmoniesNet,
    Hrm1Config,
)

HRM1_MAGIC = b"HRM1"
HRM1_VERSION = 2
HRM1_QUANT_F16 = 0
HRM1_HEADER_FMT = "<4s15I"
HRM1_HEADER_BYTES = 64


def _hrm1_tensors(model: HarmoniesNet, fused: torch.Tensor):
    # 1. FiLM
    yield from model.film_fc1.parameters()
    yield from model.film_hex.parameters()
    yield from model.film_trunk.parameters()

    # 2. Hex-Spatial trunk
    yield from model.hex_stem.parameters()
    for blk in model.hex_blocks:
        yield from blk.ln.parameters()
        yield blk.dw_w
        yield from blk.gp_proj.parameters()
        yield from blk.pw1.parameters()
        yield from blk.pw2.parameters()
    yield from model.hex_final_ln.parameters()

    # 3. Fused card embedding [73, d_card] (row 0 strictly 0)
    yield fused

    # 3a-c. Entity tokenizers
    yield from model.card_fc1.parameters()
    yield from model.card_ln1.parameters()
    yield from model.card_fc2.parameters()
    yield from model.card_ln2.parameters()
    yield model.card_pos

    yield from model.hole_fc1.parameters()
    yield from model.hole_ln1.parameters()
    yield from model.hole_fc2.parameters()
    yield from model.hole_ln2.parameters()
    yield model.hole_pos

    yield from model.opp_fc1.parameters()
    yield from model.opp_ln1.parameters()
    yield from model.opp_fc2.parameters()
    yield from model.opp_ln2.parameters()

    # 4. Cross-attention
    ca = model.cross_attn
    yield from ca.q_ln.parameters()
    yield from ca.kv_ln.parameters()
    yield from ca.q_proj.parameters()
    yield from ca.kv_proj.parameters()
    yield from ca.out_proj.parameters()
    yield from ca.ffn_ln.parameters()
    yield from ca.ffn1.parameters()
    yield from ca.ffn2.parameters()

    # 5. Entity self-attention
    for layer in model.self_attn:
        yield from layer.ln1.parameters()
        yield from layer.qkv_proj.parameters()
        yield from layer.out_proj.parameters()
        yield from layer.ln2.parameters()
        yield from layer.ffn1.parameters()
        yield from layer.ffn2.parameters()

    # 5b. Bidirectional Entity-to-Hex Reverse Cross-Attention (HRM1 v2)
    rc = model.rev_cross_attn
    yield from rc.q_ln.parameters()
    yield from rc.kv_ln.parameters()
    yield from rc.q_proj.parameters()
    yield from rc.kv_proj.parameters()
    yield from rc.out_proj.parameters()
    yield from rc.ffn_ln.parameters()
    yield from rc.ffn1.parameters()
    yield from rc.ffn2.parameters()

    # 6. Global trunk
    yield from model.trunk_in.parameters()
    yield from model.trunk_in_ln.parameters()
    for blk in model.trunk_blocks:
        yield from blk.ln.parameters()
        yield from blk.fc1.parameters()
        yield from blk.fc2.parameters()
    yield from model.trunk_final_ln.parameters()

    # 7. Policy heads
    yield from model.pol_choose_spirit.parameters()
    yield from model.pol_pick_group.parameters()
    yield from model.pol_draft_river.parameters()
    yield from model.pol_draft_sanctuary.parameters()
    yield from model.pol_place_hex.parameters()
    yield from model.pol_place_glob.parameters()
    yield from model.pol_place_out.parameters()
    yield from model.pol_settle_q.parameters()
    yield from model.pol_settle_k.parameters()
    yield model.pol_settle_bias
    yield from model.pol_store_sanc.parameters()
    yield from model.pol_end_turn.parameters()
    yield from model.pol_solo_discard.parameters()

    # 8. Value heads
    yield from model.val_hero_proj.parameters()
    for vh in (model.v_dec, model.v_after):
        yield from vh.seat_proj.parameters()
        yield from vh.glob_proj.parameters()
        yield from vh.win_out.parameters()
        yield from vh.pmf_out.parameters()


@torch.no_grad()
def load_hrm1_model(blob: bytes) -> HarmoniesNet:
    """Decode v2 inference weights, including the already-fused embedding table."""

    header = struct.unpack_from(HRM1_HEADER_FMT, blob)
    payload = memoryview(blob)[HRM1_HEADER_BYTES:]
    if (header[:3] != (HRM1_MAGIC, HRM1_VERSION, HRM1_QUANT_F16)
            or header[10:14] != (OBS_HEX_DIM, OBS_CARD_DIM, OBS_OPP_DIM, OBS_GLOBAL_DIM)
            or len(payload) != 2 * header[14] or zlib.crc32(payload) != header[15]):
        raise ValueError("invalid HRM1 v2 payload")
    cfg = Hrm1Config(*header[3:10])
    if cfg not in PRESETS.values():
        raise ValueError("GPU search requires a supported network preset")
    model = HarmoniesNet(cfg).eval()
    model.static_prop_proj.weight.zero_()
    model.static_prop_proj.bias.zero_()
    flat = torch.from_numpy(np.frombuffer(payload, dtype="<f2").astype(np.float32))
    offset = 0
    for tensor in _hrm1_tensors(model, model.card_id_emb.weight):
        stop = offset + tensor.numel()
        tensor.copy_(flat[offset:stop].view_as(tensor))
        offset = stop
    if offset != flat.numel():
        raise ValueError("HRM1 parameter count mismatch")
    return model


@torch.no_grad()
def export_hrm1_bytes(model: HarmoniesNet) -> tuple[bytes, int, int]:
    """Serialize the exact 64-byte header and f16 payload in Rust wire order."""
    cfg = model.cfg
    chunks = [t.detach().cpu().contiguous().numpy().astype(np.float16).ravel()
              for t in _hrm1_tensors(model, model.fused_card_embed())]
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
