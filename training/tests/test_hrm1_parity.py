"""Exact PyTorch <-> Rust HRM1 parity and gradient-flow verification tests."""

from __future__ import annotations

import struct
import zlib

import harmonies_py as hp
import numpy as np
import pytest
import torch

from training.export_weights import HRM1_HEADER_BYTES, export_hrm1_bytes, make_f16_dequantized_copy
from training.model import (
    NUM_ACTIONS,
    OBS_CARD_DIM,
    OBS_CARD_SLOTS,
    OBS_GLOBAL_DIM,
    OBS_HEX_COUNT,
    OBS_HEX_DIM,
    OBS_HOLE_COUNT,
    OBS_HOLE_DIM,
    OBS_OPP_ACTIVE_CARDS,
    OBS_OPP_COUNT,
    OBS_OPP_DIM,
    PRESETS,
    HarmoniesNet,
)


def _sample_diverse_batch(n: int = 32, seed: int = 42) -> dict[str, np.ndarray]:
    """Roll out real games spanning all 4 board sides (A, B, C, D) and Crescendo."""
    env = hp.HarmoniesVecEnv(
        num_envs=n,
        seed=seed,
        mode_mix={
            "players": {1: 0.2, 2: 0.3, 3: 0.25, 4: 0.25},
            "sides": {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25},
            "profiles": {
                "base": 0.25,
                "spirit": 0.25,
                "arena_b_pulse": 0.25,
                "crescendo_full": 0.25,
            },
        },
        use_canonical_mask=True,
        auto_step_forced=True,
    )
    obs = {
        "hero_hex": np.zeros((n, OBS_HEX_COUNT, OBS_HEX_DIM), dtype=np.float32),
        "card_ids": np.zeros((n, OBS_CARD_SLOTS), dtype=np.uint8),
        "card_feats": np.zeros((n, OBS_CARD_SLOTS, OBS_CARD_DIM), dtype=np.float32),
        "opp_card_ids": np.zeros((n, OBS_OPP_COUNT, OBS_OPP_ACTIVE_CARDS), dtype=np.uint8),
        "opp_feats": np.zeros((n, OBS_OPP_COUNT, OBS_OPP_DIM), dtype=np.float32),
        "holes": np.zeros((n, OBS_HOLE_COUNT, OBS_HOLE_DIM), dtype=np.float32),
        "global_feats": np.zeros((n, OBS_GLOBAL_DIM), dtype=np.float32),
        "side_idx": np.zeros((n,), dtype=np.uint8),
        "active_seats": np.zeros((n,), dtype=np.uint8),
        "action_mask": np.zeros((n, NUM_ACTIONS), dtype=np.uint8),
    }
    step = {
        "done": np.zeros((n,), dtype=np.uint8),
        "win_targets": np.zeros((n, 4), dtype=np.float32),
        "final_scores": np.zeros((n, 4), dtype=np.float32),
        "final_cat_scores": np.zeros((n, 4, 9), dtype=np.float32),
        "final_cubes": np.zeros((n, 4), dtype=np.float32),
        "episode_turns": np.zeros((n,), dtype=np.int32),
        "has_afterstate": np.zeros((n,), dtype=np.uint8),
        "afterstate_seat": np.zeros((n,), dtype=np.uint8),
        "after_hero_hex": np.zeros((n, OBS_HEX_COUNT, OBS_HEX_DIM), dtype=np.float32),
        "after_card_ids": np.zeros((n, OBS_CARD_SLOTS), dtype=np.uint8),
        "after_card_feats": np.zeros((n, OBS_CARD_SLOTS, OBS_CARD_DIM), dtype=np.float32),
        "after_opp_card_ids": np.zeros((n, OBS_OPP_COUNT, OBS_OPP_ACTIVE_CARDS), dtype=np.uint8),
        "after_opp_feats": np.zeros((n, OBS_OPP_COUNT, OBS_OPP_DIM), dtype=np.float32),
        "after_holes": np.zeros((n, OBS_HOLE_COUNT, OBS_HOLE_DIM), dtype=np.float32),
        "after_global_feats": np.zeros((n, OBS_GLOBAL_DIM), dtype=np.float32),
        "after_side_idx": np.zeros((n,), dtype=np.uint8),
        "after_active_seats": np.zeros((n,), dtype=np.uint8),
    }
    env.encode_into(**obs)

    rng = np.random.default_rng(seed)
    # Advance 18 random legal steps so boards, cards, cubes, and opponents are richly populated
    for _ in range(18):
        actions = np.empty((n,), dtype=np.uint16)
        for i in range(n):
            legal = np.flatnonzero(obs["action_mask"][i])
            actions[i] = int(legal[rng.integers(0, len(legal))])
        env.step_into(actions, **obs, **step)

    assert set(obs["side_idx"].tolist()) == {0, 1, 2, 3}, "batch must cover all 4 board sides"
    return obs


@pytest.mark.parametrize("preset", ["base", "medium", "large", "xlarge"])
def test_pytorch_rust_hrm1_parity(preset: str) -> None:
    torch.manual_seed(1234)
    batch = _sample_diverse_batch(n=32, seed=77)

    model = HarmoniesNet(PRESETS[preset]).eval()
    blob, num_params, crc = export_hrm1_bytes(model)

    # Verify header, param count, and CRC-32 match Rust codec
    assert len(blob) == HRM1_HEADER_BYTES + num_params * 2
    hdr = struct.unpack("<4s15I", blob[:HRM1_HEADER_BYTES])
    assert hdr[0] == b"HRM1"
    assert hdr[14] == num_params
    assert hdr[15] == crc
    assert (zlib.crc32(blob[HRM1_HEADER_BYTES:]) & 0xFFFFFFFF) == crc

    rust_out = hp.rust_hrm1_forward_batch(
        blob,
        batch["hero_hex"],
        batch["card_ids"],
        batch["card_feats"],
        batch["opp_card_ids"],
        batch["opp_feats"],
        batch["holes"],
        batch["global_feats"],
        batch["side_idx"],
        batch["active_seats"],
        batch["action_mask"],
        mask_illegal=True,
    )

    t_in = {
        "hero_hex": torch.from_numpy(batch["hero_hex"]),
        "card_ids": torch.from_numpy(batch["card_ids"]),
        "card_feats": torch.from_numpy(batch["card_feats"]),
        "opp_card_ids": torch.from_numpy(batch["opp_card_ids"]),
        "opp_feats": torch.from_numpy(batch["opp_feats"]),
        "holes": torch.from_numpy(batch["holes"]),
        "global_feats": torch.from_numpy(batch["global_feats"]),
        "side_idx": torch.from_numpy(batch["side_idx"]),
        "active_seats": torch.from_numpy(batch["active_seats"]),
        "action_mask": torch.from_numpy(batch["action_mask"]),
    }

    with torch.no_grad():
        # 1. Full f32 PyTorch vs f16-exported Rust (< 5e-3 tolerance)
        pt_f32 = model(**t_in, mask_illegal=True)
        for key in ("policy_logits", "v_dec_win", "pmf_dec", "v_after_win", "pmf_after"):
            pt_arr = pt_f32[key].numpy()
            rs_arr = rust_out[key]
            assert pt_arr.shape == rs_arr.shape
            max_diff = float(np.max(np.abs(pt_arr - rs_arr)))
            assert max_diff < 5e-3, f"[{preset}] f32 vs rust {key} max_diff={max_diff:.6f}"

        # 2. f16-dequantized PyTorch vs Rust (< 1e-4 exact arithmetic parity)
        q_model, q_fused = make_f16_dequantized_copy(model)
        pt_q = q_model(**t_in, mask_illegal=True, fused_card_embed_override=q_fused)
        for key in ("policy_logits", "v_dec_win", "pmf_dec", "v_after_win", "pmf_after"):
            pt_arr = pt_q[key].numpy()
            rs_arr = rust_out[key]
            max_diff = float(np.max(np.abs(pt_arr - rs_arr)))
            assert max_diff < 1e-4, f"[{preset}] dequant vs rust {key} max_diff={max_diff:.6f}"


def test_hrm1_all_trainable_params_receive_finite_nonzero_gradients() -> None:
    torch.manual_seed(999)
    batch = _sample_diverse_batch(n=32, seed=101)
    model = HarmoniesNet("base").train()

    out = model(
        hero_hex=torch.from_numpy(batch["hero_hex"]),
        card_ids=torch.from_numpy(batch["card_ids"]),
        card_feats=torch.from_numpy(batch["card_feats"]),
        opp_card_ids=torch.from_numpy(batch["opp_card_ids"]),
        opp_feats=torch.from_numpy(batch["opp_feats"]),
        holes=torch.from_numpy(batch["holes"]),
        global_feats=torch.from_numpy(batch["global_feats"]),
        side_idx=torch.from_numpy(batch["side_idx"]),
        active_seats=torch.from_numpy(batch["active_seats"]),
        action_mask=None,
        mask_illegal=False,
        return_aux=True,
    )

    loss = (
        out["policy_logits"].pow(2).mean()
        + out["v_dec_win"].pow(2).mean()
        + out["pmf_dec"].pow(2).mean()
        + out["v_after_win"].pow(2).mean()
        + out["pmf_after"].pow(2).mean()
        + out["aux_cat_scores"].pow(2).mean()
        + out["aux_final_cubes"].pow(2).mean()
        + out["aux_turns_left"].pow(2).mean()
    )
    loss.backward()

    zero_grad_params: list[str] = []
    non_finite_params: list[str] = []
    for name, param in model.named_parameters():
        assert param.requires_grad
        if param.grad is None:
            zero_grad_params.append(f"{name} (None)")
            continue
        if not torch.isfinite(param.grad).all():
            non_finite_params.append(name)
        if float(param.grad.abs().max()) == 0.0:
            zero_grad_params.append(f"{name} (all zero)")

    assert not non_finite_params, f"Non-finite gradients in: {non_finite_params}"
    assert not zero_grad_params, f"Zero/missing gradients in: {zero_grad_params}"


def test_hrm1_fp16_legal_mask_no_overflow_and_strict_legacy_checkpoint_load() -> None:
    torch.manual_seed(2026)
    batch = _sample_diverse_batch(n=16, seed=88)
    model = HarmoniesNet("base").eval()

    # Non-persistent optimization buffers must stay absent from state_dict so legacy
    # checkpoints load cleanly with strict=True.
    sd = model.state_dict()
    for forbidden_buf in (
        "nb_table_flat_pad",
        "hex_inactive_mask_table",
        "hex_active_inv_count_table",
        "opp_idx_plus1",
        "hole_present_one",
    ):
        assert forbidden_buf not in sd, f"non-persistent buffer leaked into state_dict: {forbidden_buf}"

    reloaded = HarmoniesNet("base").eval()
    reloaded.load_state_dict(sd, strict=True)

    # Simulate FP16 compute path: masking with MASKED_LOGIT (-1e9) must upcast to float32
    # rather than overflowing float16 (max finite 65,504).
    t_f16 = {
        "hero_hex": torch.from_numpy(batch["hero_hex"]).half(),
        "card_ids": torch.from_numpy(batch["card_ids"]),
        "card_feats": torch.from_numpy(batch["card_feats"]).half(),
        "opp_card_ids": torch.from_numpy(batch["opp_card_ids"]),
        "opp_feats": torch.from_numpy(batch["opp_feats"]).half(),
        "holes": torch.from_numpy(batch["holes"]).half(),
        "global_feats": torch.from_numpy(batch["global_feats"]).half(),
        "side_idx": torch.from_numpy(batch["side_idx"]),
        "active_seats": torch.from_numpy(batch["active_seats"]),
        "action_mask": torch.from_numpy(batch["action_mask"]),
    }
    model_f16 = HarmoniesNet("base").eval()
    model_f16.load_state_dict(sd, strict=True)
    model_f16 = model_f16.half()
    with torch.no_grad():
        out_f16 = model_f16(**t_f16, mask_illegal=True)

    logits = out_f16["policy_logits"]
    assert logits.dtype == torch.float32
    assert torch.all(torch.isfinite(logits))
    illegal = t_f16["action_mask"] == 0
    assert illegal.any()
    assert torch.all(logits[illegal] == -1e9)
    assert torch.all(torch.isfinite(out_f16["v_dec_win"]))
    assert torch.all(torch.isfinite(out_f16["v_after_win"]))


def test_hrm1_v1_checkpoint_backwards_compat() -> None:
    """Verify Rust PyO3 bridge loads and evaluates HRM1 v1 checkpoints alongside v2."""
    import struct
    import zlib

    # Build a valid synthetic HRM1 v1 base checkpoint (hex=40, card=16, no rev_cross_attn).
    dh, blocks, dc, layers, heads, dt, dv = 96, 6, 64, 2, 4, 256, 64
    lin = lambda i, o: i * o + o
    ln = lambda d: 2 * d
    trunk_in = 2 * dh + 4 * dc + 64
    n_params = (
        lin(12, 32) + lin(32, 2 * dh) + lin(32, 2 * dt)
        + lin(40, dh) + blocks * (ln(dh) + 7 * dh + lin(2 * dh, dh) + lin(3 * dh, dh) + lin(dh, dh)) + ln(dh)
        + 73 * dc
        + lin(dc + 16, dc) + ln(dc) + lin(dc, dc) + ln(dc) + 14 * dc
        + lin(8, dc) + ln(dc) + lin(dc, dc) + ln(dc) + 5 * dc
        + lin(dc + 48, dc) + ln(dc) + lin(dc, dc) + ln(dc)
        + ln(dc) + ln(dh) + lin(dc, dc) + lin(dh, 2 * dc) + lin(dc, dc) + ln(dc) + lin(dc, 2 * dc) + lin(2 * dc, dc)
        + layers * (ln(dc) + lin(dc, 3 * dc) + lin(dc, dc) + ln(dc) + lin(dc, 2 * dc) + lin(2 * dc, dc))
        + lin(trunk_in, dt) + ln(dt) + 2 * (ln(dt) + lin(dt, dt) + lin(dt, dt)) + ln(dt)
        + 4 * lin(dc + dt, 1) + lin(dh, dh) + lin(dt, dh) + lin(dh, 6) + lin(dc, dv) + lin(dh, dv) + 1
        + lin(dc + dt, 1) + lin(dt, 1) + lin(dc + dt, 1)
        + lin(dt, dc) + 2 * (lin(dc, dv) + lin(dt, dv) + lin(dv, 1) + lin(dv, 40))
    )
    rng = np.random.default_rng(777)
    payload = rng.uniform(-0.02, 0.02, size=(n_params,)).astype("<f2").tobytes()
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = struct.pack(
        "<4s15I",
        b"HRM1", 1, 0,
        dh, blocks, dc, layers, heads, dt, dv,
        40, 16, 48, 64,
        n_params, crc,
    )
    v1_bytes = header + payload

    # Forward batch accepts both v2-shaped (56/24) and v1-shaped (40/16) inputs on a v1 net.
    batch = _sample_diverse_batch(n=8, seed=55)
    out_from_v2 = hp.rust_hrm1_forward_batch(
        v1_bytes,
        batch["hero_hex"], batch["card_ids"], batch["card_feats"],
        batch["opp_card_ids"], batch["opp_feats"], batch["holes"],
        batch["global_feats"], batch["side_idx"], batch["active_seats"],
        batch["action_mask"], True,
    )
    out_from_v1 = hp.rust_hrm1_forward_batch(
        v1_bytes,
        np.ascontiguousarray(batch["hero_hex"][:, :, :40]),
        batch["card_ids"],
        np.ascontiguousarray(batch["card_feats"][:, :, :16]),
        batch["opp_card_ids"], batch["opp_feats"], batch["holes"],
        batch["global_feats"], batch["side_idx"], batch["active_seats"],
        batch["action_mask"], True,
    )
    assert np.allclose(out_from_v2["policy_logits"], out_from_v1["policy_logits"], atol=1e-6)
    assert np.allclose(out_from_v2["v_dec_win"], out_from_v1["v_dec_win"], atol=1e-6)

    # Head-to-head v2 vs v1 arena via rust_arena_eval
    v2_bytes, _, _ = export_hrm1_bytes(HarmoniesNet("base").eval())
    res = hp.rust_arena_eval(
        "nn:bytes", "nn:bytes",
        config_name="2p-arena",
        num_seeds=1,
        base_seed=99,
        hero_weights_bytes=v2_bytes,
        opp_weights_bytes=v1_bytes,
    )
    assert res["games_played"] == 2
