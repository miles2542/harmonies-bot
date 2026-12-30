from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import harmonies_py as hp
from training.export_weights import export_hrm1_bytes
from training.model import HarmoniesNet
from training.train_ppo import (
    AFT_OBS_KEYS,
    TrainConfig,
    _build_static_padded_comb_obs,
    _cooldown_start_step,
    _eval_pfsp_slot_logits,
    _rotate_abs_to_rel,
    _rotate_rel_to_abs,
    _select_amp_dtype,
    _value_vec_from_heads,
    compute_gae_and_targets,
    compute_masked_ppo_policy_loss,
    compute_sl_kl_coef,
    compute_wsd_lr,
    hl_gauss_targets,
    masked_pmf_loss,
    masked_value_loss,
    parse_args,
    train_ppo,
)


def test_hl_gauss_40bin_normalization_symmetry_and_gradients() -> None:
    vals = torch.tensor([20.0, 75.0, 117.5, 160.0, 215.0], dtype=torch.float32)
    probs = hl_gauss_targets(vals, num_bins=40, vmin=20.0, vmax=215.0, sigma=7.5)
    assert probs.shape == (5, 40)
    assert torch.all(torch.isfinite(probs))
    assert torch.all(probs > 0.0)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(5), atol=1e-5)

    # Midpoint 117.5 is symmetric between bin 19 (115.0) and bin 20 (120.0).
    mid = probs[2]
    assert torch.allclose(mid, torch.flip(mid, dims=[0]), atol=1e-5)

    # Verify finite CE gradients.
    logits = torch.zeros((5, 40), requires_grad=True)
    log_p = F.log_softmax(logits, dim=-1)
    loss = -(probs * log_p).sum(dim=-1).mean()
    loss.backward()
    assert logits.grad is not None
    assert torch.all(torch.isfinite(logits.grad))


def test_masked_ppo_policy_loss_zero_grad_leak_from_adversarial_non_hero_rows() -> None:
    new_logp = torch.tensor([-0.5, -1.2, 500.0, -500.0, -0.8], requires_grad=True)
    old_logp = torch.tensor([-0.6, -1.0, -500.0, 500.0, -0.8])
    advantages = torch.tensor([1.0, -0.5, 1e9, -1e9, 0.25])
    hero_mask = torch.tensor([True, True, False, False, True])

    pg_loss, clipfrac, approx_kl = compute_masked_ppo_policy_loss(
        new_logp, old_logp, advantages, hero_mask, clip_coef=0.2
    )
    assert torch.isfinite(pg_loss)
    assert torch.isfinite(clipfrac)
    assert torch.isfinite(approx_kl)

    pg_loss.backward()
    assert new_logp.grad is not None
    assert torch.all(torch.isfinite(new_logp.grad))
    # Non-hero indices (2, 3) MUST have exact 0.0 gradient.
    assert new_logp.grad[2].item() == 0.0
    assert new_logp.grad[3].item() == 0.0
    # Hero indices must receive non-zero gradients.
    assert new_logp.grad[0].item() != 0.0
    assert new_logp.grad[1].item() != 0.0


def test_wsd_lr_schedule_warmup_hold_and_cooldown() -> None:
    base_lr = 3e-4
    total = 1000
    lr0 = compute_wsd_lr(0, total, base_lr, warmup_frac=0.03, decay_mode="hold")
    lr_warm_end = compute_wsd_lr(30, total, base_lr, warmup_frac=0.03, decay_mode="hold")
    lr_mid = compute_wsd_lr(500, total, base_lr, warmup_frac=0.03, decay_mode="hold")
    lr_end_hold = compute_wsd_lr(1000, total, base_lr, warmup_frac=0.03, decay_mode="hold")

    assert 0.0 < lr0 < base_lr
    assert math.isclose(lr_warm_end, base_lr, rel_tol=1e-6)
    assert math.isclose(lr_mid, base_lr, rel_tol=1e-6)
    assert math.isclose(lr_end_hold, base_lr, rel_tol=1e-6)

    lr_cool_mid = compute_wsd_lr(515, total, base_lr, warmup_frac=0.03, decay_mode="cooldown", min_lr_frac=0.05)
    lr_cool_end = compute_wsd_lr(1000, total, base_lr, warmup_frac=0.03, decay_mode="cooldown", min_lr_frac=0.05)
    assert base_lr * 0.05 < lr_cool_mid < base_lr
    assert math.isclose(lr_cool_end, base_lr * 0.05, rel_tol=1e-5)


def test_rust_search_and_arena_determinism_and_completed_q_policy() -> None:
    model = HarmoniesNet("base")
    weights, _, _ = export_hrm1_bytes(model)

    adv1 = hp.rust_search_advise_from_seed(
        weights_bytes=weights,
        config_name="2p-crescendo-c",
        seed=1234,
        rollout_steps=16,
        sims=32,
        num_worlds=1,
        add_gumbel_noise=False,
    )
    adv2 = hp.rust_search_advise_from_seed(
        weights_bytes=weights,
        config_name="2p-crescendo-c",
        seed=1234,
        rollout_steps=16,
        sims=32,
        num_worlds=1,
        add_gumbel_noise=False,
    )
    assert adv1["best_action"] == adv2["best_action"]
    assert np.allclose(adv1["completed_q_policy"], adv2["completed_q_policy"], atol=1e-6)

    mask = adv1["action_mask"]
    pol = adv1["completed_q_policy"]
    assert mask[int(adv1["best_action"])] == 1
    assert np.isclose(pol.sum(), 1.0, atol=1e-4)
    assert np.all(pol[mask == 0] == 0.0)
    assert np.all(pol >= 0.0)

    arena = hp.rust_arena_eval(
        hero_spec="greedy",
        opp_spec="random",
        config_name="2p-arena",
        num_seeds=10,
        base_seed=42,
    )
    assert arena["hero_win_rate"] > 0.90


def test_value_vec_bootstrap_and_incomplete_rollout_value_supervision(tmp_path: Path) -> None:
    logits = torch.tensor(
        [[1.2, -0.4, 0.3, 9.0], [0.85, 5.0, -2.0, 3.0], [0.2, 0.5, -0.1, 0.9]],
        dtype=torch.float32,
    )
    seats = torch.tensor([2, 1, 4], dtype=torch.uint8)
    vecs = _value_vec_from_heads(logits, seats)
    assert vecs.shape == (3, 4)
    assert math.isclose(vecs[0, :2].sum().item(), 1.0, abs_tol=1e-5)
    assert vecs[0, 2:].abs().max().item() == 0.0
    assert math.isclose(vecs[1, 0].item(), 0.85, abs_tol=1e-5)
    assert vecs[1, 1:].abs().max().item() == 0.0
    assert math.isclose(vecs[2].sum().item(), 1.0, abs_tol=1e-5)

    # Very short rollout (8 steps) where 0 episodes finish must still train v_dec & v_after via TD(lambda).
    cfg = TrainConfig(
        preset="base",
        device="cpu",
        amp=False,
        seed=13,
        num_envs=8,
        num_steps=8,
        total_steps=64,
        update_epochs=1,
        minibatch_size=32,
        pfsp=True,
        eval_interval=0,
        out_dir=str(tmp_path / "short_td"),
    )
    summary = train_ppo(cfg)
    row = summary["last_metrics"]
    assert row["episodes_finished"] == 0
    assert row["v_dec_loss"] > 0.0 and math.isfinite(row["v_dec_loss"])
    assert math.isfinite(row["v_after_loss"])


def test_end_to_end_cpu_ppo_smoke_run(tmp_path: Path) -> None:
    cfg = TrainConfig(
        preset="base",
        device="cpu",
        amp=False,
        seed=7,
        num_envs=32,
        num_steps=32,
        total_steps=16_384,
        update_epochs=2,
        minibatch_size=256,
        pfsp=True,
        snapshot_interval=4,
        eval_interval=8,
        eval_seeds=4,
        eval_config="2p-arena",
        out_dir=str(tmp_path / "ppo_smoke"),
    )
    summary = train_ppo(cfg)
    assert summary["global_step"] == 16_384
    assert summary["update_idx"] == 16

    metrics_file = Path(summary["metrics_path"])
    lines = [json.loads(line) for line in metrics_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 16
    for row in lines:
        for k in ("pg_loss", "v_dec_loss", "v_after_loss", "pmf_loss", "aux_loss", "entropy", "kl_ema"):
            assert math.isfinite(row[k]), f"non-finite {k} in {row}"

    hrm1_path = Path(summary["latest_hrm1"])
    assert hrm1_path.exists()
    hrm1_bytes = hrm1_path.read_bytes()
    assert hrm1_bytes[:4] == b"HRM1"

    arena = hp.rust_arena_eval(
        hero_spec="nn:bytes",
        opp_spec="random",
        config_name="2p-arena",
        num_seeds=4,
        base_seed=99,
        hero_weights_bytes=hrm1_bytes,
    )
    assert arena["games_played"] == 8
    assert math.isfinite(arena["hero_mean_score"])


def test_select_amp_dtype_gates_native_bf16_by_compute_capability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cuda_dev = torch.device("cuda", 0)

    monkeypatch.setattr(torch.version, "hip", None)
    # Turing T4 (SM 7.5): PyTorch may report emulated BF16 as True when called without
    # including_emulation=False; selector must choose native FP16 + GradScaler.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (7, 5))
    monkeypatch.setattr(
        torch.cuda,
        "is_bf16_supported",
        lambda including_emulation=True: bool(including_emulation),
    )
    assert _select_amp_dtype(cuda_dev, True) == (True, torch.float16, True)

    # Ada L4 / Ampere A100 (SM >= 8.0) with native BF16 -> BF16 without GradScaler.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (8, 9))
    monkeypatch.setattr(
        torch.cuda,
        "is_bf16_supported",
        lambda including_emulation=True: True,
    )
    assert _select_amp_dtype(cuda_dev, True) == (True, torch.bfloat16, False)

    # SM >= 8.0 without native BF16 -> fallback to FP16 + GradScaler.
    monkeypatch.setattr(
        torch.cuda,
        "is_bf16_supported",
        lambda including_emulation=True: False,
    )
    assert _select_amp_dtype(cuda_dev, True) == (True, torch.float16, True)

    # Disabled AMP or CPU -> FP32 without GradScaler.
    assert _select_amp_dtype(cuda_dev, False) == (False, torch.float32, False)
    assert _select_amp_dtype(torch.device("cpu"), True) == (False, torch.float32, False)


def test_branchless_value_and_pmf_losses_parity_and_empty_mask_zero_grad() -> None:
    v_logits = torch.tensor(
        [
            [1.1, -0.3, 4.0, 2.0],
            [0.65, 3.0, -1.0, 0.5],
            [0.2, 0.7, -0.4, 0.1],
            [0.9, -0.9, 0.0, 0.0],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    targets = torch.tensor(
        [
            [0.7, 0.3, 0.0, 0.0],
            [0.55, 0.0, 0.0, 0.0],
            [0.2, 0.3, 0.5, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    seats = torch.tensor([2, 1, 3, 2], dtype=torch.uint8)
    scores = torch.tensor(
        [
            [90.0, 75.0, 0.0, 0.0],
            [82.0, 0.0, 0.0, 0.0],
            [70.0, 80.0, 95.0, 0.0],
            [60.0, 50.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    valid = torch.tensor([True, True, True, False], dtype=torch.bool)

    loss_v = masked_value_loss(v_logits, targets, seats, scores, valid)
    # Exact manual scalar reference for rows 0 (2P), 1 (1P), 2 (3P); row 3 masked out.
    lp0 = F.log_softmax(v_logits[0, :2], dim=-1)
    ce0 = -(targets[0, :2] * lp0).sum()
    sl1_1 = F.smooth_l1_loss(v_logits[1, 0], targets[1, 0])
    lp2 = F.log_softmax(v_logits[2, :3], dim=-1)
    ce2 = -(targets[2, :3] * lp2).sum()
    expected_v = (ce0 + sl1_1 + ce2) / 3.0
    assert math.isclose(loss_v.item(), expected_v.item(), abs_tol=1e-6)
    loss_v.backward()
    assert v_logits.grad is not None
    assert torch.all(torch.isfinite(v_logits.grad))
    assert v_logits.grad[3].abs().max().item() == 0.0

    # All-False mask (including degenerate seats==0 row) must return exact 0 loss & 0 grad.
    v2 = v_logits.detach().clone().requires_grad_(True)
    pmf_l = torch.randn((4, 4, 40), dtype=torch.float32, requires_grad=True)
    empty_valid = torch.zeros(4, dtype=torch.bool)
    zero_seats = torch.tensor([0, 2, 1, 4], dtype=torch.uint8)
    lv_zero = masked_value_loss(v2, targets, zero_seats, scores, empty_valid)
    lp_zero = masked_pmf_loss(pmf_l, scores, zero_seats, empty_valid)
    assert lv_zero.item() == 0.0
    assert lp_zero.item() == 0.0
    (lv_zero + lp_zero).backward()
    assert v2.grad is not None and v2.grad.abs().max().item() == 0.0
    assert pmf_l.grad is not None and pmf_l.grad.abs().max().item() == 0.0


def test_vectorized_gae_matches_scalar_reference_across_all_player_counts() -> None:
    rng = np.random.default_rng(12345)
    t_steps, n_envs = 20, 12
    env_np = np.array([1, 2, 3, 4, 2, 3, 4, 1, 2, 4, 3, 2], dtype=np.uint8)
    rb_active_seats = np.broadcast_to(env_np[None, :], (t_steps, n_envs)).copy()
    rb_active_player = np.zeros((t_steps, n_envs), dtype=np.int32)
    rb_after_seat = np.zeros((t_steps, n_envs), dtype=np.int32)
    for t in range(t_steps):
        for i in range(n_envs):
            rb_active_player[t, i] = int(rng.integers(0, int(env_np[i])))
            rb_after_seat[t, i] = int(rng.integers(0, int(env_np[i])))

    rb_val = rng.uniform(0.0, 1.0, size=(t_steps, n_envs)).astype(np.float32)
    rb_done = (rng.random((t_steps, n_envs)) < 0.12).astype(np.uint8)
    rb_has_after = (rng.random((t_steps, n_envs)) < 0.25).astype(np.uint8)
    rb_after_val = rng.uniform(0.0, 1.0, size=(t_steps, n_envs)).astype(np.float32)
    rb_after_val_vec = rng.uniform(0.0, 1.0, size=(t_steps, n_envs, 4)).astype(np.float32)
    rb_term_win = rng.uniform(0.0, 1.0, size=(t_steps, n_envs, 4)).astype(np.float32)
    rb_term_scores = rng.uniform(40.0, 140.0, size=(t_steps, n_envs, 4)).astype(np.float32)
    rb_term_cats = rng.uniform(0.0, 40.0, size=(t_steps, n_envs, 4, 9)).astype(np.float32)
    rb_term_cubes = rng.uniform(0.0, 20.0, size=(t_steps, n_envs, 4)).astype(np.float32)
    next_val_vecs_rel = rng.uniform(0.0, 1.0, size=(n_envs, 4)).astype(np.float32)
    next_ap = np.array([int(rng.integers(0, int(p))) for p in env_np], dtype=np.int32)

    gamma, gae_lambda, lambda_refill, lambda_round = 1.0, 0.95, 0.65, 0.85
    vec_out = compute_gae_and_targets(
        rb_active_seats=rb_active_seats,
        rb_active_player=rb_active_player,
        rb_val=rb_val,
        rb_done=rb_done,
        rb_has_after=rb_has_after,
        rb_after_val=rb_after_val,
        rb_after_val_vec=rb_after_val_vec,
        rb_after_seat=rb_after_seat,
        rb_term_win=rb_term_win,
        rb_term_scores=rb_term_scores,
        rb_term_cats=rb_term_cats,
        rb_term_cubes=rb_term_cubes,
        next_val_vecs_rel=next_val_vecs_rel,
        next_ap=next_ap,
        next_active_seats=env_np,
        gamma=gamma,
        gae_lambda=gae_lambda,
        lambda_refill=lambda_refill,
        lambda_round=lambda_round,
    )

    # Scalar reference matching the pre-vectorization loop.
    ref = {
        "adv_np": np.zeros((t_steps, n_envs), dtype=np.float32),
        "has_term_target": np.zeros((t_steps, n_envs), dtype=np.bool_),
        "dec_win_targ": np.zeros((t_steps, n_envs, 4), dtype=np.float32),
        "dec_score_targ": np.zeros((t_steps, n_envs, 4), dtype=np.float32),
        "dec_cat_targ": np.zeros((t_steps, n_envs, 4, 9), dtype=np.float32),
        "dec_cube_targ": np.zeros((t_steps, n_envs, 4), dtype=np.float32),
        "dec_turns_left": np.zeros((t_steps, n_envs), dtype=np.float32),
        "aft_win_targ": np.zeros((t_steps, n_envs, 4), dtype=np.float32),
        "aft_score_targ": np.zeros((t_steps, n_envs, 4), dtype=np.float32),
        "aft_has_val": np.zeros((t_steps, n_envs), dtype=np.bool_),
        "aft_has_term": np.zeros((t_steps, n_envs), dtype=np.bool_),
    }
    for i in range(n_envs):
        gae_by_seat = np.zeros(4, dtype=np.float32)
        next_v_abs = _rotate_rel_to_abs(next_val_vecs_rel[i], int(next_ap[i]), int(env_np[i]))
        next_v_by_seat = next_v_abs.copy()
        v_targ_abs = next_v_abs.copy()
        cur_has_term = False
        cur_win = np.zeros(4, dtype=np.float32)
        cur_scores = np.zeros(4, dtype=np.float32)
        cur_cats = np.zeros((4, 9), dtype=np.float32)
        cur_cubes = np.zeros(4, dtype=np.float32)
        cur_turns_rem = 0.0
        for t in range(t_steps - 1, -1, -1):
            np_t = int(rb_active_seats[t, i])
            ap_t = int(rb_active_player[t, i])
            done_t = rb_done[t, i] != 0
            if done_t:
                cur_has_term = True
                cur_win = rb_term_win[t, i].copy()
                cur_scores = rb_term_scores[t, i].copy()
                cur_cats = rb_term_cats[t, i].copy()
                cur_cubes = rb_term_cubes[t, i].copy()
                cur_turns_rem = 0.0
                gae_by_seat.fill(0.0)
                v_targ_abs.fill(0.0)
                next_v_by_seat.fill(0.0)
                for s in range(np_t):
                    tv = cur_win[s] if np_t >= 2 else (cur_scores[0] / 150.0)
                    next_v_by_seat[s] = tv
                    v_targ_abs[s] = tv
            ref["dec_win_targ"][t, i] = _rotate_abs_to_rel(v_targ_abs, ap_t, np_t)
            if cur_has_term:
                ref["has_term_target"][t, i] = True
                ref["dec_score_targ"][t, i] = _rotate_abs_to_rel(cur_scores, ap_t, np_t)
                for r in range(np_t):
                    abs_s = (ap_t + r) % np_t
                    ref["dec_cat_targ"][t, i, r] = cur_cats[abs_s]
                    ref["dec_cube_targ"][t, i, r] = cur_cubes[abs_s]
                ref["dec_turns_left"][t, i] = cur_turns_rem
            has_aft_t = rb_has_after[t, i] != 0
            if has_aft_t:
                aft_s = int(rb_after_seat[t, i])
                ref["aft_has_val"][t, i] = True
                ref["aft_win_targ"][t, i] = _rotate_abs_to_rel(v_targ_abs, aft_s, np_t)
                if cur_has_term:
                    ref["aft_has_term"][t, i] = True
                    ref["aft_score_targ"][t, i] = _rotate_abs_to_rel(cur_scores, aft_s, np_t)
                    cur_turns_rem += 1.0
                if not done_t:
                    v_targ_abs = (1.0 - lambda_round) * rb_after_val_vec[t, i] + lambda_round * v_targ_abs
            if done_t:
                r_t = cur_win[ap_t] if np_t >= 2 else (cur_scores[0] / 150.0)
                gae_by_seat[ap_t] = r_t - rb_val[t, i]
            elif has_aft_t and int(rb_after_seat[t, i]) == ap_t:
                v_after = float(rb_after_val[t, i])
                delta_dec = gamma * v_after - rb_val[t, i]
                delta_aft = gamma * next_v_by_seat[ap_t] - v_after
                gae_by_seat[ap_t] = delta_dec + gamma * lambda_refill * (
                    delta_aft + gamma * gae_lambda * gae_by_seat[ap_t]
                )
            else:
                delta = gamma * next_v_by_seat[ap_t] - rb_val[t, i]
                gae_by_seat[ap_t] = delta + gamma * gae_lambda * gae_by_seat[ap_t]
            ref["adv_np"][t, i] = gae_by_seat[ap_t]
            next_v_by_seat[ap_t] = float(rb_val[t, i])

    for key, expected in ref.items():
        got = vec_out[key]
        if expected.dtype == np.bool_:
            assert np.array_equal(got, expected), f"bool mismatch on {key}"
        else:
            assert np.allclose(got, expected, atol=1e-6), f"float mismatch on {key}"


def test_concatenated_decision_afterstate_forward_matches_separate_gradients() -> None:
    torch.manual_seed(321)
    m_sep = HarmoniesNet("base").train()
    m_cat = HarmoniesNet("base").train()
    m_cat.load_state_dict(m_sep.state_dict())

    b_dec, b_aft = 6, 4
    def _rand_obs(b: int) -> dict[str, torch.Tensor]:
        return {
            "hero_hex": torch.randn(b, 26, 56),
            "card_ids": torch.randint(0, 73, (b, 14), dtype=torch.uint8),
            "card_feats": torch.randn(b, 14, 24),
            "opp_card_ids": torch.randint(0, 73, (b, 3, 4), dtype=torch.uint8),
            "opp_feats": torch.randn(b, 3, 48),
            "holes": torch.randn(b, 5, 8),
            "global_feats": torch.randn(b, 64),
            "side_idx": torch.randint(0, 4, (b,), dtype=torch.uint8),
            "active_seats": torch.randint(1, 5, (b,), dtype=torch.uint8),
        }

    dec_obs = _rand_obs(b_dec)
    dec_mask = torch.ones(b_dec, 283, dtype=torch.uint8)
    dec_mask[:, 50:] = 0
    aft_obs = _rand_obs(b_aft)

    # Separate forward/backward
    o_d = m_sep(**dec_obs, action_mask=dec_mask, mask_illegal=True, return_aux=True)
    o_a = m_sep(**aft_obs, action_mask=None, mask_illegal=False, return_aux=False)
    loss_sep = (
        o_d["policy_logits"].masked_fill(dec_mask == 0, 0.0).pow(2).mean()
        + o_d["v_dec_win"].pow(2).mean()
        + o_d["pmf_dec"].pow(2).mean()
        + o_d["aux_cat_scores"].pow(2).mean()
        + o_d["aux_final_cubes"].pow(2).mean()
        + o_d["aux_turns_left"].pow(2).mean()
        + o_a["v_after_win"].pow(2).mean()
        + o_a["pmf_after"].pow(2).mean()
    )
    loss_sep.backward()

    # Concatenated forward/backward
    comb_obs = {k: torch.cat([dec_obs[k], aft_obs[k]], dim=0) for k in AFT_OBS_KEYS}
    o_c = m_cat(**comb_obs, action_mask=None, mask_illegal=False, return_aux=True)
    logits_c = o_c["policy_logits"][:b_dec].masked_fill(dec_mask == 0, -1e9)
    loss_cat = (
        logits_c.masked_fill(dec_mask == 0, 0.0).pow(2).mean()
        + o_c["v_dec_win"][:b_dec].pow(2).mean()
        + o_c["pmf_dec"][:b_dec].pow(2).mean()
        + o_c["aux_cat_scores"][:b_dec].pow(2).mean()
        + o_c["aux_final_cubes"][:b_dec].pow(2).mean()
        + o_c["aux_turns_left"][:b_dec].pow(2).mean()
        + o_c["v_after_win"][b_dec:].pow(2).mean()
        + o_c["pmf_after"][b_dec:].pow(2).mean()
    )
    loss_cat.backward()

    assert math.isclose(loss_sep.item(), loss_cat.item(), abs_tol=1e-5)
    for (name, p_sep), (_, p_cat) in zip(m_sep.named_parameters(), m_cat.named_parameters()):
        assert p_sep.grad is not None and p_cat.grad is not None, f"missing grad for {name}"
        max_diff = float((p_sep.grad - p_cat.grad).abs().max().item())
        assert max_diff < 1e-5, f"grad mismatch on {name}: max_diff={max_diff}"


def test_static_padded_aft_slot_and_tail_minibatch_gradient_parity() -> None:
    def _rand_obs(b: int) -> dict[str, torch.Tensor]:
        return {
            "hero_hex": torch.randn(b, 26, 56),
            "card_ids": torch.randint(0, 73, (b, 14), dtype=torch.uint8),
            "card_feats": torch.randn(b, 14, 24),
            "opp_card_ids": torch.randint(0, 73, (b, 3, 4), dtype=torch.uint8),
            "opp_feats": torch.randn(b, 3, 48),
            "holes": torch.randn(b, 5, 8),
            "global_feats": torch.randn(b, 64),
            "side_idx": torch.randint(0, 4, (b,), dtype=torch.uint8),
            "active_seats": torch.randint(1, 5, (b,), dtype=torch.uint8),
        }

    dec_slot = 16
    aft_slot = max(1, dec_slot // 4)  # 4 (25%)
    for b_dec, n_real in [(16, 0), (16, 3), (10, 2)]:
        torch.manual_seed(100 + b_dec * 10 + n_real)
        m_ref = HarmoniesNet("base").train()
        m_pad = HarmoniesNet("base").train()
        m_pad.load_state_dict(m_ref.state_dict())

        dec_obs = _rand_obs(b_dec)
        dec_mask = torch.ones(b_dec, 283, dtype=torch.uint8)
        dec_mask[:, 40:] = 0
        aft_obs = _rand_obs(max(1, n_real + 2))
        a_idx = torch.arange(n_real, dtype=torch.long) if n_real > 0 else None

        # Reference unpadded forward+backward
        o_d = m_ref(**dec_obs, action_mask=dec_mask, mask_illegal=True, return_aux=True)
        loss_ref = (
            o_d["policy_logits"].masked_fill(dec_mask == 0, 0.0).pow(2).mean()
            + o_d["v_dec_win"].pow(2).mean()
            + o_d["pmf_dec"].pow(2).mean()
            + o_d["aux_cat_scores"].pow(2).mean()
            + o_d["aux_final_cubes"].pow(2).mean()
            + o_d["aux_turns_left"].pow(2).mean()
        )
        if n_real > 0 and a_idx is not None:
            o_a = m_ref(
                **{k: v[a_idx] for k, v in aft_obs.items()},
                action_mask=None,
                mask_illegal=False,
                return_aux=False,
            )
            loss_ref = loss_ref + o_a["v_after_win"].pow(2).mean() + o_a["pmf_after"].pow(2).mean()
        loss_ref.backward()

        # Static-padded [dec_slot + aft_slot] forward+backward
        comb_obs, got_real = _build_static_padded_comb_obs(dec_obs, aft_obs, a_idx, dec_slot, aft_slot)
        assert got_real == n_real
        assert comb_obs["hero_hex"].shape[0] == dec_slot + aft_slot
        o_p = m_pad(**comb_obs, action_mask=None, mask_illegal=False, return_aux=True)
        logits_p = o_p["policy_logits"][:b_dec].masked_fill(dec_mask == 0, -1e9)
        loss_pad = (
            logits_p.masked_fill(dec_mask == 0, 0.0).pow(2).mean()
            + o_p["v_dec_win"][:b_dec].pow(2).mean()
            + o_p["pmf_dec"][:b_dec].pow(2).mean()
            + o_p["aux_cat_scores"][:b_dec].pow(2).mean()
            + o_p["aux_final_cubes"][:b_dec].pow(2).mean()
            + o_p["aux_turns_left"][:b_dec].pow(2).mean()
        )
        if got_real > 0:
            loss_pad = (
                loss_pad
                + o_p["v_after_win"][dec_slot : dec_slot + got_real].pow(2).mean()
                + o_p["pmf_after"][dec_slot : dec_slot + got_real].pow(2).mean()
            )
        loss_pad.backward()

        assert math.isclose(loss_ref.item(), loss_pad.item(), abs_tol=1e-5)
        for (name, p_ref), (_, p_pad) in zip(m_ref.named_parameters(), m_pad.named_parameters()):
            if p_ref.grad is None:
                assert p_pad.grad is None or float(p_pad.grad.abs().max().item()) == 0.0, (
                    f"unexpected grad leak (b_dec={b_dec}, n_real={n_real}) on {name}"
                )
                continue
            assert p_pad.grad is not None, f"missing grad for {name}"
            diff = float((p_ref.grad - p_pad.grad).abs().max().item())
            assert diff < 1e-5, f"grad mismatch (b_dec={b_dec}, n_real={n_real}) on {name}: {diff}"

    # Overflow guard: verify zero afterstates are dropped when n_aft > aft_slot * num_mbs.
    n_aft = 11
    num_mbs = 2
    aft_perm = torch.arange(n_aft, dtype=torch.long)
    aft_mb_size = max(1, math.ceil(n_aft / num_mbs))
    aft_cursor = 0
    visited: list[int] = []
    for _ in range(num_mbs):
        take = min(aft_mb_size, aft_slot)
        a_idx = aft_perm[aft_cursor : aft_cursor + take]
        aft_cursor += int(a_idx.shape[0])
        visited.extend(a_idx.tolist())
    while aft_cursor < n_aft:
        a_idx = aft_perm[aft_cursor : aft_cursor + aft_slot]
        aft_cursor += int(a_idx.shape[0])
        visited.extend(a_idx.tolist())
    assert visited == list(range(n_aft))


def test_shared_pfsp_opp_exec_model_foreach_copy_parity() -> None:
    torch.manual_seed(777)
    n_envs = 12
    b_pfsp = 5
    opp_models = [HarmoniesNet("base").eval() for _ in range(3)]
    for i, om in enumerate(opp_models):
        torch.manual_seed(1000 + i)
        with torch.no_grad():
            for p in om.parameters():
                p.normal_(mean=0.0, std=0.05)
    opp_slot_params = [list(om.parameters()) for om in opp_models]
    opp_exec_model = HarmoniesNet("base").eval()
    opp_exec_params = list(opp_exec_model.parameters())

    obs_t = {
        "hero_hex": torch.randn(n_envs, 26, 56),
        "card_ids": torch.randint(0, 73, (n_envs, 14), dtype=torch.uint8),
        "card_feats": torch.randn(n_envs, 14, 24),
        "opp_card_ids": torch.randint(0, 73, (n_envs, 3, 4), dtype=torch.uint8),
        "opp_feats": torch.randn(n_envs, 3, 48),
        "holes": torch.randn(n_envs, 5, 8),
        "global_feats": torch.randn(n_envs, 64),
        "side_idx": torch.randint(0, 4, (n_envs,), dtype=torch.uint8),
        "active_seats": torch.randint(1, 5, (n_envs,), dtype=torch.uint8),
        "action_mask": torch.ones(n_envs, 283, dtype=torch.uint8),
    }
    obs_t["action_mask"][:, 60:] = 0

    # Test single-chunk (padded to b_pfsp) and multi-chunk (> b_pfsp) slots.
    slot_tests = [
        (0, np.array([1, 4, 9], dtype=np.int64)),
        (1, np.array([0, 2, 3, 5, 6, 8, 11], dtype=np.int64)),
        (2, np.array([7], dtype=np.int64)),
    ]
    with torch.no_grad():
        for slot, idxs in slot_tests:
            idx_t, got_logits = _eval_pfsp_slot_logits(
                opp_exec_model,
                opp_exec_params,
                opp_slot_params[slot],
                obs_t,
                idxs,
                b_pfsp,
                device=torch.device("cpu"),
                pad_to_static=True,
                amp_enabled=False,
                amp_dtype=torch.float32,
                use_cudagraphs=False,
            )
            ref_obs = {k: v.index_select(0, idx_t) for k, v in obs_t.items()}
            ref_logits = opp_models[slot](**ref_obs, return_aux=False)["policy_logits"].to(torch.float32)
            diff = float((got_logits - ref_logits).abs().max().item())
            assert diff < 1e-5, f"slot {slot} parity mismatch: max_diff={diff}"

        # Refresh slot 0 in-place via load_state_dict and verify foreach_copy_ picks up new weights.
        opp_models[0].load_state_dict(opp_models[2].state_dict())
        idx_t, refreshed_logits = _eval_pfsp_slot_logits(
            opp_exec_model,
            opp_exec_params,
            opp_slot_params[0],
            obs_t,
            np.array([0, 3, 6], dtype=np.int64),
            b_pfsp,
            device=torch.device("cpu"),
            pad_to_static=True,
            amp_enabled=False,
            amp_dtype=torch.float32,
            use_cudagraphs=False,
        )
        ref2 = opp_models[2](
            **{k: v.index_select(0, idx_t) for k, v in obs_t.items()}, return_aux=False
        )["policy_logits"].to(torch.float32)
        assert float((refreshed_logits - ref2).abs().max().item()) < 1e-5


def test_sl_kl_anchor_schedule_training_skip_and_resume_continuity(tmp_path: Path) -> None:
    assert compute_sl_kl_coef(0, 0.0, 20_000_000) == 0.0
    assert math.isclose(compute_sl_kl_coef(0, 0.05, 1000), 0.05, rel_tol=1e-6)
    assert math.isclose(compute_sl_kl_coef(500, 0.05, 1000), 0.025, rel_tol=1e-6)
    assert compute_sl_kl_coef(1000, 0.05, 1000) == 0.0
    assert compute_sl_kl_coef(5000, 0.05, 1000) == 0.0
    assert math.isclose(compute_sl_kl_coef(0, 0.03, 1000, 0.008), 0.03, rel_tol=1e-6)
    assert math.isclose(compute_sl_kl_coef(500, 0.03, 1000, 0.008), 0.019, rel_tol=1e-6)
    assert math.isclose(compute_sl_kl_coef(1000, 0.03, 1000, 0.008), 0.008, rel_tol=1e-6)
    assert math.isclose(compute_sl_kl_coef(5000, 0.03, 1000, 0.008), 0.008, rel_tol=1e-6)
    assert math.isclose(compute_sl_kl_coef(2000, 0.03, 1000, 0.05), 0.03, rel_tol=1e-6)
    assert compute_sl_kl_coef(2000, 0.03, 1000, -0.01) == 0.0

    # Create a distinct frozen SL checkpoint.
    torch.manual_seed(999)
    sl_model = HarmoniesNet("base").eval()
    with torch.no_grad():
        for p in sl_model.parameters():
            p.normal_(mean=0.0, std=0.04)
    sl_ckpt_path = tmp_path / "frozen_sl.pt"
    torch.save({"preset": "base", "model": sl_model.state_dict()}, sl_ckpt_path)

    run_dir = tmp_path / "ppo_sl_anchor"
    # 2 updates (batch_size = 8 * 16 = 128), decay_steps = 256 -> active on upd 1 & 2.
    cfg1 = TrainConfig(
        preset="base",
        device="cpu",
        amp=False,
        seed=42,
        num_envs=8,
        num_steps=16,
        total_steps=256,
        lambda_refill=0.92,
        lambda_round=0.95,
        sl_anchor_checkpoint=str(sl_ckpt_path),
        sl_kl_coef=0.05,
        sl_kl_decay_steps=256,
        update_epochs=1,
        minibatch_size=64,
        pfsp=False,
        eval_interval=0,
        out_dir=str(run_dir),
    )
    train_ppo(cfg1)
    rows1 = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows1) == 2
    assert math.isclose(rows1[0]["eff_sl_kl_coef"], 0.05, abs_tol=1e-6)
    assert rows1[0]["kl_sl"] > 0.0 and math.isfinite(rows1[0]["kl_sl"])
    assert math.isclose(rows1[1]["eff_sl_kl_coef"], 0.025, abs_tol=1e-6)
    assert rows1[1]["kl_sl"] > 0.0 and math.isfinite(rows1[1]["kl_sl"])

    # Verify ema_model in saved checkpoint was NOT overwritten by frozen SL weights.
    ckpt_after = torch.load(run_dir / "latest.pt", map_location="cpu", weights_only=False)
    ema_diff = max(
        float((ckpt_after["ema_model"][k] - sl_model.state_dict()[k]).abs().max().item())
        for k in sl_model.state_dict()
        if ckpt_after["ema_model"][k].is_floating_point()
    )
    assert ema_diff > 1e-3

    # Resume for 1 more update (global_step=256 >= sl_kl_decay_steps=256 -> skipped cleanly).
    cfg2 = TrainConfig(
        preset="base",
        device="cpu",
        amp=False,
        seed=42,
        num_envs=8,
        num_steps=16,
        total_steps=384,
        lambda_refill=0.92,
        lambda_round=0.95,
        sl_anchor_checkpoint=str(sl_ckpt_path),
        sl_kl_coef=0.05,
        sl_kl_decay_steps=256,
        update_epochs=1,
        minibatch_size=64,
        pfsp=False,
        eval_interval=0,
        resume=str(run_dir),
        out_dir=str(run_dir),
    )
    train_ppo(cfg2)
    rows2 = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows2) == 3
    assert rows2[2]["eff_sl_kl_coef"] == 0.0
    assert rows2[2]["kl_sl"] == 0.0

    # Resume with non-zero floor (global_step=384 >= sl_kl_decay_steps=256 -> holds floor).
    cfg3 = TrainConfig(
        preset="base",
        device="cpu",
        amp=False,
        seed=42,
        num_envs=8,
        num_steps=16,
        total_steps=512,
        lambda_refill=0.92,
        lambda_round=0.95,
        sl_anchor_checkpoint=str(sl_ckpt_path),
        sl_kl_coef=0.05,
        sl_kl_floor=0.008,
        sl_kl_decay_steps=256,
        update_epochs=1,
        minibatch_size=64,
        pfsp=False,
        eval_interval=0,
        resume=str(run_dir),
        out_dir=str(run_dir),
    )
    train_ppo(cfg3)
    rows3 = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows3) == 4
    assert math.isclose(rows3[3]["eff_sl_kl_coef"], 0.008, abs_tol=1e-6)
    assert rows3[3]["kl_sl"] > 0.0 and math.isfinite(rows3[3]["kl_sl"])


def test_parse_args_horizon_and_sl_anchor_flags() -> None:
    cfg_default = parse_args([])
    assert math.isclose(cfg_default.lambda_refill, 0.65, rel_tol=1e-6)
    assert math.isclose(cfg_default.lambda_round, 0.85, rel_tol=1e-6)
    assert cfg_default.sl_anchor_checkpoint == ""
    assert cfg_default.sl_kl_coef == 0.0
    assert cfg_default.sl_kl_floor == 0.0
    assert cfg_default.sl_kl_decay_steps == 20_000_000

    cfg_custom = parse_args(
        [
            "--lambda-refill",
            "0.92",
            "--lambda-round",
            "0.95",
            "--num-steps",
            "128",
            "--sl-anchor-checkpoint",
            "best_sl.pt",
            "--sl-kl-coef",
            "0.04",
            "--sl-kl-floor",
            "0.008",
            "--sl-kl-decay-steps",
            "15000000",
        ]
    )
    assert math.isclose(cfg_custom.lambda_refill, 0.92, rel_tol=1e-6)
    assert math.isclose(cfg_custom.lambda_round, 0.95, rel_tol=1e-6)
    assert cfg_custom.num_steps == 128
    assert cfg_custom.sl_anchor_checkpoint == "best_sl.pt"
    assert math.isclose(cfg_custom.sl_kl_coef, 0.04, rel_tol=1e-6)
    assert math.isclose(cfg_custom.sl_kl_floor, 0.008, rel_tol=1e-6)
    assert cfg_custom.sl_kl_decay_steps == 15_000_000


def test_ppo_cooldown_best_metric_reset_and_resume_continuity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Pure helper & CLI defaults.
    assert _cooldown_start_step(10_000, 0.03, "hold", 2_000) is None
    assert _cooldown_start_step(10_000, 0.03, "cooldown", 0) is None
    assert _cooldown_start_step(10_000, 0.03, "cooldown", 2_000) == 8_000
    assert parse_args([]).best_after_cooldown is True
    assert parse_args(["--no-best-after-cooldown"]).best_after_cooldown is False

    # 2. End-to-end PPO run crossing WSD cooldown boundary + resume continuity.
    # batch_size = 4 * 8 = 32; total_steps = 160 (5 updates: 32, 64, 96, 128, 160).
    # cooldown_steps = 64 -> cooldown_start = 160 - 64 = 96.
    eval_schedule = {
        1: (0.99, 150.0),  # step 32 (pre-cooldown noisy spike)
        2: (0.95, 140.0),  # step 64 (pre-cooldown)
        3: (0.70, 100.0),  # step 96 (cooldown start -> best_metric resets; 0.70 becomes new best!)
        4: (0.60, 95.0),   # step 128 (post-resume, lower than 0.70 -> must NOT overwrite best!)
        5: (0.65, 98.0),   # step 160 (post-resume, lower than 0.70 -> must NOT overwrite best!)
    }
    eval_calls = {"greedy_idx": 0}

    def _fake_arena_eval(**kwargs: object) -> dict[str, float]:
        if kwargs.get("opp_spec") == "greedy":
            eval_calls["greedy_idx"] += 1
            wr, sc = eval_schedule[eval_calls["greedy_idx"]]
            return {"hero_win_rate": wr, "hero_mean_score": sc}
        return {"hero_win_rate": 0.90, "hero_mean_score": 110.0}

    monkeypatch.setattr("training.train_ppo.hp.rust_arena_eval", _fake_arena_eval)

    # Stop cleanly after update 3 (step 96) to test resume continuity inside cooldown.
    import time as _time

    real_monotonic = _time.monotonic
    t0 = real_monotonic()
    clock_state = {"after_eval_3": False}

    def _fake_monotonic() -> float:
        if eval_calls["greedy_idx"] >= 3:
            return t0 + 999.0
        return t0 + 0.1

    monkeypatch.setattr("training.train_ppo.time.monotonic", _fake_monotonic)

    run_dir = tmp_path / "ppo_cooldown_gate"
    res1 = train_ppo(
        TrainConfig(
            preset="base",
            device="cpu",
            amp=False,
            seed=23,
            num_envs=4,
            num_steps=8,
            total_steps=160,
            decay_mode="cooldown",
            cooldown_steps=64,
            best_after_cooldown=True,
            update_epochs=1,
            minibatch_size=16,
            pfsp=False,
            eval_interval=1,
            eval_seeds=2,
            save_interval_sec=3600.0,
            max_wall_sec=10.0,
            out_dir=str(run_dir),
        )
    )
    assert res1["status"] == "wall_limit_clean"
    assert res1["global_step"] == 96
    assert (run_dir / "best.hrm1").is_file()
    assert (run_dir / "best_pre_cooldown.hrm1").is_file()

    ckpt1 = torch.load(run_dir / "latest.pt", map_location="cpu", weights_only=False)
    assert ckpt1["best_metric_reset_for_cooldown"] is True
    expected_step96_metric = 0.70 + 1e-4 * 100.0
    assert math.isclose(float(ckpt1["best_metric"]), expected_step96_metric, rel_tol=1e-6)
    best_bytes_step96 = (run_dir / "best.hrm1").read_bytes()

    # Resume inside cooldown: best_metric must NOT reset a second time!
    monkeypatch.setattr("training.train_ppo.time.monotonic", real_monotonic)
    res2 = train_ppo(
        TrainConfig(
            preset="base",
            device="cpu",
            amp=False,
            seed=23,
            num_envs=4,
            num_steps=8,
            total_steps=160,
            decay_mode="cooldown",
            cooldown_steps=64,
            best_after_cooldown=True,
            update_epochs=1,
            minibatch_size=16,
            pfsp=False,
            eval_interval=1,
            eval_seeds=2,
            save_interval_sec=3600.0,
            max_wall_sec=0.0,
            resume=str(run_dir),
            out_dir=str(run_dir),
        )
    )
    assert res2["status"] == "completed"
    assert res2["global_step"] == 160
    ckpt2 = torch.load(run_dir / "latest.pt", map_location="cpu", weights_only=False)
    assert ckpt2["best_metric_reset_for_cooldown"] is True
    assert math.isclose(float(ckpt2["best_metric"]), expected_step96_metric, rel_tol=1e-6)
    assert (run_dir / "best.hrm1").read_bytes() == best_bytes_step96

    # 3. Verify best_after_cooldown=False preserves pre-cooldown spike and creates no archive.
    eval_calls["greedy_idx"] = 0
    run_disabled = tmp_path / "ppo_cooldown_disabled"
    res_dis = train_ppo(
        TrainConfig(
            preset="base",
            device="cpu",
            amp=False,
            seed=23,
            num_envs=4,
            num_steps=8,
            total_steps=160,
            decay_mode="cooldown",
            cooldown_steps=64,
            best_after_cooldown=False,
            update_epochs=1,
            minibatch_size=16,
            pfsp=False,
            eval_interval=1,
            eval_seeds=2,
            out_dir=str(run_disabled),
        )
    )
    assert res_dis["status"] == "completed"
    assert not (run_disabled / "best_pre_cooldown.hrm1").exists()
    ckpt_dis = torch.load(run_disabled / "latest.pt", map_location="cpu", weights_only=False)
    assert ckpt_dis["best_metric_reset_for_cooldown"] is False
    assert math.isclose(float(ckpt_dis["best_metric"]), 0.99 + 1e-4 * 150.0, rel_tol=1e-6)
