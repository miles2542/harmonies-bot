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
    _rotate_abs_to_rel,
    _rotate_rel_to_abs,
    _select_amp_dtype,
    _value_vec_from_heads,
    compute_gae_and_targets,
    compute_masked_ppo_policy_loss,
    compute_wsd_lr,
    hl_gauss_targets,
    masked_pmf_loss,
    masked_value_loss,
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
            "hero_hex": torch.randn(b, 26, 40),
            "card_ids": torch.randint(0, 73, (b, 14), dtype=torch.uint8),
            "card_feats": torch.randn(b, 14, 16),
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
