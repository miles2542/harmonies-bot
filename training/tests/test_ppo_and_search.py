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
    TrainConfig,
    _value_vec_from_heads,
    compute_masked_ppo_policy_loss,
    compute_wsd_lr,
    hl_gauss_targets,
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
