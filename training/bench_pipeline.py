"""Throughput benchmark for HarmoniesVecEnv, Rust HRM1 eval, and PyTorch HRM1."""

from __future__ import annotations

import time

import harmonies_py as hp
import numpy as np
import torch

from training.export_weights import export_hrm1_bytes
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
    HarmoniesNet,
)


def _alloc_obs(n: int) -> dict[str, np.ndarray]:
    return {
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


def _alloc_step(n: int) -> dict[str, np.ndarray]:
    return {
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


def bench_vec_env(num_envs: int, steps: int = 400) -> tuple[float, dict[str, np.ndarray]]:
    env = hp.HarmoniesVecEnv(
        num_envs=num_envs,
        seed=2026,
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
    obs = _alloc_obs(num_envs)
    step = _alloc_step(num_envs)
    env.encode_into(**obs)

    # Warmup
    for _ in range(20):
        actions = np.argmax(obs["action_mask"], axis=1).astype(np.uint16)
        env.step_into(actions, **obs, **step)

    t0 = time.perf_counter()
    for _ in range(steps):
        actions = np.argmax(obs["action_mask"], axis=1).astype(np.uint16)
        env.step_into(actions, **obs, **step)
    elapsed = time.perf_counter() - t0
    steps_per_sec = (num_envs * steps) / elapsed
    print(
        f"HarmoniesVecEnv N={num_envs:<3d} | {steps_per_sec:10.0f} steps/sec "
        f"({num_envs * steps} steps in {elapsed:.3f}s, {elapsed / steps * 1000:.2f} ms/batch)"
    )
    return steps_per_sec, obs


def bench_pytorch_hrm1(obs: dict[str, np.ndarray], iters: int = 5) -> None:
    n = obs["side_idx"].shape[0]
    model = HarmoniesNet("base")
    t_in = {
        "hero_hex": torch.from_numpy(obs["hero_hex"]),
        "card_ids": torch.from_numpy(obs["card_ids"]),
        "card_feats": torch.from_numpy(obs["card_feats"]),
        "opp_card_ids": torch.from_numpy(obs["opp_card_ids"]),
        "opp_feats": torch.from_numpy(obs["opp_feats"]),
        "holes": torch.from_numpy(obs["holes"]),
        "global_feats": torch.from_numpy(obs["global_feats"]),
        "side_idx": torch.from_numpy(obs["side_idx"]),
        "active_seats": torch.from_numpy(obs["active_seats"]),
        "action_mask": torch.from_numpy(obs["action_mask"]),
    }

    # Eval forward
    model.eval()
    with torch.no_grad():
        _ = model(**t_in)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = model(**t_in)
        dt_fwd = (time.perf_counter() - t0) / iters
    print(
        f"PyTorch HRM1 base fwd       (B={n}) | {dt_fwd * 1000:7.1f} ms/batch "
        f"({n / dt_fwd:7.0f} states/sec)"
    )

    # Train forward + backward
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    out = model(**t_in, return_aux=True)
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
    opt.step()
    opt.zero_grad(set_to_none=True)

    t0 = time.perf_counter()
    for _ in range(iters):
        out = model(**t_in, return_aux=True)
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
        opt.step()
        opt.zero_grad(set_to_none=True)
    dt_train = (time.perf_counter() - t0) / iters
    print(
        f"PyTorch HRM1 base fwd+bwd   (B={n}) | {dt_train * 1000:7.1f} ms/batch "
        f"({n / dt_train:7.0f} states/sec)"
    )

    # Rust eval_hrm1_batch throughput (parallel rayon)
    model.eval()
    blob, _, _ = export_hrm1_bytes(model)
    _ = hp.rust_hrm1_forward_batch(
        blob,
        obs["hero_hex"],
        obs["card_ids"],
        obs["card_feats"],
        obs["opp_card_ids"],
        obs["opp_feats"],
        obs["holes"],
        obs["global_feats"],
        obs["side_idx"],
        obs["active_seats"],
        obs["action_mask"],
        True,
    )
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = hp.rust_hrm1_forward_batch(
            blob,
            obs["hero_hex"],
            obs["card_ids"],
            obs["card_feats"],
            obs["opp_card_ids"],
            obs["opp_feats"],
            obs["holes"],
            obs["global_feats"],
            obs["side_idx"],
            obs["active_seats"],
            obs["action_mask"],
            True,
        )
    dt_rs = (time.perf_counter() - t0) / iters
    print(
        f"Rust rayon eval_hrm1_batch  (B={n}) | {dt_rs * 1000:7.1f} ms/batch "
        f"({n / dt_rs:7.0f} states/sec)"
    )


def main() -> None:
    print(f"PyTorch {torch.__version__} (threads={torch.get_num_threads()})")
    bench_vec_env(256, steps=400)
    _, obs512 = bench_vec_env(512, steps=400)
    bench_pytorch_hrm1(obs512, iters=5)


if __name__ == "__main__":
    main()
