from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import pytest
import torch

import harmonies_py as hp
from training.generate_reanalyze_shards import ShardGenConfig, generate_reanalyze_shards
from training.model import HarmoniesNet
from training.reanalyze import (
    ReanalyzeConfig,
    _eval_reanalyze_val,
    _eval_reanalyze_val_stream,
    _inspect_npz_counts,
    _load_shard_chunk,
    _strip_orig_mod_prefix,
    parse_args as parse_reanalyze_args,
    plan_shard_split,
    train_reanalyze,
)
from training.train_ppo import (
    TrainConfig,
    _atomic_export_hrm1,
    _load_optimizer_state,
    _load_scaler_state,
    compute_wsd_lr,
    train_ppo,
)
from training.train_sl import (
    SlConfig,
    assert_no_heldout_leakage,
    train_sl,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_synthetic_splits(path: Path) -> None:
    payload = {
        "splits": {
            "heldout_test": ["100000001", "100000002"],
            "val_sl": ["200000001"],
            "train_sl": ["300000001", "300000002"],
        },
        "files": {
            "100000001": "harmonies_replay_100000001.json",
            "100000002": "harmonies_replay_100000002.json",
            "200000001": "harmonies_replay_200000001.json",
            "300000001": "harmonies_replay_300000001.json",
            "300000002": "harmonies_replay_300000002.json",
        },
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_sl_heldout_leakage_guard_and_smoke(tmp_path: Path) -> None:
    splits_file = tmp_path / "_splits.json"
    _write_synthetic_splits(splits_file)

    # Clean train/val IDs must pass the guard.
    assert_no_heldout_leakage(
        [tmp_path / "harmonies_replay_300000001.json"],
        [tmp_path / "harmonies_replay_200000001.json"],
        splits_file,
    )

    # Leaking a held-out ID in train_paths must raise RuntimeError before any I/O.
    with pytest.raises(RuntimeError, match="leakage"):
        assert_no_heldout_leakage(
            [tmp_path / "harmonies_replay_100000001.json"],
            [tmp_path / "harmonies_replay_200000001.json"],
            splits_file,
        )

    # Leaking a held-out ID in val_paths via train_sl must also raise RuntimeError immediately.
    with pytest.raises(RuntimeError, match="leakage"):
        train_sl(
            SlConfig(
                train_paths=(str(tmp_path / "harmonies_replay_300000001.json"),),
                val_paths=(str(tmp_path / "harmonies_replay_100000002.json"),),
                forbidden_splits=str(splits_file),
                preset="base",
                device="cpu",
                amp=False,
                epochs=1,
                out_dir=str(tmp_path / "sl_should_abort"),
            )
        )

    # If local replay splits exist, also run a real 2-epoch CPU SL training smoke test.
    local_splits = REPO_ROOT / ".scratch" / "bga_replays" / "_splits.json"
    if not local_splits.is_file():
        return

    data = json.loads(local_splits.read_text(encoding="utf-8"))
    splits_map = data.get("splits", data)
    files_map = data.get("files", {})
    base_dir = local_splits.parent

    def _resolve(ids: list[str], limit: int) -> tuple[str, ...]:
        out: list[str] = []
        for tid in ids[:limit]:
            fname = files_map.get(str(tid), f"harmonies_replay_{tid}.json")
            p = Path(fname)
            if not p.is_absolute():
                p = base_dir / p
            if p.is_file():
                out.append(str(p))
        return tuple(out)

    held_paths = _resolve(list(splits_map.get("heldout_test", [])), 1)
    tr_paths = _resolve(list(splits_map.get("train_sl", [])), 2)
    va_paths = _resolve(list(splits_map.get("val_sl", [])), 1)
    assert held_paths and tr_paths and va_paths

    # Passing a real held-out replay into train_sl must be blocked.
    with pytest.raises(RuntimeError, match="leakage"):
        train_sl(
            SlConfig(
                train_paths=(held_paths[0],),
                val_paths=va_paths,
                forbidden_splits=str(local_splits),
                preset="base",
                device="cpu",
                amp=False,
                epochs=1,
                out_dir=str(tmp_path / "sl_real_abort"),
            )
        )

    sl_out = tmp_path / "sl_run"
    summary = train_sl(
        SlConfig(
            train_paths=tr_paths,
            val_paths=va_paths,
            forbidden_splits=str(local_splits),
            preset="base",
            device="cpu",
            amp=False,
            epochs=2,
            batch_size=32,
            lr=1e-3,
            label_smoothing=0.05,
            seed=7,
            out_dir=str(sl_out),
        )
    )
    assert summary["status"] == "completed"
    assert math.isfinite(summary["best_val_nll"])
    assert (sl_out / "best_sl.pt").is_file()
    assert (sl_out / "best_sl.hrm1").is_file()
    assert (sl_out / "sl_metrics.jsonl").is_file()
    assert (sl_out / "run_state.json").is_file()

    # Check finite training loss and valid exported .hrm1 bytes.
    lines = [
        json.loads(line)
        for line in (sl_out / "sl_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == 2
    assert all(math.isfinite(row["train_loss"]) for row in lines)
    assert all(math.isfinite(row["val_nll"]) for row in lines)

    # Verify exported SL weights run cleanly in Rust Arena.
    w_bytes = (sl_out / "best_sl.hrm1").read_bytes()
    arena = hp.rust_arena_eval(
        hero_spec="nn:bytes",
        opp_spec="greedy",
        config_name="2p-arena",
        num_seeds=1,
        base_seed=11,
        hero_weights_bytes=w_bytes,
    )
    assert math.isfinite(float(arena["hero_win_rate"]))


def test_wsd_cooldown_schedule() -> None:
    base_lr = 3e-4
    total_steps = 10_000
    warmup_frac = 0.1  # 1,000 steps
    cooldown_steps = 2_000  # starts at 8,000
    min_lr_frac = 0.05

    # Warmup starts small and hits base_lr at step 1,000.
    lr0 = compute_wsd_lr(
        0, total_steps, base_lr, warmup_frac=warmup_frac, decay_mode="cooldown",
        min_lr_frac=min_lr_frac, cooldown_steps=cooldown_steps,
    )
    lr_warm_end = compute_wsd_lr(
        1_000, total_steps, base_lr, warmup_frac=warmup_frac, decay_mode="cooldown",
        min_lr_frac=min_lr_frac, cooldown_steps=cooldown_steps,
    )
    assert lr0 < base_lr
    assert math.isclose(lr_warm_end, base_lr, rel_tol=1e-6)

    # Flat hold from warmup end right up to cooldown start (step 8,000), zero cliff.
    lr_mid = compute_wsd_lr(
        5_000, total_steps, base_lr, warmup_frac=warmup_frac, decay_mode="cooldown",
        min_lr_frac=min_lr_frac, cooldown_steps=cooldown_steps,
    )
    lr_cool_start = compute_wsd_lr(
        8_000, total_steps, base_lr, warmup_frac=warmup_frac, decay_mode="cooldown",
        min_lr_frac=min_lr_frac, cooldown_steps=cooldown_steps,
    )
    assert math.isclose(lr_mid, base_lr, rel_tol=1e-6)
    assert math.isclose(lr_cool_start, base_lr, rel_tol=1e-6)

    # Monotonic smooth cosine decay over final cooldown_steps down to min_lr_frac * base_lr.
    lr_cool_mid = compute_wsd_lr(
        9_000, total_steps, base_lr, warmup_frac=warmup_frac, decay_mode="cooldown",
        min_lr_frac=min_lr_frac, cooldown_steps=cooldown_steps,
    )
    lr_end = compute_wsd_lr(
        10_000, total_steps, base_lr, warmup_frac=warmup_frac, decay_mode="cooldown",
        min_lr_frac=min_lr_frac, cooldown_steps=cooldown_steps,
    )
    expected_mid = base_lr * (min_lr_frac + (1.0 - min_lr_frac) * 0.5)
    assert math.isclose(lr_cool_mid, expected_mid, rel_tol=1e-6)
    assert math.isclose(lr_end, base_lr * min_lr_frac, rel_tol=1e-6)

    # Hold mode stays flat all the way to total_steps.
    lr_hold_end = compute_wsd_lr(
        10_000, total_steps, base_lr, warmup_frac=warmup_frac, decay_mode="hold",
        min_lr_frac=min_lr_frac, cooldown_steps=cooldown_steps,
    )
    assert math.isclose(lr_hold_end, base_lr, rel_tol=1e-6)


def test_ppo_sl_init_wall_limit_and_cross_account_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Create a warm-start checkpoint with non-zero step/update metadata.
    init_model = HarmoniesNet("base")
    sl_ckpt_path = tmp_path / "sl_warmstart.pt"
    torch.save(
        {
            "preset": "base",
            "model": init_model.state_dict(),
            "global_step": 999_999,
            "update_idx": 777,
        },
        sl_ckpt_path,
    )

    # 2. Run PPO from --init-checkpoint with a deterministic wall-clock stop after 1+ updates.
    # Advance synthetic monotonic clock only after rollout/update 1 has run.
    real_monotonic = time.monotonic
    clock_state = {"calls": 0, "t0": real_monotonic()}

    def _fake_monotonic() -> float:
        clock_state["calls"] += 1
        # Keep early init + first update under budget, then cross max_wall_sec on next loop check.
        if clock_state["calls"] <= 4:
            return clock_state["t0"] + 0.1 * clock_state["calls"]
        return clock_state["t0"] + 500.0

    monkeypatch.setattr("training.train_ppo.time.monotonic", _fake_monotonic)

    run1_dir = tmp_path / "account_a_run"
    res1 = train_ppo(
        TrainConfig(
            preset="base",
            device="cpu",
            amp=False,
            seed=19,
            num_envs=4,
            num_steps=8,
            total_steps=160,
            update_epochs=1,
            minibatch_size=16,
            pfsp=True,
            pfsp_active_k=2,
            snapshot_interval=1,
            eval_interval=0,
            milestone_interval_steps=64,
            save_interval_sec=3600.0,
            max_wall_sec=10.0,
            init_checkpoint=str(sl_ckpt_path),
            out_dir=str(run1_dir),
        )
    )

    # Verify --init-checkpoint reset global_step/update_idx (not 999_999) and hit wall_limit_clean.
    assert res1["status"] == "wall_limit_clean"
    assert res1["update_idx"] == 1
    assert res1["global_step"] == 32
    assert (run1_dir / "latest.pt").is_file()
    assert (run1_dir / "latest.hrm1").is_file()
    assert (run1_dir / "pfsp_pool.pt").is_file()
    assert (run1_dir / "run_state.json").is_file()

    state1 = json.loads((run1_dir / "run_state.json").read_text(encoding="utf-8"))
    assert state1["status"] == "wall_limit_clean"
    assert state1["global_step"] == 32
    assert state1["latest_pt"] == "latest.pt"
    assert state1["pfsp_pool_pt"] == "pfsp_pool.pt"
    # Ensure no absolute paths leaked into run_state.json.
    for key in ("latest_pt", "latest_hrm1", "pfsp_pool_pt", "best_hrm1"):
        val = state1.get(key)
        if val is not None:
            assert not Path(val).is_absolute()
            assert "/" not in val and "\\" not in val

    pool1_payload = torch.load(run1_dir / "pfsp_pool.pt", map_location="cpu", weights_only=False)
    assert len(pool1_payload["recent"]) >= 1
    # Verify f16 quantization in pfsp_pool.pt.
    first_sd = pool1_payload["recent"][0]["state_dict"]
    assert any(t.dtype == torch.float16 for t in first_sd.values())

    # 3. Cross-account directory-copy resume: copy directory to a new location and remove original.
    monkeypatch.setattr("training.train_ppo.time.monotonic", real_monotonic)
    run2_dir = tmp_path / "account_b_copied_run"
    shutil.copytree(run1_dir, run2_dir)
    shutil.rmtree(run1_dir)

    res2 = train_ppo(
        TrainConfig(
            preset="base",
            device="cpu",
            amp=False,
            seed=19,
            num_envs=4,
            num_steps=8,
            total_steps=96,
            update_epochs=1,
            minibatch_size=16,
            pfsp=True,
            pfsp_active_k=2,
            snapshot_interval=1,
            eval_interval=0,
            milestone_interval_steps=64,
            save_interval_sec=3600.0,
            max_wall_sec=0.0,
            resume=str(run2_dir),
            out_dir=str(run2_dir),
        )
    )

    assert res2["status"] == "completed"
    assert res2["global_step"] == 96
    assert res2["update_idx"] == 3
    assert math.isfinite(float(res2["last_metrics"]["pg_loss"]))
    assert math.isfinite(float(res2["last_metrics"]["v_dec_loss"]))

    # Verify milestone .hrm1 was exported when crossing step 64.
    milestones = sorted((run2_dir / "milestones").glob("*.hrm1"))
    assert len(milestones) >= 1

    # Verify PFSP pool grew monotonically across the cross-account resume.
    pool2_payload = torch.load(run2_dir / "pfsp_pool.pt", map_location="cpu", weights_only=False)
    assert len(pool2_payload["recent"]) > len(pool1_payload["recent"])


def test_reanalyze_e2e_and_shard_resume(tmp_path: Path) -> None:
    # 1. Export a small base model to .hrm1 + .pt.
    model = HarmoniesNet("base")
    weights_hrm1 = tmp_path / "seed_model.hrm1"
    weights_pt = tmp_path / "seed_model.pt"
    _atomic_export_hrm1(model, weights_hrm1)
    torch.save({"preset": "base", "model": model.state_dict()}, weights_pt)
    w_bytes = weights_hrm1.read_bytes()

    # 2. Direct Rust batch sanity check: 4 games, sims=16.
    raw = hp.rust_generate_reanalyze_batch(
        weights_bytes=w_bytes,
        num_games=4,
        base_seed=101,
        sims=16,
        num_worlds=1,
        c_puct=1.5,
        c_scale=50.0,
        temperature=1.0,
        temp_drop_turn=8,
        num_threads=2,
    )
    assert int(raw["num_games"]) == 4
    n_dec = int(raw["num_decisions"])
    n_aft = int(raw["num_afterstates"])
    assert n_dec > 0
    assert n_aft > 0

    for k, v in raw.items():
        if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.floating):
            assert np.isfinite(v).all(), f"non-finite values in {k}"

    pi = raw["dec_pi_search"]
    mask = raw["dec_action_mask"] != 0
    # Every pi_search row must sum to ~1.0 and put zero mass on illegal actions.
    row_sums = pi.sum(axis=-1)
    assert np.allclose(row_sums, 1.0, atol=1e-4)
    illegal_mass = np.where(~mask, pi, 0.0).max()
    assert float(illegal_mass) <= 1e-6

    # 3. Shard generator + --resume skip test.
    shards_dir = tmp_path / "shards"
    gen1 = generate_reanalyze_shards(
        ShardGenConfig(
            weights=str(weights_hrm1),
            output_dir=str(shards_dir),
            num_games=4,
            num_shards=2,
            seed=202,
            sims=16,
            num_worlds=1,
            threads=2,
            tag="test_r",
            resume=False,
        )
    )
    assert gen1["status"] == "completed"
    assert gen1["generated_shards"] == 2
    assert gen1["skipped_shards"] == 0
    assert (shards_dir / "shards_manifest.json").is_file()
    assert (shards_dir / "test_r_shard_0000.npz").is_file()
    assert (shards_dir / "test_r_shard_0001.npz").is_file()

    # Re-run with resume=True and 3 shards: first 2 must be skipped, only 3rd generated.
    gen2 = generate_reanalyze_shards(
        ShardGenConfig(
            weights=str(weights_hrm1),
            output_dir=str(shards_dir),
            num_games=6,
            num_shards=3,
            seed=202,
            sims=16,
            num_worlds=1,
            threads=2,
            tag="test_r",
            resume=True,
        )
    )
    assert gen2["status"] == "completed"
    assert gen2["skipped_shards"] == 2
    assert gen2["generated_shards"] == 1
    assert gen2["completed_shards"] == 3
    assert (shards_dir / "test_r_shard_0002.npz").is_file()

    manifest = json.loads((shards_dir / "shards_manifest.json").read_text(encoding="utf-8"))
    assert manifest["completed_shards"] == 3
    assert manifest["skipped_shards"] == 2

    # 4. Run Reanalyze distillation trainer for 2 epochs on CPU.
    re_out = tmp_path / "reanalyze_out"
    re_res = train_reanalyze(
        ReanalyzeConfig(
            shards_dir=str(shards_dir),
            init_checkpoint=str(weights_pt),
            preset="base",
            out_dir=str(re_out),
            epochs=2,
            batch_size=32,
            lr=1e-4,
            val_frac=0.34,
            alpha_z=0.35,
            beta_prev_kl=0.01,
            device="cpu",
            amp=False,
            seed=303,
        )
    )
    assert re_res["status"] == "completed"
    assert math.isfinite(float(re_res["best_val_loss"]))
    assert len(re_res["history"]) == 2
    assert math.isfinite(float(re_res["history"][-1]["val_kl_to_search"]))
    assert (re_out / "best_reanalyze.pt").is_file()
    assert (re_out / "best_reanalyze.hrm1").is_file()
    assert (re_out / "latest.pt").is_file()
    assert (re_out / "run_state.json").is_file()

    # 5. Verify distilled .hrm1 loads and executes cleanly in Rust Arena.
    distilled_bytes = (re_out / "best_reanalyze.hrm1").read_bytes()
    arena = hp.rust_arena_eval(
        hero_spec="nn:bytes",
        opp_spec="nn:bytes",
        config_name="2p-arena",
        num_seeds=2,
        base_seed=404,
        hero_weights_bytes=distilled_bytes,
        opp_weights_bytes=w_bytes,
    )
    assert math.isfinite(float(arena["hero_win_rate"]))
    assert math.isfinite(float(arena["mean_score_margin"]))


def test_empty_scaler_resume_and_perf_profile_logging(tmp_path: Path) -> None:
    # Resuming a checkpoint saved without GradScaler (scaler={}) into use_scaler=True
    # must leave GradScaler cleanly initialized rather than raising.
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    _load_scaler_state(scaler, {}, use_scaler=True)
    _load_scaler_state(scaler, None, use_scaler=True)
    assert math.isfinite(float(scaler.get_scale()))

    # Verify optimizer state resume helper preserves moments cleanly on CPU.
    m = HarmoniesNet("base")
    opt1 = torch.optim.AdamW(m.parameters(), lr=1e-3)
    opt2 = torch.optim.AdamW(m.parameters(), lr=1e-3)
    for p in m.parameters():
        p.grad = torch.ones_like(p) * 1e-3
    opt1.step()
    _load_optimizer_state(opt2, opt1.state_dict(), torch.device("cpu"))
    assert len(opt2.state) == len(opt1.state)

    # Verify --profile-perf emits valid perf_profile.jsonl rows.
    prof_dir = tmp_path / "ppo_prof"
    summary = train_ppo(
        TrainConfig(
            preset="base",
            device="cpu",
            amp=False,
            profile_perf=True,
            seed=17,
            num_envs=4,
            num_steps=8,
            total_steps=64,
            update_epochs=1,
            minibatch_size=16,
            pfsp=True,
            eval_interval=0,
            out_dir=str(prof_dir),
        )
    )
    assert summary["update_idx"] == 2
    prof_file = prof_dir / "perf_profile.jsonl"
    assert prof_file.is_file()
    rows = [json.loads(line) for line in prof_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2
    for row in rows:
        assert row["sps_pure_train"] > 0.0
        assert "t_ppo_update_ms" in row and "t_rollout_total_ms" in row


def test_macro_search_arena_and_reanalyze_schema_parity(tmp_path: Path) -> None:
    model = HarmoniesNet("base")
    w_path = tmp_path / "base_macro.hrm1"
    _atomic_export_hrm1(model, w_path)
    w_bytes = w_path.read_bytes()

    # 1. Verify macro: vs search: works end-to-end in rust_arena_eval.
    arena = hp.rust_arena_eval(
        hero_spec="macro:bytes:evals=48:w_root=4:k_root=8:w_d1=2:k_d1=4:w_deep=1:k_deep=1:r_max=2",
        opp_spec="search:bytes:sims=16:reuse=1",
        config_name="2p-arena",
        num_seeds=1,
        base_seed=77,
        hero_weights_bytes=w_bytes,
        opp_weights_bytes=w_bytes,
    )
    assert arena["games_played"] == 2
    assert math.isfinite(float(arena["hero_win_rate"]))
    assert math.isfinite(float(arena["mean_score_margin"]))

    # 2. Verify macro Reanalyze shard generation matches micro schema identically.
    shard_dir = tmp_path / "macro_shards"
    res = generate_reanalyze_shards(
        ShardGenConfig(
            weights=str(w_path),
            output_dir=str(shard_dir),
            num_games=2,
            num_shards=1,
            seed=99,
            search_mode="macro",
            macro_eval_budget=48,
            macro_w_root=4,
            macro_k_root=8,
            macro_w_d1=2,
            macro_k_d1=4,
            macro_w_deep=1,
            macro_k_deep=1,
            macro_r_max=2,
            threads=2,
            tag="macro_smoke",
        )
    )
    assert res["status"] == "completed"
    assert res["total_decisions"] > 0
    assert res["total_afterstates"] > 0

    shard_file = shard_dir / "macro_smoke_shard_0000.npz"
    with np.load(shard_file, allow_pickle=False) as data:
        pi = data["dec_pi_search"]
        mask = data["dec_action_mask"]
        assert np.isfinite(pi).all()
        assert np.allclose(pi.sum(axis=-1), 1.0, atol=1e-4)
        assert np.all(pi[mask == 0] == 0.0)
        assert np.isfinite(data["dec_v_search"]).all()

    # 3. Verify reanalyze.py distills cleanly from macro-generated shards.
    w_pt = tmp_path / "base_macro.pt"
    torch.save({"preset": "base", "model": model.state_dict()}, w_pt)
    re_out = tmp_path / "macro_reanalyze_out"
    re_res = train_reanalyze(
        ReanalyzeConfig(
            shards_dir=str(shard_dir),
            init_checkpoint=str(w_pt),
            out_dir=str(re_out),
            preset="base",
            device="cpu",
            amp=False,
            epochs=1,
            batch_size=32,
            val_frac=0.2,
            seed=13,
        )
    )
    assert re_res["status"] == "completed"
    assert len(re_res["history"]) == 1
    assert math.isfinite(float(re_res["history"][0]["val_kl_to_search"]))


def test_reanalyze_streaming_multishard_parity_resume_and_compile_strip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Generate 6 independent shards (1 game each, fast CPU search).
    model = HarmoniesNet("base")
    w_hrm1 = tmp_path / "seed.hrm1"
    w_pt = tmp_path / "seed.pt"
    _atomic_export_hrm1(model, w_hrm1)
    torch.save({"preset": "base", "model": model.state_dict()}, w_pt)

    shards_dir = tmp_path / "multi_shards"
    gen = generate_reanalyze_shards(
        ShardGenConfig(
            weights=str(w_hrm1),
            output_dir=str(shards_dir),
            num_games=6,
            num_shards=6,
            seed=505,
            sims=8,
            num_worlds=1,
            threads=2,
            tag="stream_t",
            resume=False,
        )
    )
    assert gen["status"] == "completed"
    assert gen["completed_shards"] == 6

    # 2. Verify header-only metadata scan and zero-leakage shard split.
    plan = plan_shard_split(shards_dir, val_frac=0.2, seed=42)
    assert plan.shard_level_split is True
    assert len(plan.train_paths) == 5
    assert len(plan.val_paths) == 1
    assert set(plan.train_paths).isdisjoint(set(plan.val_paths))
    for p, (nd, na) in plan.shard_counts.items():
        with np.load(p, allow_pickle=False) as d:
            assert nd == int(d["dec_hero_hex"].shape[0])
            assert na == int(d["aft_hero_hex"].shape[0])
        assert _inspect_npz_counts(p) == (nd, na)

    plan_noval = plan_shard_split(shards_dir, val_frac=0.0, seed=42)
    assert plan_noval.shard_level_split is True
    assert plan_noval.train_paths == plan_noval.val_paths

    # Verify chunk-size-invariant streamed validation matches full-RAM validation.
    plan_2val = plan_shard_split(shards_dir, val_frac=0.34, seed=42)
    assert len(plan_2val.val_paths) == 2
    val_dec_full, val_aft_full = _load_shard_chunk(plan_2val.val_paths, plan_2val.shard_counts)
    val_cfg = ReanalyzeConfig(shards_dir=str(shards_dir), batch_size=16, chunk_shards=1, device="cpu", amp=False)
    v_full = _eval_reanalyze_val(
        model, None, val_dec_full, val_aft_full, val_cfg, torch.device("cpu"), False, torch.float32
    )
    v_stream = _eval_reanalyze_val_stream(
        model, None, plan_2val.val_paths, plan_2val.shard_counts, val_cfg, torch.device("cpu"), False, torch.float32
    )
    for key in ("val_pi_ce", "val_kl_to_search", "val_prev_kl"):
        assert math.isclose(v_full[key], v_stream[key], rel_tol=1e-5, abs_tol=1e-5), f"mismatch on {key}"
    for key in ("val_loss", "val_v_dec", "val_v_after", "val_pmf"):
        assert math.isclose(v_full[key], v_stream[key], rel_tol=1e-2, abs_tol=1e-3), f"mismatch on {key}"

    # 3. Streaming (chunk_shards=2) vs legacy full-RAM (chunk_shards=0) parity.
    out_stream = tmp_path / "run_stream"
    res_stream = train_reanalyze(
        ReanalyzeConfig(
            shards_dir=str(shards_dir),
            init_checkpoint=str(w_pt),
            preset="base",
            out_dir=str(out_stream),
            epochs=2,
            batch_size=16,
            lr=1e-4,
            val_frac=0.2,
            chunk_shards=2,
            device="cpu",
            amp=False,
            seed=42,
        )
    )
    assert res_stream["status"] == "completed"
    assert res_stream["streaming"] is True
    assert res_stream["opt_step"] == res_stream["total_opt_steps"]
    assert len(res_stream["history"]) == 2
    assert math.isfinite(float(res_stream["best_val_loss"]))
    assert (out_stream / "best_reanalyze.hrm1").is_file()

    out_full = tmp_path / "run_full"
    res_full = train_reanalyze(
        ReanalyzeConfig(
            shards_dir=str(shards_dir),
            init_checkpoint=str(w_pt),
            preset="base",
            out_dir=str(out_full),
            epochs=2,
            batch_size=16,
            lr=1e-4,
            val_frac=0.2,
            chunk_shards=0,
            device="cpu",
            amp=False,
            seed=42,
        )
    )
    assert res_full["status"] == "completed"
    assert res_full["streaming"] is False
    assert res_full["opt_step"] == res_full["total_opt_steps"]
    assert math.isfinite(float(res_full["best_val_loss"]))

    # Verify exported streaming .hrm1 loads and executes in Rust Arena.
    stream_bytes = (out_stream / "best_reanalyze.hrm1").read_bytes()
    arena = hp.rust_arena_eval(
        hero_spec="nn:bytes",
        opp_spec="greedy",
        config_name="2p-arena",
        num_seeds=1,
        base_seed=71,
        hero_weights_bytes=stream_bytes,
    )
    assert math.isfinite(float(arena["hero_win_rate"]))

    # 4. Mid-epoch wall-limit clean exit + exact chunk resume continuity.
    real_monotonic = time.monotonic
    t0 = real_monotonic()
    clock = {"n": 0}

    def _fake_monotonic() -> float:
        clock["n"] += 1
        # Allow init + epoch 1 chunk 0, then trip max_wall_sec right after chunk 0.
        if clock["n"] <= 3:
            return t0 + 0.1 * clock["n"]
        return t0 + 999.0

    monkeypatch.setattr("training.reanalyze.time.monotonic", _fake_monotonic)
    out_resume = tmp_path / "run_resume"
    res_part1 = train_reanalyze(
        ReanalyzeConfig(
            shards_dir=str(shards_dir),
            init_checkpoint=str(w_pt),
            preset="base",
            out_dir=str(out_resume),
            epochs=2,
            batch_size=16,
            lr=1e-4,
            val_frac=0.2,
            chunk_shards=2,
            max_wall_sec=10.0,
            device="cpu",
            amp=False,
            seed=42,
        )
    )
    assert res_part1["status"] == "wall_limit_clean"
    assert res_part1["epoch"] == 0
    ckpt_mid = torch.load(out_resume / "latest.pt", map_location="cpu", weights_only=False)
    assert ckpt_mid["resume_epoch"] == 1
    assert ckpt_mid["resume_chunk_idx"] == 1
    assert ckpt_mid["opt_step"] == res_part1["opt_step"] and ckpt_mid["opt_step"] > 0

    monkeypatch.setattr("training.reanalyze.time.monotonic", real_monotonic)
    res_part2 = train_reanalyze(
        ReanalyzeConfig(
            shards_dir=str(shards_dir),
            resume=str(out_resume),
            preset="base",
            out_dir=str(out_resume),
            epochs=2,
            batch_size=16,
            lr=1e-4,
            val_frac=0.2,
            chunk_shards=2,
            max_wall_sec=0.0,
            device="cpu",
            amp=False,
            seed=42,
        )
    )
    assert res_part2["status"] == "completed"
    assert res_part2["epoch"] == 2
    assert res_part2["opt_step"] == res_stream["total_opt_steps"]
    assert (out_resume / "best_reanalyze.hrm1").is_file()

    # 5. Verify _orig_mod. prefix stripping and CLI flags (--chunk-shards, --compile, --compile-mode).
    prefixed_sd = {f"_orig_mod.{k}": v for k, v in model.state_dict().items()}
    assert all(k.startswith("_orig_mod.") for k in prefixed_sd)
    assert not any(k.startswith("_orig_mod.") for k in _strip_orig_mod_prefix(prefixed_sd))
    w_prefixed = tmp_path / "prefixed.pt"
    torch.save({"preset": "base", "model": prefixed_sd}, w_prefixed)
    out_strip = tmp_path / "run_strip"
    res_strip = train_reanalyze(
        ReanalyzeConfig(
            shards_dir=str(shards_dir),
            init_checkpoint=str(w_prefixed),
            preset="base",
            out_dir=str(out_strip),
            epochs=1,
            batch_size=32,
            val_frac=0.2,
            chunk_shards=3,
            compile=True,  # safely ignored on CPU
            compile_mode="default",
            device="cpu",
            amp=False,
            seed=42,
        )
    )
    assert res_strip["status"] == "completed"
    best_ckpt = torch.load(out_strip / "best_reanalyze.pt", map_location="cpu", weights_only=False)
    assert not any(k.startswith("_orig_mod.") for k in best_ckpt["model"])

    parsed = parse_reanalyze_args(
        [
            "--shards-dir",
            str(shards_dir),
            "--chunk-shards",
            "8",
            "--compile",
            "--compile-mode",
            "reduce-overhead",
            "--save-interval-sec",
            "300",
        ]
    )
    assert parsed.chunk_shards == 8
    assert parsed.compile is True
    assert parsed.compile_mode == "reduce-overhead"
    assert math.isclose(parsed.save_interval_sec, 300.0)


def test_score_lead_pcr_sym_aug_and_margin(tmp_path: Path) -> None:
    from training.reanalyze import _build_board_symmetry_tables

    # 1. Verify board symmetry permutations preserve exact odd-q neighbor sets on all 4 sides.
    hex_perm, act_perm, n_syms, _, _ = _build_board_symmetry_tables(torch.device("cpu"))
    nb_tbl = hp.neighbors_table()  # [4, 26, 6]
    hex_cnts = hp.hex_counts()
    for s_idx, cnt in enumerate(hex_cnts):
        for k in range(int(n_syms[s_idx])):
            p = hex_perm[s_idx, k].numpy()
            # Involution check on active hexes
            for h in range(cnt):
                assert p[p[h]] == h
                nb_orig = {int(x) for x in nb_tbl[s_idx, h] if x >= 0}
                nb_mapped = {int(p[x]) for x in nb_tbl[s_idx, p[h]] if x >= 0}
                assert nb_orig == nb_mapped
            # Action permutation must be a bijection on 0..283
            assert len(set(act_perm[s_idx, k].tolist())) == 283

    # 2. Verify score-lead Macro-PUCT knobs + PCR + aft_v_search + strong_1050 arena spec.
    model = HarmoniesNet("base")
    w_hrm1 = tmp_path / "base.hrm1"
    w_pt = tmp_path / "base.pt"
    _atomic_export_hrm1(model, w_hrm1)
    torch.save({"preset": "base", "model": model.state_dict()}, w_pt)
    w_bytes = w_hrm1.read_bytes()

    raw = hp.rust_generate_reanalyze_batch(
        weights_bytes=w_bytes,
        num_games=4,
        base_seed=314,
        search_mode="macro",
        macro_eval_budget=100,
        macro_w_root=6,
        macro_k_root=12,
        macro_w_d1=2,
        macro_k_d1=4,
        macro_w_deep=1,
        macro_k_deep=1,
        macro_r_max=2,
        macro_score_static_w=0.05,
        macro_score_dyn_w=0.12,
        macro_fpu_root=0.10,
        macro_fpu_int=0.15,
        macro_use_crn=True,
        macro_use_endgame=True,
        macro_beam_len_alpha=0.55,
        macro_inject_burst=True,
        macro_root_rerank=4.0,
        macro_use_dirichlet=True,
        macro_c_scale_damp=4.0,
        macro_use_tt=True,
        macro_strat=2,
        c_scale=25.0,
        pcr_full_prob=0.5,
        pcr_fast_budget=60,
        num_threads=2,
        use_int8=False,
    )
    assert float(raw["mean_turns"]) > 0.0
    assert "aft_v_search" in raw
    assert raw["aft_v_search"].shape == raw["aft_win_targets"].shape
    assert np.isfinite(raw["aft_v_search"]).all()
    if int(raw["num_decisions"]) > 0:
        pi = raw["dec_pi_search"]
        mask = raw["dec_action_mask"] != 0
        assert np.allclose(pi.sum(axis=-1), 1.0, atol=1e-4)
        assert float(np.where(~mask, pi, 0.0).max()) <= 1e-6

    arena = hp.rust_arena_eval(
        hero_spec=f"macro:{w_hrm1}:preset=strong_1050:evals=80:int8=0",
        opp_spec=f"macro:{w_hrm1}:preset=reanalyze_fast:evals=80:int8=0",
        config_name="2p-arena",
        num_seeds=1,
        base_seed=99,
    )
    assert int(arena["games_played"]) == 2
    assert float(arena["mean_turns"]) > 0.0

    # 3. Verify Reanalyze training with sym_aug + alpha_z_aft + pmf_sigma + margin_coef.
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    for si in range(2):
        sub = hp.rust_generate_reanalyze_batch(
            weights_bytes=w_bytes,
            num_games=3,
            base_seed=500 + si,
            search_mode="macro",
            macro_eval_budget=80,
            macro_score_static_w=0.05,
            macro_score_dyn_w=0.12,
            macro_use_endgame=True,
            macro_inject_burst=True,
            pcr_full_prob=1.0,
            num_threads=2,
            use_int8=False,
        )
        np.savez(shards_dir / f"s_{si}.npz", **{k: v for k, v in sub.items() if isinstance(v, np.ndarray)})

    out_dir = tmp_path / "run_s3"
    res = train_reanalyze(
        ReanalyzeConfig(
            shards_dir=str(shards_dir),
            init_checkpoint=str(w_pt),
            preset="base",
            out_dir=str(out_dir),
            epochs=1,
            batch_size=16,
            val_frac=0.5,
            alpha_z_aft=0.5,
            pmf_sigma=5.0,
            margin_coef=0.1,
            sym_aug=True,
            device="cpu",
            amp=False,
            seed=7,
        )
    )
    assert res["status"] == "completed"
    assert math.isfinite(float(res["best_val_loss"]))
    assert (out_dir / "best_reanalyze.hrm1").is_file()


def test_reanalyze_polyak_ema_and_resume(tmp_path: Path) -> None:
    from training.export_weights import export_hrm1_bytes
    from training.reanalyze import parse_args

    # CLI default preserves backward compatibility (ema_decay=0.0).
    parsed_default = parse_args(["--shards-dir", str(tmp_path)])
    assert parsed_default.ema_decay == 0.0
    parsed_ema = parse_args(["--shards-dir", str(tmp_path), "--ema-decay", "0.998", "--preset", "xlarge"])
    assert parsed_ema.ema_decay == pytest.approx(0.998)
    assert parsed_ema.preset == "xlarge"

    # Build a tiny 2-shard dataset on CPU.
    torch.manual_seed(11)
    seed_model = HarmoniesNet("base")
    w_hrm1 = tmp_path / "seed.hrm1"
    w_pt = tmp_path / "seed.pt"
    _atomic_export_hrm1(seed_model, w_hrm1)
    torch.save({"preset": "base", "model": seed_model.state_dict()}, w_pt)
    w_bytes = w_hrm1.read_bytes()

    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    for si in range(2):
        sub = hp.rust_generate_reanalyze_batch(
            weights_bytes=w_bytes,
            num_games=2,
            base_seed=700 + si,
            sims=16,
            num_worlds=1,
            c_puct=1.5,
            c_scale=50.0,
            temperature=1.0,
            temp_drop_turn=8,
            num_threads=2,
        )
        np.savez(
            shards_dir / f"ema_shard_{si:04d}.npz",
            **{k: v for k, v in sub.items() if isinstance(v, np.ndarray)},
        )

    # 1. Backward compatibility with ema_decay=0.0: ema_model == model, val_loss_ema is None.
    out_raw = tmp_path / "run_no_ema"
    res_raw = train_reanalyze(
        ReanalyzeConfig(
            shards_dir=str(shards_dir),
            init_checkpoint=str(w_pt),
            preset="base",
            out_dir=str(out_raw),
            epochs=1,
            batch_size=16,
            lr=1e-3,
            val_frac=0.5,
            ema_decay=0.0,
            device="cpu",
            amp=False,
            seed=19,
        )
    )
    assert res_raw["status"] == "completed"
    row_raw = res_raw["history"][-1]
    assert row_raw["val_loss_ema"] is None
    assert row_raw["best_source"] == "raw"
    assert row_raw["ema_updates"] == 0
    ckpt_raw = torch.load(out_raw / "latest.pt", map_location="cpu", weights_only=False)
    for k, v in ckpt_raw["model"].items():
        assert torch.equal(v, ckpt_raw["ema_model"][k])

    # 2. Polyak EMA enabled (ema_decay=0.95): EMA diverges from raw, both val losses logged,
    #    and best_reanalyze.hrm1 exports whichever of raw/ema has lower val_loss.
    out_ema = tmp_path / "run_ema"
    res_ema1 = train_reanalyze(
        ReanalyzeConfig(
            shards_dir=str(shards_dir),
            init_checkpoint=str(w_pt),
            preset="base",
            out_dir=str(out_ema),
            epochs=2,
            batch_size=16,
            lr=2e-3,
            val_frac=0.5,
            ema_decay=0.95,
            device="cpu",
            amp=False,
            seed=19,
        )
    )
    assert res_ema1["status"] == "completed"
    assert len(res_ema1["history"]) == 2
    row_e2 = res_ema1["history"][-1]
    assert math.isfinite(float(row_e2["val_loss_raw"]))
    assert row_e2["val_loss_ema"] is not None and math.isfinite(float(row_e2["val_loss_ema"]))
    assert row_e2["val_loss"] == pytest.approx(min(row_e2["val_loss_raw"], row_e2["val_loss_ema"]))
    assert row_e2["ema_updates"] == res_ema1["opt_step"] > 0

    ckpt_e1 = torch.load(out_ema / "latest.pt", map_location="cpu", weights_only=False)
    max_diff = max(
        float((ckpt_e1["model"][k] - ckpt_e1["ema_model"][k]).abs().max().item())
        for k in ckpt_e1["model"]
        if ckpt_e1["model"][k].is_floating_point()
    )
    assert max_diff > 1e-6, "EMA shadow weights must diverge from raw weights"
    assert int(ckpt_e1["ema_updates"]) == int(res_ema1["opt_step"])

    best_ckpt = torch.load(out_ema / "best_reanalyze.pt", map_location="cpu", weights_only=False)
    expected_src = "ema" if best_ckpt["val_loss_ema"] < best_ckpt["val_loss_raw"] else "raw"
    assert best_ckpt["best_source"] == expected_src
    verify_net = HarmoniesNet("base").eval()
    verify_net.load_state_dict(
        best_ckpt["ema_model"] if expected_src == "ema" else best_ckpt["model"]
    )
    expected_bytes, _, _ = export_hrm1_bytes(verify_net)
    assert (out_ema / "best_reanalyze.hrm1").read_bytes() == expected_bytes

    # 3. Resume round-trip preserves ema_updates continuity and keeps updating EMA weights.
    prev_updates = int(ckpt_e1["ema_updates"])
    res_ema2 = train_reanalyze(
        ReanalyzeConfig(
            shards_dir=str(shards_dir),
            resume=str(out_ema),
            preset="base",
            out_dir=str(out_ema),
            epochs=3,
            batch_size=16,
            lr=2e-3,
            val_frac=0.5,
            ema_decay=0.95,
            device="cpu",
            amp=False,
            seed=19,
        )
    )
    assert res_ema2["status"] == "completed"
    ckpt_e2 = torch.load(out_ema / "latest.pt", map_location="cpu", weights_only=False)
    assert int(ckpt_e2["ema_updates"]) > prev_updates
    assert int(ckpt_e2["ema_updates"]) == int(res_ema2["opt_step"])
    ema_delta = max(
        float((ckpt_e2["ema_model"][k] - ckpt_e1["ema_model"][k]).abs().max().item())
        for k in ckpt_e2["ema_model"]
        if ckpt_e2["ema_model"][k].is_floating_point()
    )
    assert ema_delta > 1e-6, "EMA weights must continue updating after resume"
