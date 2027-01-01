from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import queue
import signal
import threading
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import harmonies_py as hp
from training.train_ppo import _atomic_write_json, _parse_mode_mix_json

REQUIRED_SHARD_KEYS: tuple[str, ...] = (
    "dec_hero_hex",
    "dec_card_ids",
    "dec_card_feats",
    "dec_opp_card_ids",
    "dec_opp_feats",
    "dec_holes",
    "dec_global_feats",
    "dec_side_idx",
    "dec_active_seats",
    "dec_action_mask",
    "dec_pi_search",
    "dec_v_search",
    "dec_win_targets",
    "dec_final_scores",
    "dec_final_cat_scores",
    "dec_final_cubes",
    "dec_turns_left",
    "aft_hero_hex",
    "aft_card_ids",
    "aft_card_feats",
    "aft_opp_card_ids",
    "aft_opp_feats",
    "aft_holes",
    "aft_global_feats",
    "aft_side_idx",
    "aft_active_seats",
    "aft_win_targets",
    "aft_final_scores",
)


def split_games_across_shards(num_games: int, num_shards: int) -> list[int]:
    if num_games <= 0:
        raise ValueError(f"--num-games must be > 0, got {num_games}")
    if num_shards <= 0:
        raise ValueError(f"--num-shards must be > 0, got {num_shards}")
    actual = min(num_games, num_shards)
    base = num_games // actual
    rem = num_games % actual
    return [base + (1 if i < rem else 0) for i in range(actual)]


def _check_arrays_finite(arrays: dict[str, np.ndarray]) -> None:
    for k, arr in arrays.items():
        if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
            raise ValueError(f"non-finite values detected in Reanalyze array '{k}'")


def _inspect_existing_shard(path: Path) -> dict[str, Any] | None:
    """Return summary dict if `path` is a valid, finite, readable `.npz` shard; else None."""
    if not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            keys = set(data.files)
            if any(k not in keys for k in REQUIRED_SHARD_KEYS):
                return None
            for k in REQUIRED_SHARD_KEYS:
                arr = data[k]
                if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
                    return None
            n_dec = int(data["dec_hero_hex"].shape[0])
            n_aft = int(data["aft_hero_hex"].shape[0])
            pi = data["dec_pi_search"]
            if n_dec > 0:
                safe = np.where(pi > 1e-12, pi, 1.0)
                ent = float((-np.where(pi > 1e-12, pi * np.log(safe), 0.0)).sum(axis=-1).mean())
            else:
                ent = 0.0
            n_games = (
                int(len(np.unique(data["dec_game_id"])))
                if "dec_game_id" in keys and n_dec > 0
                else 0
            )
            return {
                "file": path.name,
                "num_games": n_games,
                "num_decisions": n_dec,
                "num_afterstates": n_aft,
                "mean_pi_entropy": ent,
                "size_bytes": int(path.stat().st_size),
                "resumed": True,
            }
    except Exception:
        return None


@dataclass
class ShardGenConfig:
    weights: str
    output_dir: str
    num_games: int = 64
    num_shards: int = 4
    seed: int = 42
    sims: int = 64
    num_worlds: int = 1
    c_puct: float = 1.5
    c_scale: float = 50.0
    max_root_children: int = 24
    max_internal_children: int = 10
    cross_turn_lookahead: bool = True
    add_gumbel_noise: bool = True
    temperature: float = 1.0
    temp_drop_turn: int = 12
    mode_mix: dict[str, Any] | None = None
    threads: int = 0
    search_mode: str = "micro"
    gpu_batch_size: int = 0
    gpu_workers: int = 0
    macro_eval_budget: int = 450
    macro_w_root: int = 8
    macro_k_root: int = 18
    macro_w_d1: int = 2
    macro_k_d1: int = 5
    macro_w_deep: int = 2
    macro_k_deep: int = 4
    macro_r_max: int = 2
    macro_win_weight: float = 1.0
    macro_score_static_w: float = 0.0
    macro_score_static_s: float = 30.0
    macro_score_dyn_w: float = 0.0
    macro_score_dyn_s: float = 15.0
    macro_score_abs_w: float = 0.0
    macro_fpu_root: float = 0.0
    macro_fpu_int: float = 0.0
    macro_use_crn: bool = False
    macro_use_endgame: bool = False
    macro_beam_len_alpha: float = 0.0
    macro_inject_burst: bool = False
    macro_root_rerank: float = 0.0
    macro_use_dirichlet: bool = False
    macro_c_scale_damp: float = 0.0
    macro_use_tt: bool = False
    macro_strat: int = 0
    macro_conf_d1: float = 0.90
    macro_conf_deep: float = 0.85
    pcr_full_prob: float = 1.0
    pcr_fast_budget: int = 250
    tag: str = "reanalyze"
    max_wall_sec: float = 39600.0
    resume: bool = False


def _resolve_gpu_devices(requested_workers: int, pending_shards: int) -> list[str]:
    """Return per-worker CUDA_VISIBLE_DEVICES tokens (empty => single-process GPU 0)."""
    if pending_shards <= 1 or requested_workers == 1:
        return []
    import torch

    n_devices = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    if n_devices <= 1:
        return []
    target = n_devices if requested_workers <= 0 else min(requested_workers, n_devices)
    target = min(target, pending_shards)
    if target <= 1:
        return []
    env_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if env_vis:
        tokens = [tok.strip() for tok in env_vis.split(",") if tok.strip()]
        if len(tokens) >= target:
            return tokens[:target]
    return [str(i) for i in range(target)]


def _run_one_shard(
    cfg: ShardGenConfig,
    weights_bytes: bytes,
    out_dir: Path,
    shard_idx: int,
    n_games: int,
    shard_seed: int,
    gpu_kwargs: dict[str, Any],
    threads: int,
    gpu_index: int | None = None,
) -> dict[str, Any]:
    shard_name = f"{cfg.tag}_shard_{shard_idx:04d}.npz"
    shard_path = out_dir / shard_name
    t0 = time.monotonic()
    raw = hp.rust_generate_reanalyze_batch(
        weights_bytes=weights_bytes,
        num_games=n_games,
        base_seed=shard_seed,
        mode_mix=cfg.mode_mix,
        sims=cfg.sims,
        num_worlds=cfg.num_worlds,
        c_puct=cfg.c_puct,
        c_scale=cfg.c_scale,
        max_root_children=cfg.max_root_children,
        max_internal_children=cfg.max_internal_children,
        cross_turn_lookahead=cfg.cross_turn_lookahead,
        add_gumbel_noise=cfg.add_gumbel_noise,
        temperature=cfg.temperature,
        temp_drop_turn=cfg.temp_drop_turn,
        num_threads=threads,
        search_mode=cfg.search_mode,
        macro_eval_budget=cfg.macro_eval_budget,
        macro_w_root=cfg.macro_w_root,
        macro_k_root=cfg.macro_k_root,
        macro_w_d1=cfg.macro_w_d1,
        macro_k_d1=cfg.macro_k_d1,
        macro_w_deep=cfg.macro_w_deep,
        macro_k_deep=cfg.macro_k_deep,
        macro_r_max=cfg.macro_r_max,
        macro_win_weight=cfg.macro_win_weight,
        macro_score_static_w=cfg.macro_score_static_w,
        macro_score_static_s=cfg.macro_score_static_s,
        macro_score_dyn_w=cfg.macro_score_dyn_w,
        macro_score_dyn_s=cfg.macro_score_dyn_s,
        macro_score_abs_w=cfg.macro_score_abs_w,
        macro_fpu_root=cfg.macro_fpu_root,
        macro_fpu_int=cfg.macro_fpu_int,
        macro_use_crn=cfg.macro_use_crn,
        macro_use_endgame=cfg.macro_use_endgame,
        macro_beam_len_alpha=cfg.macro_beam_len_alpha,
        macro_inject_burst=cfg.macro_inject_burst,
        macro_root_rerank=cfg.macro_root_rerank,
        macro_use_dirichlet=cfg.macro_use_dirichlet,
        macro_c_scale_damp=cfg.macro_c_scale_damp,
        macro_use_tt=cfg.macro_use_tt,
        macro_strat=cfg.macro_strat,
        macro_conf_d1=cfg.macro_conf_d1,
        macro_conf_deep=cfg.macro_conf_deep,
        pcr_full_prob=cfg.pcr_full_prob,
        pcr_fast_budget=cfg.pcr_fast_budget,
        **gpu_kwargs,
    )
    dt = max(1e-6, time.monotonic() - t0)

    arrays = {k: v for k, v in raw.items() if isinstance(v, np.ndarray)}
    _check_arrays_finite(arrays)

    tmp_path = out_dir / f"{cfg.tag}_shard_{shard_idx:04d}.tmp.npz"
    if gpu_kwargs:
        with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for name, array in arrays.items():
                with archive.open(f"{name}.npy", "w", force_zip64=True) as member:
                    np.lib.format.write_array(member, array, allow_pickle=False)
    else:
        np.savez_compressed(tmp_path, **arrays)
    os.replace(tmp_path, shard_path)

    n_dec = int(raw["num_decisions"])
    n_aft = int(raw["num_afterstates"])
    mean_ent = float(raw["mean_pi_entropy"])
    mean_score = float(raw["mean_score"])
    size_bytes = int(shard_path.stat().st_size)

    entry: dict[str, Any] = {
        "shard_idx": shard_idx,
        "file": shard_name,
        "seed": shard_seed,
        "num_games": n_games,
        "num_decisions": n_dec,
        "num_afterstates": n_aft,
        "mean_pi_entropy": mean_ent,
        "mean_score": mean_score,
        "size_bytes": size_bytes,
        "elapsed_sec": round(dt, 3),
        "resumed": False,
    }
    if gpu_kwargs:
        entry["gpu_evals"] = int(raw["gpu_evals"])
        entry["gpu_evals_per_sec"] = entry["gpu_evals"] / dt
        entry["gpu_batch_size"] = cfg.gpu_batch_size
        if gpu_index is not None:
            entry["gpu_index"] = gpu_index
    return entry


def _gpu_shard_worker(
    worker_idx: int,
    cuda_visible: str,
    cfg: ShardGenConfig,
    worker_threads: int,
    task_queue: Any,
    result_queue: Any,
    stop_event: Any,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = cuda_visible
    try:
        # Import torch / MacroSearchBatchRunner only after pinning CUDA_VISIBLE_DEVICES.
        from training.gpu_search import MacroSearchBatchRunner

        weights_bytes = Path(cfg.weights).read_bytes()
        out_dir = Path(cfg.output_dir)
        gpu_kwargs = {"gpu_eval": MacroSearchBatchRunner(weights_bytes, cfg.gpu_batch_size)}
        while not stop_event.is_set():
            try:
                task = task_queue.get_nowait()
            except queue.Empty:
                break
            shard_idx, n_games, shard_seed = task
            entry = _run_one_shard(
                cfg=cfg,
                weights_bytes=weights_bytes,
                out_dir=out_dir,
                shard_idx=shard_idx,
                n_games=n_games,
                shard_seed=shard_seed,
                gpu_kwargs=gpu_kwargs,
                threads=worker_threads,
                gpu_index=worker_idx,
            )
            result_queue.put(("ok", entry))
    except BaseException as exc:
        import traceback

        result_queue.put(("err", worker_idx, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"))
    finally:
        result_queue.put(("done", worker_idx))


def generate_reanalyze_shards(cfg: ShardGenConfig) -> dict[str, Any]:
    t_start = time.monotonic()
    weights_path = Path(cfg.weights)
    if not weights_path.is_file():
        raise FileNotFoundError(f"weights file not found: {weights_path}")
    if cfg.gpu_batch_size and cfg.search_mode != "macro":
        raise ValueError("--gpu-batch-size requires --search-mode macro")
    if cfg.gpu_workers < 0:
        raise ValueError(f"--gpu-workers must be >= 0, got {cfg.gpu_workers}")

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "shards_manifest.json"
    shard_counts = split_games_across_shards(cfg.num_games, cfg.num_shards)

    stop_requested = False
    stop_reason: str | None = None

    def _on_signal(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested, stop_reason
        stop_requested = True
        stop_reason = "sigterm_clean"

    prev_sigterm = None
    prev_sigint = None
    signals_installed = False
    if threading.current_thread() is threading.main_thread():
        try:
            prev_sigterm = signal.signal(signal.SIGTERM, _on_signal)
            prev_sigint = signal.signal(signal.SIGINT, _on_signal)
            signals_installed = True
        except (ValueError, OSError):
            signals_installed = False

    completed_shards: list[dict[str, Any]] = []
    skipped_shards = 0
    generated_shards = 0
    total_games = 0
    total_decisions = 0
    total_afterstates = 0
    final_status = "completed"
    active_gpu_workers = 0

    def _flush_manifest(status: str) -> None:
        ordered = sorted(completed_shards, key=lambda e: int(e.get("shard_idx", 0)))
        payload: dict[str, Any] = {
            "status": status,
            "tag": cfg.tag,
            "weights_file": weights_path.name,
            "seed": int(cfg.seed),
            "sims": int(cfg.sims),
            "num_worlds": int(cfg.num_worlds),
            "c_puct": float(cfg.c_puct),
            "c_scale": float(cfg.c_scale),
            "temperature": float(cfg.temperature),
            "temp_drop_turn": int(cfg.temp_drop_turn),
            "search_mode": cfg.search_mode,
            "macro_eval_budget": int(cfg.macro_eval_budget),
            "macro_w_root": int(cfg.macro_w_root),
            "macro_k_root": int(cfg.macro_k_root),
            "macro_w_d1": int(cfg.macro_w_d1),
            "macro_k_d1": int(cfg.macro_k_d1),
            "macro_w_deep": int(cfg.macro_w_deep),
            "macro_k_deep": int(cfg.macro_k_deep),
            "macro_r_max": int(cfg.macro_r_max),
            "target_shards": len(shard_counts),
            "completed_shards": len(ordered),
            "generated_shards": generated_shards,
            "skipped_shards": skipped_shards,
            "total_games": total_games,
            "total_decisions": total_decisions,
            "total_afterstates": total_afterstates,
            "elapsed_sec": round(time.monotonic() - t_start, 3),
            "shards": ordered,
        }
        if cfg.gpu_batch_size:
            payload["gpu_batch_size"] = int(cfg.gpu_batch_size)
            payload["gpu_workers"] = int(max(1, active_gpu_workers))
        _atomic_write_json(payload, manifest_path)

    def _record_entry(entry: dict[str, Any]) -> None:
        nonlocal generated_shards, total_games, total_decisions, total_afterstates
        completed_shards.append(entry)
        generated_shards += 1
        total_games += int(entry["num_games"])
        total_decisions += int(entry["num_decisions"])
        total_afterstates += int(entry["num_afterstates"])
        _flush_manifest("running")

        dt = max(1e-6, float(entry["elapsed_sec"]))
        elapsed_min = (time.monotonic() - t_start) / 60.0
        gpu_tag = f" gpu={entry['gpu_index']}" if "gpu_index" in entry else ""
        print(
            f"[shard {int(entry['shard_idx']) + 1}/{len(shard_counts)}{gpu_tag}] {entry['file']} "
            f"games={entry['num_games']} ({entry['num_games'] / dt:.2f} g/s) "
            f"dec={entry['num_decisions']} ({entry['num_decisions'] / dt:.1f} d/s) "
            f"aft={entry['num_afterstates']} pi_ent={entry['mean_pi_entropy']:.3f} "
            f"score={entry['mean_score']:.1f} "
            f"size={entry['size_bytes'] / (1024 * 1024):.2f}MB elapsed={elapsed_min:.2f}m",
            flush=True,
        )

    try:
        pending_tasks: list[tuple[int, int, int]] = []
        for shard_idx, n_games in enumerate(shard_counts):
            shard_name = f"{cfg.tag}_shard_{shard_idx:04d}.npz"
            shard_path = out_dir / shard_name
            if cfg.resume:
                existing = _inspect_existing_shard(shard_path)
                if existing is not None:
                    if existing["num_games"] == 0:
                        existing["num_games"] = n_games
                    existing["shard_idx"] = shard_idx
                    completed_shards.append(existing)
                    skipped_shards += 1
                    total_games += int(existing["num_games"])
                    total_decisions += int(existing["num_decisions"])
                    total_afterstates += int(existing["num_afterstates"])
                    _flush_manifest("running")
                    print(
                        f"[shard {shard_idx + 1}/{len(shard_counts)}] skipped existing valid {shard_name} "
                        f"(dec={existing['num_decisions']}, aft={existing['num_afterstates']})",
                        flush=True,
                    )
                    continue
            shard_seed = int((cfg.seed + shard_idx * 1_000_003) & 0xFFFFFFFFFFFFFFFF)
            pending_tasks.append((shard_idx, n_games, shard_seed))

        gpu_devices = (
            _resolve_gpu_devices(cfg.gpu_workers, len(pending_tasks))
            if cfg.gpu_batch_size
            else []
        )

        if gpu_devices:
            active_gpu_workers = len(gpu_devices)
            total_cpus = cfg.threads if cfg.threads > 0 else (os.cpu_count() or 1)
            worker_threads = max(1, total_cpus // active_gpu_workers)
            print(
                f"[gpu-pool] launching {active_gpu_workers} GPU workers "
                f"(devices={gpu_devices}, threads_per_worker={worker_threads}, "
                f"pending_shards={len(pending_tasks)})",
                flush=True,
            )
            ctx = mp.get_context("spawn")
            task_queue = ctx.Queue()
            result_queue = ctx.Queue()
            stop_event = ctx.Event()
            for task in pending_tasks:
                task_queue.put(task)

            procs = [
                ctx.Process(
                    target=_gpu_shard_worker,
                    args=(
                        worker_idx,
                        cuda_vis,
                        cfg,
                        worker_threads,
                        task_queue,
                        result_queue,
                        stop_event,
                    ),
                )
                for worker_idx, cuda_vis in enumerate(gpu_devices)
            ]
            for p in procs:
                p.start()

            workers_done = 0
            worker_error: str | None = None
            try:
                while workers_done < len(procs):
                    if stop_requested:
                        final_status = stop_reason or "sigterm_clean"
                        stop_event.set()
                    elif cfg.max_wall_sec > 0 and (time.monotonic() - t_start) >= cfg.max_wall_sec:
                        final_status = "wall_limit_clean"
                        stop_event.set()

                    try:
                        msg = result_queue.get(timeout=0.5)
                    except queue.Empty:
                        if all(not p.is_alive() for p in procs) and result_queue.empty():
                            break
                        continue

                    kind = msg[0]
                    if kind == "ok":
                        _record_entry(msg[1])
                    elif kind == "err":
                        _, w_idx, tb = msg
                        worker_error = f"GPU worker {w_idx} failed:\n{tb}"
                        stop_event.set()
                    elif kind == "done":
                        workers_done += 1
            finally:
                for p in procs:
                    p.join(timeout=30.0)
                    if p.is_alive():
                        p.terminate()
                        p.join(timeout=5.0)
                if worker_error is None:
                    bad = [(i, p.exitcode) for i, p in enumerate(procs) if p.exitcode not in (0, None)]
                    if bad:
                        worker_error = f"GPU worker(s) exited abnormally: {bad}"

            if worker_error is not None:
                _flush_manifest("failed")
                raise RuntimeError(worker_error)
        elif pending_tasks:
            weights_bytes = weights_path.read_bytes()
            gpu_kwargs: dict[str, Any] = {}
            if cfg.gpu_batch_size:
                from training.gpu_search import MacroSearchBatchRunner

                active_gpu_workers = 1
                gpu_kwargs["gpu_eval"] = MacroSearchBatchRunner(weights_bytes, cfg.gpu_batch_size)

            for shard_idx, n_games, shard_seed in pending_tasks:
                if stop_requested:
                    final_status = stop_reason or "sigterm_clean"
                    break
                if cfg.max_wall_sec > 0 and (time.monotonic() - t_start) >= cfg.max_wall_sec:
                    final_status = "wall_limit_clean"
                    break
                entry = _run_one_shard(
                    cfg=cfg,
                    weights_bytes=weights_bytes,
                    out_dir=out_dir,
                    shard_idx=shard_idx,
                    n_games=n_games,
                    shard_seed=shard_seed,
                    gpu_kwargs=gpu_kwargs,
                    threads=cfg.threads,
                    gpu_index=0 if gpu_kwargs else None,
                )
                _record_entry(entry)

        _flush_manifest(final_status)
    finally:
        if signals_installed:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
                signal.signal(signal.SIGINT, prev_sigint)
            except (ValueError, OSError):
                pass

    ordered_shards = sorted(completed_shards, key=lambda e: int(e.get("shard_idx", 0)))
    return {
        "status": final_status,
        "manifest_path": str(manifest_path),
        "completed_shards": len(ordered_shards),
        "generated_shards": generated_shards,
        "skipped_shards": skipped_shards,
        "total_games": total_games,
        "total_decisions": total_decisions,
        "total_afterstates": total_afterstates,
        "gpu_workers": max(1, active_gpu_workers) if cfg.gpu_batch_size else 0,
        "shards": ordered_shards,
    }


def parse_args(argv: Sequence[str] | None = None) -> ShardGenConfig:
    p = argparse.ArgumentParser(
        description="Generate parallel Completed-Q Reanalyze .npz shards via harmonies_py."
    )
    p.add_argument("--weights", required=True, help="Path to .hrm1 weights file.")
    p.add_argument("--output-dir", required=True, help="Directory to write .npz shards.")
    p.add_argument("--num-games", type=int, default=64)
    p.add_argument("--num-shards", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sims", type=int, default=64)
    p.add_argument("--num-worlds", type=int, default=1)
    p.add_argument("--c-puct", type=float, default=1.5)
    p.add_argument("--c-scale", type=float, default=50.0)
    p.add_argument("--max-root-children", type=int, default=24)
    p.add_argument("--max-internal-children", type=int, default=10)
    p.add_argument(
        "--cross-turn-lookahead",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument(
        "--add-gumbel-noise",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--temp-drop-turn", type=int, default=12)
    p.add_argument("--search-mode", choices=("micro", "macro"), default="micro")
    p.add_argument("--gpu-batch-size", type=int, default=0, help="Games per GPU buffer (0 for CPU)")
    p.add_argument(
        "--gpu-workers",
        type=int,
        default=0,
        help="Parallel GPU shard workers when --gpu-batch-size > 0 (0 = auto across visible GPUs)",
    )
    p.add_argument("--macro-eval-budget", type=int, default=450)
    p.add_argument("--macro-w-root", type=int, default=8)
    p.add_argument("--macro-k-root", type=int, default=18)
    p.add_argument("--macro-w-d1", type=int, default=2)
    p.add_argument("--macro-k-d1", type=int, default=5)
    p.add_argument("--macro-w-deep", type=int, default=2)
    p.add_argument("--macro-k-deep", type=int, default=4)
    p.add_argument("--macro-r-max", type=int, default=2)
    p.add_argument("--macro-win-weight", type=float, default=1.0)
    p.add_argument("--macro-score-static-w", type=float, default=0.0)
    p.add_argument("--macro-score-static-s", type=float, default=30.0)
    p.add_argument("--macro-score-dyn-w", type=float, default=0.0)
    p.add_argument("--macro-score-dyn-s", type=float, default=15.0)
    p.add_argument("--macro-score-abs-w", type=float, default=0.0)
    p.add_argument("--macro-fpu-root", type=float, default=0.0)
    p.add_argument("--macro-fpu-int", type=float, default=0.0)
    p.add_argument("--macro-use-crn", action="store_true", default=False)
    p.add_argument("--macro-use-endgame", action="store_true", default=False)
    p.add_argument("--macro-beam-len-alpha", type=float, default=0.0)
    p.add_argument("--macro-inject-burst", action="store_true", default=False)
    p.add_argument("--macro-root-rerank", type=float, default=0.0)
    p.add_argument("--macro-use-dirichlet", action="store_true", default=False)
    p.add_argument("--macro-c-scale-damp", type=float, default=0.0)
    p.add_argument("--macro-use-tt", action="store_true", default=False)
    p.add_argument("--macro-strat", type=int, default=0)
    p.add_argument("--macro-conf-d1", type=float, default=0.90)
    p.add_argument("--macro-conf-deep", type=float, default=0.85)
    p.add_argument("--pcr-full-prob", type=float, default=1.0)
    p.add_argument("--pcr-fast-budget", type=int, default=250)
    p.add_argument("--mode-mix-json", default="")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--tag", default="reanalyze")
    p.add_argument("--max-wall-sec", type=float, default=39600.0)
    p.add_argument("--resume", action="store_true", default=False)
    a = p.parse_args(argv)
    mode_mix = _parse_mode_mix_json(a.mode_mix_json) if a.mode_mix_json else None
    return ShardGenConfig(
        weights=a.weights,
        output_dir=a.output_dir,
        num_games=a.num_games,
        num_shards=a.num_shards,
        seed=a.seed,
        sims=a.sims,
        num_worlds=a.num_worlds,
        c_puct=a.c_puct,
        c_scale=a.c_scale,
        max_root_children=a.max_root_children,
        max_internal_children=a.max_internal_children,
        cross_turn_lookahead=a.cross_turn_lookahead,
        add_gumbel_noise=a.add_gumbel_noise,
        temperature=a.temperature,
        temp_drop_turn=a.temp_drop_turn,
        search_mode=a.search_mode,
        gpu_batch_size=a.gpu_batch_size,
        gpu_workers=a.gpu_workers,
        macro_eval_budget=a.macro_eval_budget,
        macro_w_root=a.macro_w_root,
        macro_k_root=a.macro_k_root,
        macro_w_d1=a.macro_w_d1,
        macro_k_d1=a.macro_k_d1,
        macro_w_deep=a.macro_w_deep,
        macro_k_deep=a.macro_k_deep,
        macro_r_max=a.macro_r_max,
        macro_win_weight=a.macro_win_weight,
        macro_score_static_w=a.macro_score_static_w,
        macro_score_static_s=a.macro_score_static_s,
        macro_score_dyn_w=a.macro_score_dyn_w,
        macro_score_dyn_s=a.macro_score_dyn_s,
        macro_score_abs_w=a.macro_score_abs_w,
        macro_fpu_root=a.macro_fpu_root,
        macro_fpu_int=a.macro_fpu_int,
        macro_use_crn=a.macro_use_crn,
        macro_use_endgame=a.macro_use_endgame,
        macro_beam_len_alpha=a.macro_beam_len_alpha,
        macro_inject_burst=a.macro_inject_burst,
        macro_root_rerank=a.macro_root_rerank,
        macro_use_dirichlet=a.macro_use_dirichlet,
        macro_c_scale_damp=a.macro_c_scale_damp,
        macro_use_tt=a.macro_use_tt,
        macro_strat=a.macro_strat,
        macro_conf_d1=a.macro_conf_d1,
        macro_conf_deep=a.macro_conf_deep,
        pcr_full_prob=a.pcr_full_prob,
        pcr_fast_budget=a.pcr_fast_budget,
        mode_mix=mode_mix,
        threads=a.threads,
        tag=a.tag,
        max_wall_sec=a.max_wall_sec,
        resume=a.resume,
    )


if __name__ == "__main__":
    generate_reanalyze_shards(parse_args())
