from __future__ import annotations

import argparse
import copy
import json
import math
import signal
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from numpy.lib import format as np_format
import torch
import torch.nn as nn
import torch.nn.functional as F

from training.inference import InferenceGraph
from training.model import MASKED_LOGIT, NUM_ACTIONS, HarmoniesNet
from training.train_ppo import (
    _atomic_export_hrm1,
    _atomic_torch_save,
    _atomic_write_json,
    _can_compile,
    _configure_cuda_backend,
    _pad_obs_dict_to_size,
    _load_optimizer_state,
    _load_scaler_state,
    _make_adamw,
    _native_trainer,
    _seat_idx_tensor,
    _select_amp_dtype,
    _select_device,
    _weights_are_finite,
    masked_pmf_loss,
    masked_value_loss,
)

DEC_OBS_KEYS: tuple[str, ...] = (
    "hero_hex",
    "card_ids",
    "card_feats",
    "opp_card_ids",
    "opp_feats",
    "holes",
    "global_feats",
    "side_idx",
    "active_seats",
    "action_mask",
)

AFT_OBS_KEYS: tuple[str, ...] = (
    "hero_hex",
    "card_ids",
    "card_feats",
    "opp_card_ids",
    "opp_feats",
    "holes",
    "global_feats",
    "side_idx",
    "active_seats",
)

FLOAT_OBS_KEYS: frozenset[str] = frozenset(
    ("hero_hex", "card_feats", "opp_feats", "holes", "global_feats")
)

DEC_ARRAY_KEYS: tuple[str, ...] = (
    *(f"dec_{k}" for k in DEC_OBS_KEYS),
    "dec_pi_search",
    "dec_v_search",
    "dec_win_targets",
    "dec_final_scores",
    "dec_final_cat_scores",
    "dec_final_cubes",
    "dec_turns_left",
)

AFT_ARRAY_KEYS: tuple[str, ...] = (
    *(f"aft_{k}" for k in AFT_OBS_KEYS),
    "aft_win_targets",
    "aft_final_scores",
    "aft_v_search",
)


def _build_board_symmetry_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute exact dihedral board symmetries for Sides A (4), B (4), C (2), D (1).

    Returns `(hex_perm [4,4,26], act_perm [4,4,283], n_syms [4], col_norm [4,26], row_norm [4,26])`.
    """
    side_coords: list[list[tuple[int, int]]] = [
        [(c, r) for c in range(5) for r in range(5 if c % 2 == 0 else 4)],
        [(c, r) for c in range(7) for r in range(4 if c % 2 == 0 else 3)],
        [
            (0, 2), (0, 3), (0, 4),
            (1, 1), (1, 2), (1, 3), (1, 4),
            (2, 1), (2, 2), (2, 3), (2, 4),
            (3, 0), (3, 1), (3, 3), (3, 4),
            (4, 1), (4, 2), (4, 3), (4, 4),
            (5, 1), (5, 2), (5, 3), (5, 4),
            (6, 2), (6, 3), (6, 4),
        ],
        [
            (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 1), (2, 2), (2, 3),
            (3, 0), (3, 1), (3, 2), (3, 3), (4, 1), (4, 2), (4, 3),
            (5, 0), (5, 1), (5, 2), (5, 3), (6, 0), (6, 1), (6, 2), (6, 3),
            (7, 0), (7, 1),
        ],
    ]
    hex_perm = np.broadcast_to(np.arange(26, dtype=np.int64), (4, 4, 26)).copy()
    act_perm = np.broadcast_to(np.arange(NUM_ACTIONS, dtype=np.int64), (4, 4, NUM_ACTIONS)).copy()
    n_syms = np.array([4, 4, 2, 1], dtype=np.int64)
    col_norm = np.zeros((4, 26), dtype=np.float32)
    row_norm = np.zeros((4, 26), dtype=np.float32)

    for s_idx, coords in enumerate(side_coords):
        c_to_i = {c: i for i, c in enumerate(coords)}
        for i, (col, row) in enumerate(coords):
            col_norm[s_idx, i] = col / 7.0
            row_norm[s_idx, i] = row / 4.0

        def _make_perm(fn) -> np.ndarray:
            p = np.arange(26, dtype=np.int64)
            for new_i, coord in enumerate(coords):
                src_coord = fn(coord)
                p[new_i] = c_to_i[src_coord]
            return p

        if s_idx == 0:
            perms = [
                _make_perm(lambda xy: xy),
                _make_perm(lambda xy: (4 - xy[0], xy[1])),
                _make_perm(lambda xy: (xy[0], (4 if xy[0] % 2 == 0 else 3) - xy[1])),
                _make_perm(lambda xy: (4 - xy[0], (4 if xy[0] % 2 == 0 else 3) - xy[1])),
            ]
        elif s_idx == 1:
            perms = [
                _make_perm(lambda xy: xy),
                _make_perm(lambda xy: (6 - xy[0], xy[1])),
                _make_perm(lambda xy: (xy[0], (3 if xy[0] % 2 == 0 else 2) - xy[1])),
                _make_perm(lambda xy: (6 - xy[0], (3 if xy[0] % 2 == 0 else 2) - xy[1])),
            ]
        elif s_idx == 2:
            mh = _make_perm(lambda xy: (6 - xy[0], xy[1]))
            perms = [np.arange(26, dtype=np.int64), mh, np.arange(26, dtype=np.int64), mh]
        else:
            perms = [np.arange(26, dtype=np.int64)] * 4

        for k, hp_k in enumerate(perms):
            hex_perm[s_idx, k] = hp_k
            ap = np.arange(NUM_ACTIONS, dtype=np.int64)
            for c in range(6):
                ap[15 + c * 26 : 15 + (c + 1) * 26] = 15 + c * 26 + hp_k
            for sl in range(4):
                ap[171 + sl * 26 : 171 + (sl + 1) * 26] = 171 + sl * 26 + hp_k
            act_perm[s_idx, k] = ap

    return (
        torch.from_numpy(hex_perm).to(device),
        torch.from_numpy(act_perm).to(device),
        torch.from_numpy(n_syms).to(device),
        torch.from_numpy(col_norm).to(device),
        torch.from_numpy(row_norm).to(device),
    )


def _apply_symmetry_aug_batch(
    hero_hex: torch.Tensor,
    side_idx: torch.Tensor,
    tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    action_mask: torch.Tensor | None = None,
    pi_search: torch.Tensor | None = None,
    eligible_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    hex_perm, act_perm, n_syms, col_norm, row_norm = tables
    b = hero_hex.shape[0]
    if b == 0:
        return hero_hex, action_mask, pi_search
    s_l = side_idx.long().clamp(0, 3)
    k = torch.randint(0, 4, (b,), device=hero_hex.device) % n_syms[s_l]
    if eligible_mask is not None:
        k = torch.where(eligible_mask, k, torch.zeros_like(k))
    hp_b = hex_perm[s_l, k]
    hx_out = torch.gather(
        hero_hex, 1, hp_b.unsqueeze(-1).expand(-1, -1, hero_hex.shape[-1])
    ).clone()
    hx_out[:, :, 37] = col_norm[s_l].to(hx_out.dtype)
    hx_out[:, :, 38] = row_norm[s_l].to(hx_out.dtype)
    am_out = action_mask
    pi_out = pi_search
    if action_mask is not None or pi_search is not None:
        ap_b = act_perm[s_l, k]
        if action_mask is not None:
            am_out = torch.gather(action_mask, 1, ap_b)
        if pi_search is not None:
            pi_out = torch.gather(pi_search, 1, ap_b)
    return hx_out, am_out, pi_out


def _expected_score_margin_loss(
    pmf_logits: torch.Tensor,
    final_scores: torch.Tensor,
    active_seats: torch.Tensor,
    bin_centers: torch.Tensor,
) -> torch.Tensor:
    """Smooth-L1 margin calibration loss on expected scores from the 40-bin PMF head."""
    seats = active_seats.long()
    mp = seats >= 2
    if not bool(mp.any()):
        return torch.zeros((), device=pmf_logits.device, dtype=torch.float32)
    exp_s = (pmf_logits.to(torch.float32).softmax(dim=-1) * bin_centers).sum(dim=-1)
    idx = _seat_idx_tensor(pmf_logits.device)
    opp_ok = (idx >= 1) & (idx < seats.unsqueeze(1))
    opp_pred = exp_s.masked_fill(~opp_ok, -1e9).max(dim=-1).values
    opp_true = final_scores.to(torch.float32).masked_fill(~opp_ok, -1e9).max(dim=-1).values
    pred_margin = (exp_s[:, 0] - opp_pred) / 50.0
    true_margin = (final_scores[:, 0].to(torch.float32) - opp_true) / 50.0
    err = F.smooth_l1_loss(pred_margin, true_margin, reduction="none")
    w = mp.to(torch.float32)
    return (err * w).sum() / w.sum().clamp_min(1.0)


def discover_shard_paths(shards_dir: str | Path) -> list[Path]:
    root = Path(shards_dir)
    if root.is_file() and root.suffix == ".npz":
        return [root]
    if not root.is_dir():
        raise FileNotFoundError(f"shards directory not found: {root}")
    paths = sorted(p for p in root.rglob("*.npz") if not p.name.endswith(".tmp.npz"))
    if not paths:
        raise FileNotFoundError(f"no .npz shard files found under: {root}")
    return paths


def _concat_dicts(items: list[dict[str, np.ndarray]], keys: tuple[str, ...]) -> dict[str, np.ndarray]:
    if not items:
        return {}
    return {k: np.concatenate([it[k] for it in items], axis=0) for k in keys}


def _slice_dict(d: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[mask] for k, v in d.items()}


def _strip_orig_mod_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    prefix = "_orig_mod."
    if not any(k.startswith(prefix) for k in state_dict):
        return state_dict
    return {
        (k[len(prefix) :] if k.startswith(prefix) else k): v
        for k, v in state_dict.items()
    }


def _read_npy_first_dim(zf: zipfile.ZipFile, member: str) -> int | None:
    if member not in zf.namelist():
        return None
    with zf.open(member, "r") as fh:
        major, minor = np_format.read_magic(fh)
        if (major, minor) == (1, 0):
            shape, _, _ = np_format.read_array_header_1_0(fh)
        elif (major, minor) == (2, 0):
            shape, _, _ = np_format.read_array_header_2_0(fh)
        else:
            return None
    return int(shape[0]) if shape else 0


def _inspect_npz_counts(path: Path) -> tuple[int, int]:
    """Read `(n_dec, n_aft)` from `.npz` array headers without decompressing payloads."""
    try:
        with zipfile.ZipFile(path, "r") as zf:
            n_dec = _read_npy_first_dim(zf, "dec_hero_hex.npy")
            n_aft = _read_npy_first_dim(zf, "aft_hero_hex.npy")
            if n_dec is not None and n_aft is not None:
                return n_dec, n_aft
    except zipfile.BadZipFile:
        pass
    with np.load(path, allow_pickle=False) as data:
        n_dec = int(data["dec_hero_hex"].shape[0])
        n_aft = int(data["aft_hero_hex"].shape[0]) if "aft_hero_hex" in data.files else 0
    return n_dec, n_aft


@dataclass(frozen=True)
class ShardSplitPlan:
    train_paths: tuple[Path, ...]
    val_paths: tuple[Path, ...]
    shard_counts: dict[Path, tuple[int, int]]
    total_train_dec: int
    total_train_aft: int
    total_val_dec: int
    total_val_aft: int
    shard_level_split: bool


def plan_shard_split(
    shards_dir: str | Path,
    val_frac: float = 0.05,
    seed: int = 42,
) -> ShardSplitPlan:
    """Deterministically split shard paths with zero cross-shard leakage and header-only counts."""
    paths = discover_shard_paths(shards_dir)
    rng = np.random.default_rng(seed)

    n_val_shards = int(round(len(paths) * val_frac)) if len(paths) >= 5 and val_frac > 0.0 else 0
    if len(paths) >= 5 and val_frac > 0.0:
        n_val_shards = max(1, min(len(paths) - 1, n_val_shards))

    shard_counts = {p: _inspect_npz_counts(p) for p in paths}

    if n_val_shards > 0:
        perm = rng.permutation(len(paths))
        val_set = set(int(i) for i in perm[:n_val_shards])
        train_paths = tuple(p for idx, p in enumerate(paths) if idx not in val_set)
        val_paths = tuple(p for idx, p in enumerate(paths) if idx in val_set)
        shard_level_split = True
    elif len(paths) >= 2 and val_frac <= 0.0:
        train_paths = tuple(paths)
        val_paths = tuple(paths)
        shard_level_split = True
    else:
        train_paths = tuple(paths)
        val_paths = ()
        shard_level_split = False

    total_train_dec = sum(shard_counts[p][0] for p in train_paths)
    total_train_aft = sum(shard_counts[p][1] for p in train_paths)
    total_val_dec = sum(shard_counts[p][0] for p in val_paths)
    total_val_aft = sum(shard_counts[p][1] for p in val_paths)
    return ShardSplitPlan(
        train_paths=train_paths,
        val_paths=val_paths,
        shard_counts=shard_counts,
        total_train_dec=total_train_dec,
        total_train_aft=total_train_aft,
        total_val_dec=total_val_dec,
        total_val_aft=total_val_aft,
        shard_level_split=shard_level_split,
    )


def _load_shard_chunk(
    paths: Sequence[Path],
    shard_counts: dict[Path, tuple[int, int]] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load a small chunk of shards into pre-allocated arrays (avoids 2x concat RAM spike)."""
    if not paths:
        return {}, {}

    counts = [
        shard_counts[p] if (shard_counts is not None and p in shard_counts) else _inspect_npz_counts(p)
        for p in paths
    ]
    total_dec = sum(c[0] for c in counts)
    total_aft = sum(c[1] for c in counts)

    entries: list[tuple[Path, int, int, int, int]] = []
    dec_off = 0
    aft_off = 0
    for p, (nd, na) in zip(paths, counts):
        entries.append((p, dec_off, nd, aft_off, na))
        dec_off += nd
        aft_off += na

    dec_out: dict[str, np.ndarray] = {}
    aft_out: dict[str, np.ndarray] = {}

    def _fill_one(entry: tuple[Path, int, int, int, int], allocate: bool) -> None:
        p, d_off, nd, a_off, na = entry
        with np.load(p, allow_pickle=False) as data:
            for keys, output, offset, size, total in (
                (DEC_ARRAY_KEYS, dec_out, d_off, nd, total_dec),
                (AFT_ARRAY_KEYS, aft_out, a_off, na, total_aft),
            ):
                if not size and (keys is AFT_ARRAY_KEYS or output):
                    continue
                for k in keys:
                    if k == "aft_v_search" and k not in data.files:
                        array = data["aft_win_targets"]
                    else:
                        array = data[k]
                    if allocate and k not in output:
                        output[k] = np.empty((total, *array.shape[1:]), dtype=array.dtype)
                    output[k][offset : offset + size] = array

    # Seed pre-allocated buffers from the first shard (plus first afterstate shard if needed).
    seeded: set[int] = {0}
    _fill_one(entries[0], allocate=True)
    if total_aft > 0 and not aft_out:
        for i, entry in enumerate(entries[1:], start=1):
            if entry[4] > 0:
                _fill_one(entry, allocate=True)
                seeded.add(i)
                break

    remaining = [entry for i, entry in enumerate(entries) if i not in seeded]
    if len(remaining) > 1:
        workers = min(4, len(remaining))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(lambda e: _fill_one(e, allocate=False), remaining))
    else:
        for entry in remaining:
            _fill_one(entry, allocate=False)

    return dec_out, aft_out


def _prefetch_chunks(chunks, counts):
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = None
        for paths in chunks:
            current = pending
            pending = pool.submit(_load_shard_chunk, paths, counts)
            if current is not None:
                yield current.result()
                del current
        if pending is not None:
            yield pending.result()


def _plan_streaming_epochs(
    train_paths: Sequence[Path],
    shard_counts: dict[Path, tuple[int, int]],
    epochs: int,
    chunk_shards: int,
    batch_size: int,
    seed: int,
) -> tuple[list[list[tuple[Path, ...]]], list[int]]:
    """Pre-plan deterministic per-epoch shard chunks and exact optimizer step counts."""
    cs = max(1, int(chunk_shards))
    epoch_chunks: list[list[tuple[Path, ...]]] = []
    epoch_steps: list[int] = []
    for epoch in range(1, max(1, int(epochs)) + 1):
        ep_rng = np.random.default_rng(int(seed) + epoch * 10007)
        perm = ep_rng.permutation(len(train_paths))
        shuffled = [train_paths[int(i)] for i in perm]
        chunks = [tuple(shuffled[i : i + cs]) for i in range(0, len(shuffled), cs)]
        steps = 0
        for ch in chunks:
            ch_dec = sum(shard_counts[p][0] for p in ch)
            if ch_dec > 0:
                steps += max(1, math.ceil(ch_dec / batch_size))
        epoch_chunks.append(chunks)
        epoch_steps.append(max(1, steps))
    return epoch_chunks, epoch_steps


def load_and_split_shards(
    shards_dir: str | Path,
    val_frac: float = 0.05,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load all `.npz` shards and split deterministically by shard/game with zero game leakage."""
    paths = discover_shard_paths(shards_dir)
    rng = np.random.default_rng(seed)

    n_val_shards = int(round(len(paths) * val_frac)) if len(paths) >= 5 and val_frac > 0.0 else 0
    if len(paths) >= 5 and val_frac > 0.0:
        n_val_shards = max(1, min(len(paths) - 1, n_val_shards))

    if n_val_shards > 0:
        perm = rng.permutation(len(paths))
        val_set = set(int(i) for i in perm[:n_val_shards])
        tr_dec_list: list[dict[str, np.ndarray]] = []
        tr_aft_list: list[dict[str, np.ndarray]] = []
        va_dec_list: list[dict[str, np.ndarray]] = []
        va_aft_list: list[dict[str, np.ndarray]] = []
        for idx, p in enumerate(paths):
            with np.load(p, allow_pickle=False) as data:
                dec_d = {k: data[k] for k in DEC_ARRAY_KEYS}
                aft_d = {
                    k: (data["aft_win_targets"] if (k == "aft_v_search" and k not in data.files) else data[k])
                    for k in AFT_ARRAY_KEYS
                }
            if idx in val_set:
                va_dec_list.append(dec_d)
                va_aft_list.append(aft_d)
            else:
                tr_dec_list.append(dec_d)
                tr_aft_list.append(aft_d)
        return (
            _concat_dicts(tr_dec_list, DEC_ARRAY_KEYS),
            _concat_dicts(tr_aft_list, AFT_ARRAY_KEYS),
            _concat_dicts(va_dec_list, DEC_ARRAY_KEYS),
            _concat_dicts(va_aft_list, AFT_ARRAY_KEYS),
        )

    # Single shard or tiny val_frac: split cleanly by unique (shard_idx, game_id) so no game leaks.
    dec_chunks: list[dict[str, np.ndarray]] = []
    aft_chunks: list[dict[str, np.ndarray]] = []
    dec_gids: list[np.ndarray] = []
    aft_gids: list[np.ndarray] = []
    gid_offset = 0
    for p in paths:
        with np.load(p, allow_pickle=False) as data:
            dec_d = {k: data[k] for k in DEC_ARRAY_KEYS}
            aft_d = {
                k: (data["aft_win_targets"] if (k == "aft_v_search" and k not in data.files) else data[k])
                for k in AFT_ARRAY_KEYS
            }
            n_d = int(dec_d["dec_hero_hex"].shape[0])
            n_a = int(aft_d["aft_hero_hex"].shape[0])
            dg = data["dec_game_id"].astype(np.int64) if "dec_game_id" in data.files else np.zeros(n_d, dtype=np.int64)
            ag = data["aft_game_id"].astype(np.int64) if "aft_game_id" in data.files else np.zeros(n_a, dtype=np.int64)
            max_g = int(max(dg.max(initial=0), ag.max(initial=0))) + 1
            dec_gids.append(dg + gid_offset)
            aft_gids.append(ag + gid_offset)
            gid_offset += max_g
            dec_chunks.append(dec_d)
            aft_chunks.append(aft_d)

    all_dec = _concat_dicts(dec_chunks, DEC_ARRAY_KEYS)
    all_aft = _concat_dicts(aft_chunks, AFT_ARRAY_KEYS)
    all_dg = np.concatenate(dec_gids, axis=0)
    all_ag = np.concatenate(aft_gids, axis=0)

    unique_games = np.unique(all_dg)
    if len(unique_games) >= 2 and val_frac > 0.0:
        n_val_g = max(1, min(len(unique_games) - 1, int(round(len(unique_games) * val_frac))))
        g_perm = rng.permutation(unique_games)
        val_games = set(int(g) for g in g_perm[:n_val_g])
        va_d_mask = np.isin(all_dg, list(val_games))
        va_a_mask = np.isin(all_ag, list(val_games))
        return (
            _slice_dict(all_dec, ~va_d_mask),
            _slice_dict(all_aft, ~va_a_mask),
            _slice_dict(all_dec, va_d_mask),
            _slice_dict(all_aft, va_a_mask),
        )

    return all_dec, all_aft, all_dec, all_aft


def _compute_reanalyze_lr(step: int, total_steps: int, base_lr: float, warmup_frac: float = 0.05) -> float:
    total = max(1, int(total_steps))
    s = max(0, min(int(step), total))
    warmup = max(1, int(round(total * warmup_frac)))
    if s < warmup:
        return base_lr * ((s + 1) / warmup)
    progress = (s - warmup) / max(1, total - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (0.05 + 0.95 * cosine)


def _policy_distill_metrics(
    logits: torch.Tensor,
    pi_search: torch.Tensor,
    action_mask: torch.Tensor,
    prev_log_p: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns `(pi_ce, kl_to_search, prev_kl)` over legal actions."""
    mask_bool = action_mask != 0
    log_p = F.log_softmax(logits.to(torch.float32), dim=-1)
    safe_lp = torch.where(mask_bool, log_p, torch.zeros_like(log_p))
    pi = pi_search.to(torch.float32) * mask_bool.to(torch.float32)
    pi = pi / pi.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    pi_ce = -(pi * safe_lp).sum(dim=-1).mean()
    safe_pi_log = torch.where(pi > 1e-12, pi.clamp_min(1e-12).log(), torch.zeros_like(pi))
    pi_ent = -(pi * safe_pi_log).sum(dim=-1).mean()
    kl_to_search = (pi_ce - pi_ent).clamp_min(0.0)

    if prev_log_p is not None:
        probs = log_p.exp()
        safe_prev_lp = torch.where(mask_bool, prev_log_p, torch.zeros_like(prev_log_p))
        prev_kl = (probs * (safe_lp - safe_prev_lp)).sum(dim=-1).clamp_min(0.0).mean()
    else:
        prev_kl = torch.zeros((), device=logits.device, dtype=torch.float32)
    return pi_ce, kl_to_search, prev_kl


def _blend_value_targets(
    z_targets: torch.Tensor,
    v_search: torch.Tensor,
    active_seats: torch.Tensor,
    alpha_z: float,
) -> torch.Tensor:
    idx = torch.arange(4, device=z_targets.device).unsqueeze(0)
    seat_ok = (idx < active_seats.long().unsqueeze(1)).to(torch.float32)
    blended = (alpha_z * z_targets.to(torch.float32) + (1.0 - alpha_z) * v_search.to(torch.float32)) * seat_ok
    is_mp = (active_seats.long() >= 2).unsqueeze(1)
    mp_norm = blended / blended.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return torch.where(is_mp, mp_norm, blended)


def _accum_reanalyze_val_chunk(
    model: nn.Module,
    prev_model: nn.Module | None,
    val_dec: dict[str, np.ndarray],
    val_aft: dict[str, np.ndarray],
    cfg: "ReanalyzeConfig",
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    acc: dict[str, float],
    use_cudagraphs: bool = False,
) -> None:
    n_dec = int(val_dec["dec_hero_hex"].shape[0]) if val_dec else 0
    n_aft = int(val_aft["aft_hero_hex"].shape[0]) if val_aft else 0

    with torch.no_grad():
        for s0 in range(0, n_dec, cfg.batch_size):
            s1 = min(n_dec, s0 + cfg.batch_size)
            bn = float(s1 - s0)
            obs = {k: torch.from_numpy(val_dec[f"dec_{k}"][s0:s1]).to(device) for k in DEC_OBS_KEYS}
            pi_s = torch.from_numpy(val_dec["dec_pi_search"][s0:s1]).to(device)
            v_s = torch.from_numpy(val_dec["dec_v_search"][s0:s1]).to(device)
            z_t = torch.from_numpy(val_dec["dec_win_targets"][s0:s1]).to(device)
            sc_t = torch.from_numpy(val_dec["dec_final_scores"][s0:s1]).to(device)
            cat_t = torch.from_numpy(val_dec["dec_final_cat_scores"][s0:s1]).to(device)
            cb_t = torch.from_numpy(val_dec["dec_final_cubes"][s0:s1]).to(device)
            tr_t = torch.from_numpy(val_dec["dec_turns_left"][s0:s1]).to(device)

            if use_cudagraphs:
                torch.compiler.cudagraph_mark_step_begin()
            with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                out = model(**obs, return_aux=True)
                prev_lp = None
                if prev_model is not None and cfg.beta_prev_kl > 0.0:
                    if use_cudagraphs:
                        torch.compiler.cudagraph_mark_step_begin()
                    p_out = prev_model(**obs, return_aux=False)
                    prev_lp = F.log_softmax(p_out["policy_logits"].to(torch.float32), dim=-1)

            pi_ce, kl_s, prev_kl = _policy_distill_metrics(
                out["policy_logits"], pi_s, obs["action_mask"], prev_lp
            )
            v_targ = _blend_value_targets(z_t, v_s, obs["active_seats"], cfg.alpha_z)
            all_valid = torch.ones((s1 - s0,), device=device, dtype=torch.bool)
            v_dec = masked_value_loss(out["v_dec_win"], v_targ, obs["active_seats"], sc_t, all_valid)
            pmf_dec = masked_pmf_loss(out["pmf_dec"], sc_t, obs["active_seats"], all_valid, sigma=cfg.pmf_sigma)

            seat_idx = _seat_idx_tensor(device)
            seat_w = (seat_idx < obs["active_seats"].long().unsqueeze(1)).to(torch.float32)
            seat_denom = seat_w.sum().clamp_min(1.0)
            cat_l = ((out["aux_cat_scores"].to(torch.float32) - cat_t / 50.0).pow(2).mean(dim=-1) * seat_w).sum() / seat_denom
            cb_l = ((out["aux_final_cubes"].to(torch.float32) - cb_t / 20.0).pow(2) * seat_w).sum() / seat_denom
            tr_l = (out["aux_turns_left"].to(torch.float32) - tr_t / 40.0).pow(2).mean()
            aux_l = cfg.aux_cat_coef * cat_l + 0.05 * cb_l + 0.05 * tr_l

            acc["pi_ce"] += float(pi_ce.item()) * bn
            acc["kl_search"] += float(kl_s.item()) * bn
            acc["prev_kl"] += float(prev_kl.item()) * bn
            acc["vdec"] += float(v_dec.item()) * bn
            acc["pmf_dec"] += float(pmf_dec.item()) * bn
            acc["aux"] += float(aux_l.item()) * bn
            acc["n_dec"] += bn

        for s0 in range(0, n_aft, cfg.batch_size):
            s1 = min(n_aft, s0 + cfg.batch_size)
            bn = float(s1 - s0)
            a_obs = {k: torch.from_numpy(val_aft[f"aft_{k}"][s0:s1]).to(device) for k in AFT_OBS_KEYS}
            a_z = torch.from_numpy(val_aft["aft_win_targets"][s0:s1]).to(device)
            a_sc = torch.from_numpy(val_aft["aft_final_scores"][s0:s1]).to(device)
            a_vs = torch.from_numpy(val_aft["aft_v_search"][s0:s1]).to(device)
            if use_cudagraphs:
                torch.compiler.cudagraph_mark_step_begin()
            with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                a_out = model(**a_obs, action_mask=None, mask_illegal=False, return_aux=False)
            a_valid = torch.ones((s1 - s0,), device=device, dtype=torch.bool)
            a_targ = _blend_value_targets(a_z, a_vs, a_obs["active_seats"], cfg.alpha_z_aft)
            acc["vaft"] += (
                float(masked_value_loss(a_out["v_after_win"], a_targ, a_obs["active_seats"], a_sc, a_valid).item())
                * bn
            )
            acc["pmf_aft"] += (
                float(masked_pmf_loss(a_out["pmf_after"], a_sc, a_obs["active_seats"], a_valid, sigma=cfg.pmf_sigma).item())
                * bn
            )
            acc["n_aft"] += bn


def _finalize_val_metrics(acc: dict[str, float], cfg: "ReanalyzeConfig") -> dict[str, float]:
    inv_d = 1.0 / max(1.0, acc["n_dec"])
    has_aft = acc["n_aft"] > 0.0
    inv_a = 1.0 / max(1.0, acc["n_aft"])
    val_pi_ce = acc["pi_ce"] * inv_d
    val_kl_to_search = acc["kl_search"] * inv_d
    val_prev_kl = acc["prev_kl"] * inv_d
    val_v_dec = acc["vdec"] * inv_d
    val_v_after = acc["vaft"] * inv_a if has_aft else 0.0
    val_pmf = (acc["pmf_dec"] * inv_d) + (acc["pmf_aft"] * inv_a if has_aft else 0.0)
    val_aux = acc["aux"] * inv_d
    val_loss = (
        val_pi_ce
        + cfg.beta_prev_kl * val_prev_kl
        + cfg.vf_dec_coef * val_v_dec
        + cfg.vf_after_coef * val_v_after
        + cfg.pmf_coef * val_pmf
        + val_aux
    )
    return {
        "val_loss": val_loss,
        "val_pi_ce": val_pi_ce,
        "val_kl_to_search": val_kl_to_search,
        "val_prev_kl": val_prev_kl,
        "val_v_dec": val_v_dec,
        "val_v_after": val_v_after,
        "val_pmf": val_pmf,
    }


def _new_val_acc() -> dict[str, float]:
    return {
        "pi_ce": 0.0,
        "kl_search": 0.0,
        "prev_kl": 0.0,
        "vdec": 0.0,
        "pmf_dec": 0.0,
        "aux": 0.0,
        "vaft": 0.0,
        "pmf_aft": 0.0,
        "n_dec": 0.0,
        "n_aft": 0.0,
    }


def _eval_reanalyze_val(
    model: nn.Module,
    prev_model: nn.Module | None,
    val_dec: dict[str, np.ndarray],
    val_aft: dict[str, np.ndarray],
    cfg: "ReanalyzeConfig",
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    use_cudagraphs: bool = False,
) -> dict[str, float]:
    model.eval()
    acc = _new_val_acc()
    _accum_reanalyze_val_chunk(
        model, prev_model, val_dec, val_aft, cfg, device, amp_enabled, amp_dtype, acc, use_cudagraphs
    )
    return _finalize_val_metrics(acc, cfg)


def _eval_reanalyze_val_stream(
    model: nn.Module,
    prev_model: nn.Module | None,
    val_paths: Sequence[Path],
    shard_counts: dict[Path, tuple[int, int]],
    cfg: "ReanalyzeConfig",
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    use_cudagraphs: bool = False,
) -> dict[str, float]:
    model.eval()
    acc = _new_val_acc()
    cs = max(1, int(cfg.chunk_shards))
    for i in range(0, len(val_paths), cs):
        ch_paths = val_paths[i : i + cs]
        ch_dec, ch_aft = _load_shard_chunk(ch_paths, shard_counts)
        _accum_reanalyze_val_chunk(
            model, prev_model, ch_dec, ch_aft, cfg, device, amp_enabled, amp_dtype, acc, use_cudagraphs
        )
        del ch_dec, ch_aft
    return _finalize_val_metrics(acc, cfg)


@dataclass
class ReanalyzeConfig:
    shards_dir: str
    init_checkpoint: str = ""
    resume: str = ""
    preset: str = "base"
    out_dir: str = ".scratch/reanalyze_runs/default"
    epochs: int = 4
    batch_size: int = 512
    lr: float = 1e-4
    val_frac: float = 0.05
    alpha_z: float = 0.35
    alpha_z_aft: float = 1.0
    beta_prev_kl: float = 0.01
    vf_dec_coef: float = 0.5
    vf_after_coef: float = 0.5
    pmf_coef: float = 0.25
    pmf_sigma: float = 7.5
    margin_coef: float = 0.0
    sym_aug: bool = False
    aux_cat_coef: float = 0.15
    weight_decay: float = 1e-4
    max_grad_norm: float = 0.5
    ema_decay: float = 0.0
    device: str = "auto"
    amp: bool = True
    fast_kernels: bool | None = None
    compile: bool = False
    compile_mode: str = "default"
    chunk_shards: int = 16
    save_interval_sec: float = 0.0
    seed: int = 42
    max_wall_sec: float = 0.0


def train_reanalyze(cfg: ReanalyzeConfig) -> dict[str, Any]:
    if cfg.resume and cfg.init_checkpoint:
        raise ValueError("cannot specify both --resume and --init-checkpoint")
    if not (0.0 <= cfg.ema_decay < 1.0):
        raise ValueError(f"ema_decay must be in [0.0, 1.0), got {cfg.ema_decay}")

    t_start = time.monotonic()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = _select_device(cfg.device)
    _configure_cuda_backend(device)
    amp_enabled, amp_dtype, use_scaler = _select_amp_dtype(device, cfg.amp)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "reanalyze_metrics.jsonl"
    latest_pt = out_dir / "latest.pt"
    best_pt = out_dir / "best_reanalyze.pt"
    best_hrm1 = out_dir / "best_reanalyze.hrm1"
    run_state_path = out_dir / "run_state.json"

    plan = plan_shard_split(cfg.shards_dir, val_frac=cfg.val_frac, seed=cfg.seed)
    use_streaming = cfg.chunk_shards > 0 and plan.shard_level_split

    tr_dec: dict[str, np.ndarray] = {}
    tr_aft: dict[str, np.ndarray] = {}
    va_dec: dict[str, np.ndarray] = {}
    va_aft: dict[str, np.ndarray] = {}
    epoch_chunks: list[list[tuple[Path, ...]]] = []
    epoch_steps: list[int] = []

    if use_streaming:
        n_dec = plan.total_train_dec
        n_aft = plan.total_train_aft
        n_val_dec = plan.total_val_dec
        n_val_aft = plan.total_val_aft
        if n_dec == 0:
            raise ValueError("loaded 0 training decisions from shards")
        epoch_chunks, epoch_steps = _plan_streaming_epochs(
            plan.train_paths,
            plan.shard_counts,
            epochs=cfg.epochs,
            chunk_shards=cfg.chunk_shards,
            batch_size=cfg.batch_size,
            seed=cfg.seed,
        )
        total_opt_steps = max(1, sum(epoch_steps))
    else:
        tr_dec, tr_aft, va_dec, va_aft = load_and_split_shards(
            cfg.shards_dir, val_frac=cfg.val_frac, seed=cfg.seed
        )
        n_dec = int(tr_dec["dec_hero_hex"].shape[0])
        n_aft = int(tr_aft["aft_hero_hex"].shape[0]) if tr_aft else 0
        n_val_dec = int(va_dec["dec_hero_hex"].shape[0])
        n_val_aft = int(va_aft["aft_hero_hex"].shape[0]) if va_aft else 0
        if n_dec == 0:
            raise ValueError("loaded 0 training decisions from shards")
        steps_per_epoch = max(1, math.ceil(n_dec / cfg.batch_size))
        epoch_steps = [steps_per_epoch] * max(1, cfg.epochs)
        total_opt_steps = steps_per_epoch * max(1, cfg.epochs)

    model = HarmoniesNet(cfg.preset).to(device)
    optimizer = _make_adamw(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, device=device
    )

    start_epoch = 0
    resume_epoch = 0
    resume_chunk_idx = 0
    saved_opt_step: int | None = None
    best_val_loss = float("inf")
    prev_model: HarmoniesNet | None = None
    ema_model: HarmoniesNet | None = None
    ema_updates = 0
    resume_ema_sd: dict[str, torch.Tensor] | None = None

    if cfg.resume:
        r_path = Path(cfg.resume)
        ckpt_path = (r_path / "latest.pt") if r_path.is_dir() else r_path
        if not ckpt_path.exists():
            raise FileNotFoundError(f"resume checkpoint not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(_strip_orig_mod_prefix(ckpt["model"]))
        if "optimizer" in ckpt:
            _load_optimizer_state(optimizer, ckpt["optimizer"], device)
        _load_scaler_state(scaler, ckpt.get("scaler"), use_scaler)
        start_epoch = int(ckpt.get("epoch", 0))
        resume_epoch = int(ckpt.get("resume_epoch", 0))
        resume_chunk_idx = int(ckpt.get("resume_chunk_idx", 0))
        if ckpt.get("opt_step") is not None:
            saved_opt_step = int(ckpt["opt_step"])
        if ckpt.get("best_val_loss") is not None:
            best_val_loss = float(ckpt["best_val_loss"])
        if "ema_model" in ckpt:
            resume_ema_sd = _strip_orig_mod_prefix(ckpt["ema_model"])
        if ckpt.get("ema_updates") is not None:
            ema_updates = int(ckpt["ema_updates"])
        elif saved_opt_step is not None and cfg.ema_decay > 0.0:
            ema_updates = int(saved_opt_step)
        if "prev_model" in ckpt:
            prev_model = HarmoniesNet(cfg.preset).to(device)
            prev_model.load_state_dict(_strip_orig_mod_prefix(ckpt["prev_model"]))
            prev_model.eval()
            for p in prev_model.parameters():
                p.requires_grad_(False)
    elif cfg.init_checkpoint:
        init_path = Path(cfg.init_checkpoint)
        if not init_path.exists():
            raise FileNotFoundError(f"init checkpoint not found: {init_path}")
        ckpt = torch.load(init_path, map_location=device, weights_only=False)
        model.load_state_dict(_strip_orig_mod_prefix(ckpt["model"]))

    if cfg.ema_decay > 0.0:
        ema_model = copy.deepcopy(model).to(device=device, dtype=torch.float32)
        if resume_ema_sd is not None:
            ema_model.load_state_dict(resume_ema_sd)
        ema_model.eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)
    else:
        ema_updates = 0
    model_params = list(model.parameters())
    ema_params = list(ema_model.parameters()) if ema_model is not None else []

    if prev_model is None and cfg.beta_prev_kl > 0.0:
        prev_model = copy.deepcopy(model).to(device)
        prev_model.eval()
        for p in prev_model.parameters():
            p.requires_grad_(False)

    use_compile = _can_compile(device, cfg.compile)
    use_cudagraphs = use_compile and cfg.compile_mode == "reduce-overhead"
    native = _native_trainer(model, optimizer, scaler, amp_dtype, cfg.fast_kernels)
    train_model: nn.Module = native.model if native else model
    prev_eval_model: nn.Module | None = prev_model
    if native:
        from training.fast_kernels import native_copy

        amp_enabled = False
        if prev_model is not None:
            prev_eval_model = native_copy(prev_model, amp_dtype)
    if prev_eval_model is not None and device.type == "cuda" and cfg.fast_kernels is not False:
        prev_eval_model = InferenceGraph(prev_eval_model, cfg.batch_size, policy_only=True)
    if use_compile:
        train_model = torch.compile(train_model, mode=cfg.compile_mode, dynamic=False)

    # All chunks share a signature, including unusually afterstate-heavy shards.
    aft_slot = math.ceil(cfg.batch_size / 4)
    if use_compile:
        sizes = [(n_dec, n_aft)] if not use_streaming else [
            tuple(map(sum, zip(*(plan.shard_counts[p] for p in chunk))))
            for chunks in epoch_chunks for chunk in chunks
        ]
        for nd, na in sizes:
            aft_slot = max(aft_slot, math.ceil(na / max(1, math.ceil(nd / cfg.batch_size))))

    def transfer(array: np.ndarray) -> torch.Tensor:
        host = torch.from_numpy(array)
        if device.type == "cuda":
            return host.pin_memory().to(device, non_blocking=True)
        return host

    # Reusable double-buffered pinned host staging eliminates per-step hipHostMalloc/cudaHostAlloc.
    pinned_slots: list[dict[str, Any]] = []
    stage_pool: ThreadPoolExecutor | None = (
        ThreadPoolExecutor(max_workers=1) if device.type == "cuda" else None
    )

    def _ensure_pinned_slots(
        chunk_dec: dict[str, np.ndarray],
        chunk_aft: dict[str, np.ndarray],
        aft_cap: int,
    ) -> list[dict[str, Any]]:
        need_aft = max(1, aft_cap)
        if not pinned_slots:
            for _ in range(2):
                dec_pin = {
                    k: torch.empty(
                        (cfg.batch_size, *chunk_dec[k].shape[1:]),
                        dtype=torch.from_numpy(chunk_dec[k][:0]).dtype,
                        pin_memory=True,
                    )
                    for k in DEC_ARRAY_KEYS
                }
                idx_pin = torch.empty((cfg.batch_size,), dtype=torch.int64, pin_memory=True)
                aft_pin: dict[str, torch.Tensor] = {}
                if chunk_aft:
                    aft_pin = {
                        k: torch.empty(
                            (need_aft, *chunk_aft[k].shape[1:]),
                            dtype=torch.from_numpy(chunk_aft[k][:0]).dtype,
                            pin_memory=True,
                        )
                        for k in AFT_ARRAY_KEYS
                    }
                pinned_slots.append(
                    {
                        "dec_pin": dec_pin,
                        "dec_np": {k: t.numpy() for k, t in dec_pin.items()},
                        "idx_pin": idx_pin,
                        "idx_np": idx_pin.numpy(),
                        "aft_pin": aft_pin,
                        "aft_np": {k: t.numpy() for k, t in aft_pin.items()},
                        "aft_cap": need_aft if aft_pin else 0,
                        "event": torch.cuda.Event(),
                    }
                )
        elif chunk_aft and pinned_slots[0]["aft_cap"] < need_aft:
            for slot in pinned_slots:
                slot["event"].synchronize()
                aft_pin = {
                    k: torch.empty(
                        (need_aft, *chunk_aft[k].shape[1:]),
                        dtype=torch.from_numpy(chunk_aft[k][:0]).dtype,
                        pin_memory=True,
                    )
                    for k in AFT_ARRAY_KEYS
                }
                slot["aft_pin"] = aft_pin
                slot["aft_np"] = {k: t.numpy() for k, t in aft_pin.items()}
                slot["aft_cap"] = need_aft
        return pinned_slots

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

    opt_step = saved_opt_step if saved_opt_step is not None else sum(epoch_steps[:start_epoch])
    history: list[dict[str, Any]] = []
    final_status = "completed"
    last_metrics: dict[str, Any] = {}
    has_best = best_hrm1.exists()
    last_save_time = t_start

    def _wall_limit_hit() -> bool:
        return cfg.max_wall_sec > 0 and (time.monotonic() - t_start) >= cfg.max_wall_sec

    def _clean_state_dict(m: nn.Module) -> dict[str, torch.Tensor]:
        return {
            k: v.detach().cpu().clone()
            for k, v in _strip_orig_mod_prefix(m.state_dict()).items()
        }

    def _save_latest(
        epoch_done: int,
        *,
        res_epoch: int = 0,
        res_chunk: int = 0,
        best_val: float | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        nonlocal last_save_time
        sd_cpu = _clean_state_dict(model)
        ema_sd_cpu = _clean_state_dict(ema_model) if ema_model is not None else sd_cpu
        eff_best = best_val_loss if best_val is None else best_val
        ckpt_payload: dict[str, Any] = {
            "preset": cfg.preset,
            "global_step": 0,
            "update_idx": 0,
            "epoch": int(epoch_done),
            "resume_epoch": int(res_epoch),
            "resume_chunk_idx": int(res_chunk),
            "opt_step": int(opt_step),
            "ema_decay": float(cfg.ema_decay),
            "ema_updates": int(ema_updates),
            "best_val_loss": None if not math.isfinite(eff_best) else float(eff_best),
            "model": sd_cpu,
            "ema_model": ema_sd_cpu,
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
        }
        if prev_model is not None:
            ckpt_payload["prev_model"] = _clean_state_dict(prev_model)
        _atomic_torch_save(ckpt_payload, latest_pt)
        last_save_time = time.monotonic()
        return sd_cpu, ema_sd_cpu

    def _write_state(status: str, epoch_num: int, error: str | None = None) -> None:
        _atomic_write_json(
            {
                "status": status,
                "preset": cfg.preset,
                "epoch": int(epoch_num),
                "total_epochs": int(cfg.epochs),
                "opt_step": int(opt_step),
                "total_opt_steps": int(total_opt_steps),
                "streaming": bool(use_streaming),
                "chunk_shards": int(cfg.chunk_shards),
                "best_val_loss": None if not math.isfinite(best_val_loss) else best_val_loss,
                "latest_pt": "latest.pt" if latest_pt.exists() else None,
                "best_reanalyze_pt": "best_reanalyze.pt" if best_pt.exists() else None,
                "best_reanalyze_hrm1": "best_reanalyze.hrm1" if has_best else None,
                "last_metrics": last_metrics,
                "elapsed_sec": round(time.monotonic() - t_start, 3),
                "error": error,
            },
            run_state_path,
        )

    # The teacher is frozen for the run. Shard identity survives epoch shuffling.
    teacher_cache: dict[Path, np.ndarray] = {}
    sym_tables = _build_board_symmetry_tables(device) if cfg.sym_aug else None
    pmf_bin_centers = torch.arange(20.0, 220.0, 5.0, device=device, dtype=torch.float32)

    def _run_chunk_batches(
        chunk_dec: dict[str, np.ndarray],
        chunk_aft: dict[str, np.ndarray],
        chunk_rng: np.random.Generator,
        acc_loss: torch.Tensor,
        paths: Sequence[Path] = (),
    ) -> tuple[int, float]:
        nonlocal opt_step, ema_updates
        c_dec = int(chunk_dec["dec_hero_hex"].shape[0])
        c_aft = int(chunk_aft["aft_hero_hex"].shape[0]) if chunk_aft else 0
        if c_dec == 0:
            return 0, cfg.lr

        cacheable = (device.type == "cuda" and cfg.fast_kernels is not False and bool(paths) and cfg.epochs > 1
                     and prev_eval_model is not None and cfg.beta_prev_kl > 0 and not cfg.sym_aug
                     and n_dec * NUM_ACTIONS * 2 <= 3_000_000_000
                     and c_dec * NUM_ACTIONS * 2 <= 512_000_000)
        cached = cacheable and all(p in teacher_cache for p in paths)
        teacher = None
        if cacheable:
            if cached:
                teacher = torch.from_numpy(
                    np.concatenate([teacher_cache[p] for p in paths])
                ).to(device)
            else:
                teacher = torch.zeros((c_dec, NUM_ACTIONS), device=device, dtype=torch.float16)

        c_steps = max(1, math.ceil(c_dec / cfg.batch_size))
        perm = chunk_rng.permutation(c_dec)
        aft_perm = chunk_rng.permutation(c_aft) if c_aft > 0 else None
        aft_mb_size = max(1, math.ceil(c_aft / c_steps)) if c_aft > 0 else 0
        n_b = 0
        lr_local = cfg.lr

        step_slices: list[tuple[np.ndarray, np.ndarray | None]] = []
        aft_cursor = 0
        for s0 in range(0, c_dec, cfg.batch_size):
            idx_s = perm[s0 : s0 + cfg.batch_size]
            if aft_perm is not None:
                a_idx_s: np.ndarray | None = aft_perm[aft_cursor : aft_cursor + aft_mb_size]
                aft_cursor += len(a_idx_s)
            else:
                a_idx_s = None
            step_slices.append((idx_s, a_idx_s))

        cast_obs = native is not None and amp_dtype != torch.float32

        if stage_pool is not None:
            slots = _ensure_pinned_slots(chunk_dec, chunk_aft, aft_mb_size)

            def _stage(slot_i: int, idx_s: np.ndarray, a_idx_s: np.ndarray | None) -> tuple[int, int, int]:
                slot = slots[slot_i]
                slot["event"].synchronize()
                nd = int(idx_s.shape[0])
                dec_np = slot["dec_np"]
                for k in DEC_ARRAY_KEYS:
                    np.take(chunk_dec[k], idx_s, axis=0, out=dec_np[k][:nd])
                slot["idx_np"][:nd] = idx_s
                na = int(a_idx_s.shape[0]) if a_idx_s is not None else 0
                if na > 0:
                    aft_np = slot["aft_np"]
                    for k in AFT_ARRAY_KEYS:
                        np.take(chunk_aft[k], a_idx_s, axis=0, out=aft_np[k][:na])
                return slot_i, nd, na

            next_fut = stage_pool.submit(_stage, 0, step_slices[0][0], step_slices[0][1])
        else:
            slots = []
            next_fut = None

        for step_i, (idx, a_idx) in enumerate(step_slices):
            lr_local = _compute_reanalyze_lr(opt_step, total_opt_steps, cfg.lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_local
            opt_step += 1

            if next_fut is not None:
                slot_i, n_d, n_a = next_fut.result()
                slot = slots[slot_i]
                dec_pin = slot["dec_pin"]
                obs = {}
                for k in DEC_OBS_KEYS:
                    t = dec_pin[f"dec_{k}"][:n_d].to(device, non_blocking=True)
                    if cast_obs and k in FLOAT_OBS_KEYS:
                        t = t.to(amp_dtype)
                    obs[k] = t
                pi_s = dec_pin["dec_pi_search"][:n_d].to(device, non_blocking=True)
                v_s = dec_pin["dec_v_search"][:n_d].to(device, non_blocking=True)
                z_t = dec_pin["dec_win_targets"][:n_d].to(device, non_blocking=True)
                sc_t = dec_pin["dec_final_scores"][:n_d].to(device, non_blocking=True)
                cat_t = dec_pin["dec_final_cat_scores"][:n_d].to(device, non_blocking=True)
                cb_t = dec_pin["dec_final_cubes"][:n_d].to(device, non_blocking=True)
                tr_t = dec_pin["dec_turns_left"][:n_d].to(device, non_blocking=True)
                idx_dev = (
                    slot["idx_pin"][:n_d].to(device, non_blocking=True)
                    if teacher is not None
                    else None
                )
                combined = {k: obs[k] for k in AFT_OBS_KEYS}
                if n_a > 0:
                    aft_pin = slot["aft_pin"]
                    for k in AFT_OBS_KEYS:
                        av = aft_pin[f"aft_{k}"][:n_a].to(device, non_blocking=True)
                        if cast_obs and k in FLOAT_OBS_KEYS:
                            av = av.to(amp_dtype)
                        combined[k] = torch.cat((combined[k], av))
                    a_z_dev = aft_pin["aft_win_targets"][:n_a].to(device, non_blocking=True)
                    a_sc_dev = aft_pin["aft_final_scores"][:n_a].to(device, non_blocking=True)
                    a_vs_dev = aft_pin["aft_v_search"][:n_a].to(device, non_blocking=True)
                else:
                    a_z_dev = None
                    a_sc_dev = None
                    a_vs_dev = None
                slot["event"].record(torch.cuda.current_stream(device))
                if step_i + 1 < len(step_slices):
                    nxt_idx, nxt_a = step_slices[step_i + 1]
                    next_fut = stage_pool.submit(_stage, 1 - slot_i, nxt_idx, nxt_a)
                else:
                    next_fut = None
            else:
                n_d = int(idx.shape[0])
                n_a = int(a_idx.shape[0]) if a_idx is not None else 0
                obs = {k: transfer(chunk_dec[f"dec_{k}"][idx]) for k in DEC_OBS_KEYS}
                pi_s = transfer(chunk_dec["dec_pi_search"][idx])
                v_s = transfer(chunk_dec["dec_v_search"][idx])
                z_t = transfer(chunk_dec["dec_win_targets"][idx])
                sc_t = transfer(chunk_dec["dec_final_scores"][idx])
                cat_t = transfer(chunk_dec["dec_final_cat_scores"][idx])
                cb_t = transfer(chunk_dec["dec_final_cubes"][idx])
                tr_t = transfer(chunk_dec["dec_turns_left"][idx])
                idx_dev = transfer(idx) if teacher is not None else None
                combined = {k: obs[k] for k in AFT_OBS_KEYS}
                if n_a > 0 and a_idx is not None:
                    combined = {
                        k: torch.cat((v, transfer(chunk_aft[f"aft_{k}"][a_idx])))
                        for k, v in combined.items()
                    }
                    a_z_dev = transfer(chunk_aft["aft_win_targets"][a_idx])
                    a_sc_dev = transfer(chunk_aft["aft_final_scores"][a_idx])
                    a_vs_dev = transfer(chunk_aft["aft_v_search"][a_idx])
                else:
                    a_z_dev = None
                    a_sc_dev = None
                    a_vs_dev = None

            if sym_tables is not None:
                dec_elig = (obs["global_feats"][:, 15] < 0.5) | (
                    (obs["global_feats"][:, 21] > 0.05)
                    & (obs["global_feats"][:, 32:38].max(dim=-1).values <= 0.35)
                )
                d_hx, d_am, d_pi = _apply_symmetry_aug_batch(
                    obs["hero_hex"],
                    obs["side_idx"],
                    sym_tables,
                    obs["action_mask"],
                    pi_s,
                    dec_elig,
                )
                obs["hero_hex"] = d_hx
                assert d_am is not None and d_pi is not None
                obs["action_mask"] = d_am
                pi_s = d_pi
                if n_a > 0:
                    a_hx, _, _ = _apply_symmetry_aug_batch(
                        combined["hero_hex"][n_d : n_d + n_a],
                        combined["side_idx"][n_d : n_d + n_a],
                        sym_tables,
                    )
                    combined["hero_hex"] = torch.cat((d_hx, a_hx), dim=0)
                else:
                    combined["hero_hex"] = d_hx

            if use_compile:
                combined = _pad_obs_dict_to_size(combined, AFT_OBS_KEYS, cfg.batch_size + aft_slot)

            if not native:
                optimizer.zero_grad(set_to_none=True)
            if use_cudagraphs:
                torch.compiler.cudagraph_mark_step_begin()
            with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                prev_lp = None
                if cached and teacher is not None and idx_dev is not None:
                    prev_lp = teacher.index_select(0, idx_dev).float()
                elif prev_eval_model is not None and cfg.beta_prev_kl > 0.0:
                    with torch.no_grad():
                        p_out = prev_eval_model(**obs, return_aux=False)
                        prev_lp = F.log_softmax(p_out["policy_logits"].float(), dim=-1)
                        if teacher is not None and idx_dev is not None:
                            legal_lp = prev_lp.masked_fill(obs["action_mask"] == 0, 0)
                            teacher.index_copy_(0, idx_dev, legal_lp.half())
                both = train_model(**combined, action_mask=None, mask_illegal=False, return_aux=True)
            out = {k: v[:n_d] for k, v in both.items()}
            out["policy_logits"] = out["policy_logits"].float().masked_fill(
                obs["action_mask"] == 0, MASKED_LOGIT
            )
            pi_ce, _kl_s, prev_kl = _policy_distill_metrics(
                out["policy_logits"], pi_s, obs["action_mask"], prev_lp
            )
            v_targ = _blend_value_targets(z_t, v_s, obs["active_seats"], cfg.alpha_z)
            all_valid = torch.ones((n_d,), device=device, dtype=torch.bool)
            v_dec_loss = masked_value_loss(
                out["v_dec_win"], v_targ, obs["active_seats"], sc_t, all_valid
            )
            pmf_dec_loss = masked_pmf_loss(
                out["pmf_dec"], sc_t, obs["active_seats"], all_valid, sigma=cfg.pmf_sigma
            )

            if n_a > 0 and a_z_dev is not None and a_sc_dev is not None and a_vs_dev is not None:
                rows = slice(n_d, n_d + n_a)
                a_out = {k: v[rows] for k, v in both.items()}
                a_seats = combined["active_seats"][rows]
                a_valid = torch.ones((n_a,), device=device, dtype=torch.bool)
                a_targ = _blend_value_targets(a_z_dev, a_vs_dev, a_seats, cfg.alpha_z_aft)
                v_aft_loss = masked_value_loss(
                    a_out["v_after_win"], a_targ, a_seats, a_sc_dev, a_valid
                )
                pmf_aft_loss = masked_pmf_loss(
                    a_out["pmf_after"], a_sc_dev, a_seats, a_valid, sigma=cfg.pmf_sigma
                )
                margin_aft_loss = (
                    _expected_score_margin_loss(a_out["pmf_after"], a_sc_dev, a_seats, pmf_bin_centers)
                    if cfg.margin_coef > 0.0
                    else torch.zeros((), device=device)
                )
            else:
                v_aft_loss = torch.zeros((), device=device)
                pmf_aft_loss = torch.zeros((), device=device)
                margin_aft_loss = torch.zeros((), device=device)

            margin_dec_loss = (
                _expected_score_margin_loss(out["pmf_dec"], sc_t, obs["active_seats"], pmf_bin_centers)
                if cfg.margin_coef > 0.0
                else torch.zeros((), device=device)
            )
            margin_total = margin_dec_loss + margin_aft_loss

            seat_idx = _seat_idx_tensor(device)
            seat_w = (seat_idx < obs["active_seats"].long().unsqueeze(1)).to(torch.float32)
            seat_denom = seat_w.sum().clamp_min(1.0)
            cat_l = (
                (out["aux_cat_scores"].to(torch.float32) - cat_t / 50.0).pow(2).mean(dim=-1)
                * seat_w
            ).sum() / seat_denom
            cb_l = (
                (out["aux_final_cubes"].to(torch.float32) - cb_t / 20.0).pow(2) * seat_w
            ).sum() / seat_denom
            tr_l = (out["aux_turns_left"].to(torch.float32) - tr_t / 40.0).pow(2).mean()
            aux_total = cfg.aux_cat_coef * cat_l + 0.05 * cb_l + 0.05 * tr_l
            pmf_total = pmf_dec_loss + pmf_aft_loss

            loss = (
                pi_ce
                + cfg.beta_prev_kl * prev_kl
                + cfg.vf_dec_coef * v_dec_loss
                + cfg.vf_after_coef * v_aft_loss
                + cfg.pmf_coef * pmf_total
                + cfg.margin_coef * margin_total
                + aux_total
            )

            if native:
                native.step(loss, cfg.max_grad_norm)
            elif use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()

            if ema_model is not None:
                ema_updates += 1
                eff_decay = min(cfg.ema_decay, (1.0 + ema_updates) / (10.0 + ema_updates))
                one_minus = 1.0 - eff_decay
                with torch.no_grad():
                    for ep, mp in zip(ema_params, model_params):
                        ep.lerp_(mp.detach().to(dtype=torch.float32), one_minus)

            with torch.no_grad():
                acc_loss += loss.detach()
            n_b += 1

        if teacher is not None and not cached:
            offset = 0
            for path in paths:
                end = offset + plan.shard_counts[path][0]
                teacher_cache[path] = teacher[offset:end].cpu().numpy()
                offset = end
        return n_b, lr_local

    print(
        f"[reanalyze init] preset={cfg.preset} device={device} streaming={use_streaming} "
        f"chunk_shards={cfg.chunk_shards} compile={use_compile} "
        f"train_shards={len(plan.train_paths)} val_shards={len(plan.val_paths)} "
        f"train_dec={n_dec} train_aft={n_aft} val_dec={n_val_dec} val_aft={n_val_aft} "
        f"total_opt_steps={total_opt_steps}",
        flush=True,
    )
    _write_state("running", start_epoch)

    cur_epoch = start_epoch
    try:
        for epoch in range(start_epoch + 1, cfg.epochs + 1):
            if stop_requested:
                final_status = stop_reason or "sigterm_clean"
                break
            if _wall_limit_hit():
                final_status = "wall_limit_clean"
                break

            epoch_start = time.monotonic()
            train_model.train()
            acc_loss = torch.zeros((), device=device)
            n_batches = 0
            lr_now = cfg.lr
            interrupted_mid_epoch = False

            if use_streaming:
                chunks = epoch_chunks[epoch - 1]
                c_start = resume_chunk_idx if (resume_epoch == epoch and resume_chunk_idx > 0) else 0
                batches = _prefetch_chunks(chunks[c_start:], plan.shard_counts)
                for ci, (ch_dec, ch_aft) in enumerate(batches, start=c_start):
                    ch_rng = np.random.default_rng(int(cfg.seed) + epoch * 100003 + ci * 1009)
                    nb, lr_now = _run_chunk_batches(ch_dec, ch_aft, ch_rng, acc_loss, chunks[ci])
                    n_batches += nb
                    del ch_dec, ch_aft

                    if not _weights_are_finite(model):
                        final_status = "failed_nonfinite"
                        _write_state("failed_nonfinite", cur_epoch, error="non-finite model parameters detected")
                        interrupted_mid_epoch = True
                        break

                    next_ci = ci + 1
                    has_more_chunks = next_ci < len(chunks)
                    if has_more_chunks and (stop_requested or _wall_limit_hit()):
                        final_status = (stop_reason or "sigterm_clean") if stop_requested else "wall_limit_clean"
                        _save_latest(cur_epoch, res_epoch=epoch, res_chunk=next_ci)
                        _write_state(final_status, cur_epoch)
                        interrupted_mid_epoch = True
                        break
                    if (
                        has_more_chunks
                        and cfg.save_interval_sec > 0
                        and (time.monotonic() - last_save_time) >= cfg.save_interval_sec
                    ):
                        _save_latest(cur_epoch, res_epoch=epoch, res_chunk=next_ci)
                        _write_state("running", cur_epoch)
                resume_epoch = 0
                resume_chunk_idx = 0
            else:
                ep_rng = np.random.default_rng(int(cfg.seed) + epoch * 100003)
                nb, lr_now = _run_chunk_batches(tr_dec, tr_aft, ep_rng, acc_loss)
                n_batches += nb

            if interrupted_mid_epoch:
                break

            cur_epoch = epoch
            if not _weights_are_finite(model) or (ema_model is not None and not _weights_are_finite(ema_model)):
                final_status = "failed_nonfinite"
                _write_state("failed_nonfinite", epoch, error="non-finite model parameters detected")
                break

            train_ms = (time.monotonic() - epoch_start) * 1000 / max(1, n_batches)

            def _eval_val(eval_m: nn.Module) -> dict[str, float]:
                if use_streaming:
                    return _eval_reanalyze_val_stream(
                        eval_m,
                        prev_eval_model,
                        plan.val_paths,
                        plan.shard_counts,
                        cfg,
                        device,
                        amp_enabled,
                        amp_dtype,
                        use_cudagraphs=False,
                    )
                return _eval_reanalyze_val(
                    eval_m,
                    prev_eval_model,
                    va_dec,
                    va_aft,
                    cfg,
                    device,
                    amp_enabled,
                    amp_dtype,
                    use_cudagraphs=False,
                )

            val_stats_raw = _eval_val(native.model if native else model)
            val_loss_raw = float(val_stats_raw["val_loss"])
            if ema_model is not None:
                if native:
                    from training.fast_kernels import native_copy

                    ema_eval_m: nn.Module = native_copy(ema_model, amp_dtype)
                else:
                    ema_eval_m = ema_model
                val_stats_ema = _eval_val(ema_eval_m)
                val_loss_ema: float | None = float(val_stats_ema["val_loss"])
                use_ema_best = val_loss_ema < val_loss_raw
                val_stats = val_stats_ema if use_ema_best else val_stats_raw
                selected_model = ema_model if use_ema_best else model
                selected_source = "ema" if use_ema_best else "raw"
            else:
                val_loss_ema = None
                val_stats = val_stats_raw
                selected_model = model
                selected_source = "raw"

            row: dict[str, Any] = {
                "epoch": epoch,
                "opt_step": int(opt_step),
                "lr": lr_now,
                "train_ms_per_step": train_ms,
                "train_loss": float((acc_loss / max(1, n_batches)).item()),
                **val_stats,
                "val_loss_raw": val_loss_raw,
                "val_loss_ema": val_loss_ema,
                "best_source": selected_source,
                "ema_decay": float(cfg.ema_decay),
                "ema_updates": int(ema_updates),
                "elapsed_sec": round(time.monotonic() - t_start, 3),
            }
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(row) + "\n")
            history.append(row)
            last_metrics = row

            new_best = min(best_val_loss, float(val_stats["val_loss"]))
            sd_cpu, ema_sd_cpu = _save_latest(epoch, res_epoch=0, res_chunk=0, best_val=new_best)

            if val_stats["val_loss"] < best_val_loss:
                best_val_loss = float(val_stats["val_loss"])
                _atomic_torch_save(
                    {
                        "preset": cfg.preset,
                        "global_step": 0,
                        "update_idx": 0,
                        "epoch": epoch,
                        "opt_step": int(opt_step),
                        "ema_decay": float(cfg.ema_decay),
                        "ema_updates": int(ema_updates),
                        "val_loss": best_val_loss,
                        "val_loss_raw": val_loss_raw,
                        "val_loss_ema": val_loss_ema,
                        "best_source": selected_source,
                        "model": sd_cpu,
                        "ema_model": ema_sd_cpu,
                    },
                    best_pt,
                )
                _atomic_export_hrm1(selected_model, best_hrm1)
                has_best = True

            _write_state("running", epoch)
            ema_str = (
                f" val_raw={val_loss_raw:.4f} val_ema={val_loss_ema:.4f} best={selected_source}"
                if val_loss_ema is not None
                else ""
            )
            print(
                f"[reanalyze epoch {epoch}/{cfg.epochs}] train_loss={row['train_loss']:.4f} "
                f"val_loss={row['val_loss']:.4f}{ema_str} pi_ce={row['val_pi_ce']:.4f} "
                f"kl_search={row['val_kl_to_search']:.4f} prev_kl={row['val_prev_kl']:.4f} "
                f"v_dec={row['val_v_dec']:.4f} v_aft={row['val_v_after']:.4f} pmf={row['val_pmf']:.4f}",
                flush=True,
            )

            if stop_requested:
                final_status = stop_reason or "sigterm_clean"
                break
            if _wall_limit_hit():
                final_status = "wall_limit_clean"
                break

        if final_status != "failed_nonfinite":
            _write_state(final_status, cur_epoch)
    except Exception as exc:
        _write_state("failed_error", cur_epoch, error=str(exc))
        raise
    finally:
        if stage_pool is not None:
            stage_pool.shutdown(wait=True)
        if signals_installed:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
                signal.signal(signal.SIGINT, prev_sigint)
            except (ValueError, OSError):
                pass

    return {
        "status": final_status,
        "epoch": cur_epoch,
        "opt_step": int(opt_step),
        "total_opt_steps": int(total_opt_steps),
        "streaming": bool(use_streaming),
        "chunk_shards": int(cfg.chunk_shards),
        "best_val_loss": best_val_loss,
        "latest_pt": str(latest_pt),
        "best_reanalyze_pt": str(best_pt),
        "best_reanalyze_hrm1": str(best_hrm1),
        "run_state_path": str(run_state_path),
        "metrics_path": str(metrics_path),
        "history": history,
    }


def parse_args(argv: Sequence[str] | None = None) -> ReanalyzeConfig:
    p = argparse.ArgumentParser(
        description="Distill Completed-Q Reanalyze .npz shards into HarmoniesNet."
    )
    p.add_argument("--shards-dir", required=True)
    p.add_argument("--init-checkpoint", default="")
    p.add_argument("--resume", default="")
    p.add_argument("--preset", choices=["base", "medium", "large", "xlarge"], default="base")
    p.add_argument("--out-dir", default=".scratch/reanalyze_runs/default")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--val-frac", type=float, default=0.05)
    p.add_argument("--alpha-z", type=float, default=0.35)
    p.add_argument("--alpha-z-aft", type=float, default=1.0)
    p.add_argument("--beta-prev-kl", type=float, default=0.01)
    p.add_argument("--vf-dec-coef", type=float, default=0.5)
    p.add_argument("--vf-after-coef", type=float, default=0.5)
    p.add_argument("--pmf-coef", type=float, default=0.25)
    p.add_argument("--pmf-sigma", type=float, default=7.5)
    p.add_argument("--margin-coef", type=float, default=0.0)
    p.add_argument("--sym-aug", action="store_true", default=False)
    p.add_argument("--aux-cat-coef", type=float, default=0.15)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--ema-decay", type=float, default=0.0)
    p.add_argument("--device", default="auto")
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fast-kernels", action=argparse.BooleanOptionalAction)
    p.add_argument("--compile", action="store_true", default=False)
    p.add_argument(
        "--compile-mode",
        choices=["default", "reduce-overhead", "max-autotune-no-cudagraphs"],
        default="default",
    )
    p.add_argument("--chunk-shards", type=int, default=16)
    p.add_argument("--save-interval-sec", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-wall-sec", type=float, default=0.0)
    a = p.parse_args(argv)
    return ReanalyzeConfig(
        shards_dir=a.shards_dir,
        init_checkpoint=a.init_checkpoint,
        resume=a.resume,
        preset=a.preset,
        out_dir=a.out_dir,
        epochs=a.epochs,
        batch_size=a.batch_size,
        lr=a.lr,
        val_frac=a.val_frac,
        alpha_z=a.alpha_z,
        alpha_z_aft=a.alpha_z_aft,
        beta_prev_kl=a.beta_prev_kl,
        vf_dec_coef=a.vf_dec_coef,
        vf_after_coef=a.vf_after_coef,
        pmf_coef=a.pmf_coef,
        pmf_sigma=a.pmf_sigma,
        margin_coef=a.margin_coef,
        sym_aug=a.sym_aug,
        aux_cat_coef=a.aux_cat_coef,
        weight_decay=a.weight_decay,
        max_grad_norm=a.max_grad_norm,
        ema_decay=a.ema_decay,
        device=a.device,
        amp=a.amp,
        fast_kernels=a.fast_kernels,
        compile=a.compile,
        compile_mode=a.compile_mode,
        chunk_shards=a.chunk_shards,
        save_interval_sec=a.save_interval_sec,
        seed=a.seed,
        max_wall_sec=a.max_wall_sec,
    )


if __name__ == "__main__":
    train_reanalyze(parse_args())
