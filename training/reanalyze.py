from __future__ import annotations

import argparse
import copy
import json
import math
import signal
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from training.model import HarmoniesNet
from training.train_ppo import (
    _atomic_export_hrm1,
    _atomic_torch_save,
    _atomic_write_json,
    _configure_cuda_backend,
    _load_optimizer_state,
    _load_scaler_state,
    _make_adamw,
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
)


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


def load_and_split_shards(
    shards_dir: str | Path,
    val_frac: float = 0.05,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load all `.npz` shards and split deterministically by shard/game with zero game leakage."""
    paths = discover_shard_paths(shards_dir)
    rng = np.random.default_rng(seed)

    n_val_shards = int(round(len(paths) * val_frac)) if len(paths) >= 2 and val_frac > 0.0 else 0
    if len(paths) >= 2 and val_frac > 0.0:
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
                aft_d = {k: data[k] for k in AFT_ARRAY_KEYS}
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
            aft_d = {k: data[k] for k in AFT_ARRAY_KEYS}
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


def _eval_reanalyze_val(
    model: HarmoniesNet,
    prev_model: HarmoniesNet | None,
    val_dec: dict[str, np.ndarray],
    val_aft: dict[str, np.ndarray],
    cfg: "ReanalyzeConfig",
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    model.eval()
    n_dec = int(val_dec["dec_hero_hex"].shape[0])
    n_aft = int(val_aft["aft_hero_hex"].shape[0]) if val_aft else 0

    acc_pi_ce = 0.0
    acc_kl_search = 0.0
    acc_prev_kl = 0.0
    acc_vdec = 0.0
    acc_pmf_dec = 0.0
    acc_aux = 0.0
    n_d_b = 0

    with torch.no_grad():
        for s0 in range(0, n_dec, cfg.batch_size):
            s1 = min(n_dec, s0 + cfg.batch_size)
            obs = {k: torch.from_numpy(val_dec[f"dec_{k}"][s0:s1]).to(device) for k in DEC_OBS_KEYS}
            pi_s = torch.from_numpy(val_dec["dec_pi_search"][s0:s1]).to(device)
            v_s = torch.from_numpy(val_dec["dec_v_search"][s0:s1]).to(device)
            z_t = torch.from_numpy(val_dec["dec_win_targets"][s0:s1]).to(device)
            sc_t = torch.from_numpy(val_dec["dec_final_scores"][s0:s1]).to(device)
            cat_t = torch.from_numpy(val_dec["dec_final_cat_scores"][s0:s1]).to(device)
            cb_t = torch.from_numpy(val_dec["dec_final_cubes"][s0:s1]).to(device)
            tr_t = torch.from_numpy(val_dec["dec_turns_left"][s0:s1]).to(device)

            with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                out = model(**obs, return_aux=True)
                prev_lp = None
                if prev_model is not None and cfg.beta_prev_kl > 0.0:
                    p_out = prev_model(**obs, return_aux=False)
                    prev_lp = F.log_softmax(p_out["policy_logits"].to(torch.float32), dim=-1)

            pi_ce, kl_s, prev_kl = _policy_distill_metrics(
                out["policy_logits"], pi_s, obs["action_mask"], prev_lp
            )
            v_targ = _blend_value_targets(z_t, v_s, obs["active_seats"], cfg.alpha_z)
            all_valid = torch.ones((s1 - s0,), device=device, dtype=torch.bool)
            v_dec = masked_value_loss(out["v_dec_win"], v_targ, obs["active_seats"], sc_t, all_valid)
            pmf_dec = masked_pmf_loss(out["pmf_dec"], sc_t, obs["active_seats"], all_valid)

            seat_idx = torch.arange(4, device=device).unsqueeze(0)
            seat_w = (seat_idx < obs["active_seats"].long().unsqueeze(1)).to(torch.float32)
            seat_denom = seat_w.sum().clamp_min(1.0)
            cat_l = ((out["aux_cat_scores"].to(torch.float32) - cat_t / 50.0).pow(2).mean(dim=-1) * seat_w).sum() / seat_denom
            cb_l = ((out["aux_final_cubes"].to(torch.float32) - cb_t / 20.0).pow(2) * seat_w).sum() / seat_denom
            tr_l = (out["aux_turns_left"].to(torch.float32) - tr_t / 40.0).pow(2).mean()
            aux_l = cfg.aux_cat_coef * cat_l + 0.05 * cb_l + 0.05 * tr_l

            acc_pi_ce += float(pi_ce.item())
            acc_kl_search += float(kl_s.item())
            acc_prev_kl += float(prev_kl.item())
            acc_vdec += float(v_dec.item())
            acc_pmf_dec += float(pmf_dec.item())
            acc_aux += float(aux_l.item())
            n_d_b += 1

        acc_vaft = 0.0
        acc_pmf_aft = 0.0
        n_a_b = 0
        for s0 in range(0, n_aft, cfg.batch_size):
            s1 = min(n_aft, s0 + cfg.batch_size)
            a_obs = {k: torch.from_numpy(val_aft[f"aft_{k}"][s0:s1]).to(device) for k in AFT_OBS_KEYS}
            a_z = torch.from_numpy(val_aft["aft_win_targets"][s0:s1]).to(device)
            a_sc = torch.from_numpy(val_aft["aft_final_scores"][s0:s1]).to(device)
            with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                a_out = model(**a_obs, action_mask=None, mask_illegal=False, return_aux=False)
            a_valid = torch.ones((s1 - s0,), device=device, dtype=torch.bool)
            acc_vaft += float(
                masked_value_loss(a_out["v_after_win"], a_z, a_obs["active_seats"], a_sc, a_valid).item()
            )
            acc_pmf_aft += float(
                masked_pmf_loss(a_out["pmf_after"], a_sc, a_obs["active_seats"], a_valid).item()
            )
            n_a_b += 1

    inv_d = 1.0 / max(1, n_d_b)
    inv_a = 1.0 / max(1, n_a_b)
    val_pi_ce = acc_pi_ce * inv_d
    val_kl_to_search = acc_kl_search * inv_d
    val_prev_kl = acc_prev_kl * inv_d
    val_v_dec = acc_vdec * inv_d
    val_v_after = acc_vaft * inv_a if n_a_b > 0 else 0.0
    val_pmf = (acc_pmf_dec * inv_d) + (acc_pmf_aft * inv_a if n_a_b > 0 else 0.0)
    val_aux = acc_aux * inv_d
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
    beta_prev_kl: float = 0.01
    vf_dec_coef: float = 0.5
    vf_after_coef: float = 0.5
    pmf_coef: float = 0.25
    aux_cat_coef: float = 0.15
    weight_decay: float = 1e-4
    max_grad_norm: float = 0.5
    device: str = "auto"
    amp: bool = True
    seed: int = 42
    max_wall_sec: float = 0.0


def train_reanalyze(cfg: ReanalyzeConfig) -> dict[str, Any]:
    if cfg.resume and cfg.init_checkpoint:
        raise ValueError("cannot specify both --resume and --init-checkpoint")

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

    tr_dec, tr_aft, va_dec, va_aft = load_and_split_shards(
        cfg.shards_dir, val_frac=cfg.val_frac, seed=cfg.seed
    )
    n_dec = int(tr_dec["dec_hero_hex"].shape[0])
    n_aft = int(tr_aft["aft_hero_hex"].shape[0]) if tr_aft else 0
    if n_dec == 0:
        raise ValueError("loaded 0 training decisions from shards")

    model = HarmoniesNet(cfg.preset).to(device)
    optimizer = _make_adamw(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, device=device
    )

    start_epoch = 0
    best_val_loss = float("inf")
    prev_model: HarmoniesNet | None = None

    if cfg.resume:
        r_path = Path(cfg.resume)
        ckpt_path = (r_path / "latest.pt") if r_path.is_dir() else r_path
        if not ckpt_path.exists():
            raise FileNotFoundError(f"resume checkpoint not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            _load_optimizer_state(optimizer, ckpt["optimizer"], device)
        _load_scaler_state(scaler, ckpt.get("scaler"), use_scaler)
        start_epoch = int(ckpt.get("epoch", 0))
        if ckpt.get("best_val_loss") is not None:
            best_val_loss = float(ckpt["best_val_loss"])
        if "prev_model" in ckpt:
            prev_model = HarmoniesNet(cfg.preset).to(device)
            prev_model.load_state_dict(ckpt["prev_model"])
            prev_model.eval()
            for p in prev_model.parameters():
                p.requires_grad_(False)
    elif cfg.init_checkpoint:
        init_path = Path(cfg.init_checkpoint)
        if not init_path.exists():
            raise FileNotFoundError(f"init checkpoint not found: {init_path}")
        ckpt = torch.load(init_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])

    if prev_model is None and cfg.beta_prev_kl > 0.0:
        prev_model = copy.deepcopy(model).to(device)
        prev_model.eval()
        for p in prev_model.parameters():
            p.requires_grad_(False)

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

    steps_per_epoch = max(1, math.ceil(n_dec / cfg.batch_size))
    total_opt_steps = steps_per_epoch * max(1, cfg.epochs)
    opt_step = start_epoch * steps_per_epoch
    history: list[dict[str, Any]] = []
    final_status = "completed"
    last_metrics: dict[str, Any] = {}
    has_best = best_hrm1.exists()

    def _write_state(status: str, epoch_num: int, error: str | None = None) -> None:
        _atomic_write_json(
            {
                "status": status,
                "preset": cfg.preset,
                "epoch": int(epoch_num),
                "total_epochs": int(cfg.epochs),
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

    print(
        f"[reanalyze init] preset={cfg.preset} device={device} "
        f"train_dec={n_dec} train_aft={n_aft} "
        f"val_dec={int(va_dec['dec_hero_hex'].shape[0])} "
        f"val_aft={int(va_aft['aft_hero_hex'].shape[0]) if va_aft else 0}",
        flush=True,
    )
    _write_state("running", start_epoch)

    cur_epoch = start_epoch
    try:
        for epoch in range(start_epoch + 1, cfg.epochs + 1):
            if stop_requested:
                final_status = stop_reason or "sigterm_clean"
                break
            if cfg.max_wall_sec > 0 and (time.monotonic() - t_start) >= cfg.max_wall_sec:
                final_status = "wall_limit_clean"
                break

            cur_epoch = epoch
            model.train()
            perm = np.random.permutation(n_dec)
            aft_perm = np.random.permutation(n_aft) if n_aft > 0 else None
            aft_mb_size = max(1, math.ceil(n_aft / steps_per_epoch)) if n_aft > 0 else 0
            aft_cursor = 0

            acc_loss = torch.zeros((), device=device)
            n_batches = 0
            lr_now = cfg.lr

            for s0 in range(0, n_dec, cfg.batch_size):
                idx = perm[s0 : s0 + cfg.batch_size]
                lr_now = _compute_reanalyze_lr(opt_step, total_opt_steps, cfg.lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now
                opt_step += 1

                obs = {k: torch.from_numpy(tr_dec[f"dec_{k}"][idx]).to(device) for k in DEC_OBS_KEYS}
                pi_s = torch.from_numpy(tr_dec["dec_pi_search"][idx]).to(device)
                v_s = torch.from_numpy(tr_dec["dec_v_search"][idx]).to(device)
                z_t = torch.from_numpy(tr_dec["dec_win_targets"][idx]).to(device)
                sc_t = torch.from_numpy(tr_dec["dec_final_scores"][idx]).to(device)
                cat_t = torch.from_numpy(tr_dec["dec_final_cat_scores"][idx]).to(device)
                cb_t = torch.from_numpy(tr_dec["dec_final_cubes"][idx]).to(device)
                tr_t = torch.from_numpy(tr_dec["dec_turns_left"][idx]).to(device)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                    out = model(**obs, return_aux=True)
                    prev_lp = None
                    if prev_model is not None and cfg.beta_prev_kl > 0.0:
                        with torch.no_grad():
                            p_out = prev_model(**obs, return_aux=False)
                        prev_lp = F.log_softmax(p_out["policy_logits"].to(torch.float32), dim=-1)

                pi_ce, _kl_s, prev_kl = _policy_distill_metrics(
                    out["policy_logits"], pi_s, obs["action_mask"], prev_lp
                )
                v_targ = _blend_value_targets(z_t, v_s, obs["active_seats"], cfg.alpha_z)
                all_valid = torch.ones((idx.shape[0],), device=device, dtype=torch.bool)
                v_dec_loss = masked_value_loss(
                    out["v_dec_win"], v_targ, obs["active_seats"], sc_t, all_valid
                )
                pmf_dec_loss = masked_pmf_loss(
                    out["pmf_dec"], sc_t, obs["active_seats"], all_valid
                )

                if n_aft > 0 and aft_perm is not None and aft_cursor < n_aft:
                    a_idx = aft_perm[aft_cursor : aft_cursor + aft_mb_size]
                    aft_cursor += aft_mb_size
                    a_obs = {
                        k: torch.from_numpy(tr_aft[f"aft_{k}"][a_idx]).to(device)
                        for k in AFT_OBS_KEYS
                    }
                    a_z = torch.from_numpy(tr_aft["aft_win_targets"][a_idx]).to(device)
                    a_sc = torch.from_numpy(tr_aft["aft_final_scores"][a_idx]).to(device)
                    with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                        a_out = model(**a_obs, action_mask=None, mask_illegal=False, return_aux=False)
                    a_valid = torch.ones((a_idx.shape[0],), device=device, dtype=torch.bool)
                    v_aft_loss = masked_value_loss(
                        a_out["v_after_win"], a_z, a_obs["active_seats"], a_sc, a_valid
                    )
                    pmf_aft_loss = masked_pmf_loss(
                        a_out["pmf_after"], a_sc, a_obs["active_seats"], a_valid
                    )
                else:
                    v_aft_loss = torch.zeros((), device=device)
                    pmf_aft_loss = torch.zeros((), device=device)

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
                    + aux_total
                )

                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    optimizer.step()

                with torch.no_grad():
                    acc_loss += loss.detach()
                n_batches += 1

            if not _weights_are_finite(model):
                final_status = "failed_nonfinite"
                _write_state("failed_nonfinite", epoch, error="non-finite model parameters detected")
                break

            val_stats = _eval_reanalyze_val(
                model, prev_model, va_dec, va_aft, cfg, device, amp_enabled, amp_dtype
            )
            row: dict[str, Any] = {
                "epoch": epoch,
                "lr": lr_now,
                "train_loss": float((acc_loss / max(1, n_batches)).item()),
                **val_stats,
                "elapsed_sec": round(time.monotonic() - t_start, 3),
            }
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(row) + "\n")
            history.append(row)
            last_metrics = row

            sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            ckpt_payload: dict[str, Any] = {
                "preset": cfg.preset,
                "global_step": 0,
                "update_idx": 0,
                "epoch": epoch,
                "best_val_loss": min(best_val_loss, val_stats["val_loss"]),
                "model": sd_cpu,
                "ema_model": sd_cpu,
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
            }
            if prev_model is not None:
                ckpt_payload["prev_model"] = {
                    k: v.detach().cpu().clone() for k, v in prev_model.state_dict().items()
                }
            _atomic_torch_save(ckpt_payload, latest_pt)

            if val_stats["val_loss"] < best_val_loss:
                best_val_loss = float(val_stats["val_loss"])
                _atomic_torch_save(
                    {
                        "preset": cfg.preset,
                        "global_step": 0,
                        "update_idx": 0,
                        "epoch": epoch,
                        "val_loss": best_val_loss,
                        "model": sd_cpu,
                        "ema_model": sd_cpu,
                    },
                    best_pt,
                )
                _atomic_export_hrm1(model, best_hrm1)
                has_best = True

            _write_state("running", epoch)
            print(
                f"[reanalyze epoch {epoch}/{cfg.epochs}] train_loss={row['train_loss']:.4f} "
                f"val_loss={row['val_loss']:.4f} pi_ce={row['val_pi_ce']:.4f} "
                f"kl_search={row['val_kl_to_search']:.4f} prev_kl={row['val_prev_kl']:.4f} "
                f"v_dec={row['val_v_dec']:.4f} v_aft={row['val_v_after']:.4f} pmf={row['val_pmf']:.4f}",
                flush=True,
            )

            if stop_requested:
                final_status = stop_reason or "sigterm_clean"
                break
            if cfg.max_wall_sec > 0 and (time.monotonic() - t_start) >= cfg.max_wall_sec:
                final_status = "wall_limit_clean"
                break

        if final_status != "failed_nonfinite":
            _write_state(final_status, cur_epoch)
    except Exception as exc:
        _write_state("failed_error", cur_epoch, error=str(exc))
        raise
    finally:
        if signals_installed:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
                signal.signal(signal.SIGINT, prev_sigint)
            except (ValueError, OSError):
                pass

    return {
        "status": final_status,
        "epoch": cur_epoch,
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
    p.add_argument("--preset", choices=["base", "medium", "large"], default="base")
    p.add_argument("--out-dir", default=".scratch/reanalyze_runs/default")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--val-frac", type=float, default=0.05)
    p.add_argument("--alpha-z", type=float, default=0.35)
    p.add_argument("--beta-prev-kl", type=float, default=0.01)
    p.add_argument("--vf-dec-coef", type=float, default=0.5)
    p.add_argument("--vf-after-coef", type=float, default=0.5)
    p.add_argument("--pmf-coef", type=float, default=0.25)
    p.add_argument("--aux-cat-coef", type=float, default=0.15)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--device", default="auto")
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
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
        beta_prev_kl=a.beta_prev_kl,
        vf_dec_coef=a.vf_dec_coef,
        vf_after_coef=a.vf_after_coef,
        pmf_coef=a.pmf_coef,
        aux_cat_coef=a.aux_cat_coef,
        weight_decay=a.weight_decay,
        max_grad_norm=a.max_grad_norm,
        device=a.device,
        amp=a.amp,
        seed=a.seed,
        max_wall_sec=a.max_wall_sec,
    )


if __name__ == "__main__":
    train_reanalyze(parse_args())
