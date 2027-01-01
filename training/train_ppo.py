from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import shutil
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import harmonies_py as hp
from training.inference import InferenceGraph
from training.export_weights import export_hrm1_file
from training.model import (
    HarmoniesNet,
    MASKED_LOGIT,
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
    SCORE_PMF_BINS,
)

SCORE_PMF_MIN = 20.0
SCORE_PMF_STEP = 5.0
SCORE_PMF_MAX = SCORE_PMF_MIN + SCORE_PMF_STEP * (SCORE_PMF_BINS - 1)  # 215.0
GLOB_ROUND_NORM_IDX = 19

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

_SEAT_IDX_CACHE: dict[tuple[str, int | None], torch.Tensor] = {}
_HL_EDGES_CACHE: dict[tuple[str, int | None, int, float, float], torch.Tensor] = {}


def _seat_idx_tensor(device: torch.device) -> torch.Tensor:
    key = (device.type, device.index)
    t = _SEAT_IDX_CACHE.get(key)
    if t is None:
        t = torch.arange(4, device=device, dtype=torch.long).unsqueeze(0)
        _SEAT_IDX_CACHE[key] = t
    return t


def _configure_cuda_backend(device: torch.device) -> None:
    if device.type != "cuda":
        return
    torch.set_float32_matmul_precision("high")
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = True
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = True


def _make_adamw(
    params: Any,
    *,
    lr: float,
    weight_decay: float,
    device: torch.device,
) -> torch.optim.AdamW:
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(
                params, lr=lr, weight_decay=weight_decay, fused=True
            )
        except (RuntimeError, TypeError):
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def _load_optimizer_state(
    optimizer: torch.optim.Optimizer,
    state_dict: dict[str, Any],
    device: torch.device,
) -> None:
    # Preserve fused=True when resuming checkpoints saved by unfused AdamW.
    want_fused = [bool(pg.get("fused", False)) for pg in optimizer.param_groups]
    optimizer.load_state_dict(state_dict)
    for pg, fused in zip(optimizer.param_groups, want_fused):
        if fused and device.type == "cuda":
            pg["fused"] = True
            pg["foreach"] = None
    if device.type == "cuda" and any(want_fused):
        for st in optimizer.state.values():
            step = st.get("step")
            if isinstance(step, torch.Tensor):
                st["step"] = step.to(device=device, dtype=torch.float32)


def _load_scaler_state(
    scaler: torch.amp.GradScaler,
    scaler_state: dict[str, Any] | None,
    use_scaler: bool,
) -> None:
    if use_scaler and scaler_state:
        scaler.load_state_dict(scaler_state)


def hl_gauss_targets(
    values: torch.Tensor,
    num_bins: int = SCORE_PMF_BINS,
    vmin: float = SCORE_PMF_MIN,
    vmax: float = SCORE_PMF_MAX,
    sigma: float = 7.5,
) -> torch.Tensor:
    """Computes normalized HL-Gauss categorical target distributions over `num_bins` bins."""
    key = (values.device.type, values.device.index, int(num_bins), float(vmin), float(vmax))
    edges = _HL_EDGES_CACHE.get(key)
    if edges is None:
        step = (vmax - vmin) / max(num_bins - 1, 1)
        edges = torch.linspace(
            vmin - 0.5 * step,
            vmax + 0.5 * step,
            num_bins + 1,
            device=values.device,
            dtype=torch.float32,
        )
        _HL_EDGES_CACHE[key] = edges
    v = values.to(torch.float32).clamp(vmin, vmax).unsqueeze(-1)
    denom = math.sqrt(2.0) * sigma
    cdf = 0.5 * (1.0 + torch.erf((edges - v) / denom))
    probs = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(1e-12)
    return probs / probs.sum(dim=-1, keepdim=True)


def compute_sl_kl_coef(
    global_step: int,
    sl_kl_coef: float,
    sl_kl_decay_steps: int,
    sl_kl_floor: float = 0.0,
) -> float:
    """Linearly decays fixed-SL KL anchor weight from `sl_kl_coef` to `sl_kl_floor`."""
    if sl_kl_coef <= 0.0:
        return 0.0
    floor = max(0.0, min(float(sl_kl_floor), float(sl_kl_coef)))
    if sl_kl_decay_steps <= 0:
        return float(sl_kl_coef)
    if global_step >= sl_kl_decay_steps:
        return floor
    progress = max(0.0, float(global_step) / float(sl_kl_decay_steps))
    return floor + (float(sl_kl_coef) - floor) * (1.0 - progress)


def compute_wsd_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    warmup_frac: float = 0.03,
    decay_mode: str = "hold",
    min_lr_frac: float = 0.05,
    cooldown_steps: int = 0,
) -> float:
    """Warmup-Stable-Decay learning rate schedule with optional trailing cooldown window."""
    total = max(1, int(total_steps))
    s = max(0, min(int(step), total))
    warmup_steps = max(1, int(round(total * warmup_frac)))
    if s < warmup_steps:
        return base_lr * ((s + 1) / warmup_steps)
    if decay_mode == "hold":
        return base_lr
    if decay_mode == "cooldown":
        if cooldown_steps > 0:
            decay_start = max(warmup_steps, total - int(cooldown_steps))
            if s <= decay_start:
                return base_lr
            progress = (s - decay_start) / max(1, total - decay_start)
        else:
            progress = (s - warmup_steps) / max(1, total - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return base_lr * (min_lr_frac + (1.0 - min_lr_frac) * cosine)
    raise ValueError(f"unknown decay_mode '{decay_mode}' (expected 'hold' or 'cooldown')")


def _cooldown_start_step(
    total_steps: int,
    warmup_frac: float,
    decay_mode: str,
    cooldown_steps: int,
) -> int | None:
    if decay_mode != "cooldown" or int(cooldown_steps) <= 0:
        return None
    total = max(1, int(total_steps))
    warmup_steps = max(1, int(round(total * warmup_frac)))
    return max(warmup_steps, total - int(cooldown_steps))


def compute_masked_ppo_policy_loss(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    advantages: torch.Tensor,
    hero_mask: torch.Tensor,
    clip_coef: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Masked clipped PPO surrogate loss with zeroed non-hero logratio before exp()."""
    mask_bool = hero_mask.to(torch.bool)
    mask_f = mask_bool.to(new_logp.dtype)
    denom = mask_f.sum().clamp_min(1.0)

    # Zero non-hero logratio BEFORE exp() so extreme opponent logprobs cannot produce Inf/NaN.
    logratio = torch.where(mask_bool, new_logp - old_logp, torch.zeros_like(new_logp))
    ratio = torch.exp(logratio)
    adv_m = torch.where(mask_bool, advantages, torch.zeros_like(advantages))

    pg_loss1 = -adv_m * ratio
    pg_loss2 = -adv_m * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
    pg_loss = (torch.maximum(pg_loss1, pg_loss2) * mask_f).sum() / denom

    with torch.no_grad():
        clipfrac = (((ratio - 1.0).abs() > clip_coef).to(new_logp.dtype) * mask_f).sum() / denom
        approx_kl = (((ratio - 1.0) - logratio) * mask_f).sum() / denom
    return pg_loss, clipfrac, approx_kl


def masked_value_loss(
    v_logits: torch.Tensor,
    targets: torch.Tensor,
    active_seats: torch.Tensor,
    final_scores: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Branchless multiplayer masked softmax CE for 2P-4P + smooth-L1 for 1P Solo."""
    vm = valid_mask.to(torch.bool)
    seats = active_seats.long()
    mp_f = (vm & (seats >= 2)).to(torch.float32)
    solo_f = (vm & (seats == 1)).to(torch.float32)

    idx = _seat_idx_tensor(v_logits.device)
    seat_ok = idx < seats.unsqueeze(1)
    safe_seat_ok = seat_ok | (idx == 0)
    v_f32 = v_logits.to(torch.float32)
    masked_l = v_f32.masked_fill(~safe_seat_ok, MASKED_LOGIT)
    log_p = F.log_softmax(masked_l, dim=-1)
    t_mp = targets.to(torch.float32) * seat_ok.to(torch.float32)
    ce = -(t_mp * log_p).sum(dim=-1)

    sl1 = F.smooth_l1_loss(v_f32[:, 0], targets[:, 0].to(torch.float32), reduction="none")
    total = (ce * mp_f).sum() + (sl1 * solo_f).sum()
    count = (mp_f.sum() + solo_f.sum()).clamp_min(1.0)
    return total / count


def masked_pmf_loss(
    pmf_logits: torch.Tensor,
    final_scores: torch.Tensor,
    active_seats: torch.Tensor,
    valid_mask: torch.Tensor,
    sigma: float = 7.5,
) -> torch.Tensor:
    """Branchless 40-bin HL-Gauss cross-entropy over active player seats."""
    vm = valid_mask.to(torch.bool)
    idx = _seat_idx_tensor(pmf_logits.device)
    seat_ok = (idx < active_seats.long().unsqueeze(1)) & vm.unsqueeze(1)
    targets = hl_gauss_targets(final_scores, sigma=sigma)
    log_p = F.log_softmax(pmf_logits.to(torch.float32), dim=-1)
    ce = -(targets * log_p).sum(dim=-1)  # [B, 4]
    w = seat_ok.to(torch.float32)
    return (ce * w).sum() / w.sum().clamp_min(1.0)


def _alloc_obs_np(n: int) -> dict[str, np.ndarray]:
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
        "action_mask": np.zeros((n, 283), dtype=np.uint8),
    }


def _alloc_obs_buffers(
    n: int, pin_memory: bool
) -> tuple[dict[str, np.ndarray], dict[str, torch.Tensor]]:
    """Allocate observation buffers; on CUDA, back NumPy views with pinned host tensors."""
    if not pin_memory:
        obs_np = _alloc_obs_np(n)
        return obs_np, {k: torch.from_numpy(v) for k, v in obs_np.items()}
    specs: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
        "hero_hex": ((n, OBS_HEX_COUNT, OBS_HEX_DIM), torch.float32),
        "card_ids": ((n, OBS_CARD_SLOTS), torch.uint8),
        "card_feats": ((n, OBS_CARD_SLOTS, OBS_CARD_DIM), torch.float32),
        "opp_card_ids": ((n, OBS_OPP_COUNT, OBS_OPP_ACTIVE_CARDS), torch.uint8),
        "opp_feats": ((n, OBS_OPP_COUNT, OBS_OPP_DIM), torch.float32),
        "holes": ((n, OBS_HOLE_COUNT, OBS_HOLE_DIM), torch.float32),
        "global_feats": ((n, OBS_GLOBAL_DIM), torch.float32),
        "side_idx": ((n,), torch.uint8),
        "active_seats": ((n,), torch.uint8),
        "action_mask": ((n, 283), torch.uint8),
    }
    obs_pin = {
        k: torch.zeros(shape, dtype=dtype, pin_memory=True)
        for k, (shape, dtype) in specs.items()
    }
    obs_np = {k: t.numpy() for k, t in obs_pin.items()}
    return obs_np, obs_pin


def _alloc_step_np(n: int) -> dict[str, np.ndarray]:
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


@dataclass
class OpponentEntry:
    name: str
    state_dict: dict[str, torch.Tensor]
    ema_wr: float = 0.5
    games: int = 0


class PfspPool:
    """4-tier PFSP opponent pool (mirror / recent / anchor / external_greedy)."""

    def __init__(
        self,
        max_recent: int = 16,
        max_anchor: int = 24,
        pfsp_power: float = 2.0,
        mirror_prob: float = 0.55,
        recent_prob: float = 0.20,
        anchor_prob: float = 0.15,
        greedy_prob: float = 0.10,
    ) -> None:
        self.max_recent = max_recent
        self.max_anchor = max_anchor
        self.pfsp_power = pfsp_power
        self.probs = (mirror_prob, recent_prob, anchor_prob, greedy_prob)
        self.recent: list[OpponentEntry] = []
        self.anchors: list[OpponentEntry] = []
        self.greedy_ema_wr: float = 0.5
        self._next_anchor_update = 1

    def add_snapshot(self, update_idx: int, model: HarmoniesNet) -> None:
        sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        entry = OpponentEntry(name=f"upd_{update_idx}", state_dict=sd)
        self.recent.append(entry)
        if len(self.recent) > self.max_recent:
            self.recent.pop(0)
        if update_idx >= self._next_anchor_update and len(self.anchors) < self.max_anchor:
            self.anchors.append(
                OpponentEntry(name=f"anchor_{update_idx}", state_dict=sd)
            )
            self._next_anchor_update = max(
                update_idx + 1, int(round(self._next_anchor_update * 1.5))
            )

    def _sample_from(self, pool: list[OpponentEntry], rng: random.Random) -> int:
        weights = [max(0.05, 1.0 - e.ema_wr) ** self.pfsp_power for e in pool]
        total = sum(weights)
        u = rng.random() * total
        acc = 0.0
        for i, w in enumerate(weights):
            acc += w
            if u <= acc:
                return i
        return len(pool) - 1

    def sample_tier(self, rng: random.Random) -> tuple[str, int]:
        u = rng.random()
        p_m, p_r, p_a, _ = self.probs
        if u < p_m:
            return ("mirror", -1)
        if u < p_m + p_r:
            if self.recent:
                return ("recent", self._sample_from(self.recent, rng))
            return ("mirror", -1)
        if u < p_m + p_r + p_a:
            if self.anchors:
                return ("anchor", self._sample_from(self.anchors, rng))
            if self.recent:
                return ("recent", self._sample_from(self.recent, rng))
            return ("mirror", -1)
        return ("greedy", -1)

    def sample_snapshot_entry(self, tier: str, rng: random.Random) -> OpponentEntry | None:
        if tier == "recent" and self.recent:
            return self.recent[self._sample_from(self.recent, rng)]
        if tier == "anchor" and self.anchors:
            return self.anchors[self._sample_from(self.anchors, rng)]
        if self.recent:
            return self.recent[self._sample_from(self.recent, rng)]
        return None

    def update_wr_by_name(self, tier: str, name: str, hero_win: float, alpha: float = 0.05) -> None:
        if tier == "greedy":
            self.greedy_ema_wr = (1.0 - alpha) * self.greedy_ema_wr + alpha * hero_win
            return
        pool = self.recent if tier == "recent" else self.anchors
        for e in pool:
            if e.name == name:
                e.ema_wr = (1.0 - alpha) * e.ema_wr + alpha * hero_win
                e.games += 1
                return

    def update_wr(self, tier: str, idx: int, hero_win: float, alpha: float = 0.05) -> None:
        if tier == "recent" and 0 <= idx < len(self.recent):
            e = self.recent[idx]
            e.ema_wr = (1.0 - alpha) * e.ema_wr + alpha * hero_win
            e.games += 1
        elif tier == "anchor" and 0 <= idx < len(self.anchors):
            e = self.anchors[idx]
            e.ema_wr = (1.0 - alpha) * e.ema_wr + alpha * hero_win
            e.games += 1
        elif tier == "greedy":
            self.greedy_ema_wr = (1.0 - alpha) * self.greedy_ema_wr + alpha * hero_win

    def state_dict_f16(self) -> dict[str, Any]:
        """Serialize pool snapshots quantized to float16 for compact cross-account resume."""
        def _pack(entries: list[OpponentEntry]) -> list[dict[str, Any]]:
            packed: list[dict[str, Any]] = []
            for e in entries:
                sd_f16 = {
                    k: (v.detach().cpu().to(torch.float16) if v.is_floating_point() else v.detach().cpu().clone())
                    for k, v in e.state_dict.items()
                }
                packed.append(
                    {
                        "name": e.name,
                        "ema_wr": float(e.ema_wr),
                        "games": int(e.games),
                        "state_dict": sd_f16,
                    }
                )
            return packed

        return {
            "max_recent": self.max_recent,
            "max_anchor": self.max_anchor,
            "pfsp_power": self.pfsp_power,
            "probs": list(self.probs),
            "greedy_ema_wr": float(self.greedy_ema_wr),
            "next_anchor_update": int(self._next_anchor_update),
            "recent": _pack(self.recent),
            "anchors": _pack(self.anchors),
        }

    def load_state_dict_f16(self, data: dict[str, Any]) -> None:
        """Restore pool snapshots, upcasting float16 tensors back to float32."""
        def _unpack(items: list[dict[str, Any]]) -> list[OpponentEntry]:
            out: list[OpponentEntry] = []
            for item in items:
                sd = {
                    k: (v.detach().cpu().to(torch.float32) if v.is_floating_point() else v.detach().cpu().clone())
                    for k, v in item["state_dict"].items()
                }
                out.append(
                    OpponentEntry(
                        name=str(item["name"]),
                        state_dict=sd,
                        ema_wr=float(item.get("ema_wr", 0.5)),
                        games=int(item.get("games", 0)),
                    )
                )
            return out

        self.recent = _unpack(data.get("recent", []))
        self.anchors = _unpack(data.get("anchors", []))
        self.greedy_ema_wr = float(data.get("greedy_ema_wr", 0.5))
        self._next_anchor_update = int(data.get("next_anchor_update", 1))


def _rotate_rel_to_abs(vec: np.ndarray, active_player: int, num_players: int) -> np.ndarray:
    out = np.zeros_like(vec)
    for r in range(num_players):
        out[(active_player + r) % num_players] = vec[r]
    return out


def _rotate_abs_to_rel(vec: np.ndarray, active_player: int, num_players: int) -> np.ndarray:
    out = np.zeros_like(vec)
    for r in range(num_players):
        out[r] = vec[(active_player + r) % num_players]
    return out


def _build_seat_rotation_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rel_to_abs = np.zeros((5, 4, 4), dtype=np.intp)
    abs_to_rel = np.zeros((5, 4, 4), dtype=np.intp)
    valid = np.zeros((5, 4, 4), dtype=np.float32)
    for n_p in range(1, 5):
        for ap in range(4):
            for s in range(n_p):
                valid[n_p, ap, s] = 1.0
                abs_to_rel[n_p, ap, s] = (ap + s) % n_p
                rel_to_abs[n_p, ap, s] = (s - ap) % n_p
    return rel_to_abs, abs_to_rel, valid


_REL_TO_ABS_IDX, _ABS_TO_REL_IDX, _SEAT_VALID_MASK = _build_seat_rotation_tables()


def _rotate_batch_4(
    vecs: np.ndarray,
    ap: np.ndarray,
    np_cnt: np.ndarray,
    *,
    to_abs: bool,
) -> np.ndarray:
    """Vectorized seat rotation for `[N, 4]` or `[N, 4, C]` arrays."""
    n = vecs.shape[0]
    np_c = np.clip(np_cnt, 0, 4)
    ap_c = np.clip(ap, 0, 3)
    tbl = _REL_TO_ABS_IDX if to_abs else _ABS_TO_REL_IDX
    idx = tbl[np_c, ap_c]
    mask = _SEAT_VALID_MASK[np_c, ap_c]
    rows = np.arange(n)[:, None]
    if vecs.ndim == 2:
        return vecs[rows, idx] * mask
    return vecs[rows, idx] * mask[:, :, None]


def compute_gae_and_targets(
    *,
    rb_active_seats: np.ndarray,
    rb_active_player: np.ndarray,
    rb_val: np.ndarray,
    rb_done: np.ndarray,
    rb_has_after: np.ndarray,
    rb_after_val: np.ndarray,
    rb_after_val_vec: np.ndarray,
    rb_after_seat: np.ndarray,
    rb_term_win: np.ndarray,
    rb_term_scores: np.ndarray,
    rb_term_cats: np.ndarray,
    rb_term_cubes: np.ndarray,
    next_val_vecs_rel: np.ndarray,
    next_ap: np.ndarray,
    next_active_seats: np.ndarray,
    gamma: float,
    gae_lambda: float,
    lambda_refill: float,
    lambda_round: float,
) -> dict[str, np.ndarray]:
    """Vectorized backward Afterstate-GAE + full-vector TD(lambda) + terminal target backfill."""
    t_steps, n_envs = rb_val.shape
    env_arange = np.arange(n_envs)
    seat_arange = np.arange(4)[None, :]

    adv_np = np.zeros((t_steps, n_envs), dtype=np.float32)
    has_term_target = np.zeros((t_steps, n_envs), dtype=np.bool_)
    dec_win_targ = np.zeros((t_steps, n_envs, 4), dtype=np.float32)
    dec_score_targ = np.zeros((t_steps, n_envs, 4), dtype=np.float32)
    dec_cat_targ = np.zeros((t_steps, n_envs, 4, 9), dtype=np.float32)
    dec_cube_targ = np.zeros((t_steps, n_envs, 4), dtype=np.float32)
    dec_turns_left = np.zeros((t_steps, n_envs), dtype=np.float32)

    aft_win_targ = np.zeros((t_steps, n_envs, 4), dtype=np.float32)
    aft_score_targ = np.zeros((t_steps, n_envs, 4), dtype=np.float32)
    aft_has_val = np.zeros((t_steps, n_envs), dtype=np.bool_)
    aft_has_term = np.zeros((t_steps, n_envs), dtype=np.bool_)

    gae_by_seat = np.zeros((n_envs, 4), dtype=np.float32)
    next_v_abs = _rotate_batch_4(next_val_vecs_rel, next_ap, next_active_seats, to_abs=True)
    next_v_by_seat = next_v_abs.copy()
    v_targ_abs = next_v_abs.copy()

    cur_has_term = np.zeros(n_envs, dtype=np.bool_)
    cur_win = np.zeros((n_envs, 4), dtype=np.float32)
    cur_scores = np.zeros((n_envs, 4), dtype=np.float32)
    cur_cats = np.zeros((n_envs, 4, 9), dtype=np.float32)
    cur_cubes = np.zeros((n_envs, 4), dtype=np.float32)
    cur_turns_rem = np.zeros(n_envs, dtype=np.float32)

    for t in range(t_steps - 1, -1, -1):
        np_t = rb_active_seats[t].astype(np.intp, copy=False)
        ap_t = rb_active_player[t].astype(np.intp, copy=False)
        done_t = rb_done[t] != 0

        if done_t.any():
            d_idx = np.flatnonzero(done_t)
            cur_has_term[d_idx] = True
            cur_win[d_idx] = rb_term_win[t, d_idx]
            cur_scores[d_idx] = rb_term_scores[t, d_idx]
            cur_cats[d_idx] = rb_term_cats[t, d_idx]
            cur_cubes[d_idx] = rb_term_cubes[t, d_idx]
            cur_turns_rem[d_idx] = 0.0
            gae_by_seat[d_idx] = 0.0

            np_d = np_t[d_idx]
            seat_ok_d = (seat_arange < np_d[:, None]).astype(np.float32)
            tv_mp = cur_win[d_idx] * seat_ok_d
            tv_solo = np.zeros_like(tv_mp)
            tv_solo[:, 0] = cur_scores[d_idx, 0] / 150.0
            tv_vec = np.where((np_d >= 2)[:, None], tv_mp, tv_solo)
            next_v_by_seat[d_idx] = tv_vec
            v_targ_abs[d_idx] = tv_vec

        # 100% of decision rows receive full-vector TD(lambda) value supervision.
        dec_win_targ[t] = _rotate_batch_4(v_targ_abs, ap_t, np_t, to_abs=False)

        if cur_has_term.any():
            has_term_target[t] = cur_has_term
            ht = np.flatnonzero(cur_has_term)
            dec_score_targ[t, ht] = _rotate_batch_4(cur_scores[ht], ap_t[ht], np_t[ht], to_abs=False)
            dec_cat_targ[t, ht] = _rotate_batch_4(cur_cats[ht], ap_t[ht], np_t[ht], to_abs=False)
            dec_cube_targ[t, ht] = _rotate_batch_4(cur_cubes[ht], ap_t[ht], np_t[ht], to_abs=False)
            dec_turns_left[t, ht] = cur_turns_rem[ht]

        has_aft_t = rb_has_after[t] != 0
        if has_aft_t.any():
            ai = np.flatnonzero(has_aft_t)
            aft_s_ai = rb_after_seat[t, ai].astype(np.intp, copy=False)
            aft_has_val[t, ai] = True
            aft_win_targ[t, ai] = _rotate_batch_4(v_targ_abs[ai], aft_s_ai, np_t[ai], to_abs=False)

            ai_term = ai[cur_has_term[ai]]
            if ai_term.size > 0:
                aft_has_term[t, ai_term] = True
                aft_score_targ[t, ai_term] = _rotate_batch_4(
                    cur_scores[ai_term],
                    rb_after_seat[t, ai_term].astype(np.intp, copy=False),
                    np_t[ai_term],
                    to_abs=False,
                )
                cur_turns_rem[ai_term] += 1.0

            ai_not_done = ai[~done_t[ai]]
            if ai_not_done.size > 0:
                v_targ_abs[ai_not_done] = (
                    (1.0 - lambda_round) * rb_after_val_vec[t, ai_not_done]
                    + lambda_round * v_targ_abs[ai_not_done]
                )

        # Afterstate-GAE backup for active player `ap_t`.
        v_cur = rb_val[t]
        next_v_ap = next_v_by_seat[env_arange, ap_t]
        gae_prev = gae_by_seat[env_arange, ap_t]

        r_t = np.where(np_t >= 2, cur_win[env_arange, ap_t], cur_scores[:, 0] / 150.0)
        gae_done = r_t - v_cur

        v_aft = rb_after_val[t]
        delta_dec = gamma * v_aft - v_cur
        delta_aft = gamma * next_v_ap - v_aft
        gae_aft = delta_dec + gamma * lambda_refill * (
            delta_aft + gamma * gae_lambda * gae_prev
        )

        gae_std = (gamma * next_v_ap - v_cur) + gamma * gae_lambda * gae_prev

        is_aft_same = (~done_t) & has_aft_t & (rb_after_seat[t] == ap_t)
        new_gae = np.where(done_t, gae_done, np.where(is_aft_same, gae_aft, gae_std)).astype(
            np.float32
        )
        gae_by_seat[env_arange, ap_t] = new_gae
        adv_np[t] = new_gae
        next_v_by_seat[env_arange, ap_t] = v_cur

    return {
        "adv_np": adv_np,
        "has_term_target": has_term_target,
        "dec_win_targ": dec_win_targ,
        "dec_score_targ": dec_score_targ,
        "dec_cat_targ": dec_cat_targ,
        "dec_cube_targ": dec_cube_targ,
        "dec_turns_left": dec_turns_left,
        "aft_win_targ": aft_win_targ,
        "aft_score_targ": aft_score_targ,
        "aft_has_val": aft_has_val,
        "aft_has_term": aft_has_term,
    }


def _obs_np_to_torch(
    obs: dict[str, np.ndarray], device: torch.device, indices: np.ndarray | None = None
) -> dict[str, torch.Tensor]:
    if indices is None:
        return {
            "hero_hex": torch.from_numpy(obs["hero_hex"]).to(device, non_blocking=True),
            "card_ids": torch.from_numpy(obs["card_ids"]).to(device, non_blocking=True),
            "card_feats": torch.from_numpy(obs["card_feats"]).to(device, non_blocking=True),
            "opp_card_ids": torch.from_numpy(obs["opp_card_ids"]).to(device, non_blocking=True),
            "opp_feats": torch.from_numpy(obs["opp_feats"]).to(device, non_blocking=True),
            "holes": torch.from_numpy(obs["holes"]).to(device, non_blocking=True),
            "global_feats": torch.from_numpy(obs["global_feats"]).to(device, non_blocking=True),
            "side_idx": torch.from_numpy(obs["side_idx"]).to(device, non_blocking=True),
            "active_seats": torch.from_numpy(obs["active_seats"]).to(device, non_blocking=True),
            "action_mask": torch.from_numpy(obs["action_mask"]).to(device, non_blocking=True),
        }
    return {
        "hero_hex": torch.from_numpy(obs["hero_hex"][indices]).to(device, non_blocking=True),
        "card_ids": torch.from_numpy(obs["card_ids"][indices]).to(device, non_blocking=True),
        "card_feats": torch.from_numpy(obs["card_feats"][indices]).to(device, non_blocking=True),
        "opp_card_ids": torch.from_numpy(obs["opp_card_ids"][indices]).to(device, non_blocking=True),
        "opp_feats": torch.from_numpy(obs["opp_feats"][indices]).to(device, non_blocking=True),
        "holes": torch.from_numpy(obs["holes"][indices]).to(device, non_blocking=True),
        "global_feats": torch.from_numpy(obs["global_feats"][indices]).to(device, non_blocking=True),
        "side_idx": torch.from_numpy(obs["side_idx"][indices]).to(device, non_blocking=True),
        "active_seats": torch.from_numpy(obs["active_seats"][indices]).to(device, non_blocking=True),
        "action_mask": torch.from_numpy(obs["action_mask"][indices]).to(device, non_blocking=True),
    }


def _select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _select_amp_dtype(device: torch.device, use_amp: bool) -> tuple[bool, torch.dtype, bool]:
    if not use_amp or device.type != "cuda":
        return (False, torch.float32, False)
    if torch.version.hip is not None:
        arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
        # RDNA 2 reports native BF16 even when it is emulated.
        if not arch.startswith(("gfx90a", "gfx94", "gfx95", "gfx11", "gfx12")):
            return True, torch.float16, True
    major, _minor = torch.cuda.get_device_capability(device)
    if torch.version.hip or major >= 8:
        try:
            native_bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:
            native_bf16 = bool(torch.cuda.is_bf16_supported())
        if native_bf16:
            return (True, torch.bfloat16, False)
    return (True, torch.float16, True)


def _can_compile(device: torch.device, requested: bool) -> bool:
    if not requested or device.type != "cuda":
        return False
    if sys.platform == "win32" and torch.version.hip is not None:
        print("Disabling torch.compile on Windows ROCm", flush=True)
        return False
    return True


def _native_trainer(model, optimizer, scaler, dtype, requested):
    if requested is False or dtype == torch.float32 or model.cfg.d_hex not in (96, 128, 192):
        return None
    device = next(model.parameters()).device
    if not torch.version.hip and torch.cuda.get_device_capability(device) < (7, 5):
        return None
    try:
        from training.fast_kernels import O2MasterOptimizer, kernels

        kernels(device, dtype)
    except (ImportError, OSError, RuntimeError, AttributeError) as exc:
        if requested:
            raise
        print(f"Fused kernels unavailable, using autocast ({exc})", flush=True)
        return None
    return O2MasterOptimizer(model, optimizer, scaler, dtype)


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _atomic_export_hrm1(model: HarmoniesNet, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    export_hrm1_file(model, tmp)
    tmp.replace(path)


def _atomic_write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _weights_are_finite(model: nn.Module) -> bool:
    return bool(torch.stack([torch.isfinite(p).all() for p in model.parameters()]).all().item())


def _format_milestone_name(step: int) -> str:
    if step >= 1_000_000 and step % 1_000_000 == 0:
        return f"step_{step // 1_000_000}m.hrm1"
    return f"step_{step}.hrm1"


def _parse_mode_mix_json(spec: str) -> dict[str, Any]:
    p = Path(spec)
    raw = p.read_text(encoding="utf-8") if p.is_file() else spec
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("mode_mix JSON must decode to a JSON object")
    if "players" in data and isinstance(data["players"], dict):
        data["players"] = {int(k): float(v) for k, v in data["players"].items()}
    return data


def _resolve_human_eval_paths(
    human_eval_dir: str,
    human_eval_splits: str,
    human_eval_split: str,
) -> list[str]:
    if human_eval_splits:
        sp_path = Path(human_eval_splits)
        if not sp_path.exists():
            raise FileNotFoundError(f"human_eval_splits not found: {sp_path}")
        data = json.loads(sp_path.read_text(encoding="utf-8"))
        splits_map = data.get("splits", data)
        if human_eval_split not in splits_map:
            raise ValueError(
                f"split '{human_eval_split}' not found in {sp_path} (available: {sorted(splits_map.keys())})"
            )
        files_map = data.get("files", {})
        base_dir = Path(human_eval_dir) if human_eval_dir else sp_path.parent
        paths: list[str] = []
        for tid in splits_map[human_eval_split]:
            tid_s = str(tid)
            fname = files_map.get(tid_s, f"harmonies_replay_{tid_s}.json")
            candidate = Path(fname)
            if not candidate.is_absolute():
                candidate = base_dir / candidate
            if candidate.exists():
                paths.append(str(candidate))
        return sorted(paths)
    if human_eval_dir and Path(human_eval_dir).exists():
        return sorted(
            str(p)
            for p in Path(human_eval_dir).glob("*.json")
            if not p.name.startswith("_")
        )
    return []


@dataclass
class TrainConfig:
    preset: str = "base"
    device: str = "auto"
    amp: bool = True
    fast_kernels: bool | None = None
    compile: bool = False
    compile_mode: str = "default"
    profile_perf: bool = False
    seed: int = 42
    num_envs: int = 256
    num_steps: int = 64
    total_steps: int = 1_000_000
    lr: float = 3e-4
    warmup_frac: float = 0.03
    decay_mode: str = "hold"
    cooldown_steps: int = 0
    min_lr_frac: float = 0.05
    best_after_cooldown: bool = True
    gamma: float = 1.0
    gae_lambda: float = 0.95
    lambda_refill: float = 0.65
    lambda_round: float = 0.85
    clip_coef: float = 0.2
    ent_coef: float = 0.005
    ent_floor_coef: float = 0.10
    ent_floor_early: float = 0.15
    ent_floor_late: float = 0.06
    vf_dec_coef: float = 0.5
    vf_after_coef: float = 0.5
    pmf_coef: float = 0.25
    aux_cat_coef: float = 0.15
    aux_cubes_coef: float = 0.05
    aux_turns_coef: float = 0.05
    beta_kl: float = 0.02
    ema_decay: float = 0.995
    sl_anchor_checkpoint: str = ""
    sl_kl_coef: float = 0.0
    sl_kl_floor: float = 0.0
    sl_kl_decay_steps: int = 20_000_000
    update_epochs: int = 3
    minibatch_size: int = 512
    max_grad_norm: float = 1.0
    weight_decay: float = 1e-4
    pfsp: bool = True
    pfsp_active_k: int = 4
    snapshot_interval: int = 10
    eval_interval: int = 25
    eval_seeds: int = 20
    eval_config: str = "2p-arena"
    human_eval_dir: str = ""
    human_eval_splits: str = ""
    human_eval_split: str = "heldout_test"
    out_dir: str = ".scratch/ppo_runs/default"
    resume: str = ""
    init_checkpoint: str = ""
    save_interval_sec: float = 900.0
    milestone_interval_steps: int = 10_000_000
    max_wall_sec: float = 0.0
    mode_mix: dict[str, Any] = field(
        default_factory=lambda: {
            "players": {1: 0.05, 2: 0.55, 3: 0.20, 4: 0.20},
            "sides": {"A": 0.20, "B": 0.40, "C": 0.25, "D": 0.15},
            "profiles": {
                "base": 0.10,
                "spirit": 0.15,
                "arena_b_pulse": 0.35,
                "crescendo_full": 0.40,
            },
        }
    )


def _pad_index_to_size(idx: torch.Tensor, target_size: int) -> torch.Tensor:
    n_real = int(idx.shape[0])
    if n_real >= target_size:
        return idx
    pad_idx = idx[:1].expand(target_size - n_real)
    return torch.cat([idx, pad_idx], dim=0)


def _pad_obs_dict_to_size(
    obs: dict[str, torch.Tensor],
    keys: tuple[str, ...],
    target_size: int,
) -> dict[str, torch.Tensor]:
    first = obs[keys[0]]
    n_real = int(first.shape[0])
    if n_real >= target_size:
        return {k: obs[k] for k in keys}
    pad_n = target_size - n_real
    return {
        k: torch.cat(
            [obs[k], obs[k][:1].expand((pad_n,) + obs[k].shape[1:])],
            dim=0,
        )
        for k in keys
    }


def _build_static_padded_comb_obs(
    mb_obs: dict[str, torch.Tensor],
    aft_obs_t: dict[str, torch.Tensor],
    a_idx: torch.Tensor | None,
    dec_slot: int,
    aft_slot: int,
) -> tuple[dict[str, torch.Tensor], int]:
    """Builds a fixed `[dec_slot + aft_slot]` mask-free observation dict for static compile."""
    dec_pad = _pad_obs_dict_to_size(mb_obs, AFT_OBS_KEYS, dec_slot)
    if a_idx is not None and int(a_idx.shape[0]) > 0:
        n_real = int(a_idx.shape[0])
        a_idx_pad = _pad_index_to_size(a_idx, aft_slot)
        comb_obs = {
            k: torch.cat([dec_pad[k], aft_obs_t[k][a_idx_pad]], dim=0)
            for k in AFT_OBS_KEYS
        }
        return comb_obs, n_real
    comb_obs = {
        k: torch.cat([dec_pad[k], dec_pad[k][:aft_slot]], dim=0)
        for k in AFT_OBS_KEYS
    }
    return comb_obs, 0


def _eval_pfsp_slot_logits(
    opp_exec_eval: nn.Module,
    opp_exec_params: list[torch.Tensor],
    slot_params: list[torch.Tensor],
    obs_t: dict[str, torch.Tensor],
    slot_idxs: np.ndarray,
    b_pfsp: int,
    *,
    device: torch.device,
    pad_to_static: bool,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    use_cudagraphs: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluates one PFSP opponent slot through the shared compiled exec model."""
    if slot_params:
        torch._foreach_copy_(opp_exec_params, slot_params)
    n_total = int(slot_idxs.size)
    idx_all = torch.from_numpy(slot_idxs).to(
        device=device, dtype=torch.long, non_blocking=True
    )
    if n_total <= b_pfsp:
        idx_pad = _pad_index_to_size(idx_all, b_pfsp) if pad_to_static else idx_all
        o_obs = {k: obs_t[k].index_select(0, idx_pad) for k in AFT_OBS_KEYS}
        if use_cudagraphs:
            torch.compiler.cudagraph_mark_step_begin()
        with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
            o_out = opp_exec_eval(
                **o_obs, action_mask=None, mask_illegal=False, return_aux=False
            )
        o_mask = obs_t["action_mask"].index_select(0, idx_all)
        o_logits = (
            o_out["policy_logits"][:n_total]
            .to(torch.float32)
            .masked_fill(o_mask == 0, MASKED_LOGIT)
        )
        return idx_all, o_logits

    logits_parts: list[torch.Tensor] = []
    for c0 in range(0, n_total, b_pfsp):
        idx_c = idx_all[c0 : c0 + b_pfsp]
        n_real = int(idx_c.shape[0])
        idx_pad = _pad_index_to_size(idx_c, b_pfsp) if pad_to_static else idx_c
        o_obs = {k: obs_t[k].index_select(0, idx_pad) for k in AFT_OBS_KEYS}
        if use_cudagraphs:
            torch.compiler.cudagraph_mark_step_begin()
        with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
            o_out = opp_exec_eval(
                **o_obs, action_mask=None, mask_illegal=False, return_aux=False
            )
        o_mask = obs_t["action_mask"].index_select(0, idx_c)
        logits_parts.append(
            o_out["policy_logits"][:n_real]
            .to(torch.float32)
            .masked_fill(o_mask == 0, MASKED_LOGIT)
        )
    return idx_all, torch.cat(logits_parts, dim=0)


def _eval_model_logp_chunks(
    eval_model: nn.Module,
    flat_obs: dict[str, torch.Tensor],
    hero_flat_idx: torch.Tensor,
    eval_chunk: int,
    *,
    device: torch.device,
    batch_size: int,
    pad_to_static: bool,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    use_cudagraphs: bool,
) -> torch.Tensor:
    """Computes masked float32 policy log-probs on hero rows in static-padded chunks."""
    out_logp = torch.zeros((batch_size, 283), device=device, dtype=torch.float32)
    n_hero_flat = int(hero_flat_idx.shape[0])
    for s0 in range(0, n_hero_flat, eval_chunk):
        h_slice = hero_flat_idx[s0 : s0 + eval_chunk]
        n_real = int(h_slice.shape[0])
        h_pad = _pad_index_to_size(h_slice, eval_chunk) if pad_to_static else h_slice
        mb_obs = {k: flat_obs[k].index_select(0, h_pad) for k in AFT_OBS_KEYS}
        if use_cudagraphs:
            torch.compiler.cudagraph_mark_step_begin()
        with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
            e_out = eval_model(
                **mb_obs, action_mask=None, mask_illegal=False, return_aux=False
            )
        e_mask = flat_obs["action_mask"].index_select(0, h_slice)
        e_logits = (
            e_out["policy_logits"][:n_real]
            .to(torch.float32)
            .masked_fill(e_mask == 0, MASKED_LOGIT)
        )
        out_logp.index_copy_(0, h_slice, F.log_softmax(e_logits, dim=-1))
    return out_logp


def _value_vec_from_heads(
    v_logits: torch.Tensor, active_seats: torch.Tensor
) -> torch.Tensor:
    """Returns player-relative value vectors `[B, 4]` (win probs for 2P-4P, raw scalar in col 0 for 1P)."""
    seats = active_seats.long()
    idx = _seat_idx_tensor(v_logits.device)
    seat_ok = idx < seats.unsqueeze(1)
    safe_seat_ok = seat_ok | (idx == 0)
    v_f32 = v_logits.to(torch.float32)
    probs = F.softmax(v_f32.masked_fill(~safe_seat_ok, MASKED_LOGIT), dim=-1)
    probs = probs * seat_ok.to(torch.float32)
    solo_vec = torch.zeros_like(probs)
    solo_vec[:, 0] = v_f32[:, 0]
    return torch.where((seats >= 2).unsqueeze(1), probs, solo_vec)


def _scalar_value_from_heads(
    v_logits: torch.Tensor, active_seats: torch.Tensor
) -> torch.Tensor:
    """Extracts hero scalar value from `v_dec_win` or `v_after_win` (prob for 2P-4P, raw for 1P)."""
    return _value_vec_from_heads(v_logits, active_seats)[:, 0]


def train_ppo(cfg: TrainConfig) -> dict[str, Any]:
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
    metrics_path = out_dir / "metrics.jsonl"
    latest_pt = out_dir / "latest.pt"
    latest_hrm1 = out_dir / "latest.hrm1"
    pfsp_pool_pt = out_dir / "pfsp_pool.pt"
    best_hrm1 = out_dir / "best.hrm1"
    run_state_path = out_dir / "run_state.json"

    model = HarmoniesNet(cfg.preset).to(device)
    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    active_k = max(1, int(cfg.pfsp_active_k))
    opp_models: list[HarmoniesNet] = []
    opp_slot_params: list[list[torch.Tensor]] = []
    opp_exec_model: HarmoniesNet | None = None
    opp_exec_params: list[torch.Tensor] = []
    if cfg.pfsp:
        for _ in range(active_k):
            om = HarmoniesNet(cfg.preset).to(device)
            om.eval()
            for p in om.parameters():
                p.requires_grad_(False)
            opp_models.append(om)
            opp_slot_params.append(list(om.parameters()))
        opp_exec_model = copy.deepcopy(model).to(device)
        opp_exec_model.eval()
        for p in opp_exec_model.parameters():
            p.requires_grad_(False)
        opp_exec_params = list(opp_exec_model.parameters())
    active_opp_meta: list[tuple[str, str]] = []  # slot -> (tier, entry_name)

    optimizer = _make_adamw(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, device=device
    )

    global_step = 0
    update_idx = 0
    best_metric: float | None = None
    best_metric_reset_for_cooldown = False
    cooldown_start = _cooldown_start_step(
        cfg.total_steps, cfg.warmup_frac, cfg.decay_mode, cfg.cooldown_steps
    )
    pool = PfspPool()
    pool_loaded = False
    pool_dirty = False

    if cfg.resume:
        resume_target = Path(cfg.resume)
        if resume_target.is_dir():
            ckpt_path = resume_target / "latest.pt"
            resume_pfsp_path = resume_target / "pfsp_pool.pt"
        else:
            ckpt_path = resume_target
            resume_pfsp_path = resume_target.parent / "pfsp_pool.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"resume checkpoint not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt.get("ema_model", ckpt["model"]))
        if "optimizer" in ckpt:
            _load_optimizer_state(optimizer, ckpt["optimizer"], device)
        _load_scaler_state(scaler, ckpt.get("scaler"), use_scaler)
        global_step = int(ckpt.get("global_step", 0))
        update_idx = int(ckpt.get("update_idx", 0))
        if ckpt.get("best_metric") is not None:
            best_metric = float(ckpt["best_metric"])
        best_metric_reset_for_cooldown = bool(ckpt.get("best_metric_reset_for_cooldown", False))
        if cfg.pfsp and resume_pfsp_path.exists():
            pool_data = torch.load(resume_pfsp_path, map_location="cpu", weights_only=False)
            pool.load_state_dict_f16(pool_data)
            pool_loaded = True
            pool_dirty = True
    elif cfg.init_checkpoint:
        init_path = Path(cfg.init_checkpoint)
        if not init_path.exists():
            raise FileNotFoundError(f"init checkpoint not found: {init_path}")
        ckpt = torch.load(init_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt.get("ema_model", ckpt["model"]))
        global_step = 0
        update_idx = 0

    start_global_step = global_step
    seed_offset = int(update_idx) * 10007
    env_seed = int(cfg.seed) + seed_offset
    py_rng = random.Random(env_seed)

    has_sl_anchor = bool(cfg.sl_anchor_checkpoint) and cfg.sl_kl_coef > 0.0
    sl_anchor_params: list[torch.Tensor] | None = None
    eval_exec_model: HarmoniesNet | None = None
    eval_exec_params: list[torch.Tensor] = []
    if has_sl_anchor:
        sl_path = Path(cfg.sl_anchor_checkpoint)
        if not sl_path.exists():
            raise FileNotFoundError(f"sl_anchor_checkpoint not found: {sl_path}")
        sl_ckpt = torch.load(sl_path, map_location=device, weights_only=False)
        sl_model = HarmoniesNet(cfg.preset).to(device)
        sl_model.load_state_dict(sl_ckpt["model"])
        sl_model.eval()
        sl_anchor_params = [p.detach().clone() for p in sl_model.parameters()]
        del sl_model
        eval_exec_model = copy.deepcopy(ema_model).to(device)
        eval_exec_model.eval()
        for p in eval_exec_model.parameters():
            p.requires_grad_(False)
        eval_exec_params = list(eval_exec_model.parameters())

    use_static_compile = _can_compile(device, cfg.compile)
    native = _native_trainer(model, optimizer, scaler, amp_dtype, cfg.fast_kernels)
    if native:
        from training.fast_kernels import native_copy

        amp_enabled = False
        eval_exec_model = native_copy(ema_model, amp_dtype)
        eval_exec_params = list(eval_exec_model.parameters())
        if opp_exec_model is not None:
            opp_exec_model = native_copy(opp_exec_model, amp_dtype)
            opp_exec_params = list(opp_exec_model.parameters())
    train_model: nn.Module = native.model if native else model
    hero_eval_model: nn.Module = train_model
    ema_eval_model: nn.Module = eval_exec_model if eval_exec_model is not None else ema_model
    opp_exec_eval: nn.Module | None = opp_exec_model
    use_cudagraphs = use_static_compile and cfg.compile_mode == "reduce-overhead"
    if use_static_compile:
        # Static-shape Inductor graphs avoid dynamic=True backward stalls on SM 8.9
        # while keeping rollout, EMA, afterstate, and shared PFSP eval fully compiled.
        train_model = torch.compile(
            train_model,
            mode=cfg.compile_mode,
            dynamic=False,
        )
        hero_eval_model = train_model
        ema_eval_model = torch.compile(
            eval_exec_model if eval_exec_model is not None else ema_model,
            mode=cfg.compile_mode,
            dynamic=False,
        )
        if opp_exec_model is not None:
            opp_exec_eval = torch.compile(
                opp_exec_model,
                mode=cfg.compile_mode,
                dynamic=False,
            )

    env = hp.HarmoniesVecEnv(
        num_envs=cfg.num_envs,
        seed=env_seed,
        mode_mix=cfg.mode_mix,
        use_canonical_mask=True,
        auto_step_forced=True,
    )
    n_envs = cfg.num_envs
    t_steps = cfg.num_steps
    batch_size = n_envs * t_steps
    b_pfsp = min(n_envs, max(128, n_envs // 2))
    eval_chunk = min(batch_size, max(4096, cfg.minibatch_size))
    if native and not use_static_compile:
        hero_eval_model = InferenceGraph(train_model, n_envs)
        eval_chunk = min(eval_chunk, 2048)
        ema_eval_model = InferenceGraph(ema_eval_model, eval_chunk, policy_only=True)
        if opp_exec_model is not None:
            b_pfsp = min(b_pfsp, 128)
            opp_exec_eval = InferenceGraph(opp_exec_model, b_pfsp, policy_only=True)
    aft_slot = max(1, cfg.minibatch_size // 4)
    total_updates = max(1, math.ceil(cfg.total_steps / batch_size))

    if cfg.pfsp and not pool_loaded:
        pool.add_snapshot(0, model)
        pool_dirty = True

    def _refresh_resident_opponents() -> None:
        active_opp_meta.clear()
        if not cfg.pfsp or not opp_models:
            return
        for slot_i, om in enumerate(opp_models):
            tier = "recent" if (slot_i % 2 == 0 or not pool.anchors) else "anchor"
            entry = pool.sample_snapshot_entry(tier, py_rng)
            if entry is None:
                break
            om.load_state_dict(entry.state_dict)
            active_opp_meta.append((tier, entry.name))

    # Tier IDs: 0=mirror, 1=pfsp_opp, 2=greedy.
    env_tier_id = np.zeros(n_envs, dtype=np.int8)
    env_opp_slot_np = np.full(n_envs, -1, dtype=np.int16)
    env_hero_seats = np.zeros(n_envs, dtype=np.int32)

    def _assign_env_opponent(env_i: int, num_p: int) -> None:
        if not cfg.pfsp or num_p < 2:
            env_tier_id[env_i] = 0
            env_opp_slot_np[env_i] = -1
            env_hero_seats[env_i] = 0
            return
        t_name, _ = pool.sample_tier(py_rng)
        if t_name in ("recent", "anchor") and active_opp_meta:
            matching = [s for s, (tr, _) in enumerate(active_opp_meta) if tr == t_name]
            slot = py_rng.choice(matching) if matching else py_rng.randrange(len(active_opp_meta))
            env_tier_id[env_i] = 1
            env_opp_slot_np[env_i] = slot
            env_hero_seats[env_i] = py_rng.randrange(num_p)
        elif t_name == "greedy":
            env_tier_id[env_i] = 2
            env_opp_slot_np[env_i] = -1
            env_hero_seats[env_i] = py_rng.randrange(num_p)
        else:
            env_tier_id[env_i] = 0
            env_opp_slot_np[env_i] = -1
            env_hero_seats[env_i] = 0

    _refresh_resident_opponents()
    env_np = env.env_num_players()
    for i in range(n_envs):
        _assign_env_opponent(i, int(env_np[i]))

    cur_obs, cur_obs_pin = _alloc_obs_buffers(n_envs, pin_memory=(device.type == "cuda"))
    step_buf = _alloc_step_np(n_envs)
    env.encode_into(**cur_obs)

    is_cuda = device.type == "cuda"
    gpu_rollout = bool(native and batch_size * 4608 < 1_500_000_000)
    gpu_obs = {
        k: torch.zeros((t_steps, *v.shape), device=device,
                       dtype=amp_dtype if v.is_floating_point() else v.dtype)
        for k, v in cur_obs_pin.items()
    } if gpu_rollout else {}
    gpu_stage_f32 = {
        k: torch.empty(v.shape, device=device, dtype=v.dtype)
        for k, v in cur_obs_pin.items()
        if v.is_floating_point() and amp_dtype != v.dtype
    } if gpu_rollout else {}
    gpu_logp = torch.empty((t_steps, n_envs), device=device, dtype=torch.float32) if is_cuda else None
    gpu_val = torch.empty((t_steps, n_envs), device=device, dtype=torch.float32) if is_cuda else None
    rb_obs = {
        k: np.zeros((t_steps,) + v.shape, dtype=v.dtype) for k, v in cur_obs.items()
        if not gpu_rollout or k == "active_seats"
    }
    rb_actions = np.zeros((t_steps, n_envs), dtype=np.int64)
    rb_logp = np.zeros((t_steps, n_envs), dtype=np.float32)
    rb_val = np.zeros((t_steps, n_envs), dtype=np.float32)
    rb_hero_mask = np.zeros((t_steps, n_envs), dtype=np.bool_)
    rb_active_player = np.zeros((t_steps, n_envs), dtype=np.int32)
    rb_done = np.zeros((t_steps, n_envs), dtype=np.uint8)
    rb_has_after = np.zeros((t_steps, n_envs), dtype=np.uint8)
    rb_after_val = np.zeros((t_steps, n_envs), dtype=np.float32)
    rb_after_val_vec = np.zeros((t_steps, n_envs, 4), dtype=np.float32)
    rb_after_seat = np.zeros((t_steps, n_envs), dtype=np.int32)

    rb_after_obs = {
        "hero_hex": np.zeros((t_steps, n_envs, OBS_HEX_COUNT, OBS_HEX_DIM), dtype=np.float32),
        "card_ids": np.zeros((t_steps, n_envs, OBS_CARD_SLOTS), dtype=np.uint8),
        "card_feats": np.zeros((t_steps, n_envs, OBS_CARD_SLOTS, OBS_CARD_DIM), dtype=np.float32),
        "opp_card_ids": np.zeros((t_steps, n_envs, OBS_OPP_COUNT, OBS_OPP_ACTIVE_CARDS), dtype=np.uint8),
        "opp_feats": np.zeros((t_steps, n_envs, OBS_OPP_COUNT, OBS_OPP_DIM), dtype=np.float32),
        "holes": np.zeros((t_steps, n_envs, OBS_HOLE_COUNT, OBS_HOLE_DIM), dtype=np.float32),
        "global_feats": np.zeros((t_steps, n_envs, OBS_GLOBAL_DIM), dtype=np.float32),
        "side_idx": np.zeros((t_steps, n_envs), dtype=np.uint8),
        "active_seats": np.zeros((t_steps, n_envs), dtype=np.uint8),
    }

    rb_term_win = np.zeros((t_steps, n_envs, 4), dtype=np.float32)
    rb_term_scores = np.zeros((t_steps, n_envs, 4), dtype=np.float32)
    rb_term_cats = np.zeros((t_steps, n_envs, 4, 9), dtype=np.float32)
    rb_term_cubes = np.zeros((t_steps, n_envs, 4), dtype=np.float32)
    rb_term_turns = np.zeros((t_steps, n_envs), dtype=np.int32)

    perf_profile_path = out_dir / "perf_profile.jsonl"
    session_update_idx = 0
    ema_params_list = list(ema_model.parameters())
    model_params_list = list(model.parameters())

    last_metrics: dict[str, Any] = {}
    human_paths = _resolve_human_eval_paths(
        cfg.human_eval_dir, cfg.human_eval_splits, cfg.human_eval_split
    )

    next_milestone_step = (
        ((global_step // cfg.milestone_interval_steps) + 1) * cfg.milestone_interval_steps
        if cfg.milestone_interval_steps > 0
        else 0
    )
    last_save_time = t_start
    has_saved_pt = latest_pt.exists()
    has_saved_hrm1 = latest_hrm1.exists()
    has_saved_pfsp = pfsp_pool_pt.exists()
    has_saved_best = best_hrm1.exists()
    saved_milestones: list[str] = []

    stop_requested = False
    stop_reason: str | None = None

    def _on_signal(signum: int, _frame: Any) -> None:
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

    def _write_run_state(status: str, error: str | None = None) -> None:
        _atomic_write_json(
            {
                "status": status,
                "preset": cfg.preset,
                "global_step": int(global_step),
                "total_steps": int(cfg.total_steps),
                "update_idx": int(update_idx),
                "elapsed_sec": round(time.monotonic() - t_start, 3),
                "latest_pt": "latest.pt" if has_saved_pt else None,
                "latest_hrm1": "latest.hrm1" if has_saved_hrm1 else None,
                "pfsp_pool_pt": "pfsp_pool.pt" if (cfg.pfsp and has_saved_pfsp) else None,
                "best_hrm1": "best.hrm1" if has_saved_best else None,
                "last_metrics": last_metrics,
                "error": error,
            },
            run_state_path,
        )

    def _save_checkpoint(
        status: str,
        *,
        force_pfsp: bool = False,
        export_hrm1: bool = True,
    ) -> bool:
        nonlocal last_save_time, pool_dirty, has_saved_pt, has_saved_hrm1, has_saved_pfsp
        if not _weights_are_finite(model) or not _weights_are_finite(ema_model):
            _write_run_state("failed_nonfinite", error="non-finite model parameters detected")
            print(
                f"[abort step={global_step}] non-finite parameters detected; preserving previous checkpoint.",
                flush=True,
            )
            return False
        _atomic_torch_save(
            {
                "preset": cfg.preset,
                "global_step": int(global_step),
                "update_idx": int(update_idx),
                "model": model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "seed": int(cfg.seed),
                "best_metric": best_metric,
                "best_metric_reset_for_cooldown": bool(best_metric_reset_for_cooldown),
            },
            latest_pt,
        )
        has_saved_pt = True
        if export_hrm1:
            _atomic_export_hrm1(model, latest_hrm1)
            has_saved_hrm1 = True
        if cfg.pfsp and (pool_dirty or force_pfsp or not has_saved_pfsp):
            _atomic_torch_save(pool.state_dict_f16(), pfsp_pool_pt)
            has_saved_pfsp = True
            pool_dirty = False
        last_save_time = time.monotonic()
        _write_run_state(status)
        return True

    def _wall_limit_hit() -> bool:
        return cfg.max_wall_sec > 0 and (time.monotonic() - t_start) >= cfg.max_wall_sec

    final_status = "completed"
    _write_run_state("running")

    try:
        while global_step < cfg.total_steps:
            if stop_requested:
                final_status = stop_reason or "sigterm_clean"
                break
            if _wall_limit_hit():
                final_status = "wall_limit_clean"
                break

            update_idx += 1
            session_update_idx += 1
            prof_on = cfg.profile_perf
            prof_sync = prof_on and is_cuda and (
                session_update_idx == 2 or session_update_idx % 50 == 0
            )
            if prof_on:
                if prof_sync:
                    torch.cuda.synchronize()
                t_upd_start = time.perf_counter()
                t_roll_hero_ms = 0.0
                t_roll_pfsp_ms = 0.0
                t_roll_greedy_ms = 0.0
                t_roll_env_ms = 0.0
                t_roll_after_ms = 0.0
                t_roll_boot_ms = 0.0

            lr_now = compute_wsd_lr(
                global_step,
                cfg.total_steps,
                cfg.lr,
                warmup_frac=cfg.warmup_frac,
                decay_mode=cfg.decay_mode,
                min_lr_frac=cfg.min_lr_frac,
                cooldown_steps=cfg.cooldown_steps,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            train_model.eval()
            if cfg.pfsp and update_idx > 1:
                _refresh_resident_opponents()
            episodes_finished = 0
            ep_scores_sum = 0.0
            n_active_opps = len(active_opp_meta)
            # PFSP samples with replacement. Equal snapshots share one evaluation.
            representatives: dict[str, int] = {}
            slot_map = np.arange(active_k)
            for slot, (_, name) in enumerate(active_opp_meta):
                if native:
                    slot_map[slot] = representatives.setdefault(name, slot)
                else:
                    representatives[str(slot)] = slot
            resident_slot = None

            if prof_on:
                t_rollout_start = time.perf_counter()

            with torch.no_grad():
                for t in range(t_steps):
                    ap = env.active_players()
                    for k in rb_obs:
                        rb_obs[k][t] = cur_obs[k]
                    rb_active_player[t] = ap

                    is_mirror = env_tier_id == 0
                    is_hero_turn = ap == env_hero_seats
                    is_greedy_turn = (env_tier_id == 2) & (~is_hero_turn)
                    valid_slot = (env_opp_slot_np >= 0) & (env_opp_slot_np < n_active_opps)
                    is_pfsp_turn = (env_tier_id == 1) & (~is_hero_turn) & valid_slot
                    hero_mask_t = is_mirror | is_hero_turn | ((env_tier_id == 1) & (~valid_slot))
                    rb_hero_mask[t] = hero_mask_t

                    if prof_on:
                        ts0 = time.perf_counter()
                    if gpu_rollout:
                        obs_t = {k: v[t] for k, v in gpu_obs.items()}
                        for k, value in obs_t.items():
                            stage = gpu_stage_f32.get(k)
                            if stage is not None:
                                stage.copy_(cur_obs_pin[k], non_blocking=True)
                                value.copy_(stage)
                            else:
                                value.copy_(cur_obs_pin[k], non_blocking=True)
                    else:
                        obs_t = {
                            k: (
                                v.to(device, dtype=amp_dtype, non_blocking=True)
                                if (native and v.is_floating_point())
                                else v.to(device, non_blocking=True)
                            )
                            for k, v in cur_obs_pin.items()
                        }
                    if use_cudagraphs:
                        torch.compiler.cudagraph_mark_step_begin()
                    obs_no_mask = {k: obs_t[k] for k in AFT_OBS_KEYS}
                    with torch.amp.autocast(
                        device.type, enabled=amp_enabled, dtype=amp_dtype
                    ):
                        out = hero_eval_model(
                            **obs_no_mask,
                            action_mask=None,
                            mask_illegal=False,
                            return_aux=False,
                        )
                    logits = out["policy_logits"].to(torch.float32).masked_fill(
                        obs_t["action_mask"] == 0, MASKED_LOGIT
                    )
                    log_probs = F.log_softmax(logits, dim=-1)
                    probs = log_probs.exp()
                    actions_gpu = torch.multinomial(probs, num_samples=1).squeeze(-1)
                    chosen_logp = log_probs.gather(1, actions_gpu.unsqueeze(-1)).squeeze(-1)
                    val_scalar_gpu = _scalar_value_from_heads(
                        out["v_dec_win"], obs_t["active_seats"]
                    )
                    if prof_on:
                        if prof_sync:
                            torch.cuda.synchronize()
                        t_roll_hero_ms += (time.perf_counter() - ts0) * 1000.0

                    # Slice obs_t on GPU for active PFSP opponent slots via 1 shared compiled exec model.
                    if prof_on:
                        ts0 = time.perf_counter()
                    if is_pfsp_turn.any() and opp_exec_eval is not None:
                        assigned = slot_map[np.maximum(env_opp_slot_np, 0)]
                        for slot in representatives.values():
                            slot_idxs = np.flatnonzero(is_pfsp_turn & (assigned == slot))
                            if slot_idxs.size == 0:
                                continue
                            idx_t, o_logits = _eval_pfsp_slot_logits(
                                opp_exec_eval,
                                opp_exec_params,
                                opp_slot_params[slot] if resident_slot != slot else [],
                                obs_t,
                                slot_idxs,
                                b_pfsp,
                                device=device,
                                pad_to_static=use_static_compile,
                                amp_enabled=amp_enabled,
                                amp_dtype=amp_dtype,
                                use_cudagraphs=use_cudagraphs,
                            )
                            resident_slot = slot
                            o_probs = F.softmax(o_logits, dim=-1)
                            o_acts = torch.multinomial(o_probs, num_samples=1).squeeze(-1)
                            actions_gpu.index_copy_(0, idx_t, o_acts)
                    if prof_on:
                        if prof_sync:
                            torch.cuda.synchronize()
                        t_roll_pfsp_ms += (time.perf_counter() - ts0) * 1000.0

                    # Run Rayon GreedyTurnBot on CPU while GPU executes hero + PFSP forwards.
                    if prof_on:
                        ts0 = time.perf_counter()
                    greedy_idxs = np.flatnonzero(is_greedy_turn)
                    g_acts = (
                        env.select_greedy_actions(greedy_idxs)
                        if greedy_idxs.size > 0
                        else None
                    )
                    if prof_on:
                        t_roll_greedy_ms += (time.perf_counter() - ts0) * 1000.0

                    # Synchronize only actions back to CPU before step_into mutates cur_obs_pin.
                    if gpu_logp is not None and gpu_val is not None:
                        gpu_logp[t].copy_(chosen_logp)
                        gpu_val[t].copy_(val_scalar_gpu)
                    else:
                        rb_logp[t] = chosen_logp.cpu().numpy().astype(np.float32)
                        rb_val[t] = val_scalar_gpu.cpu().numpy().astype(np.float32)
                    actions_np = actions_gpu.cpu().numpy().astype(np.uint16)
                    if g_acts is not None:
                        actions_np[greedy_idxs] = g_acts

                    rb_actions[t] = actions_np.astype(np.int64)

                    if prof_on:
                        ts0 = time.perf_counter()
                    env.step_into(actions_np, **cur_obs, **step_buf)
                    if prof_on:
                        t_roll_env_ms += (time.perf_counter() - ts0) * 1000.0

                    rb_done[t] = step_buf["done"]
                    rb_has_after[t] = step_buf["has_afterstate"]
                    rb_after_seat[t] = step_buf["afterstate_seat"].astype(np.int32)
                    rb_term_win[t] = step_buf["win_targets"]
                    rb_term_scores[t] = step_buf["final_scores"]
                    rb_term_cats[t] = step_buf["final_cat_scores"]
                    rb_term_cubes[t] = step_buf["final_cubes"]
                    rb_term_turns[t] = step_buf["episode_turns"]

                    after_idxs = np.flatnonzero(step_buf["has_afterstate"])
                    if after_idxs.size > 0:
                        for k in rb_after_obs:
                            rb_after_obs[k][t, after_idxs] = step_buf[f"after_{k}"][after_idxs]

                    done_idxs = np.flatnonzero(step_buf["done"])
                    if done_idxs.size > 0:
                        env_np_new = env.env_num_players()
                        for idx in done_idxs:
                            episodes_finished += 1
                            np_prev = int(rb_obs["active_seats"][t, idx])
                            hs = int(env_hero_seats[idx])
                            tid = int(env_tier_id[idx])
                            if np_prev >= 2 and tid != 0:
                                if tid == 2:
                                    pool.update_wr_by_name(
                                        "greedy", "", float(step_buf["win_targets"][idx, hs])
                                    )
                                else:
                                    slot = int(env_opp_slot_np[idx])
                                    if 0 <= slot < len(active_opp_meta):
                                        tr, ename = active_opp_meta[slot]
                                        pool.update_wr_by_name(
                                            tr, ename, float(step_buf["win_targets"][idx, hs])
                                        )
                            ep_scores_sum += float(step_buf["final_scores"][idx, :np_prev].mean())
                            _assign_env_opponent(int(idx), int(env_np_new[idx]))

                if gpu_logp is not None and gpu_val is not None:
                    rb_logp[:] = gpu_logp.cpu().numpy()
                    rb_val[:] = gpu_val.cpu().numpy()

                # Full 4-seat bootstrap value vectors for trailing incomplete episodes.
                if prof_on:
                    ts0 = time.perf_counter()
                next_obs_t = {
                    k: (
                        v.to(device, dtype=amp_dtype, non_blocking=True)
                        if (native and v.is_floating_point())
                        else v.to(device, non_blocking=True)
                    )
                    for k, v in cur_obs_pin.items()
                }
                if use_cudagraphs:
                    torch.compiler.cudagraph_mark_step_begin()
                next_obs_no_mask = {k: next_obs_t[k] for k in AFT_OBS_KEYS}
                with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                    next_out = hero_eval_model(
                        **next_obs_no_mask,
                        action_mask=None,
                        mask_illegal=False,
                        return_aux=False,
                    )
                next_val_vecs_rel = (
                    _value_vec_from_heads(next_out["v_dec_win"], next_obs_t["active_seats"])
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
                next_ap = env.active_players()
                if prof_on:
                    if prof_sync:
                        torch.cuda.synchronize()
                    t_roll_boot_ms = (time.perf_counter() - ts0) * 1000.0

                # Deferred GPU evaluation of captured afterstates via compiled hero_eval_model.
                if prof_on:
                    ts0 = time.perf_counter()
                aft_idxs = np.flatnonzero(rb_has_after.reshape(batch_size))
                n_aft = int(aft_idxs.size)
                aft_eval_chunk = n_envs if use_static_compile or native else eval_chunk
                if n_aft > 0:
                    aft_obs_t = {
                        k: torch.from_numpy(
                            v.reshape((batch_size,) + v.shape[2:])[aft_idxs]
                        ).to(device, non_blocking=True)
                        for k, v in rb_after_obs.items()
                    }
                    if native:
                        aft_obs_t = {k: v.to(amp_dtype) if v.is_floating_point() else v
                                     for k, v in aft_obs_t.items()}
                    aft_vecs_parts: list[np.ndarray] = []
                    for a0 in range(0, n_aft, aft_eval_chunk):
                        a1 = min(n_aft, a0 + aft_eval_chunk)
                        n_real_a = a1 - a0
                        a_chunk_raw = {k: v[a0:a1] for k, v in aft_obs_t.items()}
                        a_chunk = (
                            _pad_obs_dict_to_size(a_chunk_raw, AFT_OBS_KEYS, aft_eval_chunk)
                            if use_static_compile
                            else a_chunk_raw
                        )
                        if use_cudagraphs:
                            torch.compiler.cudagraph_mark_step_begin()
                        with torch.amp.autocast(
                            device.type, enabled=amp_enabled, dtype=amp_dtype
                        ):
                            a_out = hero_eval_model(
                                **a_chunk, action_mask=None, mask_illegal=False, return_aux=False
                            )
                        aft_vecs_parts.append(
                            _value_vec_from_heads(
                                a_out["v_after_win"][:n_real_a], a_chunk_raw["active_seats"]
                            )
                            .cpu()
                            .numpy()
                            .astype(np.float32)
                        )
                    aft_vecs_rel = np.concatenate(aft_vecs_parts, axis=0)
                    aft_t_idx = aft_idxs // n_envs
                    aft_e_idx = aft_idxs % n_envs
                    rb_after_val[aft_t_idx, aft_e_idx] = aft_vecs_rel[:, 0]
                    rb_after_val_vec[aft_t_idx, aft_e_idx] = _rotate_batch_4(
                        aft_vecs_rel,
                        rb_after_seat[aft_t_idx, aft_e_idx],
                        rb_after_obs["active_seats"][aft_t_idx, aft_e_idx],
                        to_abs=True,
                    )
                else:
                    aft_obs_t = {}
                if prof_on:
                    if prof_sync:
                        torch.cuda.synchronize()
                    t_roll_after_ms = (time.perf_counter() - ts0) * 1000.0
                    t_rollout_total_ms = (time.perf_counter() - t_rollout_start) * 1000.0

            # Vectorized backward pass: Afterstate-GAE + full-vector TD(lambda) + terminal aux targets.
            if prof_on:
                ts0 = time.perf_counter()
            gae_out = compute_gae_and_targets(
                rb_active_seats=rb_obs["active_seats"],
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
                next_active_seats=cur_obs["active_seats"],
                gamma=cfg.gamma,
                gae_lambda=cfg.gae_lambda,
                lambda_refill=cfg.lambda_refill,
                lambda_round=cfg.lambda_round,
            )
            adv_np = gae_out["adv_np"]
            has_term_target = gae_out["has_term_target"]
            dec_win_targ = gae_out["dec_win_targ"]
            dec_score_targ = gae_out["dec_score_targ"]
            dec_cat_targ = gae_out["dec_cat_targ"]
            dec_cube_targ = gae_out["dec_cube_targ"]
            dec_turns_left = gae_out["dec_turns_left"]
            aft_win_targ = gae_out["aft_win_targ"]
            aft_score_targ = gae_out["aft_score_targ"]
            aft_has_term = gae_out["aft_has_term"]
            if prof_on:
                t_gae_cpu_ms = (time.perf_counter() - ts0) * 1000.0

            # Flatten rollout [T, N, ...] -> [B, ...]
            if prof_on:
                ts0 = time.perf_counter()
            flat_obs = {k: v.flatten(0, 1) for k, v in gpu_obs.items()} if gpu_rollout else {
                k: torch.from_numpy(v.reshape((batch_size,) + v.shape[2:])).to(
                    device, non_blocking=True
                )
                for k, v in rb_obs.items()
            }
            flat_actions = torch.from_numpy(rb_actions.reshape(batch_size)).to(
                device, non_blocking=True
            )
            flat_old_logp = torch.from_numpy(rb_logp.reshape(batch_size)).to(
                device, non_blocking=True
            )
            flat_adv = torch.from_numpy(adv_np.reshape(batch_size)).to(
                device, non_blocking=True
            )
            flat_hero_mask = torch.from_numpy(rb_hero_mask.reshape(batch_size)).to(
                device, non_blocking=True
            )
            flat_has_term = torch.from_numpy(has_term_target.reshape(batch_size)).to(
                device, non_blocking=True
            )
            flat_win_targ = torch.from_numpy(dec_win_targ.reshape(batch_size, 4)).to(
                device, non_blocking=True
            )
            flat_score_targ = torch.from_numpy(dec_score_targ.reshape(batch_size, 4)).to(
                device, non_blocking=True
            )
            flat_cat_targ = torch.from_numpy(dec_cat_targ.reshape(batch_size, 4, 9)).to(
                device, non_blocking=True
            )
            flat_cube_targ = torch.from_numpy(dec_cube_targ.reshape(batch_size, 4)).to(
                device, non_blocking=True
            )
            flat_turns_targ = torch.from_numpy(dec_turns_left.reshape(batch_size)).to(
                device, non_blocking=True
            )

            # Normalize advantages over hero_mask entries only.
            if flat_hero_mask.any():
                h_adv = flat_adv[flat_hero_mask]
                flat_adv = (flat_adv - h_adv.mean()) / (h_adv.std(unbiased=False) + 1e-8)

            # Upload afterstate targets (aft_obs_t is already resident on device).
            if n_aft > 0:
                aft_win_t = torch.from_numpy(
                    aft_win_targ.reshape(batch_size, 4)[aft_idxs]
                ).to(device, non_blocking=True)
                aft_score_t = torch.from_numpy(
                    aft_score_targ.reshape(batch_size, 4)[aft_idxs]
                ).to(device, non_blocking=True)
                aft_has_term_t = torch.from_numpy(
                    aft_has_term.reshape(batch_size)[aft_idxs]
                ).to(device, non_blocking=True)
            else:
                aft_win_t = torch.empty((0, 4), device=device)
                aft_score_t = torch.empty((0, 4), device=device)
                aft_has_term_t = torch.empty((0,), device=device, dtype=torch.bool)
            if prof_on:
                if prof_sync:
                    torch.cuda.synchronize()
                t_flatten_h2d_ms = (time.perf_counter() - ts0) * 1000.0

            # Precompute EMA (and optional frozen SL anchor) policy log_probs on hero rows.
            if prof_on:
                ts0 = time.perf_counter()
            eff_sl_kl = (
                compute_sl_kl_coef(
                    global_step, cfg.sl_kl_coef, cfg.sl_kl_decay_steps, cfg.sl_kl_floor
                )
                if has_sl_anchor
                else 0.0
            )
            sl_logp_all: torch.Tensor | None = None
            with torch.no_grad():
                hero_flat_idx = torch.nonzero(flat_hero_mask, as_tuple=False).squeeze(-1)
                if eval_exec_model is not None:
                    torch._foreach_copy_(eval_exec_params, ema_params_list)
                ema_logp_all = _eval_model_logp_chunks(
                    ema_eval_model,
                    flat_obs,
                    hero_flat_idx,
                    eval_chunk,
                    device=device,
                    batch_size=batch_size,
                    pad_to_static=use_static_compile,
                    amp_enabled=amp_enabled,
                    amp_dtype=amp_dtype,
                    use_cudagraphs=use_cudagraphs,
                )
                if eff_sl_kl > 0.0 and sl_anchor_params is not None and eval_exec_model is not None:
                    torch._foreach_copy_(eval_exec_params, sl_anchor_params)
                    sl_logp_all = _eval_model_logp_chunks(
                        ema_eval_model,
                        flat_obs,
                        hero_flat_idx,
                        eval_chunk,
                        device=device,
                        batch_size=batch_size,
                        pad_to_static=use_static_compile,
                        amp_enabled=amp_enabled,
                        amp_dtype=amp_dtype,
                        use_cudagraphs=use_cudagraphs,
                    )
            if prof_on:
                if prof_sync:
                    torch.cuda.synchronize()
                t_ema_precomp_ms = (time.perf_counter() - ts0) * 1000.0

            # Accumulate metrics on device until the update is complete.
            acc_pg = torch.zeros((), device=device)
            acc_vdec = torch.zeros((), device=device)
            acc_vaft = torch.zeros((), device=device)
            acc_pmf = torch.zeros((), device=device)
            acc_aux = torch.zeros((), device=device)
            acc_ent = torch.zeros((), device=device)
            acc_kl_ema = torch.zeros((), device=device)
            acc_kl_sl = torch.zeros((), device=device)
            acc_clip = torch.zeros((), device=device)
            n_mbs = 0

            if prof_on:
                t_ppo_start = time.perf_counter()
            train_model.train()
            for _epoch in range(cfg.update_epochs):
                perm = torch.randperm(batch_size, device=device)
                aft_perm = torch.randperm(n_aft, device=device) if n_aft > 0 else None
                aft_cursor = 0
                aft_mb_size = max(1, math.ceil(n_aft / max(1, math.ceil(batch_size / cfg.minibatch_size))))

                for s0 in range(0, batch_size, cfg.minibatch_size):
                    mb = perm[s0 : s0 + cfg.minibatch_size]
                    b_dec = int(mb.shape[0])
                    mb_obs = {k: v[mb] for k, v in flat_obs.items()}
                    mb_act = flat_actions[mb]
                    mb_old_lp = flat_old_logp[mb]
                    mb_adv = flat_adv[mb]
                    mb_hero = flat_hero_mask[mb]
                    mb_term = flat_has_term[mb]
                    mb_win = flat_win_targ[mb]
                    mb_score = flat_score_targ[mb]
                    mb_cat = flat_cat_targ[mb]
                    mb_cube = flat_cube_targ[mb]
                    mb_turns = flat_turns_targ[mb]
                    mb_ema_lp = ema_logp_all[mb]

                    has_aft_mb = n_aft > 0 and aft_perm is not None and aft_cursor < n_aft
                    if not native:
                        optimizer.zero_grad(set_to_none=True)
                    if use_cudagraphs:
                        torch.compiler.cudagraph_mark_step_begin()
                    if use_static_compile:
                        dec_slot = cfg.minibatch_size
                        if has_aft_mb:
                            assert aft_perm is not None
                            take = min(aft_mb_size, aft_slot)
                            a_idx = aft_perm[aft_cursor : aft_cursor + take]
                            aft_cursor += int(a_idx.shape[0])
                        else:
                            a_idx = None
                        comb_obs, n_real = _build_static_padded_comb_obs(
                            mb_obs, aft_obs_t, a_idx, dec_slot, aft_slot
                        )
                        with torch.amp.autocast(
                            device.type, enabled=amp_enabled, dtype=amp_dtype
                        ):
                            comb_out = train_model(
                                **comb_obs, action_mask=None, mask_illegal=False, return_aux=True
                            )
                        logits = comb_out["policy_logits"][:b_dec].to(torch.float32).masked_fill(
                            mb_obs["action_mask"] == 0, MASKED_LOGIT
                        )
                        v_dec_win = comb_out["v_dec_win"][:b_dec]
                        pmf_dec = comb_out["pmf_dec"][:b_dec]
                        aux_cat_pred = comb_out["aux_cat_scores"][:b_dec]
                        aux_cubes_pred = comb_out["aux_final_cubes"][:b_dec]
                        aux_turns_pred = comb_out["aux_turns_left"][:b_dec]
                        if n_real > 0 and a_idx is not None:
                            a_seats = aft_obs_t["active_seats"][a_idx]
                            a_valid = torch.ones((n_real,), device=device, dtype=torch.bool)
                            v_aft_loss = masked_value_loss(
                                comb_out["v_after_win"][dec_slot : dec_slot + n_real],
                                aft_win_t[a_idx],
                                a_seats,
                                aft_score_t[a_idx],
                                a_valid,
                            )
                            pmf_aft_loss = masked_pmf_loss(
                                comb_out["pmf_after"][dec_slot : dec_slot + n_real],
                                aft_score_t[a_idx],
                                a_seats,
                                aft_has_term_t[a_idx],
                            )
                        else:
                            v_aft_loss = torch.zeros((), device=device)
                            pmf_aft_loss = torch.zeros((), device=device)
                    elif has_aft_mb:
                        assert aft_perm is not None
                        a_idx = aft_perm[aft_cursor : aft_cursor + aft_mb_size]
                        aft_cursor += aft_mb_size
                        a_seats = aft_obs_t["active_seats"][a_idx]
                        comb_obs = {
                            k: torch.cat([mb_obs[k], aft_obs_t[k][a_idx]], dim=0)
                            for k in AFT_OBS_KEYS
                        }
                        with torch.amp.autocast(
                            device.type, enabled=amp_enabled, dtype=amp_dtype
                        ):
                            comb_out = train_model(
                                **comb_obs, action_mask=None, mask_illegal=False, return_aux=True
                            )
                        logits = comb_out["policy_logits"][:b_dec].to(torch.float32).masked_fill(
                            mb_obs["action_mask"] == 0, MASKED_LOGIT
                        )
                        v_dec_win = comb_out["v_dec_win"][:b_dec]
                        pmf_dec = comb_out["pmf_dec"][:b_dec]
                        aux_cat_pred = comb_out["aux_cat_scores"][:b_dec]
                        aux_cubes_pred = comb_out["aux_final_cubes"][:b_dec]
                        aux_turns_pred = comb_out["aux_turns_left"][:b_dec]

                        a_valid = torch.ones((a_idx.shape[0],), device=device, dtype=torch.bool)
                        v_aft_loss = masked_value_loss(
                            comb_out["v_after_win"][b_dec:],
                            aft_win_t[a_idx],
                            a_seats,
                            aft_score_t[a_idx],
                            a_valid,
                        )
                        pmf_aft_loss = masked_pmf_loss(
                            comb_out["pmf_after"][b_dec:],
                            aft_score_t[a_idx],
                            a_seats,
                            aft_has_term_t[a_idx],
                        )
                    else:
                        mb_obs_no_mask = {k: mb_obs[k] for k in AFT_OBS_KEYS}
                        with torch.amp.autocast(
                            device.type, enabled=amp_enabled, dtype=amp_dtype
                        ):
                            out = train_model(
                                **mb_obs_no_mask,
                                action_mask=None,
                                mask_illegal=False,
                                return_aux=True,
                            )
                        logits = out["policy_logits"].to(torch.float32).masked_fill(
                            mb_obs["action_mask"] == 0, MASKED_LOGIT
                        )
                        v_dec_win = out["v_dec_win"]
                        pmf_dec = out["pmf_dec"]
                        aux_cat_pred = out["aux_cat_scores"]
                        aux_cubes_pred = out["aux_final_cubes"]
                        aux_turns_pred = out["aux_turns_left"]
                        v_aft_loss = torch.zeros((), device=device)
                        pmf_aft_loss = torch.zeros((), device=device)

                    log_p = F.log_softmax(logits, dim=-1)
                    probs = log_p.exp()
                    new_lp = log_p.gather(1, mb_act.unsqueeze(-1)).squeeze(-1)

                    pg_loss, clipfrac, _ = compute_masked_ppo_policy_loss(
                        new_lp, mb_old_lp, mb_adv, mb_hero, clip_coef=cfg.clip_coef
                    )

                    # Entropy + round-aware floor hinge on hero rows with >= 2 legal actions.
                    legal_cnt = mb_obs["action_mask"].sum(dim=-1)
                    ent_mask = mb_hero & (legal_cnt >= 2)
                    ent_f = ent_mask.to(torch.float32)
                    ent_denom = ent_f.sum().clamp_min(1.0)
                    mask_valid = mb_obs["action_mask"] != 0
                    safe_lp = torch.where(mask_valid, log_p, torch.zeros_like(log_p))
                    entropy = -(probs * safe_lp).sum(dim=-1)
                    mean_ent = (entropy * ent_f).sum() / ent_denom

                    is_early = mb_obs["global_feats"][:, GLOB_ROUND_NORM_IDX] <= 0.2501
                    target_floor = torch.where(
                        is_early,
                        torch.full_like(entropy, cfg.ent_floor_early),
                        torch.full_like(entropy, cfg.ent_floor_late),
                    )
                    ent_hinge = (F.relu(target_floor - entropy) * ent_f).sum() / ent_denom

                    # KL-to-EMA policy anchor over legal actions on hero rows.
                    safe_ema_lp = torch.where(mask_valid, mb_ema_lp, torch.zeros_like(mb_ema_lp))
                    kl_per_row = (probs * (safe_lp - safe_ema_lp)).sum(dim=-1).clamp_min(0.0)
                    hero_f = mb_hero.to(torch.float32)
                    hero_denom = hero_f.sum().clamp_min(1.0)
                    kl_ema = (kl_per_row * hero_f).sum() / hero_denom

                    # Optional decaying fixed-SL KL anchor over legal actions on hero rows.
                    if eff_sl_kl > 0.0 and sl_logp_all is not None:
                        mb_sl_lp = sl_logp_all[mb]
                        safe_sl_lp = torch.where(mask_valid, mb_sl_lp, torch.zeros_like(mb_sl_lp))
                        kl_sl_per_row = (probs * (safe_lp - safe_sl_lp)).sum(dim=-1).clamp_min(0.0)
                        kl_sl = (kl_sl_per_row * hero_f).sum() / hero_denom
                    else:
                        kl_sl = torch.zeros((), device=device)

                    # Decision value (100% of rows via TD-lambda) + Score-PMF (terminal-labeled rows).
                    all_valid = torch.ones((b_dec,), device=device, dtype=torch.bool)
                    v_dec_loss = masked_value_loss(
                        v_dec_win, mb_win, mb_obs["active_seats"], mb_score, all_valid
                    )
                    pmf_dec_loss = masked_pmf_loss(
                        pmf_dec, mb_score, mb_obs["active_seats"], mb_term
                    )

                    # Branchless KataGo-style auxiliary losses on terminal-labeled rows.
                    seat_idx = _seat_idx_tensor(device)
                    seat_ok = (seat_idx < mb_obs["active_seats"].long().unsqueeze(1)) & mb_term.unsqueeze(1)
                    seat_w = seat_ok.to(torch.float32)
                    seat_denom = seat_w.sum().clamp_min(1.0)

                    cat_err = (aux_cat_pred.to(torch.float32) - mb_cat / 50.0).pow(2).mean(dim=-1)
                    aux_cat_loss = (cat_err * seat_w).sum() / seat_denom

                    cube_err = (aux_cubes_pred.to(torch.float32) - mb_cube / 20.0).pow(2)
                    aux_cube_loss = (cube_err * seat_w).sum() / seat_denom

                    term_f = mb_term.to(torch.float32)
                    turns_err = (aux_turns_pred.to(torch.float32) - mb_turns / 40.0).pow(2)
                    aux_turns_loss = (turns_err * term_f).sum() / term_f.sum().clamp_min(1.0)

                    aux_total = (
                        cfg.aux_cat_coef * aux_cat_loss
                        + cfg.aux_cubes_coef * aux_cube_loss
                        + cfg.aux_turns_coef * aux_turns_loss
                    )
                    pmf_total = pmf_dec_loss + pmf_aft_loss

                    loss = (
                        pg_loss
                        - cfg.ent_coef * mean_ent
                        + cfg.ent_floor_coef * ent_hinge
                        + cfg.vf_dec_coef * v_dec_loss
                        + cfg.vf_after_coef * v_aft_loss
                        + cfg.pmf_coef * pmf_total
                        + aux_total
                        + cfg.beta_kl * kl_ema
                        + eff_sl_kl * kl_sl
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

                    with torch.no_grad():
                        acc_pg += pg_loss.detach()
                        acc_vdec += v_dec_loss.detach()
                        acc_vaft += v_aft_loss.detach()
                        acc_pmf += pmf_total.detach()
                        acc_aux += aux_total.detach()
                        acc_ent += mean_ent.detach()
                        acc_kl_ema += kl_ema.detach()
                        acc_kl_sl += kl_sl.detach()
                        acc_clip += clipfrac.detach()
                        n_mbs += 1

                # Overflow guard: never silently drop trailing afterstates if n_aft > aft_slot * num_mbs.
                if use_static_compile and n_aft > 0 and aft_perm is not None and aft_cursor < n_aft:
                    dec_slot = cfg.minibatch_size
                    dummy_dec_obs = {k: flat_obs[k][: min(batch_size, dec_slot)] for k in AFT_OBS_KEYS}
                    while aft_cursor < n_aft:
                        a_idx = aft_perm[aft_cursor : aft_cursor + aft_slot]
                        aft_cursor += int(a_idx.shape[0])
                        comb_obs, n_real = _build_static_padded_comb_obs(
                            dummy_dec_obs, aft_obs_t, a_idx, dec_slot, aft_slot
                        )
                        optimizer.zero_grad(set_to_none=True)
                        if use_cudagraphs:
                            torch.compiler.cudagraph_mark_step_begin()
                        with torch.amp.autocast(
                            device.type, enabled=amp_enabled, dtype=amp_dtype
                        ):
                            comb_out = train_model(
                                **comb_obs, action_mask=None, mask_illegal=False, return_aux=True
                            )
                        a_seats = aft_obs_t["active_seats"][a_idx]
                        a_valid = torch.ones((n_real,), device=device, dtype=torch.bool)
                        v_aft_ov = masked_value_loss(
                            comb_out["v_after_win"][dec_slot : dec_slot + n_real],
                            aft_win_t[a_idx],
                            a_seats,
                            aft_score_t[a_idx],
                            a_valid,
                        )
                        pmf_aft_ov = masked_pmf_loss(
                            comb_out["pmf_after"][dec_slot : dec_slot + n_real],
                            aft_score_t[a_idx],
                            a_seats,
                            aft_has_term_t[a_idx],
                        )
                        ov_loss = cfg.vf_after_coef * v_aft_ov + cfg.pmf_coef * pmf_aft_ov
                        if native:
                            native.step(ov_loss, cfg.max_grad_norm)
                        elif use_scaler:
                            scaler.scale(ov_loss).backward()
                            scaler.unscale_(optimizer)
                            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            ov_loss.backward()
                            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                            optimizer.step()
            if prof_on:
                if prof_sync:
                    torch.cuda.synchronize()
                t_ppo_update_ms = (time.perf_counter() - t_ppo_start) * 1000.0

            # Fused multi-tensor EMA update once per PPO update.
            if prof_on:
                ts0 = time.perf_counter()
            with torch.no_grad():
                d = cfg.ema_decay
                torch._foreach_mul_(ema_params_list, d)
                torch._foreach_add_(ema_params_list, model_params_list, alpha=1.0 - d)
            if prof_on:
                if prof_sync:
                    torch.cuda.synchronize()
                t_ema_update_ms = (time.perf_counter() - ts0) * 1000.0
                t_pure_train_ms = (time.perf_counter() - t_upd_start) * 1000.0
                prof_row = {
                    "update": update_idx,
                    "session_update": session_update_idx,
                    "global_step": global_step + batch_size,
                    "batch_size": batch_size,
                    "n_envs": n_envs,
                    "t_steps": t_steps,
                    "minibatch_size": cfg.minibatch_size,
                    "n_aft": n_aft,
                    "amp_dtype": str(amp_dtype),
                    "compile": use_static_compile,
                    "compile_mode": cfg.compile_mode,
                    "cuda_synced": bool(prof_sync),
                    "t_rollout_total_ms": round(t_rollout_total_ms, 3),
                    "t_rollout_hero_fwd_ms": round(t_roll_hero_ms, 3),
                    "t_rollout_pfsp_opp_ms": round(t_roll_pfsp_ms, 3),
                    "t_rollout_greedy_cpu_ms": round(t_roll_greedy_ms, 3),
                    "t_rollout_env_step_ms": round(t_roll_env_ms, 3),
                    "t_rollout_afterstate_ms": round(t_roll_after_ms, 3),
                    "t_rollout_bootstrap_ms": round(t_roll_boot_ms, 3),
                    "t_gae_cpu_ms": round(t_gae_cpu_ms, 3),
                    "t_flatten_h2d_ms": round(t_flatten_h2d_ms, 3),
                    "t_ema_precomp_ms": round(t_ema_precomp_ms, 3),
                    "t_ppo_update_ms": round(t_ppo_update_ms, 3),
                    "t_ema_update_ms": round(t_ema_update_ms, 3),
                    "t_pure_train_ms": round(t_pure_train_ms, 3),
                    "sps_pure_train": round(batch_size / max(1e-6, t_pure_train_ms / 1000.0), 1),
                    "gpu_mem_peak_mb": (
                        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
                        if is_cuda
                        else 0.0
                    ),
                }
                with perf_profile_path.open("a", encoding="utf-8") as pf:
                    pf.write(json.dumps(prof_row) + "\n")

            global_step += batch_size
            inv_mb = 1.0 / max(1, n_mbs)
            # Single device->host sync per PPO update.
            stats = torch.stack(
                [
                    acc_pg * inv_mb,
                    acc_vdec * inv_mb,
                    acc_vaft * inv_mb,
                    acc_pmf * inv_mb,
                    acc_aux * inv_mb,
                    acc_ent * inv_mb,
                    acc_kl_ema * inv_mb,
                    acc_clip * inv_mb,
                    acc_kl_sl * inv_mb,
                ]
            ).cpu().tolist()

            if cfg.pfsp and (update_idx % cfg.snapshot_interval == 0):
                pool.add_snapshot(update_idx, model)
                pool_dirty = True

            elapsed = max(1e-6, time.monotonic() - t_start)
            session_steps = max(0, global_step - start_global_step)
            row: dict[str, Any] = {
                "update": update_idx,
                "global_step": global_step,
                "lr": lr_now,
                "sps": session_steps / elapsed,
                "pg_loss": stats[0],
                "v_dec_loss": stats[1],
                "v_after_loss": stats[2],
                "pmf_loss": stats[3],
                "aux_loss": stats[4],
                "entropy": stats[5],
                "kl_ema": stats[6],
                "clipfrac": stats[7],
                "episodes_finished": episodes_finished,
                "mean_ep_score": ep_scores_sum / max(1, episodes_finished),
            }
            if has_sl_anchor:
                row["kl_sl"] = stats[8]
                row["eff_sl_kl_coef"] = float(eff_sl_kl)

            if not _weights_are_finite(model) or not _weights_are_finite(ema_model):
                final_status = "failed_nonfinite"
                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(row) + "\n")
                last_metrics = row
                _write_run_state("failed_nonfinite", error="non-finite model parameters detected")
                print(
                    f"[abort step={global_step}] non-finite parameters detected; preserving previous checkpoint.",
                    flush=True,
                )
                break

            if cfg.milestone_interval_steps > 0 and next_milestone_step > 0:
                while global_step >= next_milestone_step:
                    m_name = _format_milestone_name(next_milestone_step)
                    m_path = out_dir / "milestones" / m_name
                    _atomic_export_hrm1(model, m_path)
                    saved_milestones.append(str(m_path))
                    print(
                        f"[milestone step={global_step}] saved milestones/{m_name}",
                        flush=True,
                    )
                    next_milestone_step += cfg.milestone_interval_steps

            stopping_now = stop_requested or _wall_limit_hit()
            if (
                cfg.best_after_cooldown
                and cooldown_start is not None
                and not best_metric_reset_for_cooldown
                and global_step >= cooldown_start
            ):
                prev_best = best_metric
                best_metric_reset_for_cooldown = True
                if best_hrm1.exists():
                    pre_cool_path = out_dir / "best_pre_cooldown.hrm1"
                    tmp_pre = pre_cool_path.with_suffix(".hrm1.tmp")
                    shutil.copy2(best_hrm1, tmp_pre)
                    os.replace(tmp_pre, pre_cool_path)
                best_metric = None
                print(
                    f"[cooldown step={global_step}] entered WSD cooldown (start={cooldown_start}); "
                    f"reset best_metric (prev={prev_best}) so best.hrm1 selects from post-cooldown checkpoints.",
                    flush=True,
                )
            did_eval = False
            if (
                not stopping_now
                and cfg.eval_interval > 0
                and (update_idx % cfg.eval_interval == 0 or global_step >= cfg.total_steps)
            ):
                did_eval = True
                try:
                    _atomic_export_hrm1(model, latest_hrm1)
                    has_saved_hrm1 = True
                    hrm1_bytes = latest_hrm1.read_bytes()
                    vs_rand = hp.rust_arena_eval(
                        hero_spec="nn:bytes",
                        opp_spec="random",
                        config_name=cfg.eval_config,
                        num_seeds=cfg.eval_seeds,
                        base_seed=cfg.seed + 100,
                        hero_weights_bytes=hrm1_bytes,
                    )
                    vs_greedy = hp.rust_arena_eval(
                        hero_spec="nn:bytes",
                        opp_spec="greedy",
                        config_name=cfg.eval_config,
                        num_seeds=cfg.eval_seeds,
                        base_seed=cfg.seed + 200,
                        hero_weights_bytes=hrm1_bytes,
                    )
                    row["arena_vs_random_wr"] = vs_rand["hero_win_rate"]
                    row["arena_vs_random_score"] = vs_rand["hero_mean_score"]
                    row["arena_vs_greedy_wr"] = vs_greedy["hero_win_rate"]
                    row["arena_vs_greedy_score"] = vs_greedy["hero_mean_score"]
                    eval_parts = [
                        f"rand_wr={row['arena_vs_random_wr']:.3f} ({row['arena_vs_random_score']:.1f})",
                        f"greedy_wr={row['arena_vs_greedy_wr']:.3f} ({row['arena_vs_greedy_score']:.1f})",
                    ]
                    if human_paths and not (stop_requested or _wall_limit_hit()):
                        he = hp.rust_eval_human_replays(human_paths, hrm1_bytes)
                        row["human_top1"] = he["top1"]
                        row["human_nll"] = he["mean_nll"]
                        row["human_v_dec_brier"] = he["v_dec_brier"]
                        eval_parts.append(
                            f"human_top1={row['human_top1']:.3f} human_nll={row['human_nll']:.3f}"
                        )
                    cand_metric = float(row["arena_vs_greedy_wr"]) + 1e-4 * float(
                        row["arena_vs_greedy_score"]
                    )
                    if best_metric is None or cand_metric > best_metric:
                        best_metric = cand_metric
                        _atomic_export_hrm1(model, best_hrm1)
                        has_saved_best = True
                    print(
                        f"[eval step={global_step}] " + " ".join(eval_parts),
                        flush=True,
                    )
                except Exception as exc:
                    row["eval_error"] = str(exc)
                    print(
                        f"[eval step={global_step}] eval_error={exc}",
                        flush=True,
                    )

            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(row) + "\n")
            last_metrics = row

            if update_idx == 1 or update_idx % 5 == 0 or global_step >= cfg.total_steps:
                sl_msg = (
                    f" kl_sl={row['kl_sl']:.4f} sl_w={eff_sl_kl:.4f}"
                    if has_sl_anchor
                    else ""
                )
                print(
                    f"[upd {update_idx}/{total_updates} step={global_step}] "
                    f"sps={row['sps']:.0f} lr={row['lr']:.2e} pg={row['pg_loss']:.4f} "
                    f"vd={row['v_dec_loss']:.4f} va={row['v_after_loss']:.4f} "
                    f"pmf={row['pmf_loss']:.4f} ent={row['entropy']:.3f} kl={row['kl_ema']:.4f}"
                    f"{sl_msg}",
                    flush=True,
                )

            if stop_requested:
                final_status = stop_reason or "sigterm_clean"
                break
            if _wall_limit_hit():
                final_status = "wall_limit_clean"
                break

            due_time_save = (
                cfg.save_interval_sec > 0
                and (time.monotonic() - last_save_time) >= cfg.save_interval_sec
            )
            if did_eval or due_time_save:
                if not _save_checkpoint("running"):
                    final_status = "failed_nonfinite"
                    break

        if final_status != "failed_nonfinite":
            if not _save_checkpoint(final_status, force_pfsp=True, export_hrm1=True):
                final_status = "failed_nonfinite"
    except Exception as exc:
        _write_run_state("failed_error", error=str(exc))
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
        "global_step": global_step,
        "update_idx": update_idx,
        "latest_pt": str(latest_pt),
        "latest_hrm1": str(latest_hrm1),
        "pfsp_pool_pt": str(pfsp_pool_pt) if cfg.pfsp else "",
        "best_hrm1": str(best_hrm1) if has_saved_best else "",
        "run_state_path": str(run_state_path),
        "metrics_path": str(metrics_path),
        "milestones": saved_milestones,
        "last_metrics": last_metrics,
    }


def parse_args(argv: list[str] | None = None) -> TrainConfig:
    p = argparse.ArgumentParser(description="Maskable PPO + Afterstate-GAE + PFSP trainer for Harmonies.")
    p.add_argument("--preset", choices=["base", "medium", "large", "xlarge"], default="base")
    p.add_argument("--device", default="auto")
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fast-kernels", action=argparse.BooleanOptionalAction)
    p.add_argument("--compile", action="store_true", default=False)
    p.add_argument(
        "--compile-mode",
        choices=["default", "reduce-overhead", "max-autotune-no-cudagraphs"],
        default="default",
    )
    p.add_argument("--profile-perf", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--num-steps", type=int, default=64)
    p.add_argument("--total-steps", type=int, default=1_000_000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup-frac", type=float, default=0.03)
    p.add_argument("--decay-mode", choices=["hold", "cooldown"], default="hold")
    p.add_argument("--cooldown-steps", type=int, default=0)
    p.add_argument("--min-lr-frac", type=float, default=0.05)
    p.add_argument("--best-after-cooldown", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--lambda-refill", type=float, default=0.65)
    p.add_argument("--lambda-round", type=float, default=0.85)
    p.add_argument("--sl-anchor-checkpoint", default="")
    p.add_argument("--sl-kl-coef", type=float, default=0.0)
    p.add_argument("--sl-kl-floor", type=float, default=0.0)
    p.add_argument("--sl-kl-decay-steps", type=int, default=20_000_000)
    p.add_argument("--update-epochs", type=int, default=3)
    p.add_argument("--minibatch-size", type=int, default=512)
    p.add_argument("--pfsp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--pfsp-active-k", type=int, default=4)
    p.add_argument("--snapshot-interval", type=int, default=10)
    p.add_argument("--eval-interval", type=int, default=25)
    p.add_argument("--eval-seeds", type=int, default=20)
    p.add_argument("--eval-config", default="2p-arena")
    p.add_argument("--human-eval-dir", default="")
    p.add_argument("--human-eval-splits", default="")
    p.add_argument("--human-eval-split", default="heldout_test")
    p.add_argument("--out-dir", default=".scratch/ppo_runs/default")
    p.add_argument("--resume", default="")
    p.add_argument("--init-checkpoint", default="")
    p.add_argument("--save-interval-sec", type=float, default=900.0)
    p.add_argument("--milestone-interval-steps", type=int, default=10_000_000)
    p.add_argument("--max-wall-sec", type=float, default=0.0)
    p.add_argument("--mode-mix-json", default="")
    a = p.parse_args(argv)
    cfg = TrainConfig(
        preset=a.preset,
        device=a.device,
        amp=a.amp,
        fast_kernels=a.fast_kernels,
        compile=a.compile,
        compile_mode=a.compile_mode,
        profile_perf=a.profile_perf,
        seed=a.seed,
        num_envs=a.num_envs,
        num_steps=a.num_steps,
        total_steps=a.total_steps,
        lr=a.lr,
        warmup_frac=a.warmup_frac,
        decay_mode=a.decay_mode,
        cooldown_steps=a.cooldown_steps,
        min_lr_frac=a.min_lr_frac,
        best_after_cooldown=a.best_after_cooldown,
        lambda_refill=a.lambda_refill,
        lambda_round=a.lambda_round,
        sl_anchor_checkpoint=a.sl_anchor_checkpoint,
        sl_kl_coef=a.sl_kl_coef,
        sl_kl_floor=a.sl_kl_floor,
        sl_kl_decay_steps=a.sl_kl_decay_steps,
        update_epochs=a.update_epochs,
        minibatch_size=a.minibatch_size,
        pfsp=a.pfsp,
        pfsp_active_k=a.pfsp_active_k,
        snapshot_interval=a.snapshot_interval,
        eval_interval=a.eval_interval,
        eval_seeds=a.eval_seeds,
        eval_config=a.eval_config,
        human_eval_dir=a.human_eval_dir,
        human_eval_splits=a.human_eval_splits,
        human_eval_split=a.human_eval_split,
        out_dir=a.out_dir,
        resume=a.resume,
        init_checkpoint=a.init_checkpoint,
        save_interval_sec=a.save_interval_sec,
        milestone_interval_steps=a.milestone_interval_steps,
        max_wall_sec=a.max_wall_sec,
    )
    if a.mode_mix_json:
        cfg.mode_mix = _parse_mode_mix_json(a.mode_mix_json)
    return cfg


if __name__ == "__main__":
    train_ppo(parse_args())
