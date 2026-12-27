from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import harmonies_py as hp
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


def hl_gauss_targets(
    values: torch.Tensor,
    num_bins: int = SCORE_PMF_BINS,
    vmin: float = SCORE_PMF_MIN,
    vmax: float = SCORE_PMF_MAX,
    sigma: float = 7.5,
) -> torch.Tensor:
    """Computes normalized HL-Gauss categorical target distributions over `num_bins` bins."""
    step = (vmax - vmin) / max(num_bins - 1, 1)
    edges = torch.linspace(
        vmin - 0.5 * step,
        vmax + 0.5 * step,
        num_bins + 1,
        device=values.device,
        dtype=torch.float32,
    )
    v = values.to(torch.float32).clamp(vmin, vmax).unsqueeze(-1)
    denom = math.sqrt(2.0) * sigma
    cdf = 0.5 * (1.0 + torch.erf((edges - v) / denom))
    probs = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(1e-12)
    return probs / probs.sum(dim=-1, keepdim=True)


def compute_wsd_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    warmup_frac: float = 0.03,
    decay_mode: str = "hold",
    min_lr_frac: float = 0.05,
) -> float:
    """Warmup-Stable-Decay learning rate schedule."""
    total = max(1, int(total_steps))
    s = max(0, min(int(step), total))
    warmup_steps = max(1, int(round(total * warmup_frac)))
    if s < warmup_steps:
        return base_lr * ((s + 1) / warmup_steps)
    if decay_mode == "hold":
        return base_lr
    if decay_mode == "cooldown":
        progress = (s - warmup_steps) / max(1, total - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return base_lr * (min_lr_frac + (1.0 - min_lr_frac) * cosine)
    raise ValueError(f"unknown decay_mode '{decay_mode}' (expected 'hold' or 'cooldown')")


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
    """Multiplayer masked softmax CE for 2P-4P + smooth-L1 for 1P Solo."""
    vm = valid_mask.to(torch.bool)
    if not vm.any():
        return torch.zeros((), device=v_logits.device, dtype=torch.float32)

    seats = active_seats.long()
    is_mp = vm & (seats >= 2)
    is_solo = vm & (seats == 1)

    total = torch.zeros((), device=v_logits.device, dtype=torch.float32)
    count = torch.zeros((), device=v_logits.device, dtype=torch.float32)

    if is_mp.any():
        idx = torch.arange(4, device=v_logits.device).unsqueeze(0)
        seat_ok = idx < seats.unsqueeze(1)
        masked_l = v_logits.to(torch.float32).masked_fill(~seat_ok, MASKED_LOGIT)
        log_p = F.log_softmax(masked_l, dim=-1)
        t_mp = targets.to(torch.float32) * seat_ok.to(torch.float32)
        ce = -(t_mp * log_p).sum(dim=-1)
        mp_f = is_mp.to(torch.float32)
        total = total + (ce * mp_f).sum()
        count = count + mp_f.sum()

    if is_solo.any():
        pred = v_logits[:, 0].to(torch.float32)
        targ = targets[:, 0].to(torch.float32)
        sl1 = F.smooth_l1_loss(pred, targ, reduction="none")
        solo_f = is_solo.to(torch.float32)
        total = total + (sl1 * solo_f).sum()
        count = count + solo_f.sum()

    return total / count.clamp_min(1.0)


def masked_pmf_loss(
    pmf_logits: torch.Tensor,
    final_scores: torch.Tensor,
    active_seats: torch.Tensor,
    valid_mask: torch.Tensor,
    sigma: float = 7.5,
) -> torch.Tensor:
    """40-bin HL-Gauss cross-entropy over active player seats."""
    vm = valid_mask.to(torch.bool)
    if not vm.any():
        return torch.zeros((), device=pmf_logits.device, dtype=torch.float32)
    idx = torch.arange(4, device=pmf_logits.device).unsqueeze(0)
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
    if torch.cuda.is_bf16_supported():
        return (True, torch.bfloat16, False)
    return (True, torch.float16, True)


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


@dataclass
class TrainConfig:
    preset: str = "base"
    device: str = "auto"
    amp: bool = True
    compile: bool = False
    seed: int = 42
    num_envs: int = 256
    num_steps: int = 64
    total_steps: int = 1_000_000
    lr: float = 3e-4
    warmup_frac: float = 0.03
    decay_mode: str = "hold"
    min_lr_frac: float = 0.05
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
    out_dir: str = ".scratch/ppo_runs/default"
    resume: str = ""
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


def _value_vec_from_heads(
    v_logits: torch.Tensor, active_seats: torch.Tensor
) -> torch.Tensor:
    """Returns player-relative value vectors `[B, 4]` (win probs for 2P-4P, raw scalar in col 0 for 1P)."""
    seats = active_seats.long()
    idx = torch.arange(4, device=v_logits.device).unsqueeze(0)
    seat_ok = idx < seats.unsqueeze(1)
    probs = F.softmax(v_logits.to(torch.float32).masked_fill(~seat_ok, MASKED_LOGIT), dim=-1)
    probs = probs * seat_ok.to(torch.float32)
    solo_vec = torch.zeros_like(probs)
    solo_vec[:, 0] = v_logits[:, 0].to(torch.float32)
    return torch.where((seats >= 2).unsqueeze(1), probs, solo_vec)


def _scalar_value_from_heads(
    v_logits: torch.Tensor, active_seats: torch.Tensor
) -> torch.Tensor:
    """Extracts hero scalar value from `v_dec_win` or `v_after_win` (prob for 2P-4P, raw for 1P)."""
    return _value_vec_from_heads(v_logits, active_seats)[:, 0]


def train_ppo(cfg: TrainConfig) -> dict[str, Any]:
    t_start = time.monotonic()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    py_rng = random.Random(cfg.seed)

    device = _select_device(cfg.device)
    amp_enabled, amp_dtype, use_scaler = _select_amp_dtype(device, cfg.amp)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    model = HarmoniesNet(cfg.preset).to(device)
    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    active_k = max(1, int(cfg.pfsp_active_k))
    opp_models: list[HarmoniesNet] = []
    if cfg.pfsp:
        for _ in range(active_k):
            om = HarmoniesNet(cfg.preset).to(device)
            om.eval()
            for p in om.parameters():
                p.requires_grad_(False)
            opp_models.append(om)
    active_opp_meta: list[tuple[str, str]] = []  # slot -> (tier, entry_name)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    global_step = 0
    update_idx = 0
    if cfg.resume:
        ckpt = torch.load(cfg.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt.get("ema_model", ckpt["model"]))
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        global_step = int(ckpt.get("global_step", 0))
        update_idx = int(ckpt.get("update_idx", 0))

    train_model: nn.Module = model
    if cfg.compile and device.type == "cuda":
        train_model = torch.compile(model)

    env = hp.HarmoniesVecEnv(
        num_envs=cfg.num_envs,
        seed=cfg.seed,
        mode_mix=cfg.mode_mix,
        use_canonical_mask=True,
        auto_step_forced=True,
    )
    n_envs = cfg.num_envs
    t_steps = cfg.num_steps
    batch_size = n_envs * t_steps
    total_updates = max(1, math.ceil(cfg.total_steps / batch_size))

    pool = PfspPool()
    if cfg.pfsp:
        pool.add_snapshot(0, model)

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

    def _assign_env_opponent(env_i: int, num_p: int) -> None:
        if not cfg.pfsp or num_p < 2:
            env_tiers[env_i] = "mirror"
            env_opp_slots[env_i] = -1
            env_hero_seats[env_i] = 0
            return
        t_name, _ = pool.sample_tier(py_rng)
        if t_name in ("recent", "anchor") and active_opp_meta:
            matching = [s for s, (tr, _) in enumerate(active_opp_meta) if tr == t_name]
            slot = py_rng.choice(matching) if matching else py_rng.randrange(len(active_opp_meta))
            env_tiers[env_i] = active_opp_meta[slot][0]
            env_opp_slots[env_i] = slot
            env_hero_seats[env_i] = py_rng.randrange(num_p)
        elif t_name == "greedy":
            env_tiers[env_i] = "greedy"
            env_opp_slots[env_i] = -1
            env_hero_seats[env_i] = py_rng.randrange(num_p)
        else:
            env_tiers[env_i] = "mirror"
            env_opp_slots[env_i] = -1
            env_hero_seats[env_i] = 0

    _refresh_resident_opponents()
    env_tiers: list[str] = ["mirror"] * n_envs
    env_opp_slots: list[int] = [-1] * n_envs
    env_hero_seats = np.zeros(n_envs, dtype=np.int32)
    env_np = env.env_num_players()
    for i in range(n_envs):
        _assign_env_opponent(i, int(env_np[i]))

    cur_obs = _alloc_obs_np(n_envs)
    step_buf = _alloc_step_np(n_envs)
    env.encode_into(**cur_obs)

    # Pre-allocate rollout storage on CPU (contiguous numpy arrays).
    rb_obs = {
        k: np.zeros((t_steps,) + v.shape, dtype=v.dtype) for k, v in cur_obs.items()
    }
    rb_actions = np.zeros((t_steps, n_envs), dtype=np.int64)
    rb_logp = np.zeros((t_steps, n_envs), dtype=np.float32)
    rb_val = np.zeros((t_steps, n_envs), dtype=np.float32)
    rb_val_vec = np.zeros((t_steps, n_envs, 4), dtype=np.float32)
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

    last_metrics: dict[str, Any] = {}
    human_paths: list[str] = []
    if cfg.human_eval_dir and Path(cfg.human_eval_dir).exists():
        human_paths = sorted(
            str(p)
            for p in Path(cfg.human_eval_dir).glob("*.json")
            if not p.name.startswith("_")
        )

    while global_step < cfg.total_steps:
        if cfg.max_wall_sec > 0 and (time.monotonic() - t_start) >= cfg.max_wall_sec:
            break

        update_idx += 1
        lr_now = compute_wsd_lr(
            global_step,
            cfg.total_steps,
            cfg.lr,
            warmup_frac=cfg.warmup_frac,
            decay_mode=cfg.decay_mode,
            min_lr_frac=cfg.min_lr_frac,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        model.eval()
        if cfg.pfsp and update_idx > 1:
            _refresh_resident_opponents()
        episodes_finished = 0
        ep_scores_sum = 0.0

        with torch.no_grad():
            for t in range(t_steps):
                ap = env.active_players()
                for k, v in cur_obs.items():
                    rb_obs[k][t] = v
                rb_active_player[t] = ap

                hero_mask_t = np.zeros(n_envs, dtype=np.bool_)
                greedy_idxs: list[int] = []
                opp_groups: dict[int, list[int]] = {}
                for i in range(n_envs):
                    tier = env_tiers[i]
                    if tier == "mirror" or int(ap[i]) == int(env_hero_seats[i]):
                        hero_mask_t[i] = True
                    elif tier == "greedy":
                        greedy_idxs.append(i)
                    else:
                        slot = env_opp_slots[i]
                        if 0 <= slot < len(active_opp_meta):
                            opp_groups.setdefault(slot, []).append(i)
                        else:
                            hero_mask_t[i] = True

                rb_hero_mask[t] = hero_mask_t

                obs_t = _obs_np_to_torch(cur_obs, device)
                with torch.amp.autocast(
                    device.type, enabled=amp_enabled, dtype=amp_dtype
                ):
                    out = model(**obs_t, return_aux=False)
                logits = out["policy_logits"].to(torch.float32)
                log_probs = F.log_softmax(logits, dim=-1)
                probs = log_probs.exp()
                sampled = torch.multinomial(probs, num_samples=1).squeeze(-1)
                chosen_logp = log_probs.gather(1, sampled.unsqueeze(-1)).squeeze(-1)
                val_vecs_rel = (
                    _value_vec_from_heads(out["v_dec_win"], obs_t["active_seats"])
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )

                actions_np = sampled.cpu().numpy().astype(np.uint16)
                logp_np = chosen_logp.cpu().numpy().astype(np.float32)
                val_np = val_vecs_rel[:, 0]

                # Override non-hero opponent actions using resident GPU PFSP slots (zero load_state_dict per step).
                if greedy_idxs:
                    g_arr = np.asarray(greedy_idxs, dtype=np.int64)
                    g_acts = env.select_greedy_actions(g_arr)
                    actions_np[g_arr] = g_acts

                for slot, idxs in opp_groups.items():
                    idx_arr = np.asarray(idxs, dtype=np.int64)
                    o_obs = _obs_np_to_torch(cur_obs, device, indices=idx_arr)
                    with torch.amp.autocast(
                        device.type, enabled=amp_enabled, dtype=amp_dtype
                    ):
                        o_out = opp_models[slot](**o_obs, return_aux=False)
                    o_probs = F.softmax(o_out["policy_logits"].to(torch.float32), dim=-1)
                    o_acts = torch.multinomial(o_probs, num_samples=1).squeeze(-1)
                    actions_np[idx_arr] = o_acts.cpu().numpy().astype(np.uint16)

                rb_actions[t] = actions_np.astype(np.int64)
                rb_logp[t] = logp_np
                rb_val[t] = val_np
                for i in range(n_envs):
                    rb_val_vec[t, i] = _rotate_rel_to_abs(
                        val_vecs_rel[i], int(ap[i]), int(cur_obs["active_seats"][i])
                    )

                env.step_into(actions_np, **cur_obs, **step_buf)

                rb_done[t] = step_buf["done"]
                rb_has_after[t] = step_buf["has_afterstate"]
                rb_after_seat[t] = step_buf["afterstate_seat"].astype(np.int32)
                rb_term_win[t] = step_buf["win_targets"]
                rb_term_scores[t] = step_buf["final_scores"]
                rb_term_cats[t] = step_buf["final_cat_scores"]
                rb_term_cubes[t] = step_buf["final_cubes"]
                rb_term_turns[t] = step_buf["episode_turns"]

                after_idxs = np.flatnonzero(step_buf["has_afterstate"])
                if len(after_idxs) > 0:
                    for k in rb_after_obs:
                        rb_after_obs[k][t, after_idxs] = step_buf[f"after_{k}"][after_idxs]
                    a_obs_t = {
                        k: torch.from_numpy(step_buf[f"after_{k}"][after_idxs]).to(
                            device, non_blocking=True
                        )
                        for k in rb_after_obs
                    }
                    with torch.amp.autocast(
                        device.type, enabled=amp_enabled, dtype=amp_dtype
                    ):
                        a_out = model(**a_obs_t, action_mask=None, mask_illegal=False, return_aux=False)
                    a_vecs_rel = (
                        _value_vec_from_heads(a_out["v_after_win"], a_obs_t["active_seats"])
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )
                    rb_after_val[t, after_idxs] = a_vecs_rel[:, 0]
                    for j, env_idx in enumerate(after_idxs):
                        rb_after_val_vec[t, env_idx] = _rotate_rel_to_abs(
                            a_vecs_rel[j],
                            int(step_buf["afterstate_seat"][env_idx]),
                            int(step_buf["after_active_seats"][env_idx]),
                        )

                done_idxs = np.flatnonzero(step_buf["done"])
                if len(done_idxs) > 0:
                    env_np_new = env.env_num_players()
                    for idx in done_idxs:
                        episodes_finished += 1
                        np_prev = int(rb_obs["active_seats"][t, idx])
                        hs = int(env_hero_seats[idx])
                        if np_prev >= 2 and env_tiers[idx] != "mirror":
                            if env_tiers[idx] == "greedy":
                                pool.update_wr_by_name(
                                    "greedy", "", float(step_buf["win_targets"][idx, hs])
                                )
                            else:
                                slot = env_opp_slots[idx]
                                if 0 <= slot < len(active_opp_meta):
                                    tr, ename = active_opp_meta[slot]
                                    pool.update_wr_by_name(
                                        tr, ename, float(step_buf["win_targets"][idx, hs])
                                    )
                        ep_scores_sum += float(step_buf["final_scores"][idx, :np_prev].mean())
                        _assign_env_opponent(int(idx), int(env_np_new[idx]))

            # Full 4-seat bootstrap value vectors for trailing incomplete episodes.
            next_obs_t = _obs_np_to_torch(cur_obs, device)
            with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                next_out = model(**next_obs_t, return_aux=False)
            next_val_vecs_rel = (
                _value_vec_from_heads(next_out["v_dec_win"], next_obs_t["active_seats"])
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            next_ap = env.active_players()

        # Backward pass: Afterstate-GAE + full-vector TD(lambda) value targets + terminal aux targets.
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

        for i in range(n_envs):
            gae_by_seat = np.zeros(4, dtype=np.float32)
            next_v_abs = _rotate_rel_to_abs(
                next_val_vecs_rel[i], int(next_ap[i]), int(cur_obs["active_seats"][i])
            )
            next_v_by_seat = next_v_abs.copy()
            v_targ_abs = next_v_abs.copy()

            cur_has_term = False
            cur_win = np.zeros(4, dtype=np.float32)
            cur_scores = np.zeros(4, dtype=np.float32)
            cur_cats = np.zeros((4, 9), dtype=np.float32)
            cur_cubes = np.zeros(4, dtype=np.float32)
            cur_turns_rem = 0.0

            for t in range(t_steps - 1, -1, -1):
                np_t = int(rb_obs["active_seats"][t, i])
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

                # 100% of decision rows receive full-vector TD(lambda) value supervision.
                dec_win_targ[t, i] = _rotate_abs_to_rel(v_targ_abs, ap_t, np_t)

                if cur_has_term:
                    has_term_target[t, i] = True
                    dec_score_targ[t, i] = _rotate_abs_to_rel(cur_scores, ap_t, np_t)
                    for r in range(np_t):
                        abs_s = (ap_t + r) % np_t
                        dec_cat_targ[t, i, r] = cur_cats[abs_s]
                        dec_cube_targ[t, i, r] = cur_cubes[abs_s]
                    dec_turns_left[t, i] = cur_turns_rem

                has_aft_t = rb_has_after[t, i] != 0
                if has_aft_t:
                    aft_s = int(rb_after_seat[t, i])
                    aft_has_val[t, i] = True
                    aft_win_targ[t, i] = _rotate_abs_to_rel(v_targ_abs, aft_s, np_t)
                    if cur_has_term:
                        aft_has_term[t, i] = True
                        aft_score_targ[t, i] = _rotate_abs_to_rel(cur_scores, aft_s, np_t)
                        cur_turns_rem += 1.0
                    if not done_t:
                        # Blend full-vector value target across turn/refill boundary.
                        v_targ_abs = (
                            (1.0 - cfg.lambda_round) * rb_after_val_vec[t, i]
                            + cfg.lambda_round * v_targ_abs
                        )

                # Afterstate-GAE backup for active player `ap_t`.
                if done_t:
                    r_t = cur_win[ap_t] if np_t >= 2 else (cur_scores[0] / 150.0)
                    delta = r_t - rb_val[t, i]
                    gae_by_seat[ap_t] = delta
                elif has_aft_t and int(rb_after_seat[t, i]) == ap_t:
                    v_after = float(rb_after_val[t, i])
                    delta_dec = cfg.gamma * v_after - rb_val[t, i]
                    delta_aft = cfg.gamma * next_v_by_seat[ap_t] - v_after
                    gae_by_seat[ap_t] = delta_dec + cfg.gamma * cfg.lambda_refill * (
                        delta_aft + cfg.gamma * cfg.gae_lambda * gae_by_seat[ap_t]
                    )
                else:
                    delta = cfg.gamma * next_v_by_seat[ap_t] - rb_val[t, i]
                    gae_by_seat[ap_t] = delta + cfg.gamma * cfg.gae_lambda * gae_by_seat[ap_t]

                adv_np[t, i] = gae_by_seat[ap_t]
                next_v_by_seat[ap_t] = float(rb_val[t, i])

        # Flatten rollout [T, N, ...] -> [B, ...]
        flat_obs = {
            k: torch.from_numpy(v.reshape((batch_size,) + v.shape[2:])).to(device)
            for k, v in rb_obs.items()
        }
        flat_actions = torch.from_numpy(rb_actions.reshape(batch_size)).to(device)
        flat_old_logp = torch.from_numpy(rb_logp.reshape(batch_size)).to(device)
        flat_adv = torch.from_numpy(adv_np.reshape(batch_size)).to(device)
        flat_hero_mask = torch.from_numpy(rb_hero_mask.reshape(batch_size)).to(device)
        flat_has_term = torch.from_numpy(has_term_target.reshape(batch_size)).to(device)
        flat_win_targ = torch.from_numpy(dec_win_targ.reshape(batch_size, 4)).to(device)
        flat_score_targ = torch.from_numpy(dec_score_targ.reshape(batch_size, 4)).to(device)
        flat_cat_targ = torch.from_numpy(dec_cat_targ.reshape(batch_size, 4, 9)).to(device)
        flat_cube_targ = torch.from_numpy(dec_cube_targ.reshape(batch_size, 4)).to(device)
        flat_turns_targ = torch.from_numpy(dec_turns_left.reshape(batch_size)).to(device)

        # Normalize advantages over hero_mask entries only.
        if flat_hero_mask.any():
            h_adv = flat_adv[flat_hero_mask]
            flat_adv = (flat_adv - h_adv.mean()) / (h_adv.std(unbiased=False) + 1e-8)

        # Compact afterstate batch (all captured afterstates receive V_after; terminal-labeled ones also get PMF).
        aft_valid_flat = aft_has_val.reshape(batch_size)
        aft_idxs = np.flatnonzero(aft_valid_flat)
        n_aft = len(aft_idxs)
        if n_aft > 0:
            aft_obs_t = {
                k: torch.from_numpy(v.reshape((batch_size,) + v.shape[2:])[aft_idxs]).to(device)
                for k, v in rb_after_obs.items()
            }
            aft_win_t = torch.from_numpy(aft_win_targ.reshape(batch_size, 4)[aft_idxs]).to(device)
            aft_score_t = torch.from_numpy(aft_score_targ.reshape(batch_size, 4)[aft_idxs]).to(device)
            aft_has_term_t = torch.from_numpy(aft_has_term.reshape(batch_size)[aft_idxs]).to(device)
        else:
            aft_obs_t = {}
            aft_win_t = torch.empty((0, 4), device=device)
            aft_score_t = torch.empty((0, 4), device=device)
            aft_has_term_t = torch.empty((0,), device=device, dtype=torch.bool)

        # Precompute EMA policy log_probs once before update epochs (no grad).
        with torch.no_grad():
            ema_logp_all = torch.empty((batch_size, 283), device=device, dtype=torch.float32)
            for s0 in range(0, batch_size, cfg.minibatch_size):
                s1 = min(batch_size, s0 + cfg.minibatch_size)
                mb_obs = {k: v[s0:s1] for k, v in flat_obs.items()}
                with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                    e_out = ema_model(**mb_obs, return_aux=False)
                ema_logp_all[s0:s1] = F.log_softmax(e_out["policy_logits"].to(torch.float32), dim=-1)

        # Zero per-minibatch GPU syncs: accumulate all scalars on GPU tensors.
        acc_pg = torch.zeros((), device=device)
        acc_vdec = torch.zeros((), device=device)
        acc_vaft = torch.zeros((), device=device)
        acc_pmf = torch.zeros((), device=device)
        acc_aux = torch.zeros((), device=device)
        acc_ent = torch.zeros((), device=device)
        acc_kl_ema = torch.zeros((), device=device)
        acc_clip = torch.zeros((), device=device)
        n_mbs = 0

        model.train()
        for _epoch in range(cfg.update_epochs):
            perm = torch.randperm(batch_size, device=device)
            aft_perm = torch.randperm(n_aft, device=device) if n_aft > 0 else None
            aft_cursor = 0
            aft_mb_size = max(1, math.ceil(n_aft / max(1, math.ceil(batch_size / cfg.minibatch_size))))

            for s0 in range(0, batch_size, cfg.minibatch_size):
                mb = perm[s0 : s0 + cfg.minibatch_size]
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

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                    out = train_model(**mb_obs, return_aux=True)

                logits = out["policy_logits"].to(torch.float32)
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
                kl_ema = (kl_per_row * hero_f).sum() / hero_f.sum().clamp_min(1.0)

                # Decision value (100% of rows via TD-lambda) + Score-PMF (terminal-labeled rows).
                all_valid = torch.ones((mb.shape[0],), device=device, dtype=torch.bool)
                v_dec_loss = masked_value_loss(
                    out["v_dec_win"], mb_win, mb_obs["active_seats"], mb_score, all_valid
                )
                pmf_dec_loss = masked_pmf_loss(
                    out["pmf_dec"], mb_score, mb_obs["active_seats"], mb_term
                )

                # Afterstate value (all captured afterstates) + Score-PMF (terminal-labeled afterstates).
                if n_aft > 0 and aft_perm is not None and aft_cursor < n_aft:
                    a_idx = aft_perm[aft_cursor : aft_cursor + aft_mb_size]
                    aft_cursor += aft_mb_size
                    a_mb_obs = {k: v[a_idx] for k, v in aft_obs_t.items()}
                    with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                        a_out = train_model(
                            **a_mb_obs, action_mask=None, mask_illegal=False, return_aux=False
                        )
                    a_valid = torch.ones((a_idx.shape[0],), device=device, dtype=torch.bool)
                    v_aft_loss = masked_value_loss(
                        a_out["v_after_win"],
                        aft_win_t[a_idx],
                        a_mb_obs["active_seats"],
                        aft_score_t[a_idx],
                        a_valid,
                    )
                    pmf_aft_loss = masked_pmf_loss(
                        a_out["pmf_after"],
                        aft_score_t[a_idx],
                        a_mb_obs["active_seats"],
                        aft_has_term_t[a_idx],
                    )
                else:
                    v_aft_loss = torch.zeros((), device=device)
                    pmf_aft_loss = torch.zeros((), device=device)

                # KataGo-style auxiliary losses on terminal-labeled rows.
                if mb_term.any():
                    seat_idx = torch.arange(4, device=device).unsqueeze(0)
                    seat_ok = (seat_idx < mb_obs["active_seats"].long().unsqueeze(1)) & mb_term.unsqueeze(1)
                    seat_w = seat_ok.to(torch.float32)
                    seat_denom = seat_w.sum().clamp_min(1.0)

                    cat_err = (out["aux_cat_scores"].to(torch.float32) - mb_cat / 50.0).pow(2).mean(dim=-1)
                    aux_cat_loss = (cat_err * seat_w).sum() / seat_denom

                    cube_err = (out["aux_final_cubes"].to(torch.float32) - mb_cube / 20.0).pow(2)
                    aux_cube_loss = (cube_err * seat_w).sum() / seat_denom

                    term_f = mb_term.to(torch.float32)
                    turns_err = (out["aux_turns_left"].to(torch.float32) - mb_turns / 40.0).pow(2)
                    aux_turns_loss = (turns_err * term_f).sum() / term_f.sum().clamp_min(1.0)
                else:
                    aux_cat_loss = torch.zeros((), device=device)
                    aux_cube_loss = torch.zeros((), device=device)
                    aux_turns_loss = torch.zeros((), device=device)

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
                    acc_pg += pg_loss.detach()
                    acc_vdec += v_dec_loss.detach()
                    acc_vaft += v_aft_loss.detach()
                    acc_pmf += pmf_total.detach()
                    acc_aux += aux_total.detach()
                    acc_ent += mean_ent.detach()
                    acc_kl_ema += kl_ema.detach()
                    acc_clip += clipfrac.detach()
                    n_mbs += 1

        # Update EMA model once per PPO update.
        with torch.no_grad():
            d = cfg.ema_decay
            for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                p_ema.data.mul_(d).add_(p_cur.data, alpha=1.0 - d)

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
            ]
        ).cpu().tolist()

        if cfg.pfsp and (update_idx % cfg.snapshot_interval == 0):
            pool.add_snapshot(update_idx, model)

        elapsed = max(1e-6, time.monotonic() - t_start)
        row: dict[str, Any] = {
            "update": update_idx,
            "global_step": global_step,
            "lr": lr_now,
            "sps": global_step / elapsed,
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

        if cfg.eval_interval > 0 and (
            update_idx % cfg.eval_interval == 0 or global_step >= cfg.total_steps
        ):
            latest_hrm1 = out_dir / "latest.hrm1"
            _atomic_export_hrm1(model, latest_hrm1)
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
            if human_paths:
                he = hp.rust_eval_human_replays(human_paths, hrm1_bytes)
                row["human_top1"] = he["top1"]
                row["human_nll"] = he["mean_nll"]
                row["human_v_dec_brier"] = he["v_dec_brier"]

        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(row) + "\n")
        last_metrics = row

        if update_idx == 1 or update_idx % 5 == 0 or global_step >= cfg.total_steps:
            print(
                f"[upd {update_idx}/{total_updates} step={global_step}] "
                f"sps={row['sps']:.0f} pg={row['pg_loss']:.4f} "
                f"vd={row['v_dec_loss']:.4f} va={row['v_after_loss']:.4f} "
                f"pmf={row['pmf_loss']:.4f} ent={row['entropy']:.3f} kl={row['kl_ema']:.4f}"
            )

    # Final atomic save (.pt + .hrm1).
    latest_pt = out_dir / "latest.pt"
    latest_hrm1 = out_dir / "latest.hrm1"
    _atomic_torch_save(
        {
            "preset": cfg.preset,
            "global_step": global_step,
            "update_idx": update_idx,
            "model": model.state_dict(),
            "ema_model": ema_model.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        latest_pt,
    )
    _atomic_export_hrm1(model, latest_hrm1)
    return {
        "global_step": global_step,
        "update_idx": update_idx,
        "latest_pt": str(latest_pt),
        "latest_hrm1": str(latest_hrm1),
        "metrics_path": str(metrics_path),
        "last_metrics": last_metrics,
    }


def parse_args() -> TrainConfig:
    p = argparse.ArgumentParser(description="Maskable PPO + Afterstate-GAE + PFSP trainer for Harmonies.")
    p.add_argument("--preset", choices=["base", "medium", "large"], default="base")
    p.add_argument("--device", default="auto")
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compile", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--num-steps", type=int, default=64)
    p.add_argument("--total-steps", type=int, default=1_000_000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--decay-mode", choices=["hold", "cooldown"], default="hold")
    p.add_argument("--update-epochs", type=int, default=3)
    p.add_argument("--minibatch-size", type=int, default=512)
    p.add_argument("--pfsp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--eval-interval", type=int, default=25)
    p.add_argument("--eval-seeds", type=int, default=20)
    p.add_argument("--eval-config", default="2p-arena")
    p.add_argument("--human-eval-dir", default="")
    p.add_argument("--out-dir", default=".scratch/ppo_runs/default")
    p.add_argument("--resume", default="")
    p.add_argument("--max-wall-sec", type=float, default=0.0)
    a = p.parse_args()
    return TrainConfig(
        preset=a.preset,
        device=a.device,
        amp=a.amp,
        compile=a.compile,
        seed=a.seed,
        num_envs=a.num_envs,
        num_steps=a.num_steps,
        total_steps=a.total_steps,
        lr=a.lr,
        decay_mode=a.decay_mode,
        update_epochs=a.update_epochs,
        minibatch_size=a.minibatch_size,
        pfsp=a.pfsp,
        eval_interval=a.eval_interval,
        eval_seeds=a.eval_seeds,
        eval_config=a.eval_config,
        human_eval_dir=a.human_eval_dir,
        out_dir=a.out_dir,
        resume=a.resume,
        max_wall_sec=a.max_wall_sec,
    )


if __name__ == "__main__":
    train_ppo(parse_args())
