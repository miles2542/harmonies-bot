from __future__ import annotations

import argparse
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import harmonies_py as hp
from training.model import HarmoniesNet
from training.train_ppo import (
    _atomic_export_hrm1,
    _atomic_torch_save,
    _atomic_write_json,
    _configure_cuda_backend,
    _make_adamw,
    _seat_idx_tensor,
    _select_amp_dtype,
    _select_device,
    _value_vec_from_heads,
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

_TABLE_ID_RE = re.compile(r"(\d{6,})")


def extract_table_id(path_or_id: str | Path) -> str:
    """Extract canonical numeric replay table ID from a filename, path, or raw ID."""
    s = str(path_or_id).strip()
    if s.isdigit():
        return s
    name = Path(s).name
    matches = _TABLE_ID_RE.findall(name)
    if matches:
        return matches[-1]
    return Path(s).stem


def load_heldout_ids(splits_path: str | Path) -> tuple[set[str], set[str]]:
    """Return `(heldout_table_ids, heldout_filenames)` from a `_splits.json` file."""
    p = Path(splits_path)
    if not p.exists():
        raise FileNotFoundError(f"splits file not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    splits_map = data.get("splits", data)
    raw_held = splits_map.get("heldout_test", [])
    files_map = data.get("files", {})
    held_ids: set[str] = set()
    held_names: set[str] = set()
    for item in raw_held:
        tid = extract_table_id(str(item))
        held_ids.add(tid)
        held_ids.add(str(item))
        if str(item) in files_map:
            held_names.add(Path(str(files_map[str(item)])).name)
        held_names.add(f"harmonies_replay_{tid}.json")
    return held_ids, held_names


def assert_no_heldout_leakage(
    train_paths: Sequence[str | Path],
    val_paths: Sequence[str | Path],
    forbidden_splits_path: str | Path,
) -> None:
    """Hard guard: raises `RuntimeError` if ANY `heldout_test` ID appears in train or val inputs."""
    held_ids, held_names = load_heldout_ids(forbidden_splits_path)
    if not held_ids:
        return
    leaked: list[str] = []
    for label, paths in (("train", train_paths), ("val", val_paths)):
        for raw in paths:
            p = Path(raw)
            tid = extract_table_id(p)
            if tid in held_ids or p.name in held_names or str(raw) in held_ids:
                leaked.append(f"{label}:{tid} ({p.name})")
    if leaked:
        raise RuntimeError(
            "Held-out test replay leakage detected; refusing to start SL training: "
            + ", ".join(sorted(leaked))
        )


def resolve_sl_paths(
    splits_path: str | Path | None,
    replay_dir: str | Path | None,
    train_paths: Sequence[str] | None,
    val_paths: Sequence[str] | None,
    forbidden_splits: str | Path | None,
) -> tuple[list[str], list[str], Path]:
    """Resolve and validate `(train_paths, val_paths, guard_splits_path)` with hard leakage check."""
    guard_path_raw = forbidden_splits or splits_path
    if not guard_path_raw:
        raise ValueError("must provide --splits or --forbidden-splits for held-out leakage protection")
    guard_path = Path(guard_path_raw)

    resolved_train: list[str] = []
    resolved_val: list[str] = []

    if train_paths:
        resolved_train = [str(Path(p)) for p in train_paths]
        resolved_val = [str(Path(p)) for p in (val_paths or ())]
    else:
        if not splits_path:
            raise ValueError("must provide either --splits or explicit --train-paths")
        sp = Path(splits_path)
        data = json.loads(sp.read_text(encoding="utf-8"))
        splits_map = data.get("splits", data)
        files_map = data.get("files", {})
        base_dir = Path(replay_dir) if replay_dir else sp.parent

        def _resolve_split(key: str) -> list[str]:
            out: list[str] = []
            for tid in splits_map.get(key, []):
                tid_s = str(tid)
                fname = files_map.get(tid_s, f"harmonies_replay_{tid_s}.json")
                cand = Path(fname)
                if not cand.is_absolute():
                    cand = base_dir / cand
                out.append(str(cand))
            return sorted(out)

        resolved_train = _resolve_split("train_sl")
        resolved_val = _resolve_split("val_sl")

    # Enforce leakage guard BEFORE checking disk existence or loading any replay.
    assert_no_heldout_leakage(resolved_train, resolved_val, guard_path)

    if not resolved_train:
        raise ValueError("no train_sl replay paths resolved")
    missing = [p for p in (*resolved_train, *resolved_val) if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"missing replay files: {missing[:5]}")
    return resolved_train, resolved_val, guard_path


def masked_policy_ce_loss(
    logits: torch.Tensor,
    actions: torch.Tensor,
    action_mask: torch.Tensor,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Legal-action masked cross-entropy with optional uniform smoothing over legal actions only."""
    log_p = F.log_softmax(logits.to(torch.float32), dim=-1)
    mask_bool = action_mask != 0
    if label_smoothing <= 0.0:
        return -log_p.gather(1, actions.long().unsqueeze(-1)).squeeze(-1).mean()

    eps = float(label_smoothing)
    legal_f = mask_bool.to(torch.float32)
    legal_cnt = legal_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
    smooth = (eps / legal_cnt) * legal_f
    one_hot = F.one_hot(actions.long(), num_classes=logits.shape[-1]).to(torch.float32)
    target = (1.0 - eps) * one_hot + smooth
    safe_log_p = torch.where(mask_bool, log_p, torch.zeros_like(log_p))
    return -(target * safe_log_p).sum(dim=-1).mean()


def _compute_sl_lr(step: int, total_steps: int, base_lr: float, warmup_frac: float = 0.05) -> float:
    total = max(1, int(total_steps))
    s = max(0, min(int(step), total))
    warmup = max(1, int(round(total * warmup_frac)))
    if s < warmup:
        return base_lr * ((s + 1) / warmup)
    progress = (s - warmup) / max(1, total - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (0.05 + 0.95 * cosine)


def _eval_sl_dataset(
    model: HarmoniesNet,
    ds: dict[str, np.ndarray],
    device: torch.device,
    batch_size: int,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    model.eval()
    n_dec = int(ds["num_decisions"])
    n_aft = int(ds.get("num_afterstates", 0))
    if n_dec == 0:
        return {
            "val_nll": float("nan"),
            "val_top1": 0.0,
            "val_top3": 0.0,
            "val_v_dec_brier": float("nan"),
            "val_v_after_brier": float("nan"),
        }

    nll_sum = 0.0
    top1_sum = 0
    top3_sum = 0
    vd_brier_sum = 0.0
    vd_brier_cnt = 0

    with torch.no_grad():
        for s0 in range(0, n_dec, batch_size):
            s1 = min(n_dec, s0 + batch_size)
            obs = {k: torch.from_numpy(ds[k][s0:s1]).to(device) for k in DEC_OBS_KEYS}
            act = torch.from_numpy(ds["actions"][s0:s1].astype(np.int64)).to(device)
            win_t = torch.from_numpy(ds["win_targets"][s0:s1]).to(device)
            with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                out = model(**obs, return_aux=False)
            logits = out["policy_logits"].to(torch.float32)
            log_p = F.log_softmax(logits, dim=-1)
            nll = -log_p.gather(1, act.unsqueeze(-1)).squeeze(-1)
            nll_sum += float(nll.sum().item())

            top3_idx = torch.topk(logits, k=3, dim=-1).indices
            top1_sum += int((top3_idx[:, 0] == act).sum().item())
            top3_sum += int((top3_idx == act.unsqueeze(-1)).any(dim=-1).sum().item())

            seats = obs["active_seats"].long()
            is_mp = seats >= 2
            if is_mp.any():
                pred_v = _value_vec_from_heads(out["v_dec_win"], obs["active_seats"])
                idx = torch.arange(4, device=device).unsqueeze(0)
                seat_ok = (idx < seats.unsqueeze(1)).to(torch.float32)
                sq_err = ((pred_v - win_t.to(torch.float32)) ** 2) * seat_ok
                per_row = sq_err.sum(dim=-1) / seats.to(torch.float32).clamp_min(1.0)
                vd_brier_sum += float(per_row[is_mp].sum().item())
                vd_brier_cnt += int(is_mp.sum().item())

        va_brier_sum = 0.0
        va_brier_cnt = 0
        for s0 in range(0, n_aft, batch_size):
            s1 = min(n_aft, s0 + batch_size)
            a_obs = {k: torch.from_numpy(ds[f"after_{k}"][s0:s1]).to(device) for k in AFT_OBS_KEYS}
            a_win_t = torch.from_numpy(ds["after_win_targets"][s0:s1]).to(device)
            with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                a_out = model(**a_obs, action_mask=None, mask_illegal=False, return_aux=False)
            seats = a_obs["active_seats"].long()
            is_mp = seats >= 2
            if is_mp.any():
                pred_v = _value_vec_from_heads(a_out["v_after_win"], a_obs["active_seats"])
                idx = torch.arange(4, device=device).unsqueeze(0)
                seat_ok = (idx < seats.unsqueeze(1)).to(torch.float32)
                sq_err = ((pred_v - a_win_t.to(torch.float32)) ** 2) * seat_ok
                per_row = sq_err.sum(dim=-1) / seats.to(torch.float32).clamp_min(1.0)
                va_brier_sum += float(per_row[is_mp].sum().item())
                va_brier_cnt += int(is_mp.sum().item())

    return {
        "val_nll": nll_sum / n_dec,
        "val_top1": top1_sum / n_dec,
        "val_top3": top3_sum / n_dec,
        "val_v_dec_brier": vd_brier_sum / max(1, vd_brier_cnt),
        "val_v_after_brier": va_brier_sum / max(1, va_brier_cnt),
    }


@dataclass
class SlConfig:
    splits: str = ""
    replay_dir: str = ""
    train_paths: tuple[str, ...] = ()
    val_paths: tuple[str, ...] = ()
    forbidden_splits: str = ""
    preset: str = "base"
    device: str = "auto"
    amp: bool = True
    epochs: int = 12
    batch_size: int = 256
    lr: float = 5e-4
    weight_decay: float = 1e-2
    label_smoothing: float = 0.05
    max_grad_norm: float = 1.0
    seed: int = 42
    out_dir: str = ".scratch/sl_runs/default"


def train_sl(cfg: SlConfig) -> dict[str, Any]:
    t_start = time.monotonic()
    train_paths, val_paths, _guard = resolve_sl_paths(
        splits_path=cfg.splits or None,
        replay_dir=cfg.replay_dir or None,
        train_paths=cfg.train_paths or None,
        val_paths=cfg.val_paths or None,
        forbidden_splits=cfg.forbidden_splits or None,
    )

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = _select_device(cfg.device)
    _configure_cuda_backend(device)
    amp_enabled, amp_dtype, use_scaler = _select_amp_dtype(device, cfg.amp)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "sl_metrics.jsonl"
    best_pt = out_dir / "best_sl.pt"
    best_hrm1 = out_dir / "best_sl.hrm1"
    run_state_path = out_dir / "run_state.json"

    train_ds = hp.extract_replay_dataset(train_paths)
    val_ds = hp.extract_replay_dataset(val_paths) if val_paths else None
    n_dec = int(train_ds["num_decisions"])
    n_aft = int(train_ds["num_afterstates"])
    if n_dec == 0:
        raise ValueError("extracted 0 training decisions from train_sl replays")

    print(
        f"[sl init] preset={cfg.preset} device={device} train_replays={len(train_paths)} "
        f"(dec={n_dec}, aft={n_aft}) val_replays={len(val_paths)} "
        f"(dec={int(val_ds['num_decisions']) if val_ds else 0})",
        flush=True,
    )

    model = HarmoniesNet(cfg.preset).to(device)
    optimizer = _make_adamw(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, device=device
    )

    steps_per_epoch = max(1, math.ceil(n_dec / cfg.batch_size))
    total_opt_steps = steps_per_epoch * max(1, cfg.epochs)
    opt_step = 0
    best_val_nll = float("inf")
    history: list[dict[str, Any]] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = np.random.permutation(n_dec)
        aft_perm = np.random.permutation(n_aft) if n_aft > 0 else None
        aft_mb_size = max(1, math.ceil(n_aft / steps_per_epoch)) if n_aft > 0 else 0
        aft_cursor = 0

        acc_loss = torch.zeros((), device=device)
        acc_pi = torch.zeros((), device=device)
        acc_vdec = torch.zeros((), device=device)
        acc_vaft = torch.zeros((), device=device)
        acc_pmf = torch.zeros((), device=device)
        acc_aux = torch.zeros((), device=device)
        n_batches = 0

        for s0 in range(0, n_dec, cfg.batch_size):
            idx = perm[s0 : s0 + cfg.batch_size]
            lr_now = _compute_sl_lr(opt_step, total_opt_steps, cfg.lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            opt_step += 1

            mb_obs = {k: torch.from_numpy(train_ds[k][idx]).to(device) for k in DEC_OBS_KEYS}
            mb_act = torch.from_numpy(train_ds["actions"][idx].astype(np.int64)).to(device)
            mb_win = torch.from_numpy(train_ds["win_targets"][idx]).to(device)
            mb_score = torch.from_numpy(train_ds["final_scores"][idx]).to(device)
            mb_cat = torch.from_numpy(train_ds["final_cat_scores"][idx]).to(device)
            mb_cube = torch.from_numpy(train_ds["final_cubes"][idx]).to(device)
            mb_turns = torch.from_numpy(train_ds["turns_left"][idx]).to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                out = model(**mb_obs, return_aux=True)

            all_valid = torch.ones((idx.shape[0],), device=device, dtype=torch.bool)
            pi_loss = masked_policy_ce_loss(
                out["policy_logits"], mb_act, mb_obs["action_mask"], label_smoothing=cfg.label_smoothing
            )
            v_dec_loss = masked_value_loss(
                out["v_dec_win"], mb_win, mb_obs["active_seats"], mb_score, all_valid
            )
            pmf_dec_loss = masked_pmf_loss(
                out["pmf_dec"], mb_score, mb_obs["active_seats"], all_valid
            )

            if n_aft > 0 and aft_perm is not None and aft_cursor < n_aft:
                a_idx = aft_perm[aft_cursor : aft_cursor + aft_mb_size]
                aft_cursor += aft_mb_size
                a_obs = {
                    k: torch.from_numpy(train_ds[f"after_{k}"][a_idx]).to(device)
                    for k in AFT_OBS_KEYS
                }
                a_win = torch.from_numpy(train_ds["after_win_targets"][a_idx]).to(device)
                a_score = torch.from_numpy(train_ds["after_final_scores"][a_idx]).to(device)
                with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                    a_out = model(**a_obs, action_mask=None, mask_illegal=False, return_aux=False)
                a_valid = torch.ones((a_idx.shape[0],), device=device, dtype=torch.bool)
                v_aft_loss = masked_value_loss(
                    a_out["v_after_win"], a_win, a_obs["active_seats"], a_score, a_valid
                )
                pmf_aft_loss = masked_pmf_loss(
                    a_out["pmf_after"], a_score, a_obs["active_seats"], a_valid
                )
            else:
                v_aft_loss = torch.zeros((), device=device)
                pmf_aft_loss = torch.zeros((), device=device)

            seat_idx = _seat_idx_tensor(device)
            seat_w = (seat_idx < mb_obs["active_seats"].long().unsqueeze(1)).to(torch.float32)
            seat_denom = seat_w.sum().clamp_min(1.0)
            cat_err = (out["aux_cat_scores"].to(torch.float32) - mb_cat / 50.0).pow(2).mean(dim=-1)
            aux_cat_loss = (cat_err * seat_w).sum() / seat_denom
            cube_err = (out["aux_final_cubes"].to(torch.float32) - mb_cube / 20.0).pow(2)
            aux_cube_loss = (cube_err * seat_w).sum() / seat_denom
            aux_turns_loss = (out["aux_turns_left"].to(torch.float32) - mb_turns / 40.0).pow(2).mean()
            aux_total = 0.15 * aux_cat_loss + 0.05 * aux_cube_loss + 0.05 * aux_turns_loss
            pmf_total = pmf_dec_loss + pmf_aft_loss

            loss = (
                pi_loss
                + 0.5 * v_dec_loss
                + 0.5 * v_aft_loss
                + 0.25 * pmf_total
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
                acc_pi += pi_loss.detach()
                acc_vdec += v_dec_loss.detach()
                acc_vaft += v_aft_loss.detach()
                acc_pmf += pmf_total.detach()
                acc_aux += aux_total.detach()
            n_batches += 1

        if not _weights_are_finite(model):
            _atomic_write_json(
                {
                    "status": "failed_nonfinite",
                    "preset": cfg.preset,
                    "epoch": epoch,
                    "error": "non-finite model parameters detected",
                },
                run_state_path,
            )
            raise RuntimeError("non-finite model parameters detected during SL training")

        eval_ds = val_ds if (val_ds is not None and int(val_ds["num_decisions"]) > 0) else train_ds
        val_stats = _eval_sl_dataset(model, eval_ds, device, cfg.batch_size, amp_enabled, amp_dtype)

        inv_b = 1.0 / max(1, n_batches)
        ep_stats = (
            torch.stack([acc_loss, acc_pi, acc_vdec, acc_vaft, acc_pmf, acc_aux]) * inv_b
        ).cpu().tolist()
        row: dict[str, Any] = {
            "epoch": epoch,
            "lr": lr_now,
            "train_loss": ep_stats[0],
            "train_pi_loss": ep_stats[1],
            "train_v_dec_loss": ep_stats[2],
            "train_v_after_loss": ep_stats[3],
            "train_pmf_loss": ep_stats[4],
            "train_aux_loss": ep_stats[5],
            **val_stats,
            "elapsed_sec": round(time.monotonic() - t_start, 3),
        }
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(row) + "\n")
        history.append(row)

        if val_stats["val_nll"] < best_val_nll:
            best_val_nll = float(val_stats["val_nll"])
            sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            _atomic_torch_save(
                {
                    "preset": cfg.preset,
                    "global_step": 0,
                    "update_idx": 0,
                    "epoch": epoch,
                    "val_nll": best_val_nll,
                    "model": sd_cpu,
                    "ema_model": sd_cpu,
                },
                best_pt,
            )
            _atomic_export_hrm1(model, best_hrm1)

        print(
            f"[sl epoch {epoch}/{cfg.epochs}] train_loss={row['train_loss']:.4f} "
            f"val_nll={row['val_nll']:.4f} top1={row['val_top1']:.3f} "
            f"top3={row['val_top3']:.3f} v_brier={row['val_v_dec_brier']:.4f}",
            flush=True,
        )

    _atomic_write_json(
        {
            "status": "completed",
            "preset": cfg.preset,
            "epochs": cfg.epochs,
            "best_val_nll": best_val_nll,
            "best_sl_pt": "best_sl.pt",
            "best_sl_hrm1": "best_sl.hrm1",
            "elapsed_sec": round(time.monotonic() - t_start, 3),
        },
        run_state_path,
    )

    return {
        "status": "completed",
        "best_val_nll": best_val_nll,
        "best_sl_pt": str(best_pt),
        "best_sl_hrm1": str(best_hrm1),
        "metrics_path": str(metrics_path),
        "history": history,
    }


def parse_args(argv: list[str] | None = None) -> SlConfig:
    p = argparse.ArgumentParser(
        description="Supervised warm-start trainer for HarmoniesNet with locked held-out guard."
    )
    p.add_argument("--splits", default="", help="Path to _splits.json.")
    p.add_argument("--replay-dir", default="", help="Directory containing replay JSON files.")
    p.add_argument("--train-paths", nargs="*", default=(), help="Explicit train replay paths.")
    p.add_argument("--val-paths", nargs="*", default=(), help="Explicit val replay paths.")
    p.add_argument("--forbidden-splits", default="", help="Path to _splits.json holding forbidden heldout_test IDs.")
    p.add_argument("--preset", choices=["base", "medium", "large", "xlarge"], default="base")
    p.add_argument("--device", default="auto")
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default=".scratch/sl_runs/default")
    a = p.parse_args(argv)
    return SlConfig(
        splits=a.splits,
        replay_dir=a.replay_dir,
        train_paths=tuple(a.train_paths),
        val_paths=tuple(a.val_paths),
        forbidden_splits=a.forbidden_splits,
        preset=a.preset,
        device=a.device,
        amp=a.amp,
        epochs=a.epochs,
        batch_size=a.batch_size,
        lr=a.lr,
        weight_decay=a.weight_decay,
        label_smoothing=a.label_smoothing,
        max_grad_norm=a.max_grad_norm,
        seed=a.seed,
        out_dir=a.out_dir,
    )


if __name__ == "__main__":
    train_sl(parse_args())
