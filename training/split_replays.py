from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def _stratum_key(game: dict[str, Any]) -> tuple[str, str, int, bool]:
    side = str(game.get("boardSide", "A")).upper()
    mode = str(game.get("gameMode", "Normal"))
    pc = int(game.get("playerCount", 2))
    has_crescendo = bool(
        int(game.get("whispers", 0))
        or int(game.get("sanctuaries", 0))
        or side in ("C", "D")
    )
    return (side, mode, pc, has_crescendo)


def _det_sort_key(table_id: str, seed: int) -> str:
    h = hashlib.sha256(f"{seed}:{table_id}".encode("utf-8")).hexdigest()
    return h


def build_stratified_splits(
    manifest: dict[str, Any],
    existing_splits: dict[str, Any] | None = None,
    min_elo: int = 1600,
    seed: int = 42,
    heldout_frac: float = 0.38,
    val_frac: float = 0.15,
) -> tuple[dict[str, Any], dict[tuple[str, str, int, bool], dict[str, int]]]:
    games = manifest.get("games", [])
    eligible = [
        g
        for g in games
        if int(g.get("maxElo", 0) or 0) >= min_elo and g.get("tableId") is not None
    ]

    locked_heldout: set[str] = set()
    if existing_splits:
        prev = existing_splits.get("splits", existing_splits).get("heldout_test", [])
        locked_heldout = {str(x) for x in prev}

    strata: dict[tuple[str, str, int, bool], list[dict[str, Any]]] = defaultdict(list)
    for g in eligible:
        strata[_stratum_key(g)].append(g)

    heldout: list[str] = []
    val_sl: list[str] = []
    train_sl: list[str] = []
    stratum_counts: dict[tuple[str, str, int, bool], dict[str, int]] = {}

    for key in sorted(strata.keys()):
        items = strata[key]
        items_sorted = sorted(
            items, key=lambda g: _det_sort_key(str(g["tableId"]), seed)
        )
        n = len(items_sorted)
        target_held = max(1, round(n * heldout_frac)) if n >= 2 else 0
        target_val = max(1, round(n * val_frac)) if n >= 4 else 0

        s_held: list[str] = []
        remaining: list[str] = []
        for g in items_sorted:
            tid = str(g["tableId"])
            if tid in locked_heldout:
                s_held.append(tid)
            else:
                remaining.append(tid)

        need_held = max(0, target_held - len(s_held))
        if need_held > 0 and remaining:
            take = min(need_held, len(remaining))
            s_held.extend(remaining[:take])
            remaining = remaining[take:]

        s_val: list[str] = []
        if target_val > 0 and len(remaining) >= 2:
            take = min(target_val, len(remaining) - 1)
            s_val.extend(remaining[:take])
            remaining = remaining[take:]

        s_train = remaining
        heldout.extend(s_held)
        val_sl.extend(s_val)
        train_sl.extend(s_train)
        stratum_counts[key] = {
            "total": n,
            "heldout_test": len(s_held),
            "val_sl": len(s_val),
            "train_sl": len(s_train),
        }

    # Ensure singletons are distributed deterministically if overall heldout is under target.
    all_total = len(eligible)
    singleton_tids = [
        str(strata[k][0]["tableId"])
        for k in sorted(strata.keys())
        if len(strata[k]) == 1 and str(strata[k][0]["tableId"]) not in set(heldout)
    ]
    singleton_tids.sort(key=lambda tid: _det_sort_key(tid, seed + 17))
    desired_held = round(all_total * heldout_frac)
    desired_val = round(all_total * val_frac)

    train_set = set(train_sl)
    for tid in singleton_tids:
        if len(heldout) < desired_held and tid in train_set:
            train_set.remove(tid)
            train_sl.remove(tid)
            heldout.append(tid)
            for k, items in strata.items():
                if len(items) == 1 and str(items[0]["tableId"]) == tid:
                    stratum_counts[k]["train_sl"] -= 1
                    stratum_counts[k]["heldout_test"] += 1
        elif len(val_sl) < desired_val and tid in train_set:
            train_set.remove(tid)
            train_sl.remove(tid)
            val_sl.append(tid)
            for k, items in strata.items():
                if len(items) == 1 and str(items[0]["tableId"]) == tid:
                    stratum_counts[k]["train_sl"] -= 1
                    stratum_counts[k]["val_sl"] += 1

    heldout.sort()
    val_sl.sort()
    train_sl.sort()

    file_map = {str(g["tableId"]): str(g.get("file", "")) for g in eligible}
    result = {
        "version": 1,
        "min_elo": min_elo,
        "seed": seed,
        "total_manifest_games": len(games),
        "total_eligible_games": len(eligible),
        "counts": {
            "heldout_test": len(heldout),
            "val_sl": len(val_sl),
            "train_sl": len(train_sl),
        },
        "splits": {
            "heldout_test": heldout,
            "val_sl": val_sl,
            "train_sl": train_sl,
        },
        "files": file_map,
    }
    return result, stratum_counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deterministically stratify high-Elo BGA replays into heldout_test / val_sl / train_sl."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(".scratch/bga_replays/_manifest.json"),
        help="Path to replay manifest JSON.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(".scratch/bga_replays/_splits.json"),
        help="Path to output splits JSON.",
    )
    parser.add_argument("--min-elo", type=int, default=1600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--heldout-frac", type=float, default=0.38)
    parser.add_argument("--val-frac", type=float, default=0.15)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    existing = None
    if args.output.exists():
        existing = json.loads(args.output.read_text(encoding="utf-8"))

    splits, strata = build_stratified_splits(
        manifest=manifest,
        existing_splits=existing,
        min_elo=args.min_elo,
        seed=args.seed,
        heldout_frac=args.heldout_frac,
        val_frac=args.val_frac,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.output)

    c = splits["counts"]
    print(
        f"split_replays: eligible={splits['total_eligible_games']}/{splits['total_manifest_games']} "
        f"(maxElo >= {args.min_elo}) -> heldout_test={c['heldout_test']}, "
        f"val_sl={c['val_sl']}, train_sl={c['train_sl']}"
    )
    print(f"{'Side':<5} {'Mode':<8} {'P':<3} {'Cresc':<6} | {'Tot':>3} {'Test':>4} {'Val':>4} {'Train':>5}")
    for (side, mode, pc, cresc), sc in sorted(strata.items()):
        print(
            f"{side:<5} {mode:<8} {pc:<3} {str(cresc):<6} | "
            f"{sc['total']:>3} {sc['heldout_test']:>4} {sc['val_sl']:>4} {sc['train_sl']:>5}"
        )


if __name__ == "__main__":
    main()
