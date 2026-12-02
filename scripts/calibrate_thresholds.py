#!/usr/bin/env python3
"""Calibrate a decision threshold on a labelled evaluation set.

    python scripts/calibrate_thresholds.py \
        --eval artifacts/variant_case_v3train_cjk/gold_eval_v3.jsonl \
        --task variant --target-precision 0.9

    # same model, deployment population with 3% prevalence
    python scripts/calibrate_thresholds.py --eval ... --task variant \
        --target-precision 0.9 --prevalence 0.03

Input rows are the JSONL written by `scripts/eval_gold.py` (per-row `gold` and
`score`). Thresholds are swept over observed scores; with `--prevalence` the
metrics are importance-weighted to that prior (w_pos = p/p_sample,
w_neg = (1-p)/(1-p_sample)), which is what makes a threshold transferable across
populations with different positive rates.

Exit code 2 when no threshold reaches the target on this sample.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


def load_rows(path: Path, task: str) -> tuple[np.ndarray, np.ndarray]:
    labels: list[int] = []
    scores: list[float] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if task not in record.get("gold", {}):
            continue
        labels.append(int(record["gold"][task]))
        scores.append(float(record["score"][task]))
    return np.asarray(labels), np.asarray(scores)


def weights_for(y: np.ndarray, prevalence: float | None) -> np.ndarray:
    if prevalence is None:
        return np.ones(len(y), dtype=float)
    positives = int(y.sum())
    negatives = int(len(y) - positives)
    if positives == 0 or negatives == 0:
        raise ValueError("prevalence adjustment needs both classes")
    sample_p = positives / len(y)
    if not 0.0 < prevalence < 1.0:
        raise ValueError("prevalence must be in (0, 1)")
    w_pos = prevalence / sample_p
    w_neg = (1.0 - prevalence) / (1.0 - sample_p)
    return np.where(y == 1, w_pos, w_neg)


def sweep(
    y: np.ndarray, scores: np.ndarray, weights: np.ndarray
) -> list[dict[str, float]]:
    total_w = float(weights.sum())
    out: list[dict[str, float]] = []
    for threshold in np.unique(scores):
        predicted = scores >= threshold
        tp = float(weights[predicted & (y == 1)].sum())
        fp = float(weights[predicted & (y == 0)].sum())
        fn = float(weights[~predicted & (y == 1)].sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out.append(
            {
                "threshold": float(threshold),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "flag_rate": (tp + fp) / total_w,
            }
        )
    return out


def pick(
    table: list[dict[str, float]],
    *,
    target_precision: float | None,
    target_recall: float | None,
) -> dict[str, float] | None:
    if target_precision is not None:
        eligible = [row for row in table if row["precision"] >= target_precision]
        return max(eligible, key=lambda row: row["recall"]) if eligible else None
    if target_recall is not None:
        eligible = [row for row in table if row["recall"] >= target_recall]
        return max(eligible, key=lambda row: row["precision"]) if eligible else None
    return max(table, key=lambda row: row["f1"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--target-precision", type=float, default=None)
    parser.add_argument("--target-recall", type=float, default=None)
    parser.add_argument("--prevalence", type=float, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)

    y, scores = load_rows(Path(args.eval).expanduser(), args.task)
    if len(y) == 0 or len(np.unique(y)) < 2:
        raise SystemExit(f"{args.task}: need both classes in {args.eval}")
    weights = weights_for(y, args.prevalence)
    table = sweep(y, scores, weights)
    choice = pick(
        table,
        target_precision=args.target_precision,
        target_recall=args.target_recall,
    )
    if choice is None:
        target = args.target_precision or args.target_recall
        print(f"{args.task}: no threshold reaches {target} on this sample")
        return 2

    sample_prevalence = float(y.mean())
    report: dict[str, Any] = {
        "task": args.task,
        "eval": str(Path(args.eval).resolve()),
        "n": int(len(y)),
        "positives": int(y.sum()),
        "sample_prevalence": round(sample_prevalence, 4),
        "target_precision": args.target_precision,
        "target_recall": args.target_recall,
        "prevalence_used": args.prevalence or round(sample_prevalence, 4),
        **{key: round(value, 4) for key, value in choice.items()},
    }
    print(json.dumps(report, ensure_ascii=False))
    if args.output:
        Path(args.output).expanduser().write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
