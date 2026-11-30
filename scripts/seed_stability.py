#!/usr/bin/env python3
"""Aggregate per-task metrics across seeds from gold-evaluation JSONL files.

    python scripts/seed_stability.py --eval v=artifacts/.../gold_eval_v3.jsonl \
        --eval s43=artifacts/.../gold_eval_v3.jsonl \
        --eval s44=artifacts/.../gold_eval_v3.jsonl

Prints AP and AUC per run, then mean ± sample SD across runs. Inputs are the
per-row JSONL written by `scripts/eval_gold.py` (gold labels and scores).
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _metrics(path: Path, task: str) -> tuple[float, float, int, int] | None:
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
    if len(set(labels)) < 2:
        return None
    y = np.asarray(labels)
    s = np.asarray(scores)
    return average_precision_score(y, s), roc_auc_score(y, s), len(y), int(y.sum())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", action="append", required=True, metavar="NAME=PATH")
    parser.add_argument("--task", action="append", required=True)
    args = parser.parse_args(argv)

    runs = {}
    for item in args.eval:
        name, _, path = item.partition("=")
        runs[name] = Path(path)

    for task in args.task:
        print(f"\n{task}")
        values = {"ap": [], "auc": []}
        for name, path in runs.items():
            metrics = _metrics(path, task)
            if metrics is None:
                print(f"  {name:6s} (single class or empty)")
                continue
            ap, auc, n, positive = metrics
            values["ap"].append(ap)
            values["auc"].append(auc)
            print(f"  {name:6s} n={n:3d} pos={positive:3d} AP={ap:.4f} AUC={auc:.4f}")
        if len(values["ap"]) > 1:
            for key, label in (("ap", "AP"), ("auc", "AUC")):
                mean = statistics.mean(values[key])
                sd = statistics.stdev(values[key])
                print(f"  across seeds: {label} {mean:.4f} ± {sd:.4f} (n={len(values[key])})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
