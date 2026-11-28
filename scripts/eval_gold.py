#!/usr/bin/env python3
"""Score a frozen gold standard with a trained config.

    python scripts/eval_gold.py \
        --config artifacts/variant_case/config.json \
        --data data/variant_case/case_variants.csv \
        --gold data/variant_case/gold/gold_v1.csv \
        --output artifacts/variant_case/gold_eval_v1.jsonl

Reports, per task: AP (threshold-free), AUC, P/R/F1 at the saved threshold and
the confusion matrix; optionally a conditional recall (for example variant
recall inside case-positive documents). Writes a per-row JSONL review queue
flagged `false_positive` / `false_negative` for adjudication.

The gold file must not overlap the training rows (see
`data/variant_case/gold/README.md`); this script cannot verify that for you.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pb_multitask.inference import MultiTaskPredictor  # noqa: E402


def confusion(y_true: np.ndarray, predicted: np.ndarray) -> dict[str, int]:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(predicted).astype(int)
    tp = int(((y == 1) & (p == 1)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def scores_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    y = np.asarray(y_true).astype(int)
    counts = confusion(y, (np.asarray(scores) >= threshold).astype(int))
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    both = len(np.unique(y)) > 1
    return {
        "n": int(len(y)),
        "positive": int(y.sum()),
        "threshold": float(threshold),
        "ap": float(average_precision_score(y, scores)) if both else None,
        "auc": float(roc_auc_score(y, scores)) if both else None,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        **counts,
    }


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, low_memory=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True, help="canonical CSV with text")
    parser.add_argument("--gold", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tasks", default=None, help="comma list; default: all config tasks")
    parser.add_argument("--condition-on", default=None, help="report this task's recall only where the named task is positive in gold")
    parser.add_argument("--no-postprocess", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("--ensemble", action="store_true")
    args = parser.parse_args(argv)

    predictor = MultiTaskPredictor(
        args.config, device=args.device, ensemble=args.ensemble
    )
    if args.no_postprocess:
        predictor.postprocessors = []
    tasks = (
        [task.strip() for task in args.tasks.split(",") if task.strip()]
        if args.tasks
        else list(predictor.task_names)
    )

    gold = _read(Path(args.gold).expanduser())
    if "doc_id" not in gold.columns:
        raise SystemExit("gold: missing doc_id")
    data = _read(Path(args.data).expanduser()).set_index("doc_id")
    missing = [doc_id for doc_id in gold["doc_id"].astype(str) if doc_id not in data.index]
    if missing:
        raise SystemExit(f"gold: {len(missing)} doc_ids absent from the dataset, e.g. {missing[:3]}")

    docs = []
    for doc_id in gold["doc_id"].astype(str):
        row = data.loc[doc_id]
        docs.append(
            {
                "doc_id": doc_id,
                "title": row.get("title", ""),
                "abstract": row.get("abstract", ""),
                "text": row.get("text", ""),
            }
        )
    predictions = predictor.predict_docs(docs)
    gold_index = gold.set_index("doc_id")

    condition_values = None
    if args.condition_on:
        condition_values = pd.to_numeric(
            gold_index[args.condition_on], errors="coerce"
        ).to_numpy()

    report: dict[str, Any] = {"config": str(Path(args.config).resolve()), "gold": str(Path(args.gold).resolve())}
    for task in tasks:
        if task not in gold_index.columns:
            print(f"skip {task}: not in gold")
            continue
        y_all = pd.to_numeric(gold_index[task], errors="coerce").to_numpy()
        keep = ~np.isnan(y_all)
        y = y_all[keep].astype(int)
        scores = np.array([row[task] for row in predictions])[keep]
        threshold = float(predictor.thresholds[task])
        metrics = scores_metrics(y, scores, threshold)
        report[task] = metrics
        print(
            f"{task}: n={metrics['n']} pos={metrics['positive']} "
            f"AP={metrics['ap'] if metrics['ap'] is None else round(metrics['ap'], 4)} "
            f"P={metrics['precision']:.3f} R={metrics['recall']:.3f} F1={metrics['f1']:.3f} "
            f"@thr={threshold:.4f}"
        )
        if condition_values is not None and task != args.condition_on:
            cond = keep & (condition_values == 1)
            if cond.sum():
                conditional = scores_metrics(y_all[cond].astype(int), np.array([row[task] for row in predictions])[cond], threshold)
                report[f"{task}@{args.condition_on}_positive"] = conditional
                print(
                    f"  {task} inside {args.condition_on}-positive: n={conditional['n']} "
                    f"P={conditional['precision']:.3f} R={conditional['recall']:.3f} F1={conditional['f1']:.3f}"
                )

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for gold_row, prediction in zip(gold.to_dict("records"), predictions, strict=True):
            record = {
                "doc_id": str(gold_row["doc_id"]),
                "final": prediction["final"],
                "n_tokens": prediction["n_tokens"],
                "gold": {},
                "decision": {},
                "score": {},
                "flag": None,
            }
            for task in tasks:
                if task not in gold_index.columns:
                    continue
                label = pd.to_numeric(pd.Series([gold_row[task]]), errors="coerce").iloc[0]
                if pd.isna(label):
                    continue
                decision = prediction.get(f"{task}_decision")
                record["gold"][task] = int(label)
                record["decision"][task] = decision
                record["score"][task] = prediction[task]
                if int(label) == 1 and decision != predictor.labels[task].positive:
                    record["flag"] = "false_negative"
                elif int(label) == 0 and decision == predictor.labels[task].positive:
                    record["flag"] = "false_positive"
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"wrote {len(predictions)} rows to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
