#!/usr/bin/env python3
"""Evaluate a trained config (optionally with post-processing) on labelled rows.

    python scripts/eval_postprocess.py --config artifacts/multitask/config.json \\
        --input /tmp/ref_test_docs.csv --device cuda

The input CSV/JSONL needs ``title``, ``abstract``, ``text`` and one column per
task (``relevance``, ``case``, ...). Two runs — with and without
``output.postprocess`` — show what a domain plugin buys on decision metrics.

This is a reporting tool, not part of the training core: it never imports a
domain module itself, it just honours whatever ``config.json`` points at.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pb_multitask.inference import MultiTaskPredictor  # noqa: E402


def _read(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, low_memory=False)
    return frame.to_dict("records")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--ensemble", action="store_true")
    parser.add_argument("--no-postprocess", action="store_true")
    parser.add_argument("--output", default=None, help="optional per-row JSONL")
    args = parser.parse_args(argv)

    predictor = MultiTaskPredictor(
        args.config, device=args.device, ensemble=args.ensemble
    )
    if args.no_postprocess:
        predictor.postprocessors = []

    docs = _read(Path(args.input).expanduser())
    rows = predictor.predict_docs(docs)

    for task in predictor.task_names:
        positive = predictor.labels[task].positive
        pairs = [
            (int(float(doc[task])), int(row.get(f"{task}_decision") == positive))
            for doc, row in zip(docs, rows, strict=True)
            if str(doc.get(task, "")).strip()
        ]
        truth = [label for label, _ in pairs]
        predicted = [flag for _, flag in pairs]
        if not pairs:
            print(f"{task}: no labelled rows")
            continue
        tp = sum(1 for y, p in zip(truth, predicted, strict=True) if y and p)
        fp = sum(1 for y, p in zip(truth, predicted, strict=True) if not y and p)
        fn = sum(1 for y, p in zip(truth, predicted, strict=True) if y and not p)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        print(
            f"{task}: n={len(truth)} pos={sum(truth)} "
            f"P={precision:.3f} R={recall:.3f} F1={f1:.3f} "
            f"(tp={tp} fp={fp} fn={fn})"
        )

    finals: dict[str, int] = {}
    for row in rows:
        finals[row["final"]] = finals.get(row["final"], 0) + 1
    print("final labels:", dict(sorted(finals.items(), key=lambda item: -item[1])))

    if args.output:
        destination = Path(args.output).expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8") as handle:
            for doc, row in zip(docs, rows, strict=True):
                handle.write(json.dumps({"doc_id": doc.get("doc_id"), **row}, ensure_ascii=False) + "\n")
        print(f"wrote {len(rows)} rows to {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
