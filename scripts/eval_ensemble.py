#!/usr/bin/env python3
"""Cross-fitted ensemble evaluation.

For each fold, score its test documents with the other fold models averaged (no
member of that ensemble has seen those documents), and compare with the
per-fold single-model OOF scores. AP and AUC are the fair comparison; F1 is not
reported because averaging changes calibration.

    python scripts/eval_ensemble.py --config artifacts/multitask_ensemble/config.json \\
        --data data/case_relevance.csv --device cuda
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pb_multitask.inference import MultiTaskPredictor  # noqa: E402

TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
)


def _docs(frame: pd.DataFrame, ids: list[str]) -> list[dict[str, Any]]:
    index = frame.set_index("doc_id")
    out = []
    for doc_id in ids:
        row = index.loc[doc_id]
        out.append(
            {
                "doc_id": doc_id,
                "title": row.get("title", ""),
                "abstract": row.get("abstract", ""),
                "text": row.get("text", ""),
            }
        )
    return out


def _write_config(workdir: Path, cfg: dict[str, Any], checkpoint: Path) -> Path:
    path = workdir / "config.json"
    path.write_text(json.dumps({**cfg, "checkpoint": str(checkpoint)}), encoding="utf-8")
    return path


def _stage(workdir: Path, tokenizer_dir: Path, state: Path) -> Path:
    ckpt = workdir / "ckpt"
    ckpt.mkdir(parents=True)
    for name in TOKENIZER_FILES:
        source = tokenizer_dir / name
        if source.exists():
            (ckpt / name).symlink_to(source)
    (ckpt / "model.pt").symlink_to(state)
    return ckpt / "model.pt"


def _metrics(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    if len(np.unique(labels)) < 2:
        return float("nan"), float("nan")
    return (
        float(average_precision_score(labels, scores)),
        float(roc_auc_score(labels, scores)),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--limit-folds", type=int, default=0)
    args = parser.parse_args(argv)

    config_path = Path(args.config).expanduser().resolve()
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    task_names = tuple(cfg["model"]["task_names"])
    fold_dir = config_path.parent / "cv"
    states = {int(p.parent.name.split("_")[1]): p for p in fold_dir.glob("fold_*/model.pt")}
    if not states:
        raise SystemExit("no fold checkpoints; train with cv.save_fold_models")
    tokenizer_dir = (config_path.parent / cfg["checkpoint"]).parent

    frame = pd.read_csv(args.data, dtype=str, keep_default_na=False)
    labels = {
        task: dict(
            zip(frame["doc_id"], pd.to_numeric(frame[task], errors="coerce"), strict=False)
        )
        for task in task_names
    }

    per_fold: dict[int, list[str]] = {}
    for path in sorted(fold_dir.glob("fold_*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        per_fold[int(record["fold"])] = sorted({row["doc_id"] for row in record["oof"]})

    folds = sorted(per_fold)[: args.limit_folds or None]
    single: dict[int, dict[str, np.ndarray]] = {}
    ensemble: dict[int, dict[str, np.ndarray]] = {}

    for fold in folds:
        docs = _docs(frame, per_fold[fold])
        others = [other for other in folds if other != fold]
        workdir = Path(tempfile.mkdtemp(prefix=f"ens_fold{fold}_"))
        try:
            # Single: just this fold's model.
            single_ckpt = _stage(workdir / "single", tokenizer_dir, states[fold])
            predictor = MultiTaskPredictor(
                _write_config(workdir / "single", cfg, single_ckpt), device=args.device
            )
            single[fold] = {
                task: np.array([row[task] for row in predictor.predict_docs(docs)])
                for task in task_names
            }

            # Ensemble: one other fold as base plus the remaining others in cv/.
            base_state = states[others[0]]
            ens_ckpt = _stage(workdir / "ens", tokenizer_dir, base_state)
            for other in others[1:]:
                target = workdir / "ens" / "cv" / f"fold_{other}"
                target.mkdir(parents=True)
                (target / "model.pt").symlink_to(states[other])
            (workdir / "ens" / "cv").mkdir(exist_ok=True)
            predictor = MultiTaskPredictor(
                _write_config(workdir / "ens", cfg, ens_ckpt),
                device=args.device,
                ensemble=len(others) > 1,
            )
            ensemble[fold] = {
                task: np.array([row[task] for row in predictor.predict_docs(docs)])
                for task in task_names
            }
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    print(f"folds: {folds}")
    for task in task_names:
        ys = []
        for fold in folds:
            ys.append(np.array([labels[task][d] for d in per_fold[fold]], dtype=float))
        y = np.concatenate(ys)
        keep = ~np.isnan(y)
        y = y[keep].astype(int)
        single_scores = np.concatenate([single[fold][task] for fold in folds])[keep]
        ensemble_scores = np.concatenate([ensemble[fold][task] for fold in folds])[keep]
        ap_s, auc_s = _metrics(y, single_scores)
        ap_e, auc_e = _metrics(y, ensemble_scores)
        print(
            f"{task}: OOF single AP={ap_s:.4f} AUC={auc_s:.4f} | cross-fitted ensemble "
            f"AP={ap_e:.4f} AUC={auc_e:.4f} (delta AP {ap_e - ap_s:+.4f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
