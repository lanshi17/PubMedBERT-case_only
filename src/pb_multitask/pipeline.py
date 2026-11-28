"""Cross-validation, final training, thresholds, and calibration."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .config import Config
from .data import Example, task_examples
from .metrics import (
    apply_temperature,
    binary_metrics,
    expected_calibration_error,
    fit_temperature,
    select_threshold,
)
from .modeling import build_model, build_tokenizer, resolve_device, trainable_parameters
from .splits import split_cv, split_train_val
from .trainer import Trainer


def dataset_fingerprint(examples: list[Example]) -> str:
    """Stable hash of ids and labels; guards fold results against data changes."""

    digest = hashlib.sha1()
    for example in sorted(examples, key=lambda item: item.doc_id):
        labels = ",".join(f"{task}={value}" for task, value in sorted(example.labels.items()))
        digest.update(f"{example.doc_id}|{labels}\n".encode())
    return digest.hexdigest()[:16]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _task_slice(
    examples: list[Example], scores: np.ndarray, task: str, cfg: Config
) -> tuple[list[int], np.ndarray, np.ndarray]:
    selected_ids = {id(example) for example in task_examples(examples, task, cfg)}
    indices = [index for index, example in enumerate(examples) if id(example) in selected_ids]
    labels: list[int] = []
    for index in indices:
        value = examples[index].labels.get(task)
        if value is not None:
            labels.append(int(value))
    return indices, np.asarray(labels, dtype=int), scores[indices]


def _threshold_for_task(
    examples: list[Example], scores: np.ndarray, task: str, cfg: Config
) -> float:
    _, y, probabilities = _task_slice(examples, scores, task, cfg)
    if len(y) == 0:
        return 0.5
    task_cfg = cfg.data.tasks[task]
    return select_threshold(
        y,
        probabilities,
        policy=task_cfg.threshold.policy,
        target_precision=task_cfg.threshold.target_precision,
        target_recall=task_cfg.threshold.target_recall,
    )


def _metrics_for_task(
    examples: list[Example], scores: np.ndarray, task: str, threshold: float, cfg: Config
) -> dict[str, Any]:
    _, y, probabilities = _task_slice(examples, scores, task, cfg)
    if len(y) == 0:
        return {"n": 0}
    return binary_metrics(y, probabilities, threshold)


def run_cv(
    cfg: Config,
    examples: list[Example],
    stats: dict[str, Any],
    *,
    folds: list[int] | None = None,
) -> list[dict[str, Any]]:
    device = resolve_device(cfg.device)
    tokenizer = build_tokenizer(cfg)
    splits = split_cv(examples, cfg)
    selected = sorted(set(range(len(splits)))) if folds is None else folds
    cv_dir = cfg.output_dir / "cv"
    fingerprint = dataset_fingerprint(examples)
    results: list[dict[str, Any]] = []

    for fold in selected:
        if fold < 0 or fold >= len(splits):
            raise ValueError(f"fold {fold} out of range 0..{len(splits) - 1}")
        fold_path = cv_dir / f"fold_{fold}.json"
        if fold_path.exists():
            existing = json.loads(fold_path.read_text(encoding="utf-8"))
            if existing.get("data_fingerprint") == fingerprint:
                print(f"fold {fold}: already done, skipping", flush=True)
                results.append(existing)
                continue
            print(f"fold {fold}: dataset changed since this fold, recomputing", flush=True)

        train_idx, test_idx = splits[fold]
        inner_train_idx, inner_val_idx = split_train_val(examples, train_idx, cfg)
        train = [examples[int(i)] for i in inner_train_idx]
        val = [examples[int(i)] for i in inner_val_idx]
        test = [examples[int(i)] for i in test_idx]
        print(
            f"fold {fold}: train={len(train)} val={len(val)} test={len(test)}",
            flush=True,
        )

        model = build_model(cfg)
        trainer = Trainer(model, tokenizer, cfg, device)
        info = trainer.fit(train, val, seed=cfg.cv.seed + fold)
        val_scores = trainer.predict(val)
        test_scores = trainer.predict(test)

        thresholds = {
            task: _threshold_for_task(val, val_scores[task], task, cfg) for task in cfg.task_names
        }
        test_metrics = {
            task: _metrics_for_task(test, test_scores[task], task, thresholds[task], cfg)
            for task in cfg.task_names
        }
        oof = []
        for task in cfg.task_names:
            indices, y, probabilities = _task_slice(test, test_scores[task], task, cfg)
            for index, label, score in zip(indices, y, probabilities, strict=True):
                oof.append(
                    {
                        "doc_id": test[index].doc_id,
                        "task": task,
                        "y": int(label),
                        "score": float(score),
                        "fold": fold,
                    }
                )

        checkpoint_rel: str | None = None
        if cfg.cv.save_fold_models:
            fold_dir = cv_dir / f"fold_{fold}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"model_state": model.state_dict(), "task_names": list(cfg.task_names)},
                fold_dir / "model.pt",
            )
            checkpoint_rel = f"fold_{fold}/model.pt"

        result = {
            "fold": fold,
            "n_train": len(train),
            "n_val": len(val),
            "n_test": len(test),
            "checkpoint": checkpoint_rel,
            "data_fingerprint": fingerprint,
            "best_epoch": info["best_epoch"],
            "best_monitor": info["best_monitor"],
            "trainable": info["trainable"],
            "total": info["total"],
            "thresholds": thresholds,
            "test": test_metrics,
            "history": info["history"],
            "oof": oof,
            "elapsed_sec": info["elapsed_sec"],
        }
        _write_json(fold_path, result)
        results.append(result)
        print(
            f"fold {fold}: "
            + " ".join(
                f"{task}_AP={metrics.get('ap')} {task}_F1={metrics.get('f1')}"
                for task, metrics in test_metrics.items()
            ),
            flush=True,
        )

    all_oof = [row for result in results for row in result.get("oof", [])]
    if all_oof:
        pd.DataFrame(all_oof).to_csv(cv_dir / "oof.csv", index=False)
    return results


def _aggregate(folds: list[dict[str, Any]], task: str, key: str) -> tuple[float, float]:
    values = [
        float(fold["test"][task][key])
        for fold in folds
        if fold.get("test", {}).get(task, {}).get(key) is not None
    ]
    if not values:
        return 0.0, 0.0
    return float(np.mean(values)), float(np.std(values))


def _task_metadata(cfg: Config, task: str) -> dict[str, Any]:
    """Per-task decision metadata carried into ``config.json``."""

    task_cfg = cfg.data.tasks[task]
    short = asdict(task_cfg.short_text) if task_cfg.short_text is not None else None
    return {
        "decision": asdict(task_cfg.decision),
        "review_margin": task_cfg.review_margin,
        "short_text": short,
    }


def train_final(
    cfg: Config,
    examples: list[Example],
    stats: dict[str, Any],
    folds: list[dict[str, Any]],
) -> dict[str, Any]:
    if not folds:
        raise SystemExit("run CV folds before final training")
    stats = {**stats, "fingerprint": dataset_fingerprint(examples)}
    if cfg.data.path.exists():
        stats["dataset_sha256"] = _file_sha256(cfg.data.path)
    device = resolve_device(cfg.device)
    tokenizer = build_tokenizer(cfg)
    epochs = int(round(np.median([int(fold["best_epoch"]) for fold in folds])))
    epochs = max(1, min(cfg.training.epochs, epochs))
    print(f"final: training on {len(examples)} rows for {epochs} epochs", flush=True)

    train_examples: list[Example] = examples
    val_examples: list[Example] | None = None
    if cfg.training.final_val_frac > 0:
        inner_cfg = replace(cfg, cv=replace(cfg.cv, val_frac=cfg.training.final_val_frac))
        fit_idx, val_idx = split_train_val(examples, np.arange(len(examples)), inner_cfg)
        train_examples = [examples[int(i)] for i in fit_idx]
        val_examples = [examples[int(i)] for i in val_idx]
        print(f"final: holding out {len(val_examples)} rows for early stopping", flush=True)

    model = build_model(cfg)
    trainer = Trainer(model, tokenizer, cfg, device)
    info = trainer.fit(train_examples, val_examples, epochs=epochs, seed=cfg.seed)

    checkpoint_dir = cfg.output_dir / "checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state": model.state_dict(), "task_names": list(cfg.task_names)},
        checkpoint_dir / "model.pt",
    )
    tokenizer.save_pretrained(checkpoint_dir)

    oof = pd.DataFrame([row for fold in folds for row in fold.get("oof", [])])
    thresholds: dict[str, dict[str, Any]] = {}
    calibration: dict[str, dict[str, Any]] = {}
    metrics: dict[str, Any] = {}
    for task in cfg.task_names:
        task_rows = oof[oof["task"] == task] if not oof.empty else pd.DataFrame()
        if task_rows.empty:
            thresholds[task] = {"value": 0.5, "policy": cfg.data.tasks[task].threshold.policy}
            calibration[task] = {"temperature": 1.0}
            metrics[task] = {"n": 0}
            continue
        y = task_rows["y"].to_numpy(dtype=int)
        scores = task_rows["score"].to_numpy(dtype=float)
        temperature = fit_temperature(y, scores)
        calibrated = apply_temperature(scores, temperature)
        task_cfg = cfg.data.tasks[task]
        threshold = select_threshold(
            y,
            calibrated,
            policy=task_cfg.threshold.policy,
            target_precision=task_cfg.threshold.target_precision,
            target_recall=task_cfg.threshold.target_recall,
        )
        task_metrics = binary_metrics(y, calibrated, threshold)
        task_metrics["ece_before"] = expected_calibration_error(y, scores)
        task_metrics["ece_after"] = expected_calibration_error(y, calibrated)
        thresholds[task] = {
            "value": threshold,
            "policy": task_cfg.threshold.policy,
            "target_precision": task_cfg.threshold.target_precision,
            "target_recall": task_cfg.threshold.target_recall,
            "review_margin": task_cfg.review_margin,
        }
        if task_cfg.short_text is not None:
            thresholds[task].update(asdict(task_cfg.short_text))
        calibration[task] = {"temperature": temperature}
        metrics[task] = task_metrics

    for task in cfg.task_names:
        mean_ap, std_ap = _aggregate(folds, task, "ap")
        mean_f1, std_f1 = _aggregate(folds, task, "f1")
        metrics[task]["fold_test_ap_mean"] = mean_ap
        metrics[task]["fold_test_ap_std"] = std_ap
        metrics[task]["fold_test_f1_mean"] = mean_f1
        metrics[task]["fold_test_f1_std"] = std_f1

    trainable, total = trainable_parameters(model)
    resolved = {
        "schema_version": 2,
        "name": "pubmedbert-multitask-dora",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": {
            "encoder": asdict(cfg.encoder),
            "adapter": asdict(cfg.adapter),
            "task_names": list(cfg.task_names),
            "keep_first": cfg.encoder.keep_first,
        },
        "checkpoint": "checkpoint/model.pt",
        "thresholds": thresholds,
        "calibration": calibration,
        "tasks": {task: _task_metadata(cfg, task) for task in cfg.task_names},
        "output": {
            "final": asdict(cfg.decisions.final),
            "postprocess": list(cfg.decisions.postprocess),
        },
        "metrics": metrics,
        "data": stats,
        "training": {
            "epochs": epochs,
            "final_epochs": info["best_epoch"],
            "final_val_ids": [example.doc_id for example in (val_examples or [])],
            "trainable": trainable,
            "total": total,
            "config": cfg.to_dict(root=Path.cwd()),
        },
    }
    _write_json(cfg.output_dir / "config.json", resolved)
    _write_report(cfg, resolved, folds)
    return resolved


def _write_report(cfg: Config, resolved: dict[str, Any], folds: list[dict[str, Any]]) -> None:
    lines = [
        "# PubMedBERT multi-task DoRA",
        "",
        f"- tasks: {', '.join(cfg.task_names)}",
        f"- folds: {len(folds)}",
        f"- final epochs: {resolved['training']['epochs']}",
        f"- trainable: {resolved['training']['trainable']:,} / {resolved['training']['total']:,}",
        "",
        "| Task | OOF AP | OOF F1 | Threshold | Temperature | Fold AP | Fold F1 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for task in cfg.task_names:
        metrics = resolved["metrics"][task]
        lines.append(
            "| {task} | {ap} | {f1} | {threshold:.4f} | {temperature:.4f} | "
            "{fold_ap:.3f} ± {fold_ap_std:.3f} | {fold_f1:.3f} ± {fold_f1_std:.3f} |".format(
                task=task,
                ap=f"{metrics['ap']:.3f}" if metrics.get("ap") is not None else "n/a",
                f1=f"{metrics['f1']:.3f}" if metrics.get("f1") is not None else "n/a",
                threshold=resolved["thresholds"][task]["value"],
                temperature=resolved["calibration"][task]["temperature"],
                fold_ap=metrics.get("fold_test_ap_mean", 0.0),
                fold_ap_std=metrics.get("fold_test_ap_std", 0.0),
                fold_f1=metrics.get("fold_test_f1_mean", 0.0),
                fold_f1_std=metrics.get("fold_test_f1_std", 0.0),
            )
        )
    lines.extend(
        [
            "",
            "Metrics are out-of-fold at the saved per-task threshold. "
            "Temperature scaling is fitted on OOF probabilities.",
            "",
        ]
    )
    (cfg.output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def train_all(
    cfg: Config,
    examples: list[Example],
    stats: dict[str, Any],
    *,
    folds: list[int] | None = None,
    run_final: bool = True,
) -> dict[str, Any]:
    fold_results = run_cv(cfg, examples, stats, folds=folds)
    if run_final:
        return train_final(cfg, examples, stats, fold_results)
    return {"folds": fold_results}
