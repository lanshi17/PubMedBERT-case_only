#!/usr/bin/env python3
"""Validate a domain dataset and its gold standard before training.

    python scripts/validate_domain.py \
        --dataset data/variant_case/case_variants.csv \
        --gold data/variant_case/gold/gold_v1.csv \
        --tasks relevance,case,variant

Exit code 1 when a hard error is found (schema, label domain, duplicate ids,
gold ids missing from the dataset). Warnings (small gold set, class imbalance)
do not fail the run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

TEXT_COLUMNS = ("title", "abstract", "text")
VALID_LABELS = {"", "0", "1", "0.0", "1.0"}
GOLD_REQUIRED = ("doc_id", "reviewer", "reviewed_at")


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, low_memory=False)


def validate_dataset(frame: pd.DataFrame, tasks: list[str]) -> tuple[list[str], dict[str, Any]]:
    """Return (errors, summary) for a canonical domain CSV."""

    errors: list[str] = []
    if "doc_id" not in frame.columns:
        return ["dataset: missing 'doc_id'"], {}
    ids = frame["doc_id"].astype(str)
    if (ids.str.strip() == "").any():
        errors.append(f"dataset: {int((ids.str.strip() == '').sum())} empty doc_id values")
    duplicated = ids[ids.duplicated()].unique().tolist()
    if duplicated:
        errors.append(f"dataset: duplicated doc_id ({len(duplicated)}), e.g. {duplicated[:3]}")
    if not any(column in frame.columns for column in TEXT_COLUMNS):
        errors.append("dataset: needs at least one of title/abstract/text")
    else:
        has_text = pd.Series(False, index=frame.index)
        for column in TEXT_COLUMNS:
            if column in frame.columns:
                has_text |= frame[column].astype(str).str.strip() != ""
        if (~has_text).any():
            errors.append(f"dataset: {int((~has_text).sum())} rows have no title/abstract/text")

    summary: dict[str, Any] = {"rows": int(len(frame)), "tasks": {}}
    for task in tasks:
        if task not in frame.columns:
            errors.append(f"dataset: missing label column {task!r}")
            continue
        values = frame[task].astype(str).str.strip()
        bad = values[~values.isin(VALID_LABELS)]
        if not bad.empty:
            errors.append(
                f"dataset: {task} has {len(bad)} values outside 0/1/empty, e.g. {bad.unique()[:3]}"
            )
        numeric = pd.to_numeric(values.replace("", pd.NA), errors="coerce")
        labelled = numeric.notna()
        summary["tasks"][task] = {
            "labelled": int(labelled.sum()),
            "positive": int(numeric.fillna(0).sum()),
            "missing": int((~labelled).sum()),
        }
        if labelled.any() and len(set(numeric.dropna().astype(int))) < 2:
            errors.append(f"dataset: {task} has only one class among labelled rows")
    return errors, summary


def validate_gold(
    frame: pd.DataFrame, dataset_ids: set[str], tasks: list[str]
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Return (errors, warnings, summary) for a gold CSV."""

    errors: list[str] = []
    warnings: list[str] = []
    if "doc_id" not in frame.columns:
        return ["gold: missing 'doc_id'"], warnings, {}
    for column in GOLD_REQUIRED[1:]:
        if column not in frame.columns:
            warnings.append(f"gold: missing recommended column {column!r}")
    for task in tasks:
        if task not in frame.columns:
            warnings.append(f"gold: no {task!r} column; that task is skipped in evaluation")

    ids = frame["doc_id"].astype(str)
    duplicated = ids[ids.duplicated()].unique().tolist()
    if duplicated:
        errors.append(f"gold: duplicated doc_id ({len(duplicated)}), e.g. {duplicated[:3]}")
    missing = sorted(set(ids) - dataset_ids)
    if missing:
        errors.append(f"gold: {len(missing)} doc_id not present in the dataset, e.g. {missing[:3]}")
    if "reviewed_at" in frame.columns:
        parsed = pd.to_datetime(frame["reviewed_at"], errors="coerce", utc=True)
        if parsed.isna().any():
            errors.append(f"gold: {int(parsed.isna().sum())} unparsable reviewed_at values")
    if "reviewer" in frame.columns and (frame["reviewer"].astype(str).str.strip() == "").any():
        errors.append("gold: empty reviewer values")

    summary: dict[str, Any] = {"rows": int(len(frame)), "tasks": {}}
    for task in tasks:
        if task not in frame.columns:
            continue
        values = frame[task].astype(str).str.strip()
        bad = values[~values.isin({"", "0", "1", "0.0", "1.0"})]
        if not bad.empty:
            errors.append(f"gold: {task} must be 0/1 or empty (found {bad.unique()[:3]})")
        valid = values.isin({"0", "1", "0.0", "1.0"})
        numeric = pd.to_numeric(values.where(valid), errors="coerce")
        summary["tasks"][task] = {
            "n": int(numeric.notna().sum()),
            "positive": int(numeric.fillna(0).sum()),
            "abstain": int((values == "").sum()),
        }
    if summary["rows"] < 50:
        warnings.append(f"gold: only {summary['rows']} rows; report intervals, not point estimates")
    return errors, warnings, summary


def _tasks_from_config(path: Path) -> list[str]:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from pb_multitask.config import load_config

    cfg = load_config(path)
    return list(cfg.task_names)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--gold", default=None)
    parser.add_argument("--config", default=None, help="domain config; overrides --tasks")
    parser.add_argument("--tasks", default="relevance,case,variant")
    args = parser.parse_args(argv)

    tasks = (
        _tasks_from_config(Path(args.config).expanduser())
        if args.config
        else [task.strip() for task in args.tasks.split(",") if task.strip()]
    )

    dataset = _read(Path(args.dataset).expanduser())
    errors, dataset_summary = validate_dataset(dataset, tasks)
    print(f"dataset: {Path(args.dataset)} rows={dataset_summary.get('rows')}")
    for task, counts in (dataset_summary.get("tasks") or {}).items():
        print(f"  {task}: labelled={counts['labelled']} positive={counts['positive']}")

    if args.gold:
        gold = _read(Path(args.gold).expanduser())
        gold_errors, warnings, gold_summary = validate_gold(
            gold, set(dataset["doc_id"].astype(str)), tasks
        )
        errors.extend(gold_errors)
        print(f"gold: {Path(args.gold)} rows={gold_summary.get('rows')}")
        for task, counts in (gold_summary.get("tasks") or {}).items():
            print(f"  {task}: n={counts['n']} positive={counts['positive']}")
        for warning in warnings:
            print(f"warning: {warning}")

    for error in errors:
        print(f"error: {error}")
    if errors:
        print(f"{len(errors)} error(s)")
        return 1
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
