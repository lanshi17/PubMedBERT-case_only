"""Data loading, chunking, and collation for multi-task training."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .config import Config, ConfigError, TaskConfig


@dataclass
class Example:
    doc_id: str
    group_id: str
    chunks: list[str]
    labels: dict[str, int | None] = field(default_factory=dict)
    weak: bool = False
    label_source: str = ""
    n_tokens: int = 0
    source: str = "base"


def compose_document_text(title: str, abstract: str, text: str) -> str:
    head = ". ".join(
        part for part in [str(title or "").strip(), str(abstract or "").strip()] if part
    )
    body = str(text or "").strip()
    if head and body:
        return f"{head}\n\n{body}"
    return head or body or " "


def chunk_text(
    text: str,
    tokenizer: Any,
    *,
    chunk_tokens: int,
    max_chunks: int,
    keep_first: int,
) -> list[str]:
    """Token windows; keep the first ``keep_first`` and sample the rest uniformly."""

    if not text or not str(text).strip():
        return [" "]
    ids = tokenizer(str(text), add_special_tokens=False, truncation=False)["input_ids"]
    if not ids:
        return [" "]
    chunks = [ids[i : i + chunk_tokens] for i in range(0, len(ids), chunk_tokens)]
    if max_chunks and len(chunks) > max_chunks:
        keep = max(0, min(int(keep_first), max_chunks))
        if max_chunks <= keep:
            chunks = chunks[:max_chunks]
        else:
            rest = np.linspace(keep, len(chunks) - 1, max_chunks - keep).round().astype(int)
            selected = list(range(keep)) + sorted({int(i) for i in rest if int(i) >= keep})
            chunks = [chunks[i] for i in selected[:max_chunks]]
    return [tokenizer.decode(chunk) if chunk else " " for chunk in chunks]


def chunk_document(
    text: str,
    tokenizer: Any,
    *,
    chunk_tokens: int,
    max_chunks: int,
    keep_first: int,
) -> list[str]:
    return chunk_text(
        text,
        tokenizer,
        chunk_tokens=chunk_tokens,
        max_chunks=max_chunks,
        keep_first=keep_first,
    )


def doc_to_chunks(text: str, tokenizer: Any, cfg: Config) -> list[str]:
    return chunk_document(
        text,
        tokenizer,
        chunk_tokens=cfg.encoder.chunk_tokens,
        max_chunks=cfg.encoder.max_chunks,
        keep_first=cfg.encoder.keep_first,
    )


def _as_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _coerce_label(value: Any) -> int | None:
    if value is None:
        return None
    number = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(number):
        return None
    result = int(number)
    return result if result in (0, 1) else None


def _resolve_label(row: Mapping[str, Any], task: TaskConfig) -> int | None:
    if task.label_mode == "column":
        column = task.label_column
        assert column is not None
        return _coerce_label(row.get(column))
    design = str(row.get(task.design_column, "") or "").strip().lower()
    if not design:
        return None
    assert task.positive_regex is not None and task.negative_regex is not None
    if re.search(task.positive_regex, design):
        return 1
    if re.search(task.negative_regex, design):
        return 0
    return None


def _id_column(df: pd.DataFrame, configured: str) -> str:
    if configured in df.columns:
        return configured
    for fallback in ("doc_id", "pmid"):
        if fallback in df.columns:
            return fallback
    raise ConfigError(f"no document id column found; expected {configured!r}, 'doc_id', or 'pmid'")


def prepare_frame(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Apply task label rules and return the canonical frame (no tokenization)."""

    doc_col = _id_column(df, cfg.data.doc_id_column)
    group_col = cfg.data.group_column if cfg.data.group_column in df.columns else None
    if cfg.data.group_from_column:
        if cfg.data.group_from_column not in df.columns:
            raise ConfigError(
                f"group_from_column {cfg.data.group_from_column!r} is not in the input data"
            )
        group_values = df[cfg.data.group_from_column].astype(str)
    elif group_col:
        group_values = df[group_col].astype(str)
    else:
        group_values = df[doc_col].astype(str)
    out = pd.DataFrame(
        {
            "doc_id": df[doc_col].astype(str),
            "group_id": group_values,
            "title": df[cfg.data.title_column].fillna("").astype(str)
            if cfg.data.title_column in df.columns
            else "",
            "abstract": df[cfg.data.abstract_column].fillna("").astype(str)
            if cfg.data.abstract_column in df.columns
            else "",
            "text": df[cfg.data.text_column].fillna("").astype(str)
            if cfg.data.text_column in df.columns
            else "",
            "weak": df[cfg.data.weak_column].map(_as_bool)
            if cfg.data.weak_column and cfg.data.weak_column in df.columns
            else False,
            "label_source": df[cfg.data.label_source_column].fillna("").astype(str)
            if cfg.data.label_source_column and cfg.data.label_source_column in df.columns
            else "",
        }
    )
    records = df.to_dict("records")
    for name, task in cfg.data.tasks.items():
        out[name] = [_resolve_label(row, task) for row in records]
    if cfg.data.max_rows:
        out = out.head(int(cfg.data.max_rows)).reset_index(drop=True)
    return out


def load_extra_labels(
    paths: Iterable[Path], task_names: Iterable[str]
) -> dict[tuple[str, str], int]:
    known = set(task_names)
    labels: dict[tuple[str, str], int] = {}
    for path in paths:
        if not path.exists():
            raise ConfigError(f"extra label file not found: {path}")
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        id_col = _id_column(df, "doc_id")
        if "label" not in df.columns:
            raise ConfigError(f"{path}: extra label file requires a 'label' column")
        tasks = df["task"] if "task" in df.columns else pd.Series(["relevance"] * len(df))
        for doc_id, task, label in zip(
            df[id_col].astype(str), tasks.astype(str), df["label"], strict=True
        ):
            if task not in known:
                raise ConfigError(f"{path}: task {task!r} is not declared in data.tasks")
            value = pd.to_numeric(pd.Series([label]), errors="coerce").iloc[0]
            if pd.isna(value):
                continue
            number = int(value)
            if number in (0, 1):
                labels[(doc_id, task)] = number
    return labels


def load_documents(cfg: Config, tokenizer: Any) -> tuple[list[Example], dict[str, Any]]:
    path = cfg.data.path
    if not path.exists():
        raise ConfigError(f"data file not found: {path}")
    df = pd.read_csv(path, dtype=str, keep_default_na=False, low_memory=False)
    frame = prepare_frame(df, cfg)
    extra = load_extra_labels(cfg.data.extra_labels, cfg.task_names)

    examples: list[Example] = []
    for row in frame.to_dict("records"):
        doc_id = str(row["doc_id"])
        labels = {name: _coerce_label(row.get(name)) for name in cfg.task_names}
        for name in cfg.task_names:
            if (doc_id, name) in extra:
                labels[name] = extra[(doc_id, name)]
        if all(value is None for value in labels.values()):
            continue
        title = str(row["title"] or "")
        abstract = str(row["abstract"] or "")
        text = str(row["text"] or "")
        if cfg.data.input_mode == "title":
            abstract, text = "", ""
        elif cfg.data.input_mode == "title_abstract":
            text = ""
        document = compose_document_text(title, abstract, text)
        n_tokens = len(tokenizer(document, add_special_tokens=False, truncation=False)["input_ids"])
        examples.append(
            Example(
                doc_id=doc_id,
                group_id=str(row["group_id"] or doc_id),
                chunks=doc_to_chunks(document, tokenizer, cfg),
                labels=labels,
                weak=bool(row["weak"]),
                label_source=str(row["label_source"] or ""),
                n_tokens=n_tokens,
            )
        )

    stats: dict[str, Any] = {
        "n": len(examples),
        "input_mode": cfg.data.input_mode,
        "mean_chunks": float(np.mean([len(e.chunks) for e in examples])) if examples else 0.0,
        "tasks": {},
    }
    for name in cfg.task_names:
        values: list[int] = []
        for example in examples:
            value = example.labels.get(name)
            if value is not None:
                values.append(int(value))
        positives = int(sum(values))
        stats["tasks"][name] = {
            "labeled": len(values),
            "positive": positives,
            "negative": int(len(values) - positives),
            "missing": int(len(examples) - len(values)),
        }
    return examples, stats


def collate_examples(
    batch: list[Example],
    tokenizer: Any,
    *,
    max_length: int,
    task_names: Iterable[str],
) -> dict[str, Any]:
    all_chunks: list[str] = []
    owners: list[int] = []
    n_chunks: list[int] = []
    for index, example in enumerate(batch):
        chunks = example.chunks or [" "]
        all_chunks.extend(chunks)
        owners.extend([index] * len(chunks))
        n_chunks.append(len(chunks))
    encoded = tokenizer(
        all_chunks,
        truncation=True,
        max_length=max_length,
        padding=True,
        return_tensors="pt",
    )
    labels = {}
    for name in task_names:
        labels[name] = torch.tensor(
            [
                example.labels.get(name) if example.labels.get(name) is not None else -1
                for example in batch
            ],
            dtype=torch.long,
        )
    return {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "owners": torch.tensor(owners, dtype=torch.long),
        "n_chunks": torch.tensor(n_chunks, dtype=torch.long),
        "batch_size": len(batch),
        "labels": labels,
    }


def task_examples(examples: list[Example], task: str, cfg: Config) -> list[Example]:
    """Rows usable for evaluation of one task (label present, weak policy applied)."""

    task_cfg = cfg.data.tasks[task]
    selected = []
    for example in examples:
        if example.labels.get(task) is None:
            continue
        if cfg.data.eval_exclude_weak and task_cfg.eval_exclude_weak and example.weak:
            continue
        selected.append(example)
    return selected
