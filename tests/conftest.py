from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pb_multitask.config import (  # noqa: E402
    AdapterConfig,
    Config,
    CVConfig,
    DataConfig,
    EncoderConfig,
    TaskConfig,
    ThresholdConfig,
    TrainingConfig,
)
from pb_multitask.data import Example  # noqa: E402


class FakeTokenizer:
    """Deterministic tokenizer sufficient for chunking and collation tests."""

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size

    def _encode(self, text: str) -> list[int]:
        return [1 + (ord(character) % (self.vocab_size - 2)) for character in text] or [1]

    def __call__(
        self,
        text: str | list[str],
        *,
        add_special_tokens: bool = False,
        truncation: bool = False,
        max_length: int | None = None,
        padding: bool = False,
        return_tensors: str | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        single = isinstance(text, str)
        texts = [text] if single else list(text)
        encoded = [self._encode(item) for item in texts]
        if truncation and max_length is not None:
            encoded = [ids[:max_length] for ids in encoded]
        if return_tensors == "pt":
            length = max(len(ids) for ids in encoded)
            input_ids = torch.zeros((len(encoded), length), dtype=torch.long)
            attention = torch.zeros_like(input_ids)
            for row, ids in enumerate(encoded):
                input_ids[row, : len(ids)] = torch.tensor(ids)
                attention[row, : len(ids)] = 1
            return {"input_ids": input_ids, "attention_mask": attention}
        if single:
            return {"input_ids": encoded[0]}
        return {"input_ids": encoded}

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(int(value) % 128) for value in ids)

    def save_pretrained(self, path: str | Path) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "tokenizer.json").write_text("{}", encoding="utf-8")


class FakeEncoder(nn.Module):
    def __init__(self, hidden_size: int = 8, vocab_size: int = 128) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.projection = nn.Linear(hidden_size, hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> SimpleNamespace:
        hidden = self.projection(self.embedding(input_ids))
        return SimpleNamespace(last_hidden_state=hidden)


def make_example(
    doc_id: str,
    *,
    relevance: int | None = None,
    case: int | None = None,
    group_id: str | None = None,
    chunks: list[str] | None = None,
    weak: bool = False,
) -> Example:
    return Example(
        doc_id=doc_id,
        group_id=group_id or doc_id,
        chunks=chunks or ["alpha beta", "gamma"],
        labels={"relevance": relevance, "case": case},
        weak=weak,
        n_tokens=10,
    )


def tiny_config(tmp_path: Path, *, n_folds: int = 2) -> Config:
    tasks = {
        "relevance": TaskConfig(
            name="relevance",
            label_column="relevance",
            eval_exclude_weak=False,
            threshold=ThresholdConfig(policy="target_recall", target_recall=0.95),
        ),
        "case": TaskConfig(
            name="case",
            label_column="case",
            eval_exclude_weak=False,
            threshold=ThresholdConfig(policy="max_f1"),
            short_text=None,
        ),
    }
    return Config(
        data=DataConfig(
            path=tmp_path / "data.csv",
            tasks=tasks,
            eval_exclude_weak=False,
            primary_task="relevance",
        ),
        encoder=EncoderConfig(
            model_id="tiny", chunk_tokens=16, max_chunks=4, keep_first=2, max_length=16
        ),
        adapter=AdapterConfig(type="none"),
        training=TrainingConfig(
            epochs=1,
            batch_size=2,
            eval_batch_size=2,
            grad_accum=1,
            amp="false",
            patience=1,
        ),
        cv=CVConfig(n_folds=n_folds, val_frac=0.25),
        output_dir=tmp_path / "artifacts",
        device="cpu",
    )
