from __future__ import annotations

from pathlib import Path

import pandas as pd
from conftest import FakeTokenizer, tiny_config

from pb_multitask.data import chunk_text, collate_examples, load_documents, prepare_frame


def _csv(path: Path) -> Path:
    frame = pd.DataFrame(
        [
            {
                "doc_id": "d1",
                "group_id": "g1",
                "title": "A case report of prenatal deletion",
                "abstract": "We report a fetus.",
                "text": "Full text one.",
                "relevance": "1",
                "case": "1",
                "weak": "0",
                "label_source": "human",
            },
            {
                "doc_id": "d2",
                "group_id": "g2",
                "title": "A cohort study",
                "abstract": "We followed 100 patients.",
                "text": "Full text two.",
                "relevance": "1",
                "case": "0",
                "weak": "0",
                "label_source": "human",
            },
            {
                "doc_id": "d3",
                "group_id": "g3",
                "title": "A review",
                "abstract": "",
                "text": "",
                "relevance": "0",
                "case": "",
                "weak": "1",
                "label_source": "model",
            },
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def test_load_documents_masks_missing_case_label(tmp_path: Path) -> None:
    cfg = tiny_config(tmp_path)
    _csv(cfg.data.path)
    examples, stats = load_documents(cfg, FakeTokenizer())
    assert len(examples) == 3
    assert examples[0].labels == {"relevance": 1, "case": 1}
    assert examples[2].labels["case"] is None
    assert stats["tasks"]["case"]["labeled"] == 2
    assert stats["tasks"]["case"]["missing"] == 1
    assert stats["tasks"]["relevance"]["positive"] == 2


def test_title_mode_drops_abstract_and_text(tmp_path: Path) -> None:
    cfg = tiny_config(tmp_path)
    cfg = cfg.__class__(
        **{
            **cfg.__dict__,
            "data": cfg.data.__class__(**{**cfg.data.__dict__, "input_mode": "title"}),
        }
    )
    _csv(cfg.data.path)
    examples, _ = load_documents(cfg, FakeTokenizer())
    assert examples[0].chunks
    assert "Full text one." not in " ".join(examples[0].chunks)


def test_design_regex_labels(tmp_path: Path) -> None:
    cfg = tiny_config(tmp_path)
    cfg = cfg.__class__(
        **{
            **cfg.__dict__,
            "data": cfg.data.__class__(**{**cfg.data.__dict__, "input_mode": "title"}),
        }
    )
    cfg.data.tasks["case"].__dict__["label_mode"] = "design_regex"
    cfg.data.tasks["case"].__dict__["positive_regex"] = r"^case report"
    cfg.data.tasks["case"].__dict__["negative_regex"] = r"cohort|review"
    frame = pd.DataFrame(
        [
            {
                "doc_id": "d1",
                "title": "A case report of ...",
                "design": "Case Report",
                "relevance": "1",
            },
            {"doc_id": "d2", "title": "A cohort", "design": "cohort", "relevance": "1"},
            {"doc_id": "d3", "title": "Other", "design": "other", "relevance": "1"},
        ]
    )
    prepared = prepare_frame(frame, cfg)
    values = prepared["case"].tolist()
    assert values[0] == 1
    assert values[1] == 0
    assert pd.isna(values[2])


def test_chunk_text_keeps_head_and_samples_tail() -> None:
    tokenizer = FakeTokenizer()
    text = "abcdefghijklmnopqrstuvwxyz" * 10
    chunks = chunk_text(text, tokenizer, chunk_tokens=8, max_chunks=3, keep_first=1)
    assert len(chunks) == 3
    assert chunks[0] == tokenizer.decode(tokenizer(text[:8])["input_ids"])


def test_collate_masks_missing_labels() -> None:
    examples = [
        type("E", (), {"chunks": ["a", "b"], "labels": {"relevance": 1, "case": None}})(),
        type("E", (), {"chunks": ["c"], "labels": {"relevance": 0, "case": 1}})(),
    ]
    batch = collate_examples(
        examples, FakeTokenizer(), max_length=8, task_names=("relevance", "case")
    )
    assert batch["input_ids"].shape[0] == 3
    assert batch["owners"].tolist() == [0, 0, 1]
    assert batch["labels"]["relevance"].tolist() == [1, 0]
    assert batch["labels"]["case"].tolist() == [-1, 1]
