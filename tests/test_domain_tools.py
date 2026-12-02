from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from augment_cjk import is_cjk, mirror_labels  # noqa: E402
from calibrate_thresholds import pick, sweep, weights_for  # noqa: E402
from eval_gold import confusion, scores_metrics  # noqa: E402
from eval_multilingual import detect_language  # noqa: E402
from export_ls_annotations import consensus, parse_result  # noqa: E402
from validate_domain import validate_dataset, validate_gold  # noqa: E402

TASKS = ["relevance", "case", "variant"]


def _dataset(rows: list[dict[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_dataset_accepts_canonical_rows() -> None:
    frame = _dataset(
        [
            {"doc_id": "d1", "title": "a", "abstract": "", "text": "", "relevance": "1", "case": "1", "variant": "1"},
            {"doc_id": "d2", "title": "b", "abstract": "", "text": "", "relevance": "0", "case": "0", "variant": "0"},
        ]
    )
    errors, summary = validate_dataset(frame, TASKS)
    assert errors == []
    assert summary["tasks"]["variant"] == {"labelled": 2, "positive": 1, "missing": 0}


def test_dataset_rejects_duplicates_and_bad_labels() -> None:
    frame = _dataset(
        [
            {"doc_id": "d1", "title": "a", "relevance": "1", "case": "1", "variant": "2"},
            {"doc_id": "d1", "title": "b", "relevance": "1", "case": "1", "variant": "1"},
        ]
    )
    errors, _ = validate_dataset(frame, TASKS)
    assert any("duplicated doc_id" in error for error in errors)
    assert any("outside 0/1/empty" in error for error in errors)


def test_dataset_rejects_rows_without_text() -> None:
    frame = _dataset([{"doc_id": "d1", "title": "", "abstract": " ", "text": "", "relevance": "1", "case": "", "variant": ""}])
    errors, _ = validate_dataset(frame, TASKS)
    assert any("no title/abstract/text" in error for error in errors)


def test_dataset_rejects_single_class() -> None:
    frame = _dataset(
        [
            {"doc_id": "d1", "title": "a", "relevance": "1", "case": "", "variant": "1"},
            {"doc_id": "d2", "title": "b", "relevance": "1", "case": "", "variant": "1"},
        ]
    )
    errors, _ = validate_dataset(frame, TASKS)
    assert any("only one class" in error for error in errors)


def test_gold_requires_known_ids_and_binary_labels() -> None:
    gold = pd.DataFrame(
        [
            {"doc_id": "d1", "variant": "1", "reviewer": "r", "reviewed_at": "2026-11-27"},
            {"doc_id": "zz", "variant": "2", "reviewer": "r", "reviewed_at": "2026-11-27"},
        ]
    )
    errors, warnings, summary = validate_gold(gold, {"d1"}, ["variant"])
    assert any("not present in the dataset" in error for error in errors)
    assert any("must be 0/1" in error for error in errors)
    assert any("only 2 rows" in warning for warning in warnings)
    assert summary["tasks"]["variant"]["n"] == 1


def test_gold_may_cover_only_the_new_task() -> None:
    gold = pd.DataFrame(
        [{"doc_id": "d1", "variant": "1", "reviewer": "r", "reviewed_at": "2026-11-27"}]
    )
    errors, warnings, summary = validate_gold(gold, {"d1"}, TASKS)
    assert errors == []
    assert any("no 'relevance' column" in warning for warning in warnings)
    assert "variant" in summary["tasks"]


def test_confusion_and_threshold_metrics() -> None:
    y = np.array([1, 1, 0, 0])
    scores = np.array([0.9, 0.4, 0.6, 0.1])
    counts = confusion(y, (scores >= 0.5).astype(int))
    assert counts == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
    metrics = scores_metrics(y, scores, 0.5)
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5
    assert metrics["ap"] is not None and 0.0 < metrics["ap"] < 1.0


def test_metrics_handle_single_class() -> None:
    metrics = scores_metrics(np.array([1, 1]), np.array([0.2, 0.3]), 0.5)
    assert metrics["ap"] is None and metrics["auc"] is None
    assert metrics["recall"] == 0.0


def test_parse_label_studio_result() -> None:
    result = [
        {"from_name": "case", "value": {"choices": ["case"]}},
        {"from_name": "variant", "value": {"choices": ["no_variant"]}},
        {"from_name": "reason_code", "value": {"choices": ["case_no_variant"]}},
        {"from_name": "notes", "value": {"text": ["VUS, phenotype unclear"]}},
    ]
    parsed = parse_result(result)
    assert parsed == {
        "case": "1",
        "variant": "0",
        "reason_code": "case_no_variant",
        "notes": "VUS, phenotype unclear",
    }


def test_consensus_requires_agreement() -> None:
    agreed = [
        {"case": "1", "variant": "1", "reason_code": "case_variant", "notes": "a"},
        {"case": "1", "variant": "1", "reason_code": "case_variant", "notes": "b"},
    ]
    labels, conflicts = consensus(agreed)
    assert labels is not None and labels["case"] == "1" and labels["variant"] == "1"
    assert conflicts == []
    split = [agreed[0], {**agreed[1], "variant": "0"}]
    labels, conflicts = consensus(split)
    assert labels is None
    assert len(conflicts) == 2


def test_detect_language_by_script_and_stopwords() -> None:
    assert detect_language("Rett 综合征患儿 MECP2 基因突变") == "zh"
    assert detect_language("Rett 症候群の患者では MECP2 遺伝子の変異を認めた") == "ja"
    assert detect_language("Пациент с мутацией гена MECP2 и синдромом Ретта") == "ru"
    assert detect_language("The patient was a boy with a MECP2 mutation and Rett syndrome") == "en"
    assert detect_language("El paciente era un niño con una mutación en el gen MECP2") == "es"
    assert detect_language("12345") == "unknown"


def test_is_cjk_threshold() -> None:
    assert is_cjk("Rett 综合征患儿 MECP2 基因新发突变一例")
    assert not is_cjk("The patient carried a de novo MECP2 mutation")
    assert not is_cjk("12345")


def test_mirror_labels_copies_only_augmented_documents() -> None:
    labels = pd.DataFrame(
        [
            {"doc_id": "d1", "task": "variant", "label": "1"},
            {"doc_id": "d2", "task": "case", "label": "0"},
        ]
    )
    combined = mirror_labels(labels, {"d1"}, "_cjk")
    assert len(combined) == 3
    assert set(combined.doc_id) == {"d1", "d2", "d1_cjk"}
    assert combined[combined.doc_id == "d1_cjk"].label.item() == "1"


def test_prevalence_weights_rescale_classes() -> None:
    y = np.array([1, 0, 0, 0])
    w = weights_for(y, 0.5)
    assert w[0] == pytest.approx(2.0)
    assert w[1] == pytest.approx(0.5 / 0.75)


def test_sweep_and_pick_precision_target() -> None:
    y = np.array([1, 1, 0, 0])
    scores = np.array([0.9, 0.4, 0.6, 0.1])
    table = sweep(y, scores, weights_for(y, None))
    choice = pick(table, target_precision=0.9, target_recall=None)
    assert choice is not None and choice["precision"] >= 0.9
    assert choice["threshold"] >= 0.9 - 1e-9
