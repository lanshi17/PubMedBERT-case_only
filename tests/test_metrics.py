from __future__ import annotations

import numpy as np
import pytest

from pb_multitask.decisions import DecisionLabels, ShortTextRule, task_decision
from pb_multitask.metrics import (
    apply_temperature,
    binary_metrics,
    expected_calibration_error,
    fit_temperature,
    select_threshold,
    threshold_max_f1,
    threshold_target_precision,
    threshold_target_recall,
)


def test_threshold_max_f1_recovers_separable_boundary() -> None:
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    threshold = threshold_max_f1(y, scores)
    assert 0.2 < threshold <= 0.8


def test_target_precision_and_recall() -> None:
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.4, 0.35, 0.8])
    assert threshold_target_precision(y, scores, 1.0) > 0.4
    assert threshold_target_recall(y, scores, 1.0) <= 0.35


def test_select_threshold_dispatch() -> None:
    y = np.array([0, 1])
    scores = np.array([0.2, 0.8])
    assert select_threshold(y, scores, policy="max_f1") == threshold_max_f1(y, scores)
    with pytest.raises(ValueError):
        select_threshold(y, scores, policy="unknown")


def test_binary_metrics_shape() -> None:
    metrics = binary_metrics(np.array([0, 1]), np.array([0.2, 0.8]), 0.5)
    assert metrics["confusion_matrix"] == {"tn": 1, "fp": 0, "fn": 0, "tp": 1}
    assert metrics["ap"] == 1.0


def test_temperature_is_finite_and_monotone() -> None:
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.4, 0.6, 0.9])
    temperature = fit_temperature(y, scores)
    assert 0.05 <= temperature <= 5.0
    calibrated = apply_temperature(scores, temperature)
    assert np.all(np.diff(calibrated) > 0)
    assert expected_calibration_error(y, calibrated) < 0.5


def test_task_decision_short_text_abstains() -> None:
    labels = DecisionLabels(positive="case", review="insufficient", negative="non-case")
    short = ShortTextRule(min_tokens=128, short_threshold=0.75)
    assert task_decision(0.9, 100, threshold=0.5, review_margin=0.05, labels=labels, short_text=short) == "case"
    assert task_decision(0.6, 100, threshold=0.5, review_margin=0.05, labels=labels, short_text=short) == "insufficient"
    assert task_decision(0.4, 100, threshold=0.5, review_margin=0.05, labels=labels, short_text=short) == "non-case"
    assert task_decision(0.9, 500, threshold=0.5, review_margin=0.05, labels=labels) == "case"
    assert task_decision(0.48, 500, threshold=0.5, review_margin=0.05, labels=labels) == "insufficient"
    assert task_decision(0.4, 500, threshold=0.5, review_margin=0.05, labels=labels) == "non-case"
