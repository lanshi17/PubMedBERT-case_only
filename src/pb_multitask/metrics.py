"""Binary metrics, threshold selection, calibration, and decision guards."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def threshold_candidates(scores: np.ndarray) -> np.ndarray:
    unique = np.unique(np.asarray(scores, dtype=float))
    if unique.size == 0:
        return np.array([0.5])
    return np.unique(
        np.concatenate(([0.0], (unique[:-1] + unique[1:]) / 2.0, [unique[-1] + 1e-6, 1.0]))
    )


def binary_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(scores, dtype=float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y)) > 1
    return {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "negatives": int(len(y) - y.sum()),
        "threshold": float(threshold),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "f2": float(fbeta_score(y, pred, beta=2, zero_division=0)),
        "ap": float(average_precision_score(y, p)) if both else None,
        "roc_auc": float(roc_auc_score(y, p)) if both else None,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "predicted_positive": int(pred.sum()),
        "mean_score_positive": float(p[y == 1].mean()) if (y == 1).any() else None,
        "mean_score_negative": float(p[y == 0].mean()) if (y == 0).any() else None,
    }


def threshold_max_f1(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(scores, dtype=float)
    best_t, best = 0.5, (-1.0, -1.0, -1.0)
    for threshold in threshold_candidates(p):
        pred = p >= threshold
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        if (f1, precision, recall) > best:
            best, best_t = (f1, precision, recall), float(threshold)
    return best_t


def threshold_target_precision(
    y_true: np.ndarray, scores: np.ndarray, target: float = 0.90
) -> float:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(scores, dtype=float)
    best_t, best_recall = None, -1.0
    for threshold in threshold_candidates(p):
        pred = p >= threshold
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        if precision + 1e-12 >= target and recall > best_recall:
            best_t, best_recall = float(threshold), recall
    return best_t if best_t is not None else threshold_max_f1(y, p)


def threshold_target_recall(y_true: np.ndarray, scores: np.ndarray, target: float = 0.95) -> float:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(scores, dtype=float)
    best_t, best_precision = None, -1.0
    for threshold in threshold_candidates(p):
        pred = p >= threshold
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        if recall + 1e-12 >= target and precision > best_precision:
            best_t, best_precision = float(threshold), precision
    if best_t is None:
        return float(p.min()) - 1e-6
    return best_t


def select_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    policy: str,
    target_precision: float = 0.90,
    target_recall: float = 0.95,
) -> float:
    if policy == "max_f1":
        return threshold_max_f1(y_true, scores)
    if policy == "target_precision":
        return threshold_target_precision(y_true, scores, target_precision)
    if policy == "target_recall":
        return threshold_target_recall(y_true, scores, target_recall)
    raise ValueError(f"unknown threshold policy: {policy}")


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probs, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    error = 0.0
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        mask = (p >= low) & (p < high if high < 1.0 else p <= high)
        if not mask.any():
            continue
        error += float(mask.mean()) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return error


def _logit(probs: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def fit_temperature(
    y_true: np.ndarray, probs: np.ndarray, grid: Iterable[float] | None = None
) -> float:
    """Grid-search a scalar temperature that minimises binary NLL."""

    y = np.asarray(y_true, dtype=float)
    logits = _logit(probs)
    candidates = np.asarray(list(grid) if grid is not None else np.linspace(0.05, 5.0, 100))
    best_t, best_nll = 1.0, float("inf")
    for temperature in candidates:
        if temperature <= 0:
            continue
        calibrated = 1.0 / (1.0 + np.exp(-logits / temperature))
        calibrated = np.clip(calibrated, 1e-6, 1.0 - 1e-6)
        nll = -float(np.mean(y * np.log(calibrated) + (1.0 - y) * np.log(1.0 - calibrated)))
        if nll < best_nll:
            best_t, best_nll = float(temperature), nll
    return best_t


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    logits = _logit(probs)
    return 1.0 / (1.0 + np.exp(-logits / max(temperature, 1e-6)))


def guarded_decision(
    score: float,
    n_tokens: int | None,
    *,
    threshold: float,
    review_margin: float,
    min_tokens: int = 128,
    short_threshold: float = 0.75,
) -> str:
    """Map P(case) to ``case`` / ``non-case`` / ``insufficient``.

    Short documents need the higher ``short_threshold`` for a positive call;
    scores between the normal threshold and that bar abstain.
    """

    if n_tokens is not None and n_tokens < min_tokens:
        if score >= short_threshold:
            return "case"
        if score < threshold:
            return "non-case"
        return "insufficient"
    if score >= threshold:
        return "case"
    if score >= threshold - review_margin:
        return "insufficient"
    return "non-case"
