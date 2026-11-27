from __future__ import annotations

import pytest
import torch
from conftest import make_example

from pb_multitask.losses import MultiTaskLoss, class_weights


def test_missing_task_is_masked() -> None:
    loss_fn = MultiTaskLoss(
        {"relevance": 1.0, "case": 1.0},
        {"relevance": torch.ones(2), "case": None},
    )
    logits = {"relevance": torch.randn(2, 2), "case": torch.randn(2, 2)}
    labels = {"relevance": torch.tensor([0, 1]), "case": torch.tensor([-1, -1])}
    loss, per_task = loss_fn(logits, labels)
    assert torch.isfinite(loss)
    assert set(per_task) == {"relevance"}


def test_no_valid_labels_raises() -> None:
    loss_fn = MultiTaskLoss({"relevance": 1.0}, {"relevance": None})
    with pytest.raises(ValueError, match="no valid"):
        loss_fn({"relevance": torch.randn(2, 2)}, {"relevance": torch.tensor([-1, -1])})


def test_balanced_class_weights() -> None:
    examples = [
        make_example("a", relevance=1),
        make_example("b", relevance=1),
        make_example("c", relevance=0),
        make_example("d", relevance=None),
    ]
    weights = class_weights(examples, "relevance", "balanced", torch.device("cpu"))
    assert weights is not None
    assert weights[0] > weights[1]


def test_none_class_weight_returns_none() -> None:
    examples = [make_example("a", relevance=1)]
    assert class_weights(examples, "relevance", "none", torch.device("cpu")) is None
