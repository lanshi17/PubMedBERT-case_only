"""Masked multi-task loss and class weighting."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import Example


def class_weights(
    examples: Iterable[Example], task: str, mode: str, device: torch.device
) -> torch.Tensor | None:
    labels: list[int] = []
    for example in examples:
        value = example.labels.get(task)
        if value is not None:
            labels.append(int(value))
    if mode == "none" or not labels:
        return None
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=2)
    weights = len(labels) / (2.0 * np.maximum(counts, 1))
    return torch.tensor(weights, dtype=torch.float32, device=device)


class MultiTaskLoss(nn.Module):
    """Weighted sum of per-task cross-entropy; missing labels are masked."""

    def __init__(
        self,
        task_weights: dict[str, float],
        class_weights_by_task: dict[str, torch.Tensor | None],
    ) -> None:
        super().__init__()
        self.task_weights = dict(task_weights)
        self.class_weights = dict(class_weights_by_task)

    def forward(
        self, logits: dict[str, torch.Tensor], labels: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, float]]:
        total: torch.Tensor | None = None
        denominator = 0.0
        per_task: dict[str, float] = {}
        for task, task_logits in logits.items():
            target = labels[task]
            mask = target >= 0
            if not bool(mask.any()):
                continue
            weight = self.class_weights.get(task)
            if weight is not None:
                weight = weight.to(task_logits.device)
            loss = F.cross_entropy(task_logits[mask], target[mask], weight=weight)
            task_weight = float(self.task_weights.get(task, 1.0))
            total = loss * task_weight if total is None else total + loss * task_weight
            denominator += task_weight
            per_task[task] = float(loss.detach().cpu())
        if total is None or denominator == 0:
            raise ValueError("batch contains no valid task labels")
        return total / denominator, per_task
