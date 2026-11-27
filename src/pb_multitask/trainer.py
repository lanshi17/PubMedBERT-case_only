"""Training loop for the shared encoder and per-task heads."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import get_linear_schedule_with_warmup

from .config import Config
from .data import Example, collate_examples, task_examples
from .losses import MultiTaskLoss, class_weights
from .metrics import binary_metrics, threshold_max_f1


class ChunkDataset(Dataset):
    def __init__(self, examples: list[Example]) -> None:
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> Example:
        return self.examples[index]


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        cfg: Config,
        device: torch.device,
        task_names: Sequence[str] | None = None,
    ) -> None:
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.device = device
        self.task_names = tuple(task_names or cfg.task_names)

    def _loader(self, examples: list[Example], *, shuffle: bool, batch_size: int) -> DataLoader:
        return DataLoader(
            ChunkDataset(examples),
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=self.cfg.training.num_workers,
            collate_fn=lambda batch: collate_examples(
                batch,
                self.tokenizer,
                max_length=self.cfg.encoder.max_length,
                task_names=self.task_names,
            ),
        )

    def _forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        return self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            owners=batch["owners"],
            batch_size=batch["batch_size"],
        )

    def fit(
        self,
        train: list[Example],
        val: list[Example] | None = None,
        *,
        epochs: int | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        set_seed(self.cfg.seed if seed is None else seed)
        epochs = int(epochs or self.cfg.training.epochs)
        weights = {
            task: class_weights(train, task, self.cfg.data.tasks[task].class_weight, self.device)
            for task in self.task_names
        }
        loss_fn = MultiTaskLoss(
            {task: self.cfg.data.tasks[task].weight for task in self.task_names}, weights
        )

        train_loader = self._loader(train, shuffle=True, batch_size=self.cfg.training.batch_size)
        decay, no_decay = [], []
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            if parameter.ndim == 1 or name.endswith(".bias"):
                no_decay.append(parameter)
            else:
                decay.append(parameter)
        optimizer = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": self.cfg.training.weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=self.cfg.training.lr,
        )
        steps_per_epoch = max(1, math.ceil(len(train_loader) / self.cfg.training.grad_accum))
        total_steps = steps_per_epoch * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            int(total_steps * self.cfg.training.warmup_ratio),
            total_steps,
        )
        use_amp = self.device.type == "cuda" and self.cfg.training.amp != "false"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        history: list[dict[str, Any]] = []
        best_score = -1.0
        best_epoch = -1
        best_state: dict[str, torch.Tensor] | None = None
        patience = 0
        started = time.time()

        for epoch in range(1, epochs + 1):
            self.model.train()
            running, seen = 0.0, 0
            optimizer.zero_grad(set_to_none=True)
            for step, batch in enumerate(train_loader, start=1):
                labels = {
                    task: values.to(self.device) for task, values in batch.pop("labels").items()
                }
                batch_size = int(batch.pop("batch_size"))
                batch = {key: value.to(self.device) for key, value in batch.items()}
                batch["batch_size"] = batch_size
                with torch.amp.autocast(self.device.type, enabled=use_amp):
                    logits = self._forward(batch)
                    loss, _ = loss_fn(logits, labels)
                scaler.scale(loss).backward()
                running += float(loss.detach().cpu()) * labels[self.task_names[0]].size(0)
                seen += int(labels[self.task_names[0]].size(0))
                if step % self.cfg.training.grad_accum == 0 or step == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in self.model.parameters() if p.requires_grad],
                        self.cfg.training.grad_clip,
                    )
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

            entry: dict[str, Any] = {"epoch": epoch, "train_loss": running / max(seen, 1)}
            if val:
                metrics = self.evaluate(val)
                score = self._monitor_value(metrics)
                entry["val"] = metrics
                entry["monitor"] = score
                if score > best_score + 1e-6:
                    best_score, best_epoch = score, epoch
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in self.model.state_dict().items()
                    }
                    patience = 0
                else:
                    patience += 1
                print(
                    f"epoch {epoch}/{epochs} loss={entry['train_loss']:.4f} monitor={score:.4f}",
                    flush=True,
                )
            else:
                print(f"epoch {epoch}/{epochs} loss={entry['train_loss']:.4f}", flush=True)
            history.append(entry)
            if val and patience >= self.cfg.training.patience:
                print(f"early stop at epoch {epoch}", flush=True)
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        elif val is not None and best_epoch < 0:
            raise RuntimeError("validation produced no usable monitor value")

        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        return {
            "best_epoch": best_epoch if val is not None else epochs,
            "best_monitor": best_score if val is not None else None,
            "history": history,
            "trainable": trainable,
            "total": total,
            "elapsed_sec": round(time.time() - started, 1),
        }

    def _monitor_value(self, metrics: dict[str, dict[str, Any]]) -> float:
        monitor = self.cfg.training.monitor
        if monitor == "mean_ap":
            values = [value["ap"] for value in metrics.values() if value.get("ap") is not None]
            return float(np.mean(values)) if values else -1.0
        task = monitor[: -len("_ap")]
        value = metrics.get(task, {}).get("ap")
        return float(value) if value is not None else -1.0

    @torch.inference_mode()
    def predict(self, examples: list[Example]) -> dict[str, np.ndarray]:
        self.model.eval()
        loader = self._loader(examples, shuffle=False, batch_size=self.cfg.training.eval_batch_size)
        collected: dict[str, list[np.ndarray]] = {task: [] for task in self.task_names}
        for batch in loader:
            batch.pop("labels", None)
            batch_size = int(batch.pop("batch_size"))
            batch = {key: value.to(self.device) for key, value in batch.items()}
            batch["batch_size"] = batch_size
            logits = self._forward(batch)
            for task in self.task_names:
                probabilities = torch.softmax(logits[task], dim=-1)[:, 1]
                collected[task].append(probabilities.detach().cpu().numpy())
        return {
            task: np.concatenate(values) if values else np.zeros(0, dtype=float)
            for task, values in collected.items()
        }

    def evaluate(self, examples: list[Example]) -> dict[str, dict[str, Any]]:
        scores = self.predict(examples)
        result: dict[str, dict[str, Any]] = {}
        for task in self.task_names:
            selected = task_examples(examples, task, self.cfg)
            if not selected:
                continue
            selected_ids = {id(example) for example in selected}
            indices = [
                index for index, example in enumerate(examples) if id(example) in selected_ids
            ]
            labels: list[int] = []
            for index in indices:
                value = examples[index].labels.get(task)
                if value is not None:
                    labels.append(int(value))
            y = np.asarray(labels, dtype=int)
            task_scores = scores[task][indices]
            if len(np.unique(y)) < 2:
                result[task] = {"n": int(len(y)), "ap": None, "f1": None}
                continue
            threshold = threshold_max_f1(y, task_scores)
            metrics = binary_metrics(y, task_scores, threshold)
            result[task] = metrics
        return result
