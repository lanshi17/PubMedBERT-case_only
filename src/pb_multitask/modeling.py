"""Shared chunk-pool encoder and task-specific classification heads."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import AdapterConfig, Config


class ChunkPoolEncoder(nn.Module):
    """Encode chunks, then pool to ``L2(mean_all) || L2(mean_first_k)``."""

    def __init__(self, encoder: nn.Module, hidden_size: int, keep_first: int = 2) -> None:
        super().__init__()
        self.encoder = encoder
        self.hidden_size = int(hidden_size)
        self.keep_first = int(keep_first)

    def chunk_vectors(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        output = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = output.last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        summed = (hidden * mask).sum(dim=1)
        denominator = mask.sum(dim=1).clamp(min=1e-6)
        return summed / denominator

    def pool_doc(self, vectors: torch.Tensor) -> torch.Tensor:
        mean_all = F.normalize(vectors.mean(dim=0), dim=0, eps=1e-9)
        keep = max(1, min(self.keep_first, vectors.size(0)))
        mean_head = F.normalize(vectors[:keep].mean(dim=0), dim=0, eps=1e-9)
        return torch.cat([mean_all, mean_head], dim=0)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        owners: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        vectors = self.chunk_vectors(input_ids, attention_mask)
        features = []
        for index in range(batch_size):
            selected = vectors[owners == index]
            if selected.numel() == 0:
                selected = vectors.new_zeros((1, self.hidden_size))
            features.append(self.pool_doc(selected))
        return torch.stack(features, dim=0)


class MultiTaskClassifier(nn.Module):
    """One shared document feature, one linear head per task."""

    def __init__(
        self, encoder: ChunkPoolEncoder, task_names: Sequence[str], num_labels: int = 2
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.task_names = tuple(task_names)
        self.heads = nn.ModuleDict(
            {task: nn.Linear(2 * encoder.hidden_size, num_labels) for task in self.task_names}
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        owners: torch.Tensor,
        batch_size: int,
    ) -> dict[str, torch.Tensor]:
        features = self.encoder(input_ids, attention_mask, owners, batch_size)
        return {task: head(features) for task, head in self.heads.items()}

    def features(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        owners: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        return self.encoder(input_ids, attention_mask, owners, batch_size)


def apply_adapter(encoder: ChunkPoolEncoder, cfg: AdapterConfig) -> ChunkPoolEncoder:
    if cfg.type == "none":
        return encoder
    from peft import LoraConfig, TaskType, get_peft_model

    lora = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=cfg.r,
        lora_alpha=cfg.alpha,
        lora_dropout=cfg.dropout,
        use_dora=cfg.type == "dora",
        target_modules=list(cfg.target_modules),
    )
    encoder.encoder = get_peft_model(encoder.encoder, lora)
    return encoder


def build_tokenizer(cfg: Config) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        cfg.encoder.model_id, trust_remote_code=cfg.encoder.trust_remote_code
    )


def build_model(cfg: Config, task_names: Sequence[str] | None = None) -> MultiTaskClassifier:
    from transformers import AutoModel

    names = tuple(task_names or cfg.task_names)
    encoder = AutoModel.from_pretrained(
        cfg.encoder.model_id, trust_remote_code=cfg.encoder.trust_remote_code
    )
    hidden_size = int(encoder.config.hidden_size)
    chunk_encoder = ChunkPoolEncoder(encoder, hidden_size, keep_first=cfg.encoder.keep_first)
    chunk_encoder = apply_adapter(chunk_encoder, cfg.adapter)
    return MultiTaskClassifier(chunk_encoder, names)


def trainable_parameters(model: nn.Module) -> tuple[int, int]:
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    total = sum(parameter.numel() for parameter in model.parameters())
    return trainable, total


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)
