from __future__ import annotations

import pytest
import torch
from conftest import FakeEncoder

from pb_multitask.config import AdapterConfig
from pb_multitask.modeling import ChunkPoolEncoder, MultiTaskClassifier, apply_adapter


def test_shared_features_and_two_heads() -> None:
    encoder = ChunkPoolEncoder(FakeEncoder(hidden_size=8), hidden_size=8)
    model = MultiTaskClassifier(encoder, ("relevance", "case"))
    input_ids = torch.randint(0, 100, (5, 6))
    attention = torch.ones_like(input_ids)
    owners = torch.tensor([0, 0, 0, 1, 1])
    features = model.features(input_ids, attention, owners, batch_size=2)
    logits = model(input_ids, attention, owners, batch_size=2)
    assert features.shape == (2, 16)
    assert logits["relevance"].shape == (2, 2)
    assert logits["case"].shape == (2, 2)


def test_pooled_halves_are_l2_normalized() -> None:
    encoder = ChunkPoolEncoder(FakeEncoder(hidden_size=8), hidden_size=8)
    pooled = encoder.pool_doc(torch.randn(5, 8))
    assert torch.allclose(pooled[:8].norm(), torch.tensor(1.0), atol=1e-5)
    assert torch.allclose(pooled[8:].norm(), torch.tensor(1.0), atol=1e-5)


def test_dora_adapter_trains_and_runs() -> None:
    pytest.importorskip("peft")
    from transformers import BertConfig, BertModel

    config = BertConfig(
        vocab_size=128,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
    )
    encoder = ChunkPoolEncoder(BertModel(config), hidden_size=16)
    encoder = apply_adapter(
        encoder,
        AdapterConfig(type="dora", r=2, alpha=4, dropout=0.0, target_modules=("query", "value")),
    )
    trainable = sum(
        parameter.numel() for parameter in encoder.parameters() if parameter.requires_grad
    )
    assert trainable > 0
    input_ids = torch.randint(0, 100, (2, 5))
    output = encoder(input_ids, torch.ones_like(input_ids), torch.tensor([0, 1]), batch_size=2)
    assert output.shape == (2, 32)
