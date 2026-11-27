from __future__ import annotations

import torch
from conftest import FakeEncoder, FakeTokenizer, make_example, tiny_config

from pb_multitask.modeling import ChunkPoolEncoder, MultiTaskClassifier
from pb_multitask.trainer import Trainer


def _examples() -> list:
    rows = []
    for index in range(16):
        rows.append(
            make_example(
                f"d{index}",
                relevance=index % 2,
                case=(index // 2) % 2 if index % 5 else None,
                group_id=f"g{index}",
            )
        )
    return rows


def test_trainer_runs_one_epoch_and_scores_both_tasks(tmp_path) -> None:
    cfg = tiny_config(tmp_path, n_folds=2)
    examples = _examples()
    train, val = examples[:12], examples[12:]
    model = MultiTaskClassifier(
        ChunkPoolEncoder(FakeEncoder(hidden_size=8), hidden_size=8),
        ("relevance", "case"),
    )
    trainer = Trainer(model, FakeTokenizer(), cfg, torch.device("cpu"))
    info = trainer.fit(train, val, seed=1)
    assert info["best_epoch"] >= 1
    assert info["trainable"] > 0
    scores = trainer.predict(examples)
    assert scores["relevance"].shape == (16,)
    assert scores["case"].shape == (16,)
    metrics = trainer.evaluate(val)
    assert "relevance" in metrics
    assert metrics["relevance"]["n"] > 0
