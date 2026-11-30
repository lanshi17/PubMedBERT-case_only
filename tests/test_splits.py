from __future__ import annotations

import numpy as np
from conftest import make_example, tiny_config

from pb_multitask.splits import build_strata, split_cv, split_train_val


def _examples(n_groups: int = 10) -> list:
    examples = []
    for group in range(n_groups):
        for offset in range(2):
            index = group * 2 + offset
            examples.append(
                make_example(
                    f"d{index}",
                    relevance=index % 2,
                    case=(index // 2) % 2,
                    group_id=f"g{group}",
                )
            )
    return examples


def test_grouped_cv_has_no_group_leakage(tmp_path) -> None:
    cfg = tiny_config(tmp_path, n_folds=2)
    examples = _examples()
    splits = split_cv(examples, cfg)
    for train_idx, test_idx in splits:
        train_groups = {examples[int(i)].group_id for i in train_idx}
        test_groups = {examples[int(i)].group_id for i in test_idx}
        assert not train_groups & test_groups
        assert len(test_idx) == 10


def test_inner_validation_has_no_group_leakage(tmp_path) -> None:
    cfg = tiny_config(tmp_path, n_folds=2)
    examples = _examples()
    train_idx, _ = split_cv(examples, cfg)[0]
    inner_train, inner_val = split_train_val(examples, train_idx, cfg)
    train_groups = {examples[int(i)].group_id for i in inner_train}
    val_groups = {examples[int(i)].group_id for i in inner_val}
    assert not train_groups & val_groups
    assert len(inner_val) > 0


def test_composite_strata_encode_both_tasks(tmp_path) -> None:
    cfg = tiny_config(tmp_path, n_folds=2)
    strata = build_strata(_examples(), cfg)
    assert len(np.unique(strata)) == 4


def test_rare_strata_are_merged() -> None:
    from pb_multitask.splits import _collapse_rare

    codes = np.array([0] * 8 + [1] * 8 + [2])
    collapsed = _collapse_rare(codes, 5)
    assert set(collapsed.tolist()) == {0, 1}
    assert (collapsed == 2).sum() == 0
