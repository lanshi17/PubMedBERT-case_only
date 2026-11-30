"""Group-aware cross-validation and inner validation splits."""

from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.model_selection import (
    GroupShuffleSplit,
    StratifiedGroupKFold,
    StratifiedKFold,
    StratifiedShuffleSplit,
)

from .config import Config
from .data import Example


def _primary_labels(examples: list[Example], task: str) -> np.ndarray:
    return np.asarray(
        [
            example.labels.get(task) if example.labels.get(task) is not None else -1
            for example in examples
        ],
        dtype=int,
    )


def _collapse_rare(codes: np.ndarray, n_folds: int) -> np.ndarray:
    """Merge strata smaller than ``n_folds`` into the largest usable stratum.

    Stratified k-fold needs every class to appear in every fold; singleton cells
    (for example one document with a missing primary label) would otherwise make
    the whole split impossible.
    """

    counts = Counter(codes.tolist())
    if not counts:
        return codes
    fallback = max(counts, key=lambda code: counts[code])
    collapsed = codes.copy()
    for code, count in counts.items():
        if code != fallback and count < n_folds:
            collapsed[collapsed == code] = fallback
    return collapsed


def build_strata(examples: list[Example], cfg: Config) -> np.ndarray:
    """Composite strata when every cell is populated; otherwise the primary task.

    Composite codes encode every task label (missing = 0, negative = 1,
    positive = 2) in base 3. Rare cells make stratified k-fold impossible, so
    the function falls back to the primary task labels.
    """

    tasks = list(cfg.task_names)
    codes = []
    for example in examples:
        code = 0
        for index, task in enumerate(tasks):
            value = example.labels.get(task)
            code += (value + 1 if value is not None else 0) * (3**index)
        codes.append(code)
    composite = _collapse_rare(np.asarray(codes, dtype=int), cfg.cv.n_folds)
    counts = Counter(composite.tolist())
    if counts and len(counts) >= 2 and min(counts.values()) >= cfg.cv.n_folds:
        return composite

    primary = _collapse_rare(_primary_labels(examples, cfg.primary_task), cfg.cv.n_folds)
    primary_counts = Counter(primary.tolist())
    if primary_counts and len(primary_counts) >= 2 and min(primary_counts.values()) >= cfg.cv.n_folds:
        return primary
    raise ValueError(
        "not enough examples per class for stratified cross-validation; "
        f"primary counts={dict(primary_counts)}; reduce cv.n_folds or add labels"
    )


def split_cv(examples: list[Example], cfg: Config) -> list[tuple[np.ndarray, np.ndarray]]:
    strata = build_strata(examples, cfg)
    groups = np.asarray([example.group_id for example in examples])
    has_groups = len(set(groups.tolist())) < len(groups)

    if has_groups:
        splitter = StratifiedGroupKFold(
            n_splits=cfg.cv.n_folds, shuffle=True, random_state=cfg.cv.seed
        )
        splits = list(splitter.split(np.zeros(len(examples)), strata, groups))
    else:
        splitter = StratifiedKFold(n_splits=cfg.cv.n_folds, shuffle=True, random_state=cfg.cv.seed)
        splits = list(splitter.split(np.zeros(len(examples)), strata))

    primary = _primary_labels(examples, cfg.primary_task)
    for fold, (train_idx, test_idx) in enumerate(splits):
        for name, indices in (("train", train_idx), ("test", test_idx)):
            if len(np.unique(primary[indices])) < 2:
                raise ValueError(
                    f"fold {fold} {name} split has fewer than two primary classes; "
                    "reduce cv.n_folds or collect more labels"
                )
        if has_groups and set(groups[train_idx]) & set(groups[test_idx]):
            raise ValueError(f"fold {fold} leaks groups across train and test")
    return [(np.asarray(train, dtype=int), np.asarray(test, dtype=int)) for train, test in splits]


def split_train_val(
    examples: list[Example], train_idx: np.ndarray, cfg: Config
) -> tuple[np.ndarray, np.ndarray]:
    """Split a training fold into train/validation without group leakage."""

    train_examples = [examples[int(i)] for i in train_idx]
    strata = build_strata(train_examples, cfg)
    groups = np.asarray([example.group_id for example in train_examples])
    has_groups = len(set(groups.tolist())) < len(groups)
    primary = _primary_labels(train_examples, cfg.primary_task)

    for attempt in range(100):
        seed = cfg.cv.seed + attempt
        if has_groups:
            splitter = GroupShuffleSplit(
                n_splits=1, train_size=1.0 - cfg.cv.val_frac, random_state=seed
            )
            train_rel, val_rel = next(splitter.split(np.zeros(len(train_examples)), strata, groups))
            if set(groups[train_rel]) & set(groups[val_rel]):
                continue
        else:
            splitter = StratifiedShuffleSplit(
                n_splits=1, test_size=cfg.cv.val_frac, random_state=seed
            )
            train_rel, val_rel = next(splitter.split(np.zeros(len(train_examples)), strata))
        if len(np.unique(primary[train_rel])) < 2 or len(np.unique(primary[val_rel])) < 2:
            continue
        return train_idx[train_rel], train_idx[val_rel]

    raise ValueError(
        "could not build a train/validation split with both primary classes; "
        "lower cv.val_frac or collect more labels"
    )
