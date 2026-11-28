"""Generic per-task decisions and the final combination policy.

Everything here is driven by configuration: task names, the labels each task can
emit, and how per-task decisions collapse into one final label. No task name is
hard-coded, so a new specialty domain only adds configuration.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class DecisionLabels:
    """Labels a binary task can emit."""

    positive: str = "positive"
    review: str = "review"
    negative: str = "negative"


@dataclass(frozen=True)
class ShortTextRule:
    """A short document needs the higher bar for a positive call."""

    min_tokens: int = 128
    short_threshold: float = 0.75


@dataclass(frozen=True)
class FinalConfig:
    """How per-task decisions collapse into ``final``.

    ``join`` concatenates every task decision in declaration order, e.g.
    ``relevant`` + ``case`` -> ``relevant_case``.

    ``gate`` lets one task decide first: a blocked gate label short-circuits, a
    gate label outside ``allow`` is returned as-is, and otherwise the remaining
    tasks are collapsed and mapped through ``combine`` (keyed by the
    ``separator``-joined remaining decisions). Unmapped keys fall back to
    ``<gate><separator><rest>``.
    """

    mode: str = "join"
    gate: str | None = None
    allow: tuple[str, ...] = ()
    blocked: Mapping[str, str] = field(default_factory=dict)
    combine: Mapping[str, str] = field(default_factory=dict)
    separator: str = "_"


def task_decision(
    score: float,
    n_tokens: int | None,
    *,
    threshold: float,
    review_margin: float,
    labels: DecisionLabels,
    short_text: ShortTextRule | None = None,
) -> str:
    """Map one calibrated probability to a label.

    A document shorter than ``short_text.min_tokens`` needs
    ``short_threshold`` for a positive call and abstains in between; otherwise
    the band ``[threshold - review_margin, threshold)`` abstains.
    """

    if short_text is not None and n_tokens is not None and n_tokens < short_text.min_tokens:
        if score >= short_text.short_threshold:
            return labels.positive
        if score < threshold:
            return labels.negative
        return labels.review
    if score >= threshold:
        return labels.positive
    if score >= threshold - review_margin:
        return labels.review
    return labels.negative


def combine_final(
    decisions: Mapping[str, str],
    task_names: Sequence[str],
    spec: FinalConfig,
) -> str:
    """Collapse per-task decisions into one label according to ``spec``."""

    ordered = [name for name in task_names if name in decisions]
    if not ordered:
        return ""
    if spec.mode == "join":
        return spec.separator.join(decisions[name] for name in ordered)
    if spec.mode != "gate":
        raise ValueError(f"unknown final mode: {spec.mode!r}")

    gate = spec.gate or ordered[0]
    if gate not in decisions:
        raise ValueError(f"final.gate {gate!r} is not one of the tasks")
    gate_decision = decisions[gate]
    if gate_decision in spec.blocked:
        return spec.blocked[gate_decision]
    if spec.allow and gate_decision not in spec.allow:
        return gate_decision

    rest = [decisions[name] for name in ordered if name != gate]
    if not rest:
        return gate_decision
    key = spec.separator.join(rest)
    if key in spec.combine:
        return spec.combine[key]
    return spec.separator.join([gate_decision, key])
