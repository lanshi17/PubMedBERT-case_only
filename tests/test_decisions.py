from __future__ import annotations

from pathlib import Path

import pytest

from pb_multitask.config import ConfigError, load_config
from pb_multitask.decisions import (
    DecisionLabels,
    FinalConfig,
    ShortTextRule,
    combine_final,
    task_decision,
)
from pb_multitask.plugins import apply_postprocessors, load_postprocessors

LABELS = DecisionLabels(positive="case", review="insufficient", negative="non-case")


def test_task_decision_bands() -> None:
    assert task_decision(0.8, None, threshold=0.5, review_margin=0.1, labels=LABELS) == "case"
    assert (
        task_decision(0.45, None, threshold=0.5, review_margin=0.1, labels=LABELS) == "insufficient"
    )
    assert task_decision(0.3, None, threshold=0.5, review_margin=0.1, labels=LABELS) == "non-case"


def test_short_text_needs_higher_bar() -> None:
    short = ShortTextRule(min_tokens=128, short_threshold=0.75)
    assert (
        task_decision(0.6, 50, threshold=0.5, review_margin=0.1, labels=LABELS, short_text=short)
        == "insufficient"
    )
    assert (
        task_decision(0.9, 50, threshold=0.5, review_margin=0.1, labels=LABELS, short_text=short)
        == "case"
    )
    assert (
        task_decision(0.2, 50, threshold=0.5, review_margin=0.1, labels=LABELS, short_text=short)
        == "non-case"
    )


def test_join_mode_is_task_name_agnostic() -> None:
    spec = FinalConfig(mode="join")
    decisions = {"relevance": "relevant", "design": "cohort", "species": "human"}
    assert combine_final(decisions, ["relevance", "design", "species"], spec) == (
        "relevant_cohort_human"
    )


def test_gate_mode_matches_previous_behaviour() -> None:
    spec = FinalConfig(
        mode="gate",
        gate="relevance",
        allow=("relevant",),
        blocked={"irrelevant": "irrelevant", "review": "review"},
        combine={
            "case": "relevant_case",
            "non-case": "relevant_non_case",
            "insufficient": "relevant_insufficient",
        },
    )
    names = ["relevance", "case"]
    assert combine_final({"relevance": "irrelevant", "case": "case"}, names, spec) == "irrelevant"
    assert combine_final({"relevance": "review", "case": "case"}, names, spec) == "review"
    assert combine_final({"relevance": "relevant", "case": "case"}, names, spec) == "relevant_case"
    assert (
        combine_final({"relevance": "relevant", "case": "insufficient"}, names, spec)
        == "relevant_insufficient"
    )


def test_gate_mode_rejects_unknown_gate() -> None:
    spec = FinalConfig(mode="gate", gate="missing")
    with pytest.raises(ValueError):
        combine_final({"relevance": "relevant"}, ["relevance"], spec)


def test_output_section_is_parsed(tmp_path: Path) -> None:
    path = tmp_path / "configs" / "task.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(
        """
data:
  path: data/train.csv
  tasks:
    relevance:
      label_column: relevance
      decision: {positive: relevant, review: review, negative: irrelevant}
output:
  final:
    mode: gate
    gate: relevance
    allow: [relevant]
    blocked: {irrelevant: irrelevant}
    combine: {case: relevant_case}
  postprocess: ["my_pkg.rules:apply"]
""",
        encoding="utf-8",
    )
    cfg = load_config(path)
    assert cfg.decisions.final.mode == "gate"
    assert cfg.decisions.final.gate == "relevance"
    assert cfg.decisions.postprocess == ("my_pkg.rules:apply",)
    assert cfg.data.tasks["relevance"].decision.positive == "relevant"


def test_output_gate_must_name_a_task(tmp_path: Path) -> None:
    path = tmp_path / "configs" / "task.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(
        """
data:
  path: data/train.csv
  tasks:
    relevance: {label_column: relevance}
output:
  final: {mode: gate, gate: case}
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError):
        load_config(path)


def test_postprocess_reference_requires_function(tmp_path: Path) -> None:
    path = tmp_path / "configs" / "task.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(
        """
data:
  path: data/train.csv
  tasks:
    relevance: {label_column: relevance}
output:
  postprocess: ["has_no_function"]
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError):
        load_config(path)


def test_file_postprocessor_can_override_final(tmp_path: Path) -> None:
    plugin = tmp_path / "rules.py"
    plugin.write_text(
        """
def demote(record, scores, decisions):
    if "review" in record.get("title", "").lower():
        return {"final": "irrelevant"}
    return None
""",
        encoding="utf-8",
    )
    steps = load_postprocessors([f"{plugin}:demote"])
    decisions = {"relevance_decision": "relevant", "final": "relevant_case"}
    assert apply_postprocessors(steps, {"title": "Review"}, {}, decisions)["final"] == "irrelevant"
    assert apply_postprocessors(steps, {"title": "Case"}, {}, decisions)["final"] == "relevant_case"
