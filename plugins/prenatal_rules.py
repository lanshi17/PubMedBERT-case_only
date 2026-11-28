"""Prenatal genetic-variant domain post-processing (recall-preserving rules).

This is a *domain plugin*, not core: ``pb_multitask`` never imports it. Enable it
per deployment with

    output:
      postprocess: ["plugins/prenatal_rules.py:apply"]

or override it at predict time by patching a trained ``config.json``.

Semantics (ported from the source screening project): the model owns recall, so
rules only demote. ``force_irrelevant`` removes high-precision hard negatives
(NIPT/screening cohorts, reviews/guidelines, GWAS/prediction/database papers)
unless a strong case-report cue protects the document; ``demote_review`` sends
medium-confidence cohort/method wording to human review. Rules never promote.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

REVIEW_MARGIN = 0.15

RX_REVIEW = re.compile(
    r"(?i)\b("
    r"systematic\s+review|literature\s+review|narrative\s+review|"
    r"clinical\s+review|scoping\s+review|meta[- ]analysis|"
    r"practice\s+guideline|consensus\s+statement|expert\s+consensus|"
    r"editorial|commentary|letter\s+to\s+the\s+editor"
    r")\b"
)
RX_NIPT_SCREEN = re.compile(
    r"(?i)\b("
    r"non[- ]invasive\s+prenatal\s+(testing|screening|diagnosis)|"
    r"\bnipt\b|\bnips\b|cell[- ]free\s+(fetal\s+)?dna|"
    r"cfDNA\s+screening|cffDNA"
    r")\b"
)
RX_LARGE_N = re.compile(
    r"(?i)\b("
    r"\d{3,}\s+(singleton\s+|multiple\s+)?pregnanc(?:y|ies)|"
    r"\d{3,}\s+(cases|fetuses|patients|samples|amniocenteses)|"
    r"cohort\s+of\s+\d{3,}|"
    r"\d{4,}\s+pregnanc"
    r")\b"
)
RX_COHORT_SCREEN = re.compile(
    r"(?i)\b("
    r"cohort\s+study|retrospective\s+cohort|prospective\s+cohort|"
    r"screening\s+(accuracy|performance|for\s+aneuploid)|"
    r"population[- ]based\s+(study|cohort|screening)|"
    r"large[- ]scale\s+(cohort|screening|study)"
    r")\b"
)
RX_DB_PRED = re.compile(
    r"(?i)\b("
    r"genome[- ]wide\s+association|\bgwas\b|"
    r"polygenic\s+risk|pathogenicity\s+prediction|"
    r"in\s+silico\s+(prediction|analysis|tool)|"
    r"variant\s+database|clinvar\s+curation|"
    r"machine\s+learning\s+(model|classifier)|"
    r"deep\s+learning\s+(model|network)"
    r")\b"
)
RX_METHOD_TOOL = re.compile(
    r"(?i)\b("
    r"new\s+method|novel\s+assay|bioinformatic\s+pipeline|"
    r"software\s+(tool|package)|algorithm\s+for\s+detect"
    r")\b"
)
RX_CASE_PROTECT = re.compile(
    r"(?i)\b("
    r"case\s+report|case\s+series|we\s+report|"
    r"proband|index\s+(patient|case)|"
    r"this\s+fetus|the\s+fetus\s+presented|"
    r"prenatal\s+diagnosis\s+of\s+a\s|"
    r"de\s+novo\s+(pathogenic\s+)?variant|"
    r"compound\s+heterozygous|segregation\s+analysis|"
    r"family\s+pedigree|trio\s+exome|"
    r"whole[- ]exome\s+sequencing\s+revealed|"
    r"identified\s+a\s+(novel|pathogenic)\s+variant"
    r")\b"
)


def collect_hits(record: Mapping[str, Any]) -> tuple[list[tuple[str, str]], bool]:
    """Return ``[(code, action)]`` and whether a case cue protects the document."""

    title = str(record.get("title") or "")
    abstract = str(record.get("abstract") or "")
    text = str(record.get("text") or "")
    design = str(record.get("design") or "")
    head = f"{title}\n{abstract}"
    blob = "\n".join(part for part in (title, abstract, text[:12000]) if part)
    protected = bool(RX_CASE_PROTECT.search(head) or RX_CASE_PROTECT.search(blob[:4000]))

    hits: list[tuple[str, str]] = []
    if design and re.search(r"(?i)^(review|method)\b", design.strip()):
        hits.append(("DESIGN_HARD_EXCLUDE", "force_irrelevant"))
    if design and re.search(r"(?i)screening/?validation", design.strip()) and not protected:
        hits.append(("DESIGN_SCREENING", "force_irrelevant"))

    if RX_REVIEW.search(title) or (RX_REVIEW.search(abstract) and not protected):
        hits.append(("REVIEW_OR_GUIDELINE", "force_irrelevant"))

    if RX_NIPT_SCREEN.search(head) and (RX_LARGE_N.search(head) or RX_COHORT_SCREEN.search(head)):
        hits.append(("NIPT_SCREENING_COHORT", "force_irrelevant"))
    elif RX_NIPT_SCREEN.search(head) and not protected:
        hits.append(("NIPT_SCREENING", "demote_review"))

    if RX_COHORT_SCREEN.search(head) and RX_LARGE_N.search(head) and not protected:
        hits.append(("LARGE_PRENATAL_COHORT", "force_irrelevant"))
    elif RX_COHORT_SCREEN.search(head) and not protected:
        hits.append(("COHORT_LANGUAGE", "demote_review"))

    if RX_DB_PRED.search(head) and not protected:
        hits.append(("GWAS_DB_OR_PREDICTION", "force_irrelevant"))

    if RX_METHOD_TOOL.search(title) and not protected:
        hits.append(("METHOD_TOOL_TITLE", "demote_review"))

    return hits, protected


def apply(
    record: Mapping[str, Any],
    scores: Mapping[str, float],
    decisions: Mapping[str, str],
) -> Mapping[str, str] | None:
    """Post-process the ``relevance`` decision; other tasks are left alone."""

    decision = decisions.get("relevance")
    if decision is None:
        return None
    force_irrelevant = "irrelevant"
    review = "review"

    hits, protected = collect_hits(record)
    forced = [code for code, action in hits if action == "force_irrelevant"]
    demoted = [code for code, action in hits if action == "demote_review"]

    updated = decision
    if forced:
        if protected and decision == "relevant":
            updated = review
        elif not protected and decision != force_irrelevant:
            updated = force_irrelevant
    elif demoted and decision == "relevant":
        updated = review

    if updated == decision:
        return None
    return {"relevance": updated}
