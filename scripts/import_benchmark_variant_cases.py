#!/usr/bin/env python3
"""Import ACMG_Lingua benchmark literature into the variant_case domain format.

    python scripts/import_benchmark_variant_cases.py \
        --source /data/yangzs/Projects/01_Platform/01_ACMG_Lingua/benchmark \
        --output data/variant_case/case_variants.csv \
        --candidates data/variant_case/gold/candidates_v1.csv \
        --manifest data/variant_case/IMPORT.json

Sources and derived labels (see docs/domains/variant_case.md):

| source | docs | case | variant | label_source |
| --- | --- | --- | --- | --- |
| annotation/archive/draft/rett_* (has expected.json) | 48 | from `review_notes` tag: case_report/case_series -> 1, cohort_study/review/functional_study/other -> 0 | 1 when `variants` is non-empty | rett_draft |
| data/ground_truth/clinvar_fused/fused_* | 75 | empty (not judged) | 1 when `clinvar_variants` is non-empty | clinvar_fused |
| annotation/rejected/rett_* | 41 | 0 when no HGVS and no patient wording, else empty | 0 when no HGVS, else empty | rett_rejected |

`relevance` is left empty for every row: this corpus contains only target-domain
documents, so the relevance head has nothing to learn yet.

Labels from rett are model-generated drafts (`review_status: draft`,
`reviewer: null`), so every imported row is written with `weak=1`; they are
training/weak labels, not gold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

HGVS = re.compile(r"\b[cp]\.\d+[A-Za-z0-9_>*+-]*")
PATIENT = re.compile(r"(?i)\b(patient|proband|fetus|child|boy|girl|case report|case series|family)\b")
IMAGE_LINE = re.compile(r"^!\[.*\]\(.*\)\s*$")
FRONT_MATTER = re.compile(r"\A---\n.*?\n---\n", re.S)
DETAILS_BLOCK = re.compile(r"<details>.*?</details>", re.S)
TAG = re.compile(r"\[(\w+)\]")
CASE_TAGS = {"case_report", "case_series"}
NON_CASE_TAGS = {"cohort_study", "review", "functional_study", "other"}


def clean_markdown(text: str) -> str:
    text = FRONT_MATTER.sub("", text)
    text = DETAILS_BLOCK.sub("", text)
    lines = [line for line in text.splitlines() if not IMAGE_LINE.match(line.strip())]
    return "\n".join(lines).strip()


def split_title_abstract(text: str, fallback_title: str = "") -> tuple[str, str, str]:
    """Return (title, abstract, body) with the abstract section removed from body."""

    lines = text.splitlines()
    title = ""
    title_index = None
    for index, line in enumerate(lines):
        if line.startswith("# "):
            title = line[2:].strip()
            title_index = index
            break
    if not title:
        title = fallback_title.strip()

    abstract_lines: list[str] = []
    body_lines: list[str] = []
    in_abstract = False
    abstract_level = 0
    for index, line in enumerate(lines):
        if index == title_index:
            continue
        heading = re.match(r"^(#{1,4})\s*(.+)$", line)
        if heading:
            level, name = len(heading.group(1)), heading.group(2).strip().lower()
            if in_abstract and level <= abstract_level:
                in_abstract = False
            if not in_abstract and name in {"abstract", "summary", "摘要"}:
                in_abstract, abstract_level = True, level
                continue
        if in_abstract:
            abstract_lines.append(line)
        else:
            body_lines.append(line)

    abstract = "\n".join(abstract_lines).strip()[:6000]
    body = "\n".join(body_lines).strip()
    if not body:
        body = text
    return title, abstract, body


def headline_or_snippet(text: str, fallback: str = "") -> str:
    """First meaningful line of a markdown body, else the first 120 characters."""

    for line in text.splitlines():
        stripped = line.strip().lstrip("#").strip()
        if len(stripped) > 3 and not stripped.startswith(("![", "<")):
            return stripped[:160]
    return fallback.strip() or " ".join(text.split())[:120]


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _row(
    *,
    doc_id: str,
    group_id: str,
    title: str,
    abstract: str,
    text: str,
    case: str,
    variant: str,
    label_source: str,
) -> dict[str, str]:
    return {
        "doc_id": doc_id,
        "group_id": group_id,
        "title": title,
        "abstract": abstract,
        "text": text,
        "relevance": "",
        "case": case,
        "variant": variant,
        "weak": "1",
        "label_source": label_source,
    }


def import_rett_draft(source: Path) -> list[dict[str, str]]:
    rows = []
    for expected_path in sorted(source.glob("annotation/archive/draft/rett_*/expected.json")):
        entry = expected_path.parent
        doc_id = entry.name
        data = _read_json(expected_path)
        meta_path = entry / "meta.json"
        meta = _read_json(meta_path) if meta_path.exists() else {}
        markdown = entry / "source.md"
        if not markdown.exists():
            markdown = source / "annotation" / "ground_truth" / doc_id / "source.md"
        if not markdown.exists():
            continue
        raw = clean_markdown(markdown.read_text(encoding="utf-8", errors="ignore"))
        title, abstract, body = split_title_abstract(raw, str(data.get("source_title") or ""))
        if not title or title.strip().lower() == "nan":
            title = headline_or_snippet(body or raw)
        tag_match = TAG.match(str(meta.get("review_notes") or "").strip())
        tag = tag_match.group(1) if tag_match else ""
        if tag in CASE_TAGS:
            case = "1"
        elif tag in NON_CASE_TAGS:
            case = "0"
        else:
            case = ""
        variant = "1" if data.get("variants") else "0"
        rows.append(
            _row(
                doc_id=doc_id,
                group_id=str(data.get("source_pmid") or doc_id),
                title=title,
                abstract=abstract,
                text=body,
                case=case,
                variant=variant,
                label_source="rett_draft",
            )
        )
    return rows


def import_fused(source: Path) -> list[dict[str, str]]:
    rows = []
    for expected_path in sorted(
        source.glob("data/ground_truth/clinvar_fused/fused_*/expected.json")
    ):
        entry = expected_path.parent
        data = _read_json(expected_path)
        markdown = entry / "source.md"
        if not markdown.exists():
            continue
        raw = clean_markdown(markdown.read_text(encoding="utf-8", errors="ignore"))
        title, abstract, body = split_title_abstract(raw, str(data.get("source_title") or ""))
        if not title or title.strip().lower() == "nan":
            title = headline_or_snippet(body or raw)
        variant = "1" if data.get("clinvar_variants") else "0"
        rows.append(
            _row(
                doc_id=entry.name,
                group_id=str(data.get("source_pmc") or data.get("source_pmid") or entry.name),
                title=title,
                abstract=abstract,
                text=body,
                case="",
                variant=variant,
                label_source="clinvar_fused",
            )
        )
    return rows


def import_rett_rejected(source: Path) -> list[dict[str, str]]:
    rows = []
    for entry in sorted(source.glob("annotation/rejected/rett_*")):
        markdown = entry / "source.md"
        if not markdown.exists():
            continue
        raw = clean_markdown(markdown.read_text(encoding="utf-8", errors="ignore"))
        title, abstract, body = split_title_abstract(raw)
        if not title or title.strip().lower() == "nan":
            title = headline_or_snippet(body or raw)
        has_variant = bool(HGVS.search(raw))
        has_patient = bool(PATIENT.search(raw))
        variant = "" if has_variant else "0"
        case = "" if (has_variant or has_patient) else "0"
        rows.append(
            _row(
                doc_id=f"{entry.name}_rej",
                group_id=entry.name,
                title=title,
                abstract=abstract,
                text=body,
                case=case,
                variant=variant,
                label_source="rett_rejected",
            )
        )
    return rows


def import_lingua_profiles(bundle: Path, limit: int = 0) -> list[dict[str, str]]:
    """Import the Lingua Seeker sync bundle: text + pipeline-extracted evidence.

    Labels are derived from `canonical_evidence_items.csv` (weak, pipeline):
    - variant = 1 when a variant field was found, 0 when the document has other
      evidence but no variant field, empty when it has no evidence at all;
    - case = 1 when `B.case_count` was found, 0 when it was not but other
      evidence exists, empty otherwise.
    """

    profiles = pd.read_csv(bundle / "literature_profiles.csv")
    evidence = pd.read_csv(
        bundle / "canonical_evidence_items.csv",
        usecols=["source_document_id", "field_id", "current_best_status"],
    )
    evidence = evidence[evidence["current_best_status"] == "found"]

    variant_fields = {
        "A.variant_hgvs_c",
        "A.variant_hgvs_p",
        "A.variant_type",
        "A.variant_consequence_class",
        "variant_mention",
    }
    variant_ids = set(evidence.loc[evidence["field_id"].isin(variant_fields), "source_document_id"])
    case_ids = set(evidence.loc[evidence["field_id"] == "B.case_count", "source_document_id"])
    any_ids = set(evidence["source_document_id"])

    documents = pd.read_csv(
        bundle / "source_documents.csv",
        usecols=["source_document_id", "original_text", "translated_text", "raw_metadata"],
    )
    topics = dict(zip(profiles["source_document_id"], profiles["title"], strict=False))

    cjk = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")

    def pick_text(original: object, translated: object) -> str:
        original_text = str(original or "")
        translated_text = str(translated or "")
        if not original_text.strip():
            return translated_text
        ratio = len(cjk.findall(original_text)) / max(1, len(original_text))
        if ratio > 0.02 and translated_text.strip():
            return translated_text
        return original_text

    rows: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    for record in documents.itertuples(index=False):
        source_id = str(record.source_document_id)
        if source_id not in topics and source_id not in any_ids:
            continue
        if limit and len(rows) >= limit:
            break
        text = pick_text(record.original_text, record.translated_text)
        if not text.strip():
            continue
        text_hash = hashlib.sha1(re.sub(r"\s+", " ", text).strip().encode()).hexdigest()
        if text_hash in seen_hashes:
            continue
        seen_hashes.add(text_hash)
        raw_topic = topics.get(source_id)
        fallback_title = (
            "" if raw_topic is None or pd.isna(raw_topic) else str(raw_topic).strip()
        )
        title, abstract, body = split_title_abstract(clean_markdown(text))
        if not title or title.strip().lower() == "nan":
            title, abstract, body = split_title_abstract(text, fallback_title)
        if not title or title.strip().lower() == "nan":
            title = " ".join(body.split())[:120]
        if source_id in variant_ids:
            variant = "1"
        elif source_id in any_ids:
            variant = "0"
        else:
            variant = ""
        if source_id in case_ids:
            case = "1"
        elif source_id in any_ids:
            case = "0"
        else:
            case = ""
        doc_id = f"lg_{source_id.replace('-', '')[:8]}"
        if doc_id in seen_ids:
            continue
        seen_ids.add(doc_id)
        rows.append(
            _row(
                doc_id=doc_id,
                group_id=source_id,
                title=title,
                abstract=abstract,
                text=body,
                case=case,
                variant=variant,
                label_source="lingua_profiles",
            )
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--lingua-bundle", default=None, help="Lingua Seeker sync bundle dir")
    parser.add_argument("--lingua-limit", type=int, default=0)
    parser.add_argument("--lingua-candidates", type=int, default=60)
    args = parser.parse_args(argv)

    source = Path(args.source).expanduser().resolve()
    if not source.is_dir():
        raise SystemExit(f"source not found: {source}")

    rows: list[dict[str, str]] = []
    rows.extend(import_rett_draft(source))
    rows.extend(import_fused(source))
    rows.extend(import_rett_rejected(source))
    if args.lingua_bundle:
        rows.extend(
            import_lingua_profiles(
                Path(args.lingua_bundle).expanduser().resolve(), limit=args.lingua_limit
            )
        )
    if not rows:
        raise SystemExit("no documents imported")

    seen_titles: set[str] = set()
    deduped: list[dict[str, str]] = []
    for row in rows:
        key = re.sub(r"[^a-z0-9 ]", "", (row["title"] or "").lower())[:60].strip()
        if len(key) < 30:
            key = ""
        if key and key in seen_titles:
            continue
        if key:
            seen_titles.add(key)
        deduped.append(row)
    rows = deduped

    frame = pd.DataFrame(rows)
    duplicates = frame["doc_id"][frame["doc_id"].duplicated()].tolist()
    if duplicates:
        raise SystemExit(f"duplicate doc_id after import: {duplicates[:3]}")

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)

    benchmark = frame[frame["label_source"] != "lingua_profiles"]
    subset = benchmark[
        (benchmark["case"] == "")
        | (benchmark["variant"] == "")
        | (benchmark["label_source"] == "rett_rejected")
    ]
    if args.lingua_candidates and "lingua_profiles" in set(frame["label_source"]):
        lingua = frame[frame["label_source"] == "lingua_profiles"].copy()
        lingua["cell"] = lingua["case"].fillna("") + "|" + lingua["variant"].fillna("")
        per_cell = max(1, args.lingua_candidates // max(1, lingua["cell"].nunique()))
        sampled = (
            lingua.groupby("cell", group_keys=False)
            .apply(lambda part: part.sample(min(per_cell, len(part)), random_state=42))
        )
        subset = pd.concat([subset, sampled], ignore_index=True)
    candidates = pd.DataFrame(
        {
            "doc_id": subset["doc_id"],
            "variant": subset["variant"],
            "case": subset["case"],
            "title": subset["title"],
            "reason_code": "",
            "reason_text": "",
            "reviewer": "",
            "reviewed_at": "",
            "prior_label": subset["variant"].where(subset["variant"] != "", subset["case"]),
            "prior_source": subset["label_source"],
            "notes": "",
        }
    )
    candidates_path = Path(args.candidates).expanduser()
    candidates_path.parent.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(candidates_path, index=False)

    stats = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_root": str(source),
        "rows": int(len(frame)),
        "by_source": Counter(frame["label_source"]).most_common(),
        "case": Counter(frame["case"]).most_common(),
        "variant": Counter(frame["variant"]).most_common(),
        "relevance": Counter(frame["relevance"]).most_common(),
        "rows_with_text": int((frame["text"].str.len() > 0).sum()),
        "median_text_chars": int(frame["text"].str.len().median()),
        "candidates": int(len(candidates)),
        "source_inventory": {
            str(path.relative_to(source)): {
                "files": sum(1 for item in path.rglob("*") if item.is_file()),
                "bytes": sum(item.stat().st_size for item in path.rglob("*") if item.is_file()),
            }
            for path in [
                source / "annotation/archive/draft",
                source / "data/ground_truth/clinvar_fused",
                source / "annotation/rejected",
            ]
            if path.exists()
        },
        "rules": {
            "rett_case": "review_notes [case_report|case_series]=1, [cohort_study|review|functional_study|other]=0",
            "rett_variant": "1 when expected.json variants non-empty",
            "fused_variant": "1 when expected.json clinvar_variants non-empty; case left empty",
            "rejected_variant": "0 when no HGVS pattern in text, else empty",
            "rejected_case": "0 when neither HGVS nor patient wording, else empty",
            "all_rows": "weak=1; relevance left empty (no non-target pool in this corpus)",
        },
    }
    manifest_path = Path(args.manifest).expanduser()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {len(frame)} rows to {output}")
    print(f"  by source: {dict(stats['by_source'])}")
    print(f"  case: {dict(stats['case'])}  variant: {dict(stats['variant'])}")
    print(f"wrote {len(candidates)} review candidates to {candidates_path}")
    print(f"wrote manifest to {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
