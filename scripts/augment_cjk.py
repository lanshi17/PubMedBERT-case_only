#!/usr/bin/env python3
"""Augment a domain dataset with the original-language text of CJK documents.

    python scripts/augment_cjk.py \
        --data data/variant_case/case_variants_v3train.csv \
        --bundle /data/yangzs/Projects/01_Platform/01_ACMG_Lingua/data/sync_bundle_full \
        --output data/variant_case/case_variants_v3train_cjk.csv

Rows whose `group_id` maps to a bundle document whose original text is CJK keep
their English-translated row and gain a sibling row with `doc_id` suffixed
`_cjk`, the same `group_id` (so grouped CV keeps the pair together) and the same
labels. This teaches the encoder the original script without changing any label.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from import_benchmark_variant_cases import clean_markdown, split_title_abstract  # noqa: E402

CJK = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")


def is_cjk(text: str, threshold: float = 0.1) -> bool:
    sample = str(text or "")[:4000]
    letters = [char for char in sample if char.isalpha()]
    if not letters:
        return False
    return len(CJK.findall(sample)) / len(letters) > threshold


def mirror_labels(
    labels: pd.DataFrame, originals: set[str], suffix: str
) -> pd.DataFrame:
    """Duplicate labels onto the ``<doc_id><suffix>`` copies."""

    mirrored = [
        {"doc_id": f"{row.doc_id}{suffix}", "task": row.task, "label": row.label}
        for row in labels.itertuples(index=False)
        if row.doc_id in originals
    ]
    combined = pd.concat([labels, pd.DataFrame(mirrored)], ignore_index=True)
    if combined[["doc_id", "task"]].duplicated().any():
        raise ValueError("mirrored labels introduce duplicate (doc_id, task)")
    return combined


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--suffix", default="_cjk")
    parser.add_argument("--labels-in", default=None, help="extra_labels CSV to mirror onto the copies")
    parser.add_argument("--labels-out", default=None, help="where to write the mirrored extra_labels CSV")
    args = parser.parse_args(argv)

    data = pd.read_csv(args.data, dtype=str, keep_default_na=False)
    documents = pd.read_csv(
        Path(args.bundle).expanduser() / "source_documents.csv",
        usecols=["source_document_id", "original_text"],
    )
    originals = dict(zip(documents["source_document_id"], documents["original_text"].astype(str), strict=False))

    extra: list[dict[str, str]] = []
    augmented_originals: set[str] = set()
    for row in data.to_dict("records"):
        original = originals.get(str(row["group_id"]), "")
        if not original.strip() or not is_cjk(original):
            continue
        if str(row["doc_id"]).endswith(args.suffix):
            continue
        title, abstract, body = split_title_abstract(clean_markdown(original))
        if not title or title.strip().lower() == "nan":
            title = " ".join(body.split())[:120]
        copy = dict(row)
        copy["doc_id"] = f"{row['doc_id']}{args.suffix}"
        copy["title"] = title
        copy["abstract"] = abstract
        copy["text"] = body or original
        copy["label_source"] = f"{row['label_source']}_cjk"
        extra.append(copy)
        augmented_originals.add(str(row["doc_id"]))

    if not extra:
        raise SystemExit("no CJK originals found for the given dataset")
    augmented = pd.concat([data, pd.DataFrame(extra)], ignore_index=True)
    duplicates = augmented["doc_id"][augmented["doc_id"].duplicated()].tolist()
    if duplicates:
        raise SystemExit(f"duplicate doc_id after augmentation: {duplicates[:3]}")

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    augmented.to_csv(output, index=False)

    if args.labels_in and args.labels_out:
        labels = pd.read_csv(args.labels_in, dtype=str, keep_default_na=False)
        combined = mirror_labels(labels, augmented_originals, args.suffix)
        mirrored = len(combined) - len(labels)
        labels_out = Path(args.labels_out).expanduser()
        labels_out.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(labels_out, index=False)
        print(f"mirrored {len(mirrored)} labels onto {args.suffix} copies -> {labels_out}")
    labelled = int(((augmented["case"] != "") | (augmented["variant"] != "")).sum())
    print(f"original rows {len(data)}, CJK copies {len(extra)}, total {len(augmented)}, labelled {labelled}")
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
