#!/usr/bin/env python3
"""Score documents in their original language and report per-language metrics.

    python scripts/eval_multilingual.py \
        --config artifacts/variant_case_v3train/config.json \
        --data data/variant_case/case_variants.csv \
        --gold data/variant_case/gold/gold_v3.csv \
        --bundle /data/yangzs/Projects/01_Platform/01_ACMG_Lingua/data/sync_bundle_full \
        --output artifacts/variant_case_v3train/multilingual_v3.jsonl --device cuda

The training corpus stores CJK documents as English translations; this script
recovers the original text from the Lingua Seeker bundle (via `group_id`) so the
same gold labels can be evaluated on the untranslated document. Documents that
already carry original text in the canonical CSV (benchmark rows) are used as-is.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pb_multitask.inference import MultiTaskPredictor  # noqa: E402

CJK = re.compile(r"[\u4e00-\u9fff]")
KANA = re.compile(r"[\u3040-\u30ff]")
HANGUL = re.compile(r"[\uac00-\ud7af]")
CYRILLIC = re.compile(r"[\u0400-\u04ff]")
ARABIC = re.compile(r"[\u0600-\u06ff]")
LATIN_WORD = re.compile(r"[a-zà-ÿ]{2,}")

STOPWORDS = {
    "en": {"the", "and", "of", "with", "patient", "was", "were", "this", "that", "for"},
    "es": {"el", "la", "los", "las", "de", "del", "que", "con", "para", "una", "por"},
    "pt": {"o", "a", "os", "as", "de", "do", "da", "que", "com", "para", "uma", "por"},
    "fr": {"le", "la", "les", "des", "de", "du", "que", "avec", "pour", "une", "est"},
    "de": {"der", "die", "das", "und", "mit", "von", "den", "des", "ein", "eine", "ist"},
    "it": {"il", "lo", "la", "gli", "le", "di", "del", "che", "con", "per", "una"},
    "tr": {"ve", "bir", "ile", "için", "olarak", "olan", "bu", "da", "de", "gibi"},
}


def detect_language(text: str) -> str:
    """Script first, then Latin stopword vote. Returns 'unknown' when unsure."""

    sample = str(text or "")[:6000]
    letters = [char for char in sample if char.isalpha()]
    if not letters:
        return "unknown"
    total = len(letters)
    if CJK.findall(sample) and len(CJK.findall(sample)) / total > 0.15:
        return "ja" if len(KANA.findall(sample)) / total > 0.03 else "zh"
    if len(HANGUL.findall(sample)) / total > 0.15:
        return "ko"
    if len(CYRILLIC.findall(sample)) / total > 0.15:
        return "ru"
    if len(ARABIC.findall(sample)) / total > 0.15:
        return "ar"
    words = LATIN_WORD.findall(sample.lower())
    if not words:
        return "unknown"
    counts = {
        language: sum(1 for word in words if word in vocabulary)
        for language, vocabulary in STOPWORDS.items()
    }
    best = max(counts, key=lambda language: counts[language])
    runner_up = sorted(counts.values())[-2]
    if counts[best] >= 3 and counts[best] >= 1.3 * max(runner_up, 1):
        return best
    return "unknown"


def _load_originals(bundle: Path, source_ids: set[str]) -> dict[str, str]:
    documents = pd.read_csv(
        bundle / "source_documents.csv", usecols=["source_document_id", "original_text"]
    )
    subset = documents[documents["source_document_id"].isin(source_ids)]
    return dict(zip(subset["source_document_id"], subset["original_text"].astype(str), strict=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--gold", required=True)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    gold = pd.read_csv(args.gold, dtype=str, keep_default_na=False)
    data = pd.read_csv(args.data, dtype=str, keep_default_na=False).set_index("doc_id")
    originals = _load_originals(
        Path(args.bundle).expanduser(),
        {str(data.loc[doc_id, "group_id"]) for doc_id in gold["doc_id"] if doc_id in data.index},
    )

    docs = []
    for doc_id in gold["doc_id"].astype(str):
        if doc_id not in data.index:
            continue
        row = data.loc[doc_id]
        original = originals.get(str(row["group_id"]))
        text = original if original and original.strip() else str(row["text"])
        docs.append({"doc_id": doc_id, "title": str(row["title"]), "abstract": "", "text": text})

    predictor = MultiTaskPredictor(args.config, device=args.device)
    predictions = predictor.predict_docs(docs)

    rows = []
    for doc, prediction in zip(docs, predictions, strict=True):
        record = {
            "doc_id": doc["doc_id"],
            "language": detect_language(doc["text"]),
            "n_tokens": prediction["n_tokens"],
            "gold": {},
            "score": {},
        }
        gold_row = gold.set_index("doc_id").loc[doc["doc_id"]]
        for task in predictor.task_names:
            if task in gold.columns:
                value = pd.to_numeric(pd.Series([gold_row[task]]), errors="coerce").iloc[0]
                if not pd.isna(value):
                    record["gold"][task] = int(value)
                    record["score"][task] = prediction[task]
        rows.append(record)

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    frame = pd.DataFrame(rows)
    print(f"documents: {len(frame)}  languages: {dict(Counter(frame['language']))}")
    for task in predictor.task_names:
        if task not in gold.columns:
            continue
        print(f"\n{task}")
        for language, part in frame.groupby("language"):
            pairs = [(row["gold"][task], row["score"][task]) for row in part.to_dict("records") if task in row["gold"]]
            if len(pairs) < 10:
                print(f"  {language:8s} n={len(pairs):3d} (too few)")
                continue
            y = np.array([pair[0] for pair in pairs])
            s = np.array([pair[1] for pair in pairs])
            if len(np.unique(y)) < 2:
                print(f"  {language:8s} n={len(pairs):3d} (single class)")
                continue
            print(
                f"  {language:8s} n={len(pairs):3d} pos={int(y.sum()):3d} "
                f"AP={average_precision_score(y, s):.3f} AUC={roc_auc_score(y, s):.3f}"
            )
    print(f"\nwrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
