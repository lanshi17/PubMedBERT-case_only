#!/usr/bin/env python3
"""Draw a random, label-stratified gold round from a domain dataset.

    python scripts/sample_gold_round.py \
        --data data/variant_case/case_variants.csv \
        --out data/variant_case/gold/candidates_v2.csv \
        --manifest data/variant_case/gold/sampling_v2.json \
        --exclude data/variant_case/gold/gold_v1.csv \
        --n 200 --seed 7 --name v2

Rows must carry both task labels (case and variant); ids in ``--exclude`` (any
previous gold round, repeatable) are dropped first. Allocation across (case, variant) cells
is proportional to the pool, using largest-remainder rounding, so the round
mirrors the corpus mix instead of the disagreement-enriched v1 sample.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

COLUMNS = [
    "doc_id",
    "case",
    "variant",
    "title",
    "reason_code",
    "reason_text",
    "reviewer",
    "reviewed_at",
    "prior_label",
    "prior_source",
    "notes",
]


def allocate(counts: pd.Series, n: int) -> dict[tuple[str, str], int]:
    """Proportional allocation with largest remainders."""

    total = int(counts.sum())
    exact = {cell: counts[cell] * n / total for cell in counts.index}
    base = {cell: int(value) for cell, value in exact.items()}
    remainder = n - sum(base.values())
    order = sorted(exact, key=lambda cell: exact[cell] - base[cell], reverse=True)
    for cell in order[:remainder]:
        base[cell] += 1
    return {cell: min(base[cell], int(counts[cell])) for cell in counts.index}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--exclude", action="append", default=[], help="CSV with doc_id; repeatable")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--name", default="v2")
    args = parser.parse_args(argv)

    data = pd.read_csv(args.data, dtype=str, keep_default_na=False)
    excluded: set[str] = set()
    for path in args.exclude:
        excluded |= set(pd.read_csv(path, dtype=str)["doc_id"])

    pool = data[(data["case"] != "") & (data["variant"] != "")].copy()
    pool = pool[~pool["doc_id"].isin(excluded)]
    if len(pool) < args.n:
        raise SystemExit(f"pool has {len(pool)} rows, fewer than --n {args.n}")

    pool["cell"] = list(zip(pool["case"], pool["variant"], strict=False))
    counts = pool["cell"].value_counts()
    plan = allocate(counts, args.n)

    sampled = []
    for cell, take in plan.items():
        part = pool[pool["cell"] == cell]
        sampled.append(part.sample(n=take, random_state=args.seed))
    frame = pd.concat(sampled).sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    out = pd.DataFrame(
        {
            "doc_id": frame["doc_id"],
            "case": frame["case"],
            "variant": frame["variant"],
            "title": frame["title"].str.slice(0, 160),
            "reason_code": "",
            "reason_text": "",
            "reviewer": "",
            "reviewed_at": "",
            "prior_label": frame["variant"],
            "prior_source": frame["label_source"],
            "notes": "",
        }
    )[COLUMNS]

    out_path = Path(args.out).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "name": args.name,
        "seed": args.seed,
        "requested": args.n,
        "pool_rows": int(len(pool)),
        "excluded_rows": len(excluded),
        "sampled_rows": int(len(out)),
        "cells": {f"{c}|{v}": int(n) for (c, v), n in plan.items()},
        "case_positive": int((out["case"] == "1").sum()),
        "variant_positive": int((out["variant"] == "1").sum()),
        "by_source": out["prior_source"].value_counts().to_dict(),
        "data_sha256": hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
        "sampling": "proportional stratified by (case, variant), simple random within cell",
    }
    manifest_path = Path(args.manifest).expanduser()
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {len(out)} rows to {out_path}")
    print(f"  case positive {manifest['case_positive']}, variant positive {manifest['variant_positive']}")
    print(f"  cells {manifest['cells']} by source {manifest['by_source']}")
    print(f"wrote manifest to {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
