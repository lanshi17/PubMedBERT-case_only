#!/usr/bin/env python3
"""Harvest Chinese open-access full texts from EuropePMC for a zh evaluation set.

    python scripts/fetch_zh_eval.py --limit 60 --pool 120 \
        --out data/variant_case/zh_eval_candidates.csv \
        --manifest data/variant_case/zh_eval_manifest.json

Search keeps Chinese-language OA records with a genetics term; each candidate's
fullTextXML is fetched and kept only when it is genuinely Chinese (CJK count) and
carries a variant or gene cue. `--limit` documents are sampled from the valid
pool; their labels are left empty for Label Studio adjudication.

Network: EuropePMC REST (search + fullTextXML). No credentials; requests are
spaced to stay polite. Output is a canonical-schema CSV (gitignored).
"""

from __future__ import annotations

import argparse
import html
import json
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
FULLTEXT = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
NCBI_FULLTEXT = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&retmode=xml&id={pmcid}"
CJK = re.compile(r"[\u4e00-\u9fff]")
TAG = re.compile(r"<[^>]+>")
SPACE = re.compile(r"\s+")
GENETICS = re.compile(r"突变|变异|基因|染色体|缺失|重复")
CASE_CUE = re.compile(r"病例|家系|患儿|先证者|\d+\s*例|一例")


def _get(url: str, timeout: int = 20, attempts: int = 2) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "pb-multitask-eval/1.0"})
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except (urllib.error.HTTPError, urllib.error.URLError, OSError) as exc:
            last = exc
            time.sleep(3.0 * (attempt + 1))
    assert last is not None
    raise last


def search(query: str, page_size: int = 100, cursor: str = "*") -> tuple[list[dict[str, Any]], str | None]:
    params = urllib.parse.urlencode(
        {
            "query": query,
            "format": "json",
            "pageSize": page_size,
            "resultType": "lite",
            "cursorMark": cursor,
        }
    )
    payload = json.loads(_get(f"{SEARCH}?{params}", timeout=90, attempts=4))
    return payload.get("resultList", {}).get("result", []), payload.get("nextCursorMark")


def _text(fragment: str) -> str:
    return SPACE.sub(" ", html.unescape(TAG.sub(" ", fragment))).strip()


def parse_article(xml: str) -> tuple[str, str, str]:
    def section(tag: str) -> str:
        match = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", xml, re.S)
        return _text(match.group(1)) if match else ""

    title = section("article-title")
    abstract = section("abstract")
    body = section("body")
    return title, abstract, body


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", default='LANG:chi AND OPEN_ACCESS:y')
    parser.add_argument("--page-size", type=int, default=100)
    parser.add_argument("--max-fetch", type=int, default=220)
    parser.add_argument("--pool", type=int, default=120, help="valid Chinese documents to keep")
    parser.add_argument("--limit", type=int, default=60, help="documents to emit for annotation")
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--min-cjk", type=int, default=300)
    parser.add_argument("--existing", default=None, help="previous candidate CSV; pool ids are skipped")
    parser.add_argument("--case-cue", action="store_true", help="require 病例/家系/患儿/先证者 wording")
    parser.add_argument("--variant-cue", action="store_true", help="require an HGVS-like variant or 突变+基因")
    parser.add_argument("--source", choices=["europepmc", "ncbi"], default="europepmc")
    parser.add_argument("--out", required=True)
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args(argv)

    pool: list[dict[str, str]] = []
    seen: set[str] = set()
    if args.existing:
        previous = pd.read_csv(args.existing, dtype=str, keep_default_na=False)
        seen |= set(previous["doc_id"])
        pool.extend(previous.to_dict("records"))
        print(f"seeded {len(pool)} documents from {args.existing}", flush=True)
    tried = 0
    cursor = "*"
    pages = 0

    def fetch(pmcid: str) -> str | None:
        url = (
            NCBI_FULLTEXT.format(pmcid=pmcid)
            if args.source == "ncbi"
            else FULLTEXT.format(pmcid=pmcid)
        )
        try:
            if args.source == "ncbi":
                time.sleep(0.35)  # stay under the 3 req/s E-utilities limit
            return _get(url).decode("utf-8", "ignore")
        except Exception:  # noqa: BLE001 - one bad record must not stop the harvest
            return None

    with ThreadPoolExecutor(max_workers=4 if args.source == "ncbi" else 8) as executor:
        while len(pool) < args.pool and tried < args.max_fetch and pages < 20:
            try:
                records, cursor_next = search(args.query, page_size=args.page_size, cursor=cursor)
            except Exception as exc:  # noqa: BLE001
                print(f"search page {pages + 1} failed: {exc}", flush=True)
                break
            pages += 1
            pending = []
            for record in records:
                pmcid = str(record.get("pmcid") or "")
                if not pmcid.startswith("PMC") or pmcid in seen:
                    continue
                seen.add(pmcid)
                pending.append(pmcid)
                if tried + len(pending) >= args.max_fetch:
                    break
            tried += len(pending)
            print(f"page {pages}: {len(pending)} candidates, tried {tried}, pool {len(pool)}", flush=True)
            for pmcid, xml in zip(pending, executor.map(fetch, pending), strict=False):
                if xml is None:
                    continue
                title, abstract, body = parse_article(xml)
                text = body or abstract
                cjk = len(CJK.findall(text))
                if cjk < args.min_cjk or not GENETICS.search(title + abstract + text[:4000]):
                    continue
                head = title + abstract + text[:6000]
                has_case = bool(CASE_CUE.search(head))
                if args.case_cue and not has_case:
                    continue
                if args.variant_cue and not (
                    re.search(r"\b[cp]\.\d+", text) or ("突变" in head and "基因" in head)
                ):
                    continue
                pool.append(
                    {
                        "doc_id": pmcid,
                        "group_id": pmcid,
                        "title": title or f"[{pmcid}]",
                        "abstract": abstract,
                        "text": text,
                        "relevance": "1",
                        "case": "",
                        "variant": "",
                        "weak": "1",
                        "label_source": "europepmc_zh",
                        "cjk_chars": str(cjk),
                        "case_cue": "1" if has_case else "0",
                    }
                )
            print(f"valid pool {len(pool)} after page {pages}", flush=True)
            Path(args.out).expanduser().parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(pool).to_csv(args.out, index=False)
            if not cursor_next or cursor_next == cursor:
                break
            cursor = cursor_next
            time.sleep(6)

    if not pool:
        raise SystemExit("no Chinese full texts passed the filters")

    sample = random.Random(args.seed).sample(pool, min(args.limit, len(pool)))
    frame = pd.DataFrame(sample)
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)

    manifest = {
        "query": args.query,
        "fetched": tried,
        "valid_pool": len(pool),
        "sampled": len(frame),
        "seed": args.seed,
        "case_cue_share": float(frame["case_cue"].astype(int).mean()),
        "median_cjk_chars": int(frame["cjk_chars"].astype(int).median()),
        "source": (
            "NCBI efetch (db=pmc) full text"
            if args.source == "ncbi"
            else "EuropePMC fullTextXML (OPEN_ACCESS, xml:lang=zh records)"
        ),
    }
    Path(args.manifest).expanduser().write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(frame)} candidates to {out}")
    print(json.dumps(manifest, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
