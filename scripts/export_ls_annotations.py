#!/usr/bin/env python3
"""Export Label Studio annotations into the frozen gold format.

    export LS_REFRESH_TOKEN=...           # or LS_TOKEN=<access token>
    python scripts/export_ls_annotations.py --api http://localhost:8080 \
        --project 7 --out-dir data/variant_case/gold --name v1

Writes:
- `annotations_<name>.csv` — long format, one row per (document, annotator)
- `gold_<name>.csv` — consensus rows only (all annotators agree)
- `gold_<name>_conflicts.csv` — documents with disagreeing annotators

Documents without any annotation are skipped with a count. `gold_<name>.csv`
uses the frozen schema from `data/variant_case/gold/gold_template.csv`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

CHOICE_MAP = {
    "case": {"case": "1", "non-case": "0", "insufficient": ""},
    "variant": {"variant": "1", "no_variant": "0", "variant_review": ""},
}
REASON_CODES = {
    "case_variant",
    "case_no_variant",
    "cohort_aggregate",
    "method_or_db",
    "review_or_guideline",
    "no_patient_level",
    "metadata_only",
}
GOLD_COLUMNS = [
    "doc_id",
    "case",
    "variant",
    "reason_code",
    "reason_text",
    "reviewer",
    "reviewed_at",
    "prior_label",
    "prior_source",
    "notes",
]


def _request(api: str, path: str, token: str | None = None) -> Any:
    url = f"{api.rstrip('/')}{path}"
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:400]
        raise SystemExit(f"GET {path} -> HTTP {exc.code}: {detail}") from exc


def _access_token(api: str) -> str:
    token = os.environ.get("LS_TOKEN")
    if token:
        return token
    refresh = os.environ.get("LS_REFRESH_TOKEN")
    if not refresh:
        raise SystemExit("set LS_TOKEN or LS_REFRESH_TOKEN")
    request = urllib.request.Request(
        f"{api.rstrip('/')}/api/token/refresh",
        data=json.dumps({"refresh": refresh}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return str(json.loads(response.read())["access"])


def parse_result(result: list[dict[str, Any]]) -> dict[str, str]:
    """Flatten one Label Studio annotation's `result` into our fields."""

    parsed = {"case": "", "variant": "", "reason_code": "", "notes": ""}
    for item in result:
        name = item.get("from_name")
        value = item.get("value") or {}
        if name in CHOICE_MAP:
            choices = value.get("choices") or []
            if choices:
                mapped = CHOICE_MAP[name].get(str(choices[0]))
                parsed[name] = mapped if mapped is not None else ""
        elif name == "reason_code":
            choices = value.get("choices") or []
            parsed["reason_code"] = str(choices[0]) if choices else ""
        elif name == "notes":
            texts = value.get("text") or []
            parsed["notes"] = " ".join(str(text) for text in texts).strip()
    return parsed


def consensus(rows: list[dict[str, str]]) -> tuple[dict[str, str] | None, list[dict[str, str]]]:
    """Return the agreed labels and the disagreeing rows for one document."""

    if not rows:
        return None, []
    keys = ("case", "variant")
    agreed = {key: rows[0][key] for key in keys}
    if any(row[key] != agreed[key] for row in rows for key in keys):
        return None, rows
    labels = dict(agreed)
    reasons = {row["reason_code"] for row in rows if row["reason_code"]}
    labels["reason_code"] = reasons.pop() if len(reasons) == 1 else ""
    labels["notes"] = " | ".join(sorted({row["notes"] for row in rows if row["notes"]}))
    return labels, []


def _load_from_db(db_path: Path, project_id: int) -> list[dict[str, Any]]:
    """Label Studio export shape from a read-only sqlite snapshot."""

    import sqlite3

    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = connection.execute(
            """
            select t.data, tc.result, tc.completed_by_id, tc.created_at
            from task t join task_completion tc on tc.task_id = t.id
            where t.project_id = ?
            order by t.id
            """,
            (project_id,),
        ).fetchall()
    finally:
        connection.close()
    tasks: list[dict[str, Any]] = []
    for data, result, completed_by, created_at in rows:
        tasks.append(
            {
                "data": json.loads(data),
                "annotations": [
                    {
                        "result": json.loads(result),
                        "completed_by": completed_by,
                        "created_at": created_at,
                    }
                ],
            }
        )
    return tasks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://localhost:8080")
    parser.add_argument("--project", required=True, type=int)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--db", default=None, help="read a sqlite snapshot instead of the API")
    parser.add_argument("--name", default="v1")
    args = parser.parse_args(argv)

    if args.db:
        tasks = _load_from_db(Path(args.db), args.project)
    else:
        token = _access_token(args.api)
        payload = _request(
            args.api, f"/api/projects/{args.project}/export?exportType=JSON", token=token
        )
        tasks = json.loads(payload)
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    long_rows: list[dict[str, str]] = []
    per_doc: dict[str, list[dict[str, str]]] = defaultdict(list)
    unannotated = 0
    for task in tasks:
        doc_id = str((task.get("data") or {}).get("doc_id") or "")
        annotations = task.get("annotations") or []
        if not annotations:
            unannotated += 1
            continue
        for annotation in annotations:
            parsed = parse_result(annotation.get("result") or [])
            parsed.update(
                {
                    "doc_id": doc_id,
                    "annotator": str(annotation.get("completed_by")),
                    "reviewed_at": str(annotation.get("created_at") or ""),
                }
            )
            long_rows.append(parsed)
            per_doc[doc_id].append(parsed)

    if not long_rows:
        print(f"no annotations yet on project {args.project}; nothing written")
        return 0

    long_frame = pd.DataFrame(long_rows)[
        ["doc_id", "annotator", "reviewed_at", "case", "variant", "reason_code", "notes"]
    ]
    long_path = out_dir / f"annotations_{args.name}.csv"
    long_frame.to_csv(long_path, index=False)

    gold_rows: list[dict[str, str]] = []
    conflict_rows: list[dict[str, str]] = []
    for doc_id, rows in sorted(per_doc.items()):
        labels, conflicts = consensus(rows)
        if labels is None:
            for row in conflicts:
                conflict_rows.append({"doc_id": doc_id, **row})
            continue
        gold_rows.append(
            {
                "doc_id": doc_id,
                "case": labels["case"],
                "variant": labels["variant"],
                "reason_code": labels["reason_code"],
                "reason_text": "",
                "reviewer": ";".join(sorted({row["annotator"] for row in rows})),
                "reviewed_at": max(row["reviewed_at"] for row in rows),
                "prior_label": "",
                "prior_source": "label_studio",
                "notes": labels["notes"],
            }
        )

    pd.DataFrame(gold_rows, columns=GOLD_COLUMNS).to_csv(
        out_dir / f"gold_{args.name}.csv", index=False
    )
    pd.DataFrame(conflict_rows).to_csv(out_dir / f"gold_{args.name}_conflicts.csv", index=False)

    print(f"tasks={len(tasks)} annotated_docs={len(per_doc)} unannotated={unannotated}")
    print(f"consensus={len(gold_rows)} conflicts={len({row['doc_id'] for row in conflict_rows})}")
    print(f"wrote {long_path}")
    print(f"wrote {out_dir / f'gold_{args.name}.csv'}")
    if conflict_rows:
        print(f"wrote {out_dir / f'gold_{args.name}_conflicts.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
