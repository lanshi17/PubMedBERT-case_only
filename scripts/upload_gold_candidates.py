#!/usr/bin/env python3
"""Create the variant_case adjudication project in Label Studio and import tasks.

    export LS_REFRESH_TOKEN=...          # or LS_TOKEN=<access token>
    python scripts/upload_gold_candidates.py \
        --api http://localhost:8080 \
        --candidates data/variant_case/gold/candidates_v1.csv \
        --data data/variant_case/case_variants.csv \
        --title "遗传变异病例-判定 v1"

Tasks are imported blind (no model predictions), per the gold protocol in
`data/variant_case/gold/README.md`. Re-running with an existing project only
imports when the project is empty, unless `--force` is passed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any

import pandas as pd

LABEL_CONFIG = """<View>
  <Header value="遗传变异病例判定 / variant_case adjudication" />
  <Text name="doc_id" value="$doc_id" />
  <Header value="$title" />
  <Text name="text" value="$text" />

  <Header value="1. 是否 case report / case series？" />
  <Choices name="case" toName="text" choice="single" showInline="true">
    <Choice value="case" />
    <Choice value="non-case" />
    <Choice value="insufficient" />
  </Choices>

  <Header value="2. 是否报告具体遗传变异病例（患者/家系 + 表型 + HGVS/CNV/区带）？" />
  <Choices name="variant" toName="text" choice="single" showInline="true">
    <Choice value="variant" />
    <Choice value="no_variant" />
    <Choice value="variant_review" />
  </Choices>

  <Header value="3. 主要依据" />
  <Choices name="reason_code" toName="text" choice="single" showInline="true">
    <Choice value="case_variant" />
    <Choice value="case_no_variant" />
    <Choice value="cohort_aggregate" />
    <Choice value="method_or_db" />
    <Choice value="review_or_guideline" />
    <Choice value="no_patient_level" />
    <Choice value="metadata_only" />
  </Choices>

  <Header value="4. 备注（边界情形、争议点、VUS 等）" />
  <TextArea name="notes" toName="text" rows="3" required="false" />
</View>
"""


def _request(
    api: str, method: str, path: str, *, token: str | None = None, payload: Any = None
) -> Any:
    url = f"{api.rstrip('/')}{path}"
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            body = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:500]
        raise SystemExit(f"{method} {path} -> HTTP {exc.code}: {detail}") from exc
    return json.loads(body) if body else None


def _access_token(api: str) -> str:
    token = os.environ.get("LS_TOKEN")
    if token:
        return token
    refresh = os.environ.get("LS_REFRESH_TOKEN")
    if not refresh:
        raise SystemExit("set LS_TOKEN or LS_REFRESH_TOKEN")
    data = _request(api, "POST", "/api/token/refresh", payload={"refresh": refresh})
    return str(data["access"])


def _find_project(api: str, token: str, title: str) -> dict[str, Any] | None:
    listing = _request(api, "GET", "/api/projects?page_size=100", token=token)
    for project in listing.get("results", []):
        if project.get("title") == title:
            return project
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://localhost:8080")
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--description", default="variant_case gold adjudication v1 (weak labels are NOT shown)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    token = _access_token(args.api)
    candidates = pd.read_csv(args.candidates, dtype=str, keep_default_na=False)
    data = pd.read_csv(args.data, dtype=str, keep_default_na=False).set_index("doc_id")
    missing = [doc_id for doc_id in candidates["doc_id"] if doc_id not in data.index]
    if missing:
        raise SystemExit(f"{len(missing)} candidate doc_ids missing from the dataset, e.g. {missing[:3]}")

    project = _find_project(args.api, token, args.title)
    if project is None:
        project = _request(
            args.api,
            "POST",
            "/api/projects",
            token=token,
            payload={
                "title": args.title,
                "description": args.description,
                "label_config": LABEL_CONFIG,
                "show_instruction": True,
            },
        )
        print(f"created project {project['id']}: {args.title}")
    else:
        print(f"reusing project {project['id']}: {args.title}")

    project_id = int(project["id"])
    existing = _request(args.api, "GET", f"/api/projects/{project_id}", token=token)
    task_count = int(existing.get("task_number") or 0)
    if task_count and not args.force:
        print(f"project already has {task_count} tasks; nothing imported (use --force to add again)")
        print(f"url: {args.api.rstrip('/')}/projects/{project_id}/data")
        return 0

    tasks = []
    for row in candidates.to_dict("records"):
        doc = data.loc[row["doc_id"]]
        tasks.append(
            {
                "data": {
                    "doc_id": row["doc_id"],
                    "title": str(doc.get("title") or ""),
                    "text": str(doc.get("text") or ""),
                    "abstract": str(doc.get("abstract") or ""),
                    "source": str(doc.get("label_source") or ""),
                }
            }
        )

    batch = 50
    imported = 0
    for start in range(0, len(tasks), batch):
        chunk = tasks[start : start + batch]
        _request(
            args.api,
            "POST",
            f"/api/projects/{project_id}/import",
            token=token,
            payload=chunk,
        )
        imported += len(chunk)
        print(f"imported {imported}/{len(tasks)}")

    print(f"url: {args.api.rstrip('/')}/projects/{project_id}/data")
    return 0


if __name__ == "__main__":
    sys.exit(main())
