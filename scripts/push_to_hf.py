#!/usr/bin/env python3
"""Upload the variant_case DoRA staging directory to the Hugging Face Hub.

Prerequisites
-------------
    hf auth login            # or: export HF_TOKEN=hf_...
    .venv/bin/python scripts/export_hf_bundle.py   # build the staging directory

Usage
-----
    .venv/bin/python scripts/push_to_hf.py --repo-id lanshi/variant-case-dora --public
    .venv/bin/python scripts/push_to_hf.py --repo-id lanshi/variant-case-dora --private
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STAGING = ROOT / "artifacts" / "hf_upload" / "variant-case-dora"


def candidate_tokens(explicit: str | None) -> list[tuple[str | None, str]]:
    """Token candidates in preference order: explicit, cached login, env var."""
    found: list[tuple[str | None, str]] = []
    if explicit:
        found.append((explicit, "--token"))
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    for label, path in (
        ("$HF_HOME/token", hf_home / "token"),
        ("~/.huggingface/token", Path.home() / ".huggingface" / "token"),
    ):
        if path.exists():
            token = path.read_text(encoding="utf-8").strip()
            if token:
                found.append((token, label))
    env_token = os.environ.get("HF_TOKEN")
    if env_token:
        found.append((env_token, "HF_TOKEN"))
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-id", required=True, help="e.g. username/variant-case-dora")
    ap.add_argument("--staging", type=Path, default=DEFAULT_STAGING)
    ap.add_argument("--endpoint", default="https://huggingface.co")
    ap.add_argument("--token", default=None, help="defaults to HF_TOKEN / cached login")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--public", dest="private", action="store_false")
    ap.set_defaults(private=False)
    ap.add_argument("--message", default="Upload variant_case DoRA model")
    args = ap.parse_args()

    from huggingface_hub import HfApi
    from huggingface_hub.utils import HfHubHTTPError

    api = None
    errors: list[str] = []
    for token, source in candidate_tokens(args.token):
        attempt = HfApi(endpoint=args.endpoint, token=token)
        try:
            user = attempt.whoami()
        except HfHubHTTPError as exc:
            errors.append(f"{source}: {exc}")
            continue
        api = attempt
        print(f"authenticated as: {user.get('name')} (token from {source})")
        break
    if api is None:
        print(
            "Hugging Face authentication failed; tried: "
            + "; ".join(source for _, source in candidate_tokens(args.token)),
            file=sys.stderr,
        )
        for line in errors:
            print(f"  {line}", file=sys.stderr)
        print(
            "Run `env -u HF_TOKEN hf auth login` (a stale HF_TOKEN shadows the cached login), then retry.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    if "huggingface.co" not in api.endpoint:
        print(f"warning: uploading to non-default endpoint {api.endpoint}", file=sys.stderr)
    staging = args.staging.resolve()
    if not (staging / "model.safetensors").exists():
        raise SystemExit(f"missing {staging / 'model.safetensors'}; run export_hf_bundle.py first")

    api.create_repo(args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    commit = api.upload_folder(
        repo_id=args.repo_id,
        repo_type="model",
        folder_path=str(staging),
        commit_message=args.message,
    )
    print(f"uploaded: {commit.commit_url}")

    files = sorted(info.rfilename for info in api.model_info(args.repo_id).siblings)
    print(f"repo has {len(files)} files")
    for name in files:
        print(f"  {name}")


if __name__ == "__main__":
    main()
