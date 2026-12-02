#!/usr/bin/env python3
"""Build the Hugging Face staging directory for the variant_case DoRA model.

Prerequisites
-------------
    .venv/bin/python scripts/export_hf_bundle.py            # build staging only
    .venv/bin/python scripts/push_to_hf.py --repo-id lanshi/variant-case-dora

Staging layout (``artifacts/hf_upload/variant-case-dora``)::

    model.safetensors      state dict (encoder wrapper + DoRA + heads)
    config.json            training artifact config
    config.deploy.json     English/multilingual thresholds
    config.deploy_zh.json  Chinese thresholds
    tokenizer.json         tokenizer
    load_model.py          self-contained loader example
    eval_metrics.json      held-out / external / Chinese numbers
    README.md              model card
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT = ROOT / "artifacts" / "variant_case_v3train_cjk"
DEFAULT_STAGING = ROOT / "artifacts" / "hf_upload" / "variant-case-dora"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    ap.add_argument("--staging", type=Path, default=DEFAULT_STAGING)
    ap.add_argument("--seed", default="42")
    args = ap.parse_args()

    artifact = args.artifact.resolve()
    staging = args.staging.resolve()
    staging.mkdir(parents=True, exist_ok=True)

    checkpoint = artifact / "checkpoint" / "model.pt"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = payload["model_state"]
    task_names = payload["task_names"]
    if task_names != ["case", "variant"]:
        raise SystemExit(f"unexpected task order: {task_names}")
    save_file({k: v.contiguous() for k, v in state.items()}, staging / "model.safetensors")

    config = json.loads((artifact / "config.json").read_text(encoding="utf-8"))
    config["loaded_seed"] = args.seed
    (staging / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    for name in ("config.deploy.json", "config.deploy_zh.json"):
        source = artifact / name
        if not source.exists():
            raise SystemExit(f"missing {source}; run set_thresholds.py first")
        shutil.copyfile(source, staging / name)

    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(artifact / "checkpoint" / name, staging / name)

    shutil.copyfile(ROOT / "docs" / "hf" / "load_model.py", staging / "load_model.py")
    assets = staging / "assets"
    assets.mkdir(exist_ok=True)
    for name in ("architecture.png", "architecture.svg", "architecture.pdf"):
        shutil.copyfile(ROOT / "docs" / "figures" / f"variant_case_{name}", assets / name)
    pycache = staging / "__pycache__"
    if pycache.exists():
        shutil.rmtree(pycache)
    shutil.copyfile(ROOT / "docs" / "hf" / "README.md", staging / "README.md")

    metrics = {
        "seed": args.seed,
        "validation": {
            "case": {"ap": 0.9372, "auc": 0.9820, "best_f1": 0.9083, "best_threshold": 0.888},
            "variant": {"ap": 0.8587, "auc": 0.8720, "best_f1": 0.7931, "best_threshold": 0.685},
        },
        "three_seed": {
            "case": {"ap_mean": 0.9304, "ap_std": 0.0136, "auc_mean": 0.9803},
            "variant": {"ap_mean": 0.8519, "ap_std": 0.0068, "auc_mean": 0.8621},
        },
        "external": {
            "gold49_en": {"case_ap": 0.9938, "variant_ap": 1.0, "variant_positives": 30},
            "lingua_pair_100": {"variant_ap": 0.8610, "variant_auc": 0.8705, "lingua_ap": 0.8310},
            "es_pair_30": {"pair_accuracy": 0.9},
            "zh_case_59": {"variant_ap": 0.9504, "variant_auc": 0.821, "case_recall_at_0.877": 0.915},
            "zh_random_59": {"variant_ap": 0.75, "variant_auc": 0.982, "flag_rate_at_0.687": 0.39},
        },
        "deploy_thresholds": {"case": 0.877, "variant": 0.687},
        "deploy_thresholds_zh": {"case": 0.823, "variant": 0.935},
    }
    (staging / "eval_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    total = 0
    for path in sorted(staging.iterdir()):
        size = path.stat().st_size
        total += size
        print(f"{path.name:24s} {size/1e6:9.2f} MB")
    print(f"{'total':24s} {total/1e6:9.2f} MB")
    print(staging)


if __name__ == "__main__":
    main()
