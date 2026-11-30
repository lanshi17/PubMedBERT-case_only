#!/usr/bin/env python3
"""Write a deployment config with calibrated thresholds.

    python scripts/set_thresholds.py \
        --config artifacts/variant_case_v1train/config.json \
        --output artifacts/variant_case_v1train/config.deploy.json \
        --threshold variant=0.383 \
        --note "variant: P>=0.8 on gold_v2 calibration half (2026-12-01)"

The source artifact is never modified; the output records where each threshold
came from so a deployment can be audited.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--threshold", action="append", default=[], metavar="TASK=VALUE")
    parser.add_argument("--note", default="")
    args = parser.parse_args(argv)

    config = json.loads(Path(args.config).expanduser().read_text(encoding="utf-8"))
    if "thresholds" not in config:
        raise SystemExit("config has no thresholds section")
    overrides = {}
    for item in args.threshold:
        task, _, value = item.partition("=")
        if task not in config["thresholds"]:
            raise SystemExit(f"task {task!r} not in thresholds: {sorted(config['thresholds'])}")
        overrides[task] = float(value)

    for task, value in overrides.items():
        previous = config["thresholds"][task].get("value")
        config["thresholds"][task]["value"] = value
        config["thresholds"][task]["calibration_override"] = {
            "value": value,
            "previous": previous,
            "source": args.note,
            "at": datetime.now(timezone.utc).isoformat(),
        }

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {output} with thresholds {overrides}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
