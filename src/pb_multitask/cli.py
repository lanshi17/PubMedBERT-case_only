"""Command line entry points."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

from .config import Config, ConfigError, load_config
from .data import load_documents, prepare_frame
from .inference import MultiTaskPredictor
from .modeling import build_tokenizer
from .pipeline import train_all, train_final


def _parse_folds(value: str | None) -> list[int] | None:
    if value is None or value == "all":
        return None
    return [int(part) for part in value.split(",") if part.strip()]


def _read_docs(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        docs = []
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    docs.append(json.loads(line))
        return docs
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    return frame.to_dict("records")


def _limit(examples: list[Any], limit: int | None, seed: int) -> list[Any]:
    if not limit or limit >= len(examples):
        return examples
    import random

    rng = random.Random(seed)
    selected = list(examples)
    rng.shuffle(selected)
    return selected[:limit]


def _load(config: str, root: str | None) -> Config:
    return load_config(config, base_dir=root)


def cmd_prepare_data(args: argparse.Namespace) -> int:
    cfg = _load(args.config, args.root)
    frame = pd.read_csv(args.input, dtype=str, keep_default_na=False, low_memory=False)
    prepared = prepare_frame(frame, cfg)
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    prepared.to_csv(output, index=False)
    print(f"wrote {len(prepared)} rows to {output}")
    return 0


def cmd_validate_config(args: argparse.Namespace) -> int:
    cfg = _load(args.config, args.root)
    print(json.dumps(cfg.to_dict(root=Path.cwd()), ensure_ascii=False, indent=2))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    cfg = _load(args.config, args.root)
    if args.device:
        cfg = replace(cfg, device=args.device)
    if args.seed is not None:
        cfg = replace(cfg, seed=args.seed, cv=replace(cfg.cv, seed=args.seed))
    if args.output_dir:
        cfg = replace(cfg, output_dir=Path(args.output_dir).expanduser().resolve())
    tokenizer = build_tokenizer(cfg)
    examples, stats = load_documents(cfg, tokenizer)
    examples = _limit(examples, args.limit, cfg.seed)
    print(json.dumps(stats, ensure_ascii=False, indent=2))

    if args.final_only:
        fold_files = sorted((cfg.output_dir / "cv").glob("fold_*.json"))
        if not fold_files:
            raise SystemExit(f"no fold results under {cfg.output_dir / 'cv'}")
        fold_results = [json.loads(path.read_text(encoding="utf-8")) for path in fold_files]
        train_final(cfg, examples, stats, fold_results)
        return 0

    selected_folds = _parse_folds(args.folds)
    train_all(cfg, examples, stats, folds=selected_folds, run_final=not args.cv_only)
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    predictor = MultiTaskPredictor(
        args.config, device=args.device, ensemble=bool(getattr(args, "ensemble", False))
    )
    docs = _read_docs(Path(args.input).expanduser())
    output = predictor.predict_docs(docs)
    destination = Path(args.output).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for record in output:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"wrote {len(output)} predictions to {destination}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pb-multitask")
    parser.add_argument("--version", action="version", version="0.1.0")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare-data", help="derive canonical task labels")
    prepare.add_argument("--config", required=True)
    prepare.add_argument("--root", default=None)
    prepare.add_argument("--input", required=True)
    prepare.add_argument("--output", required=True)
    prepare.set_defaults(func=cmd_prepare_data)

    validate = subparsers.add_parser("validate-config", help="print resolved config")
    validate.add_argument("--config", required=True)
    validate.add_argument("--root", default=None)
    validate.set_defaults(func=cmd_validate_config)

    train = subparsers.add_parser("train", help="run CV and final training")
    train.add_argument("--config", required=True)
    train.add_argument("--root", default=None)
    train.add_argument("--folds", default="all", help="'all' or comma-separated fold ids")
    train.add_argument("--cv-only", action="store_true")
    train.add_argument("--final-only", action="store_true")
    train.add_argument("--limit", type=int, default=None)
    train.add_argument("--seed", type=int, default=None, help="override model and CV seed")
    train.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    train.add_argument("--output-dir", default=None)
    train.set_defaults(func=cmd_train)

    predict = subparsers.add_parser("predict", help="score JSONL or CSV documents")
    predict.add_argument("--config", required=True, help="trained config.json")
    predict.add_argument("--input", required=True)
    predict.add_argument("--output", required=True)
    predict.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    predict.add_argument(
        "--ensemble",
        action="store_true",
        help="average the final model with cv/fold_*/model.pt (needs cv.save_fold_models)",
    )
    predict.set_defaults(func=cmd_predict)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
