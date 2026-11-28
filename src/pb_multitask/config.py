"""Typed configuration for the joint relevance / case-design model."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .decisions import DecisionLabels, FinalConfig


class ConfigError(ValueError):
    """Raised when a configuration file is missing or inconsistent."""


@dataclass(frozen=True)
class ThresholdConfig:
    policy: str = "max_f1"
    target_precision: float = 0.90
    target_recall: float = 0.95


@dataclass(frozen=True)
class ShortTextConfig:
    min_tokens: int = 128
    short_threshold: float = 0.75
    review_margin: float = 0.05


@dataclass(frozen=True)
class DecisionsConfig:
    final: FinalConfig = field(default_factory=FinalConfig)
    postprocess: tuple[str, ...] = ()


@dataclass(frozen=True)
class TaskConfig:
    name: str
    label_mode: str = "column"
    label_column: str | None = None
    design_column: str = "design"
    positive_regex: str | None = None
    negative_regex: str | None = None
    weight: float = 1.0
    class_weight: str = "balanced"
    eval_exclude_weak: bool = True
    threshold: ThresholdConfig = field(default_factory=ThresholdConfig)
    review_margin: float = 0.15
    short_text: ShortTextConfig | None = None
    decision: DecisionLabels = field(default_factory=DecisionLabels)


@dataclass(frozen=True)
class DataConfig:
    path: Path
    tasks: dict[str, TaskConfig]
    doc_id_column: str = "doc_id"
    group_column: str | None = "group_id"
    group_from_column: str | None = None
    title_column: str = "title"
    abstract_column: str = "abstract"
    text_column: str = "text"
    weak_column: str | None = "weak"
    label_source_column: str | None = "label_source"
    input_mode: str = "full"
    eval_exclude_weak: bool = True
    primary_task: str | None = None
    extra_labels: tuple[Path, ...] = ()
    max_rows: int | None = None


@dataclass(frozen=True)
class EncoderConfig:
    model_id: str = "NeuML/pubmedbert-base-embeddings"
    chunk_tokens: int = 480
    max_chunks: int = 12
    keep_first: int = 2
    max_length: int = 480
    trust_remote_code: bool = False


@dataclass(frozen=True)
class AdapterConfig:
    type: str = "dora"
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ("query", "value")


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 4
    batch_size: int = 2
    eval_batch_size: int = 8
    grad_accum: int = 4
    lr: float = 2.0e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    grad_clip: float = 1.0
    patience: int = 2
    amp: str = "auto"
    monitor: str = "mean_ap"
    num_workers: int = 0
    final_val_frac: float = 0.0


@dataclass(frozen=True)
class CVConfig:
    n_folds: int = 5
    val_frac: float = 0.12
    seed: int = 42
    save_fold_models: bool = False


@dataclass(frozen=True)
class Config:
    data: DataConfig
    encoder: EncoderConfig
    adapter: AdapterConfig
    training: TrainingConfig
    cv: CVConfig
    output_dir: Path
    decisions: DecisionsConfig = field(default_factory=DecisionsConfig)
    project: str = "pubmedbert-multitask"
    seed: int = 42
    device: str = "auto"

    @property
    def task_names(self) -> tuple[str, ...]:
        return tuple(self.data.tasks)

    @property
    def primary_task(self) -> str:
        if self.data.primary_task:
            return self.data.primary_task
        return self.task_names[0]

    def to_dict(self, root: Path | None = None) -> dict[str, Any]:
        def path(value: Path) -> str:
            if root is not None:
                try:
                    return value.resolve().relative_to(root.resolve()).as_posix()
                except ValueError:
                    pass
            return str(value)

        raw = {
            "project": self.project,
            "seed": self.seed,
            "device": self.device,
            "output_dir": path(self.output_dir),
            "data": {
                **asdict(self.data),
                "path": path(self.data.path),
                "extra_labels": [path(p) for p in self.data.extra_labels],
                "tasks": {name: asdict(task) for name, task in self.data.tasks.items()},
            },
            "encoder": asdict(self.encoder),
            "adapter": {
                **asdict(self.adapter),
                "target_modules": list(self.adapter.target_modules),
            },
            "training": asdict(self.training),
            "cv": asdict(self.cv),
            "output": {
                "final": asdict(self.decisions.final),
                "postprocess": list(self.decisions.postprocess),
            },
        }
        return raw


def _default_base(path: Path) -> Path:
    if path.parent.name == "configs":
        return path.parent.parent
    return path.parent


def _path(value: str | Path | None, base: Path) -> Path:
    if value is None:
        raise ConfigError("missing path")
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = base / candidate
    return candidate


def _task(name: str, raw: dict[str, Any]) -> TaskConfig:
    threshold_raw = raw.get("threshold", {}) or {}
    short_raw = raw.get("short_text")
    decision_raw = raw.get("decision", {}) or {}
    return TaskConfig(
        name=name,
        label_mode=str(raw.get("label_mode", "column")),
        label_column=raw.get("label_column"),
        design_column=str(raw.get("design_column", "design")),
        positive_regex=raw.get("positive_regex"),
        negative_regex=raw.get("negative_regex"),
        weight=float(raw.get("weight", 1.0)),
        class_weight=str(raw.get("class_weight", "balanced")),
        eval_exclude_weak=bool(raw.get("eval_exclude_weak", True)),
        threshold=ThresholdConfig(
            policy=str(threshold_raw.get("policy", "max_f1")),
            target_precision=float(threshold_raw.get("target_precision", 0.90)),
            target_recall=float(threshold_raw.get("target_recall", 0.95)),
        ),
        review_margin=float(raw.get("review_margin", 0.15)),
        short_text=ShortTextConfig(**short_raw) if short_raw else None,
        decision=DecisionLabels(
            positive=str(decision_raw.get("positive", "positive")),
            review=str(decision_raw.get("review", "review")),
            negative=str(decision_raw.get("negative", "negative")),
        ),
    )


def load_config(path: str | Path, *, base_dir: str | Path | None = None) -> Config:
    """Load a YAML config; relative paths resolve against the project root."""

    config_path = Path(path).expanduser().resolve()
    if not config_path.exists():
        raise ConfigError(f"config not found: {config_path}")
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {config_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{config_path} must contain a mapping")

    base = Path(base_dir).expanduser().resolve() if base_dir else _default_base(config_path)
    data_raw = raw.get("data")
    if not isinstance(data_raw, dict):
        raise ConfigError("data section is required")
    tasks_raw = data_raw.get("tasks")
    if not isinstance(tasks_raw, dict) or not tasks_raw:
        raise ConfigError("data.tasks must define at least one task")
    tasks = {str(name): _task(str(name), value or {}) for name, value in tasks_raw.items()}
    output_raw = raw.get("output") or {}
    final_raw = output_raw.get("final") or {}
    decisions = DecisionsConfig(
        final=FinalConfig(
            mode=str(final_raw.get("mode", "join")),
            gate=final_raw.get("gate"),
            allow=tuple(str(item) for item in (final_raw.get("allow") or ())),
            blocked={
                str(key): str(value) for key, value in (final_raw.get("blocked") or {}).items()
            },
            combine={
                str(key): str(value) for key, value in (final_raw.get("combine") or {}).items()
            },
            separator=str(final_raw.get("separator", "_")),
        ),
        postprocess=tuple(str(item) for item in (output_raw.get("postprocess") or ())),
    )

    cfg = Config(
        project=str(raw.get("project", "pubmedbert-multitask")),
        seed=int(raw.get("seed", 42)),
        device=str(raw.get("device", "auto")),
        output_dir=_path(raw.get("output_dir", "artifacts/multitask"), base),
        decisions=decisions,
        data=DataConfig(
            path=_path(data_raw.get("path"), base),
            tasks=tasks,
            doc_id_column=str(data_raw.get("doc_id_column", "doc_id")),
            group_column=data_raw.get("group_column", "group_id"),
            group_from_column=data_raw.get("group_from_column"),
            title_column=str(data_raw.get("title_column", "title")),
            abstract_column=str(data_raw.get("abstract_column", "abstract")),
            text_column=str(data_raw.get("text_column", "text")),
            weak_column=data_raw.get("weak_column", "weak"),
            label_source_column=data_raw.get("label_source_column", "label_source"),
            input_mode=str(data_raw.get("input_mode", "full")),
            eval_exclude_weak=bool(data_raw.get("eval_exclude_weak", True)),
            primary_task=data_raw.get("primary_task"),
            extra_labels=tuple(_path(p, base) for p in data_raw.get("extra_labels", [])),
            max_rows=data_raw.get("max_rows"),
        ),
        encoder=EncoderConfig(
            model_id=str(
                (raw.get("encoder") or {}).get("model_id", "NeuML/pubmedbert-base-embeddings")
            ),
            chunk_tokens=int((raw.get("encoder") or {}).get("chunk_tokens", 480)),
            max_chunks=int((raw.get("encoder") or {}).get("max_chunks", 12)),
            keep_first=int((raw.get("encoder") or {}).get("keep_first", 2)),
            max_length=int((raw.get("encoder") or {}).get("max_length", 480)),
            trust_remote_code=bool((raw.get("encoder") or {}).get("trust_remote_code", False)),
        ),
        adapter=AdapterConfig(
            type=str((raw.get("adapter") or {}).get("type", "dora")),
            r=int((raw.get("adapter") or {}).get("r", 16)),
            alpha=int((raw.get("adapter") or {}).get("alpha", 32)),
            dropout=float((raw.get("adapter") or {}).get("dropout", 0.05)),
            target_modules=tuple(
                (raw.get("adapter") or {}).get("target_modules", ["query", "value"])
            ),
        ),
        training=TrainingConfig(
            epochs=int((raw.get("training") or {}).get("epochs", 4)),
            batch_size=int((raw.get("training") or {}).get("batch_size", 2)),
            eval_batch_size=int((raw.get("training") or {}).get("eval_batch_size", 8)),
            grad_accum=int((raw.get("training") or {}).get("grad_accum", 4)),
            lr=float((raw.get("training") or {}).get("lr", 2.0e-4)),
            weight_decay=float((raw.get("training") or {}).get("weight_decay", 0.01)),
            warmup_ratio=float((raw.get("training") or {}).get("warmup_ratio", 0.06)),
            grad_clip=float((raw.get("training") or {}).get("grad_clip", 1.0)),
            patience=int((raw.get("training") or {}).get("patience", 2)),
            amp=str((raw.get("training") or {}).get("amp", "auto")).lower(),
            monitor=str((raw.get("training") or {}).get("monitor", "mean_ap")),
            num_workers=int((raw.get("training") or {}).get("num_workers", 0)),
            final_val_frac=float((raw.get("training") or {}).get("final_val_frac", 0.0)),
        ),
        cv=CVConfig(
            n_folds=int((raw.get("cv") or {}).get("n_folds", 5)),
            val_frac=float((raw.get("cv") or {}).get("val_frac", 0.12)),
            seed=int((raw.get("cv") or {}).get("seed") or raw.get("seed") or 42),
            save_fold_models=bool((raw.get("cv") or {}).get("save_fold_models", False)),
        ),
    )
    validate_config(cfg)
    return cfg


def validate_config(cfg: Config) -> None:
    if not cfg.task_names:
        raise ConfigError("at least one task is required")
    if cfg.primary_task not in cfg.task_names:
        raise ConfigError(f"primary_task {cfg.primary_task!r} is not in tasks")
    if cfg.data.input_mode not in {"full", "title_abstract", "title"}:
        raise ConfigError("data.input_mode must be full, title_abstract, or title")
    if cfg.encoder.chunk_tokens <= 0 or cfg.encoder.max_chunks <= 0:
        raise ConfigError("encoder.chunk_tokens and max_chunks must be positive")
    if cfg.encoder.keep_first < 0 or cfg.encoder.keep_first > cfg.encoder.max_chunks:
        raise ConfigError("encoder.keep_first must be between 0 and max_chunks")
    if cfg.encoder.max_length <= 0:
        raise ConfigError("encoder.max_length must be positive")
    if cfg.adapter.type not in {"dora", "lora", "none"}:
        raise ConfigError("adapter.type must be dora, lora, or none")
    if cfg.adapter.type != "none" and (cfg.adapter.r <= 0 or cfg.adapter.alpha <= 0):
        raise ConfigError("adapter.r and adapter.alpha must be positive")
    if not 0.0 <= cfg.adapter.dropout < 1.0:
        raise ConfigError("adapter.dropout must be in [0, 1)")
    if cfg.training.epochs < 1:
        raise ConfigError("training.epochs must be >= 1")
    if cfg.training.batch_size < 1 or cfg.training.eval_batch_size < 1:
        raise ConfigError("batch sizes must be >= 1")
    if cfg.training.grad_accum < 1:
        raise ConfigError("training.grad_accum must be >= 1")
    if cfg.training.lr <= 0 or cfg.training.weight_decay < 0:
        raise ConfigError("training.lr must be > 0 and weight_decay >= 0")
    if not 0.0 <= cfg.training.warmup_ratio < 1.0:
        raise ConfigError("training.warmup_ratio must be in [0, 1)")
    if cfg.training.amp not in {"auto", "true", "false"}:
        raise ConfigError("training.amp must be auto, true, or false")
    if cfg.training.monitor != "mean_ap" and not cfg.training.monitor.endswith("_ap"):
        raise ConfigError("training.monitor must be mean_ap or <task>_ap")
    if cfg.training.monitor.endswith("_ap") and cfg.training.monitor != "mean_ap":
        monitor_task = cfg.training.monitor[: -len("_ap")]
        if monitor_task not in cfg.task_names:
            raise ConfigError(f"monitor task {monitor_task!r} is not in tasks")
    if not 0.0 <= cfg.training.final_val_frac < 1.0:
        raise ConfigError("training.final_val_frac must be in [0, 1)")
    if cfg.cv.n_folds < 2:
        raise ConfigError("cv.n_folds must be >= 2")
    if not 0.0 < cfg.cv.val_frac < 1.0:
        raise ConfigError("cv.val_frac must be in (0, 1)")
    if cfg.device not in {"auto", "cpu", "cuda"}:
        raise ConfigError("device must be auto, cpu, or cuda")

    for task_cfg in cfg.data.tasks.values():
        if task_cfg.label_mode not in {"column", "design_regex"}:
            raise ConfigError(f"{task_cfg.name}: label_mode must be column or design_regex")
        if task_cfg.label_mode == "column" and not task_cfg.label_column:
            raise ConfigError(f"{task_cfg.name}: label_column is required for column mode")
        if task_cfg.label_mode == "design_regex":
            if not task_cfg.positive_regex or not task_cfg.negative_regex:
                raise ConfigError(
                    f"{task_cfg.name}: positive_regex and negative_regex are required for design_regex"
                )
            try:
                re.compile(task_cfg.positive_regex)
                re.compile(task_cfg.negative_regex)
            except re.error as exc:
                raise ConfigError(f"{task_cfg.name}: invalid regex: {exc}") from exc
        if task_cfg.class_weight not in {"balanced", "none"}:
            raise ConfigError(f"{task_cfg.name}: class_weight must be balanced or none")
        if task_cfg.threshold.policy not in {"max_f1", "target_precision", "target_recall"}:
            raise ConfigError(f"{task_cfg.name}: invalid threshold.policy")
        if not 0.0 < task_cfg.threshold.target_precision <= 1.0:
            raise ConfigError(f"{task_cfg.name}: target_precision must be in (0, 1]")
        if not 0.0 < task_cfg.threshold.target_recall <= 1.0:
            raise ConfigError(f"{task_cfg.name}: target_recall must be in (0, 1]")
        if task_cfg.weight <= 0:
            raise ConfigError(f"{task_cfg.name}: weight must be > 0")
        if task_cfg.review_margin < 0:
            raise ConfigError(f"{task_cfg.name}: review_margin must be >= 0")

    final = cfg.decisions.final
    if final.mode not in {"gate", "join"}:
        raise ConfigError("output.final.mode must be gate or join")
    if final.gate is not None and final.gate not in cfg.task_names:
        raise ConfigError(f"output.final.gate {final.gate!r} is not in tasks")
    if not final.separator:
        raise ConfigError("output.final.separator must not be empty")
    for reference in cfg.decisions.postprocess:
        if ":" not in reference:
            raise ConfigError(
                f"output.postprocess entry {reference!r} must be 'module:function' or 'file.py:function'"
            )
    for task_cfg in cfg.data.tasks.values():
        labels = task_cfg.decision
        if len({labels.positive, labels.review, labels.negative}) != 3:
            raise ConfigError(f"{task_cfg.name}: decision labels must be distinct")
