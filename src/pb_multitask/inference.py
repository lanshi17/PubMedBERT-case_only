"""Load a trained checkpoint and produce per-task scores and decisions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from .config import AdapterConfig
from .data import chunk_document, compose_document_text
from .decisions import DecisionLabels, FinalConfig, ShortTextRule, combine_final, task_decision
from .modeling import ChunkPoolEncoder, MultiTaskClassifier, apply_adapter
from .plugins import apply_postprocessors, load_postprocessors

# Artifacts trained before the decision schema landed carry no per-task labels
# or final spec; these values reproduce that behaviour exactly.
_LEGACY_TASKS: dict[str, dict[str, Any]] = {
    "relevance": {
        "decision": {"positive": "relevant", "review": "review", "negative": "irrelevant"},
        "review_margin": 0.15,
    },
    "case": {
        "decision": {"positive": "case", "review": "insufficient", "negative": "non-case"},
        "review_margin": 0.05,
        "short_text": {"min_tokens": 128, "short_threshold": 0.75},
    },
}
_LEGACY_FINAL: dict[str, Any] = {
    "mode": "gate",
    "gate": "relevance",
    "allow": ["relevant"],
    "blocked": {"irrelevant": "irrelevant", "review": "review"},
    "combine": {
        "case": "relevant_case",
        "non-case": "relevant_non_case",
        "insufficient": "relevant_insufficient",
    },
}


class MultiTaskPredictor:
    """One encoder, one forward pass, relevance and case-design probabilities."""

    def __init__(
        self,
        config_path: str | Path,
        *,
        device: str | None = None,
        ensemble: bool = False,
    ) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.config_path = Path(config_path).expanduser().resolve()
        self.cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
        checkpoint = self.config_path.parent / self.cfg["checkpoint"]
        if not checkpoint.exists():
            raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
        model_cfg = self.cfg["model"]
        encoder_cfg = model_cfg["encoder"]
        adapter_cfg = model_cfg["adapter"]
        self.task_names = tuple(model_cfg["task_names"])
        self.keep_first = int(model_cfg.get("keep_first", encoder_cfg.get("keep_first", 2)))
        self.chunk_tokens = int(encoder_cfg.get("chunk_tokens", 480))
        self.max_chunks = int(encoder_cfg.get("max_chunks", 12))
        self.max_length = int(encoder_cfg.get("max_length", self.chunk_tokens))

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint.parent)

        def build(state_path: Path) -> torch.nn.Module:
            encoder = AutoModel.from_pretrained(
                encoder_cfg["model_id"],
                trust_remote_code=bool(encoder_cfg.get("trust_remote_code", False)),
            )
            hidden_size = int(encoder.config.hidden_size)
            chunk_encoder = ChunkPoolEncoder(encoder, hidden_size, keep_first=self.keep_first)
            chunk_encoder = apply_adapter(chunk_encoder, AdapterConfig(**adapter_cfg))
            model = MultiTaskClassifier(chunk_encoder, self.task_names)
            state = torch.load(state_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state["model_state"], strict=True)
            return model.to(self.device).eval()

        self.models = [build(checkpoint)]
        if ensemble:
            fold_states = sorted((self.config_path.parent / "cv").glob("fold_*/model.pt"))
            if not fold_states:
                raise FileNotFoundError(
                    "ensemble requested but no cv/fold_*/model.pt found; retrain with cv.save_fold_models"
                )
            self.models.extend(build(path) for path in fold_states)
        self.model = self.models[0]

        self.thresholds = {
            task: float(self.cfg["thresholds"][task]["value"]) for task in self.task_names
        }
        self.temperatures = {
            task: float(self.cfg.get("calibration", {}).get(task, {}).get("temperature", 1.0))
            for task in self.task_names
        }

        artifacts_tasks = self.cfg.get("tasks") or {}
        output_cfg = self.cfg.get("output") or {}
        self.labels: dict[str, DecisionLabels] = {}
        self.review_margins: dict[str, float] = {}
        self.short_text: dict[str, ShortTextRule | None] = {}
        for task in self.task_names:
            meta = artifacts_tasks.get(task) or _LEGACY_TASKS.get(task, {})
            decision = meta.get("decision") or {}
            self.labels[task] = DecisionLabels(
                positive=str(decision.get("positive", "positive")),
                review=str(decision.get("review", "review")),
                negative=str(decision.get("negative", "negative")),
            )
            threshold_meta = self.cfg.get("thresholds", {}).get(task, {})
            self.review_margins[task] = float(
                meta.get("review_margin", threshold_meta.get("review_margin", 0.15))
            )
            short = meta.get("short_text")
            if short:
                self.short_text[task] = ShortTextRule(
                    min_tokens=int(short.get("min_tokens", 128)),
                    short_threshold=float(short.get("short_threshold", 0.75)),
                )
            elif threshold_meta.get("min_tokens"):
                self.short_text[task] = ShortTextRule(
                    min_tokens=int(threshold_meta["min_tokens"]),
                    short_threshold=float(threshold_meta.get("short_threshold", 0.75)),
                )
            else:
                self.short_text[task] = None

        final_raw = output_cfg.get("final") or _LEGACY_FINAL
        self.final_spec = FinalConfig(
            mode=str(final_raw.get("mode", "join")),
            gate=final_raw.get("gate"),
            allow=tuple(str(item) for item in (final_raw.get("allow") or ())),
            blocked={str(k): str(v) for k, v in (final_raw.get("blocked") or {}).items()},
            combine={str(k): str(v) for k, v in (final_raw.get("combine") or {}).items()},
            separator=str(final_raw.get("separator", "_")),
        )
        self.postprocessors = load_postprocessors(output_cfg.get("postprocess") or [])

    def _chunks(self, doc: dict[str, Any]) -> tuple[list[str], int]:
        title = str(doc.get("title") or "")
        abstract = str(doc.get("abstract") or "")
        text = str(doc.get("text") or "")
        document = compose_document_text(title, abstract, text)
        n_tokens = len(
            self.tokenizer(document, add_special_tokens=False, truncation=False)["input_ids"]
        )
        chunks = chunk_document(
            document,
            self.tokenizer,
            chunk_tokens=self.chunk_tokens,
            max_chunks=self.max_chunks,
            keep_first=self.keep_first,
        )
        return chunks, n_tokens

    @torch.inference_mode()
    def _score_batch(self, docs: list[dict[str, Any]]) -> tuple[list[dict[str, float]], list[int]]:
        results: list[dict[str, float]] = []
        lengths: list[int] = []
        for start in range(0, len(docs), 16):
            batch = docs[start : start + 16]
            chunked = [self._chunks(doc) for doc in batch]
            lengths.extend(n_tokens for _, n_tokens in chunked)
            chunks = [chunk for doc_chunks, _ in chunked for chunk in doc_chunks]
            encoded = self.tokenizer(
                chunks,
                truncation=True,
                max_length=self.max_length,
                padding=True,
                return_tensors="pt",
            )
            owners = torch.repeat_interleave(
                torch.arange(len(batch), dtype=torch.long),
                torch.tensor([len(doc_chunks) for doc_chunks, _ in chunked], dtype=torch.long),
            ).to(self.device)
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            totals = {
                task: torch.zeros(len(batch), device=self.device) for task in self.task_names
            }
            for model in self.models:
                logits = model(
                    input_ids=encoded["input_ids"],
                    attention_mask=encoded["attention_mask"],
                    owners=owners,
                    batch_size=len(batch),
                )
                for task in self.task_names:
                    totals[task] += torch.sigmoid(
                        torch.logit(
                            torch.softmax(logits[task], dim=-1)[:, 1].clamp(1e-6, 1 - 1e-6)
                        )
                        / self.temperatures[task]
                    )
            probabilities = {
                task: (totals[task] / len(self.models)).detach().cpu().numpy()
                for task in self.task_names
            }
            for index in range(len(batch)):
                results.append(
                    {task: float(probabilities[task][index]) for task in self.task_names}
                )
        return results, lengths

    def score_docs(self, docs: list[dict[str, Any]]) -> list[dict[str, float]]:
        scores, _ = self._score_batch(docs)
        return scores

    def decide(self, scores: dict[str, float], *, n_tokens: int | None = None) -> dict[str, str]:
        task_decisions = {
            task: task_decision(
                scores[task],
                n_tokens,
                threshold=self.thresholds[task],
                review_margin=self.review_margins[task],
                labels=self.labels[task],
                short_text=self.short_text[task],
            )
            for task in self.task_names
        }
        merged = {**task_decisions, "final": combine_final(task_decisions, self.task_names, self.final_spec)}
        return {
            "final": merged["final"],
            **{f"{task}_decision": merged[task] for task in self.task_names},
        }

    def predict_docs(self, docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        scores, lengths = self._score_batch(docs)
        output = []
        for doc, score, n_tokens in zip(docs, scores, lengths, strict=True):
            task_decisions: dict[str, str] = {
                task: task_decision(
                    score[task],
                    n_tokens,
                    threshold=self.thresholds[task],
                    review_margin=self.review_margins[task],
                    labels=self.labels[task],
                    short_text=self.short_text[task],
                )
                for task in self.task_names
            }
            if self.postprocessors:
                task_decisions = apply_postprocessors(
                    self.postprocessors, doc, score, task_decisions
                )
            output.append(
                {
                    **score,
                    "n_tokens": n_tokens,
                    "final": combine_final(task_decisions, self.task_names, self.final_spec),
                    **{f"{task}_decision": task_decisions[task] for task in self.task_names},
                }
            )
        return output
