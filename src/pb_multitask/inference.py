"""Load a trained checkpoint and produce per-task scores and decisions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from .config import AdapterConfig
from .data import chunk_document, compose_document_text
from .metrics import guarded_decision
from .modeling import ChunkPoolEncoder, MultiTaskClassifier, apply_adapter


class MultiTaskPredictor:
    """One encoder, one forward pass, relevance and case-design probabilities."""

    def __init__(self, config_path: str | Path, *, device: str | None = None) -> None:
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
        encoder = AutoModel.from_pretrained(
            encoder_cfg["model_id"],
            trust_remote_code=bool(encoder_cfg.get("trust_remote_code", False)),
        )
        hidden_size = int(encoder.config.hidden_size)
        chunk_encoder = ChunkPoolEncoder(encoder, hidden_size, keep_first=self.keep_first)
        chunk_encoder = apply_adapter(chunk_encoder, AdapterConfig(**adapter_cfg))
        model = MultiTaskClassifier(chunk_encoder, self.task_names)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model_state"], strict=True)
        self.model = model.to(self.device).eval()

        self.thresholds = {
            task: float(self.cfg["thresholds"][task]["value"]) for task in self.task_names
        }
        self.temperatures = {
            task: float(self.cfg.get("calibration", {}).get(task, {}).get("temperature", 1.0))
            for task in self.task_names
        }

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
            logits = self.model(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                owners=owners,
                batch_size=len(batch),
            )
            probabilities = {
                task: torch.sigmoid(
                    torch.logit(torch.softmax(logits[task], dim=-1)[:, 1].clamp(1e-6, 1 - 1e-6))
                    / self.temperatures[task]
                )
                .detach()
                .cpu()
                .numpy()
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
        if "relevance" not in scores or "case" not in scores:
            raise ValueError("decide requires relevance and case tasks")
        relevance = scores["relevance"]
        relevance_threshold = self.thresholds["relevance"]
        relevance_margin = float(
            self.cfg.get("thresholds", {}).get("relevance", {}).get("review_margin", 0.15)
        )
        if relevance >= relevance_threshold:
            relevance_decision = "relevant"
        elif relevance >= relevance_threshold - relevance_margin:
            relevance_decision = "review"
        else:
            relevance_decision = "irrelevant"

        case_cfg = self.cfg.get("thresholds", {}).get("case", {})
        case_decision = guarded_decision(
            scores["case"],
            n_tokens,
            threshold=self.thresholds["case"],
            review_margin=float(case_cfg.get("review_margin", 0.05)),
            min_tokens=int(case_cfg.get("min_tokens", 128)),
            short_threshold=float(case_cfg.get("short_threshold", 0.75)),
        )
        if relevance_decision == "irrelevant":
            final = "irrelevant"
        elif relevance_decision == "review":
            final = "review"
        else:
            final = {
                "case": "relevant_case",
                "non-case": "relevant_non_case",
                "insufficient": "relevant_insufficient",
            }[case_decision]
        return {
            "relevance_decision": relevance_decision,
            "case_decision": case_decision,
            "final": final,
        }

    def predict_docs(self, docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        scores, lengths = self._score_batch(docs)
        output = []
        for score, n_tokens in zip(scores, lengths, strict=True):
            output.append({**score, "n_tokens": n_tokens, **self.decide(score, n_tokens=n_tokens)})
        return output
