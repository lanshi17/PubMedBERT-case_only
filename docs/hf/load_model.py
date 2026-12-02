"""Minimal loader for the variant_case DoRA model (self-contained example).

    pip install torch transformers peft safetensors
    python load_model.py --docs docs.jsonl

The weights are a frozen PubMedBERT encoder with a DoRA adapter on `query`/`value`
plus two linear heads over a 1536-d document feature:

    chunk hidden states -> masked mean per chunk
    -> L2(mean_all) || L2(mean_first_2) -> heads

This file mirrors `src/pb_multitask/modeling.py` from the training repository; it
is provided so the checkpoint can be used without cloning that repository.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer


class ChunkPoolEncoder(nn.Module):
    def __init__(self, encoder: nn.Module, hidden_size: int, keep_first: int = 2) -> None:
        super().__init__()
        self.encoder = encoder
        self.hidden_size = hidden_size
        self.keep_first = keep_first

    def forward(self, input_ids, attention_mask, owners, batch_size):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        vectors = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        features = []
        for index in range(batch_size):
            selected = vectors[owners == index]
            if selected.numel() == 0:
                selected = vectors.new_zeros((1, vectors.size(-1)))
            mean_all = F.normalize(selected.mean(dim=0), dim=0, eps=1e-9)
            keep = max(1, min(self.keep_first, selected.size(0)))
            mean_head = F.normalize(selected[:keep].mean(dim=0), dim=0, eps=1e-9)
            features.append(torch.cat([mean_all, mean_head], dim=0))
        return torch.stack(features, dim=0)


class MultiTaskClassifier(nn.Module):
    def __init__(self, encoder: ChunkPoolEncoder, task_names) -> None:
        super().__init__()
        self.encoder = encoder
        self.task_names = tuple(task_names)
        self.heads = nn.ModuleDict(
            {task: nn.Linear(2 * encoder.hidden_size, 2) for task in self.task_names}
        )

    def forward(self, input_ids, attention_mask, owners, batch_size):
        features = self.encoder(input_ids, attention_mask, owners, batch_size)
        return {task: head(features) for task, head in self.heads.items()}


def load(model_dir: Path | str, device: str = "cuda") -> tuple[MultiTaskClassifier, AutoTokenizer, dict]:
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    model_cfg = config["model"]
    encoder_cfg = model_cfg["encoder"]
    adapter_cfg = model_cfg["adapter"]
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    encoder = AutoModel.from_pretrained(encoder_cfg["model_id"])
    chunk_encoder = ChunkPoolEncoder(encoder, int(encoder.config.hidden_size), encoder_cfg["keep_first"])

    chunk_encoder.encoder = get_peft_model(
        chunk_encoder.encoder,
        LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=adapter_cfg["r"],
            lora_alpha=adapter_cfg["alpha"],
            lora_dropout=adapter_cfg["dropout"],
            target_modules=list(adapter_cfg["target_modules"]),
            use_dora=adapter_cfg["type"] == "dora",
            bias="none",
        ),
    )
    model = MultiTaskClassifier(chunk_encoder, model_cfg["task_names"])
    state = load_file(model_dir / "model.safetensors")
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), tokenizer, config


def chunk(text: str, tokenizer, chunk_tokens: int, max_chunks: int, keep_first: int) -> list[str]:
    ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
    pieces = [ids[i : i + chunk_tokens] for i in range(0, len(ids), chunk_tokens)]
    if len(pieces) > max_chunks:
        keep = min(keep_first, max_chunks)
        rest = torch.linspace(keep, len(pieces) - 1, max_chunks - keep).round().long().tolist()
        pieces = pieces[:keep] + [pieces[i] for i in rest]
    return [tokenizer.decode(piece) for piece in pieces]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--docs", required=True, help="JSONL with title/abstract/text")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    model, tokenizer, config = load(model_dir, args.device)
    model_cfg = config["model"]
    encoder_cfg = model_cfg["encoder"]
    deploy = json.loads((model_dir / "config.deploy.json").read_text(encoding="utf-8")) \
        if (model_dir / "config.deploy.json").exists() else config
    thresholds = {task: float(deploy["thresholds"][task]["value"]) for task in model_cfg["task_names"]}
    temperatures = {task: float(deploy["calibration"][task]["temperature"]) for task in model_cfg["task_names"]}

    docs = [json.loads(line) for line in Path(args.docs).read_text(encoding="utf-8").splitlines() if line.strip()]
    for doc in docs:
        text = "\n".join(str(doc.get(k) or "") for k in ("title", "abstract", "text"))
        pieces = chunk(text, tokenizer, encoder_cfg["chunk_tokens"], encoder_cfg["max_chunks"], encoder_cfg["keep_first"])
        encoded = tokenizer(pieces, truncation=True, max_length=encoder_cfg["max_length"], padding=True, return_tensors="pt")
        owners = torch.zeros(len(pieces), dtype=torch.long)
        with torch.inference_mode():
            logits = model(
                encoded["input_ids"].to(args.device),
                encoded["attention_mask"].to(args.device),
                owners.to(args.device),
                1,
            )
        scores = {}
        for task in model.task_names:
            p = torch.softmax(logits[task], dim=-1)[0, 1].item()
            logit = torch.logit(torch.tensor(p).clamp(1e-6, 1 - 1e-6)) / temperatures[task]
            scores[task] = torch.sigmoid(logit).item()
        print(json.dumps({"doc_id": doc.get("doc_id"), **scores, **{f"{t}_threshold": thresholds[t] for t in scores}}))


if __name__ == "__main__":
    main()
