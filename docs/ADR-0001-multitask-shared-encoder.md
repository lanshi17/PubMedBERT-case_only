# ADR-001 — One shared encoder, two task heads, joint masked loss

Status: proposed
Date: 2026-11-27
Deciders: repository owner (approval not recorded)
Related: TASK-001, SPEC-001

## Context

The source project trained two separate PubMedBERT + DoRA models: a relevance
screener and a case-only design classifier. Each document was encoded twice at
inference, and the case model could not use relevance labels. The owner asked
for one model that learns both tasks in one training run.

## Decision

Use one chunk-pool PubMedBERT + DoRA encoder and two linear heads. Train them
jointly with a weighted mean of per-task cross-entropy; mask rows where a task
label is missing instead of imputing. Keep per-task thresholds and temperature
scaling so the two decisions remain independently tunable.

## Consequences

- Positive: one forward pass, one checkpoint, one tokenizer; shared text
  representation; relevance-labelled rows add signal to the encoder even when
  the design label is absent.
- Negative: task interference is possible; one early-stopping monitor must
  summarize two metrics; the combined decision needs an explicit gate.
- Follow-up: compare joint vs separate models on identical folds and report both
  task APs plus the combined decision matrix. If interference is material, try
  task-specific adapters or loss weighting before adding a second encoder.

## Alternatives considered

| Alternative | Why rejected |
| --- | --- |
| Two separate models | Duplicate encoding and checkpoints; no shared signal; the status quo the owner asked to replace. |
| Cascade relevance → case | Two passes and error propagation; a relevance false negative makes the case head unreachable. |
| One 3-class / 4-class head | Conflates two independent attributes; cannot represent relevant + non-case vs irrelevant + case with separate thresholds. |
| Shared encoder + task-specific adapters | More parameters and complexity before measuring whether the shared adapter interferes. |

## Approval and evidence

- Approval: not approved.
- Evidence: `docs/evidence/EVIDENCE-001.md` (tests and checks).
- Supersedes: none.
