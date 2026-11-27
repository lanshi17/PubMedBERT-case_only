# PubMedBERT multi-task Agent Charter

Scope: a standalone training and inference project for one PubMedBERT + DoRA
encoder with two heads (relevance and case design). It is not the source
screening corpus pipeline, the rule layer, the API, or the MCP server.

## Precedence

1. Explicit instruction from the repository owner for the current task.
2. This `AGENTS.md`.
3. `docs/SPEC.md`, `docs/ADR-0001-multitask-shared-encoder.md`.
4. Task records in `docs/tasks/`.
5. Coding-agent protocol defaults (BTAE).

## Repository map

| Area | Path | Notes |
| --- | --- | --- |
| Source | `src/pb_multitask/` | Package code. |
| Tests | `tests/` | Fake-tokenizer and tiny-encoder tests; no downloads. |
| Configs | `configs/` | Reference and smoke YAML. |
| Design | `docs/` | Spec, ADR, task records, evidence. |
| Data | `data/` | Schema only; corpora and checkpoints are ignored. |

## Authoritative commands

| Purpose | Command |
| --- | --- |
| Install | `uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"` |
| Test | `.venv/bin/python -m pytest -q` |
| Lint | `.venv/bin/python -m ruff check src tests` |
| Type/static | `.venv/bin/python -m mypy src` |
| Smoke | `.venv/bin/python -m pytest -q tests/test_trainer_smoke.py` |

Commands here override ecosystem defaults. If a command is absent, say so
instead of inventing one.

## Boundaries

- Protected paths (require explicit approval): `configs/multitask_dora.yaml`,
  `docs/SPEC.md`, `docs/ADR-0001-multitask-shared-encoder.md`, this file.
- Forbidden: committing corpora, checkpoints, secrets, or generated artifacts;
  destructive git commands; network side effects outside an explicit run.
- Data and artifacts: `data/*.csv`, `artifacts/`, and `*.pt` are gitignored.
- Do not edit the source screening repository from this project.

## Workflow and evidence

- Classify work as feature / bugfix / refactor / exploration / adoption /
  governance / tooling.
- Start each task record with `Protocol: v2`, `Tooling: repo-native
  (client=omp 19.2.1, date=...)`, and the tier.
- Design first for multi-file or contract-affecting changes.
- Record exact commands, cwd, UTC timestamps, exit codes, expected exit codes,
  and results in `docs/evidence/`.
- Never write `approved`, sign an approval, or mark evidence `valid` on the
  user's behalf.
- Keep design, implementation, verification, and evidence states separate.

## Conventions

- Entity IDs: `REQ-`, `SPEC-`, `ADR-`, `TASK-`, `EVIDENCE-`.
- Plans and records live in `docs/tasks/`; reuse before creating.
- Commit scope: only files declared for the task. Confirm before committing
  unknown work.
