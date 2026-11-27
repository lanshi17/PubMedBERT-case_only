# EVIDENCE-001 — Multi-task project checks

Task: TASK-001
Protocol: v2
Tooling: repo-native (client=omp 19.2.1, date=2026-11-27)

## Checks

| Check | Command | Start (UTC) | End (UTC) | Exit | Expected | Result |
| --- | --- | --- | --- | --- | --- | --- |
| Tests | `make test` | 2026-11-27T08:50:21Z | 2026-11-27T08:50:24Z | 0 | 0 | passed (26 tests) |
| Lint | `make lint` | 2026-11-27T08:50:24Z | 2026-11-27T08:50:24Z | 0 | 0 | passed |
| Types | `make typecheck` | 2026-11-27T08:50:24Z | 2026-11-27T08:50:25Z | 0 | 0 | passed |
| End-to-end smoke | `.venv/bin/pb-multitask train --config configs/smoke_cpu.yaml --limit 300` | 2026-11-27T08:51:00Z | 2026-11-27T08:51:17Z | 0 | 0 | passed (2 folds + final) |
| Prediction CLI | `.venv/bin/pb-multitask predict --config artifacts/smoke/config.json --input /tmp/docs.jsonl --output /tmp/scores.jsonl --device cpu` | 2026-11-27T08:51:17Z | 2026-11-27T08:51:21Z | 0 | 0 | passed (2 rows) |
| Docs links | `python "$SKILL/scripts/check-docs-links.py" --root . docs README.md AGENTS.md data/README.md` | 2026-11-27T08:51:45Z | 2026-11-27T08:51:45Z | 0 | 0 | passed (7 files) |

The checks ran from the project root with the local `.venv` and without
`PYTHONPATH`. The smoke run downloaded `hf-internal-testing/tiny-random-bert`
once; tests themselves use a fake local encoder and need no network.

## Canonical evidence object

```json
{
  "schema_version": 1,
  "id": "EVIDENCE-001",
  "run_id": "RUN-001",
  "task_id": "TASK-001",
  "changeset_id": null,
  "target_entities": ["SPEC-001", "ADR-001"],
  "checker": "pytest",
  "checker_version": "9.2.0",
  "command": ["make", "test"],
  "cwd": ".",
  "started_at": "2026-11-27T08:50:21Z",
  "finished_at": "2026-11-27T08:50:24Z",
  "exit_code": 0,
  "expected_exit_code": 0,
  "termination_reason": null,
  "result": "passed",
  "validity": "unknown",
  "input_manifest": {
    "entries": [
      {"path": "Makefile", "sha256": "7ba723dc2b70d951a23342759c716cdd7083e2aae23bb8760a9243e87fddd5b7"},
      {"path": "configs/multitask_dora.yaml", "sha256": "ca242a8e7af1eacbbfb9703de5019f9e09415d70f2c0e2a53bfcfee64054900d"},
      {"path": "configs/smoke_cpu.yaml", "sha256": "edfab8dc9932a8b3edc6bab9123067a03a326a30f76241d40709ad42aa8e7807"},
      {"path": "configs/source_corpus.yaml", "sha256": "ab1f667450f0fb3dfb99c40c794dde9619cc1c7cfd914c1d3e2bb446883149dd"},
      {"path": "pyproject.toml", "sha256": "92ee8ee69c9bd85506931f88202c02d3d729706d6bb7f43c77030e76b8d25f77"},
      {"path": "src/pb_multitask/__init__.py", "sha256": "e284551f3a0bd9aecc47921f964dd7d6358b94be80f23a4a1554c64df126c924"},
      {"path": "src/pb_multitask/__main__.py", "sha256": "307299fda7b77d22c64cb51430ec75e5f59d78e9c948786afb3b2544fe45e4b7"},
      {"path": "src/pb_multitask/cli.py", "sha256": "669fa9ee1436448259e92f67bbfd0ca10ea49ba83d5942646b47663184f8b8cd"},
      {"path": "src/pb_multitask/config.py", "sha256": "bf87eca1690e1e72071f193a3657f5861363f95469d8c04e2b24e30978248936"},
      {"path": "src/pb_multitask/data.py", "sha256": "75646bd02619c671e5c3da699c2a57d52912bafdd905b5d7286e81b683e0ccc0"},
      {"path": "src/pb_multitask/inference.py", "sha256": "e76955a99864b58e2a10650139d0bf86ed4d7fdf0413d764e102ba56ef76dba4"},
      {"path": "src/pb_multitask/losses.py", "sha256": "b7a190e00d797e95a4047d83b35401162efce1cff7211820b5e82f5ea7394f24"},
      {"path": "src/pb_multitask/metrics.py", "sha256": "7a463b067f521c20f43af93db0abe63529148f1a5ee2c3ad01b69331979a734d"},
      {"path": "src/pb_multitask/modeling.py", "sha256": "c00b03ad6608a534fab9fcd6de9a4a37326e058b8b88803eda6cc49ac26b8e20"},
      {"path": "src/pb_multitask/pipeline.py", "sha256": "e2d20925b877a44d786b8a4b19b6a3d6baf8d04f43e9817d617f1b0dea747ec2"},
      {"path": "src/pb_multitask/splits.py", "sha256": "f829a2ce9a8215d35537db2801b44443408f3ad4ad7af0791f1fc8fc9889eaa3"},
      {"path": "src/pb_multitask/trainer.py", "sha256": "0d24bf326a076d2c7d01944708554dbebd19864990672a090e5864b9c32ad746"},
      {"path": "tests/conftest.py", "sha256": "713cfb3b47aee5ee7ec48d11f5582d11fd7f2c54e2eac0c29d4c1bb9f67ea753"},
      {"path": "tests/test_config.py", "sha256": "86e5f0bfd893e43c58b5d49eed868d504fe64aa71fbf1c4aa8589bdd6aab4158"},
      {"path": "tests/test_data.py", "sha256": "8cd49fb2696a3684ac755358a8c2311223f6556d6eec9bcef7b552c8d7f91ace"},
      {"path": "tests/test_losses.py", "sha256": "e4cf18292f8832be33caf8b904c2af234bbd51e8aa963100518f7324b4d2a77d"},
      {"path": "tests/test_metrics.py", "sha256": "532f1f52ee879499e80ed87d6bb8ecc97477e90793314d2cb695d29c4ebd4a69"},
      {"path": "tests/test_model.py", "sha256": "672206079de92b5ed8ed7d77d04cacf307276ea392bb45205f1244afa673d1b4"},
      {"path": "tests/test_splits.py", "sha256": "39d7ef754ccd91578e0c6107fedc7a5e5e67d1242903ec7bee4ccf0027014e2c"},
      {"path": "tests/test_trainer_smoke.py", "sha256": "0f4c596b2b7737ada4330e4f78f751ef7e54e970306de6dc78db1571c7ec167f"}
    ],
    "digest": "3e35b542451f350f3c190da3716ab5ca83f5c78e03d0ec56d452365c756635e3"
  },
  "artifacts": [
    {"path": "artifacts/smoke/config.json", "sha256": "d96e6fa743ba7671280e786135b30eca6a31057d683374514fb93dd1c34942c1", "ephemeral": false},
    {"path": "artifacts/smoke/checkpoint/model.pt", "sha256": "44bd218c07cc86dcf19c180abf9d13f4355019cfe1127df8f9457d8e9380164e", "ephemeral": false},
    {"path": "artifacts/smoke/cv/fold_0.json", "sha256": "0eba955c3a1c965ecea5a77091820c03903a979c15e696a1e8cbd10c32573869", "ephemeral": false},
    {"path": "artifacts/smoke/cv/fold_1.json", "sha256": "1c7935148ded646c0a00beb689a323d9b74fd913fe78f3101c88a37979e08035", "ephemeral": false},
    {"path": "artifacts/smoke/cv/oof.csv", "sha256": "78e11045fa7760acfb7ef3902d8a5c7ccd8c324f95b7f97071382a6efd2115af", "ephemeral": false},
    {"path": "artifacts/smoke/report.md", "sha256": "28895ac8c133d85a6640caef0e4e429378bc433e21182cc735dbbc3b08038c05", "ephemeral": false},
    {"path": "/tmp/scores.jsonl", "sha256": "5fec63823af07e005fa332215876746c03d4813944f5e0656371544d5ab26bf4", "ephemeral": true}
  ],
  "environment": {
    "os": "linux",
    "python": "3.12.13",
    "torch": "2.15.0+cpu",
    "transformers": "5.24.1",
    "peft": "0.22.0",
    "pytest": "9.2.0",
    "ruff": "0.17.6",
    "mypy": "2.4.1"
  },
  "provenance": {
    "commit": null,
    "worktree_digest": null,
    "host": "linux/x86_64",
    "client": "omp 19.2.1"
  }
}
```

`validity` is left `unknown` rather than self-certified. Recompute the manifest
digest before treating this record as a gate. The smoke artifacts are durable
but intentionally gitignored; `/tmp/scores.jsonl` is ephemeral.
