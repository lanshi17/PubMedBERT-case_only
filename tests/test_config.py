from __future__ import annotations

from pathlib import Path

import pytest

from pb_multitask.config import ConfigError, load_config


def _write(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "configs" / "task.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(body, encoding="utf-8")
    return path


def test_load_config_resolves_paths(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        """
project: demo
seed: 7
output_dir: artifacts/demo
data:
  path: data/train.csv
  tasks:
    relevance:
      label_mode: column
      label_column: relevance
    case:
      label_mode: design_regex
      positive_regex: '^case (report|series)'
      negative_regex: 'cohort|review'
encoder:
  model_id: tiny
  chunk_tokens: 32
  max_chunks: 4
  keep_first: 2
  max_length: 32
adapter:
  type: none
training:
  epochs: 2
cv:
  n_folds: 2
""",
    )
    cfg = load_config(path)
    assert cfg.project == "demo"
    assert cfg.seed == 7
    assert cfg.data.path == tmp_path / "data" / "train.csv"
    assert cfg.output_dir == tmp_path / "artifacts" / "demo"
    assert cfg.task_names == ("relevance", "case")
    assert cfg.primary_task == "relevance"
    assert cfg.data.tasks["case"].positive_regex == "^case (report|series)"


def test_invalid_label_mode_rejected(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        """
data:
  path: data.csv
  tasks:
    relevance:
      label_mode: magic
adapter:
  type: none
""",
    )
    with pytest.raises(ConfigError, match="label_mode"):
        load_config(path)


def test_column_mode_requires_column(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        """
data:
  path: data.csv
  tasks:
    relevance:
      label_mode: column
adapter:
  type: none
""",
    )
    with pytest.raises(ConfigError, match="label_column"):
        load_config(path)


def test_to_dict_is_relative_to_root(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        """
output_dir: artifacts/demo
data:
  path: data/train.csv
  tasks:
    relevance:
      label_mode: column
      label_column: relevance
adapter:
  type: none
""",
    )
    cfg = load_config(path)
    payload = cfg.to_dict(root=tmp_path)
    assert payload["data"]["path"] == "data/train.csv"
    assert payload["output_dir"] == "artifacts/demo"
