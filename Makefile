.PHONY: install test lint typecheck check smoke

install:
	uv venv --python 3.12 .venv
	uv pip install --python .venv/bin/python -e ".[dev]"

test:
	.venv/bin/python -m pytest -q

lint:
	.venv/bin/python -m ruff check src tests

typecheck:
	.venv/bin/python -m mypy src

check: lint typecheck test

smoke:
	.venv/bin/python -m pytest -q tests/test_trainer_smoke.py
