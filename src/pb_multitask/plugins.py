"""Post-decision plugin loading.

Domain-specific post-processing (rules, allow/deny lists, journal policies) lives
outside the core: the model package only knows how to load a callable named in
the configuration and hand it one document's record. A plugin is any callable

    fn(record: dict, scores: dict[str, float], decisions: dict[str, str])
        -> dict[str, str] | None

returning replacement decisions (merged over the current ones) or ``None`` to
leave them untouched. Steps run in configuration order.

References are ``module.path:function`` or ``path/to/file.py:function``.
"""

from __future__ import annotations

import importlib
import importlib.util
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, cast

Postprocessor = Callable[
    [Mapping[str, Any], Mapping[str, float], Mapping[str, str]], Mapping[str, str] | None
]


def _load_reference(reference: str) -> Postprocessor:
    target, _, attribute = reference.partition(":")
    if not target or not attribute:
        raise ValueError(f"postprocess reference {reference!r} must be 'module:function'")
    path = Path(target).expanduser()
    if target.endswith(".py") or path.exists():
        if not path.is_file():
            raise FileNotFoundError(f"postprocess file not found: {path}")
        module_name = f"pb_multitask_postprocess_{abs(hash(path.resolve()))}"
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ValueError(f"cannot load postprocess file: {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    function = getattr(module, attribute, None)
    if not callable(function):
        raise ValueError(f"postprocess reference {reference!r} is not callable")
    return cast(Postprocessor, function)


def load_postprocessors(references: Iterable[str]) -> list[Postprocessor]:
    """Load every configured step, preserving order."""

    return [_load_reference(reference) for reference in references]


def apply_postprocessors(
    steps: Iterable[Postprocessor],
    record: Mapping[str, Any],
    scores: Mapping[str, float],
    decisions: dict[str, str],
) -> dict[str, str]:
    """Run the steps in order; each may override any decision key."""

    current = dict(decisions)
    for step in steps:
        update = step(record, scores, dict(current))
        if update:
            current.update({str(key): str(value) for key, value in update.items()})
    return current
