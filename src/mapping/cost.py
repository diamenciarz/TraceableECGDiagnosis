"""Attach one cost-callback factory to a mapping model.

Lead and document workers share this. The factory is supplied by the caller
(the evaluation job passes ``RunCostCallback``). This module does not import
``graph_building``.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

CostCallbackFactory = Callable[..., Any]


def attach_mapping_cost(
    llm: Any,
    factory: CostCallbackFactory | None,
    run_path: Path,
    model: str,
    context_length: int | None,
) -> None:
    """Append the factory's callback to ``llm.callbacks``. No-op without a factory."""
    if factory is None or llm is None:
        return
    callback = factory(run_path, model, None, context_length)
    if callback is None:
        return
    existing = list(getattr(llm, "callbacks", None) or [])
    if callback not in existing:
        try:
            llm.callbacks = existing + [callback]
        except Exception:
            pass
