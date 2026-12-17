"""Load a diagnosis-reasoning agent package's ``run.py``."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from typing import Any

from ecgpipeline.paths import REASONING_AGENTS_DIR


class AgentPackageNotFoundError(FileNotFoundError):
    """``data/reasoning_agents/<name>/run.py`` is missing."""


class AgentPackageLoadError(ImportError):
    """Could not build a module spec or loader for ``run.py``."""


class AgentPackageMissingRunError(AttributeError):
    """``run.py`` loaded but has no callable ``run``."""


def load_package_run(name: str) -> Callable[..., Any]:
    """Import ``data/reasoning_agents/<name>/run.py`` and return ``run``."""
    run_path = REASONING_AGENTS_DIR / name / "run.py"
    if not run_path.is_file():
        raise AgentPackageNotFoundError(f"Missing agent run.py: {run_path}")
    spec = importlib.util.spec_from_file_location(f"reasoning_agent_{name}.run", run_path)
    if spec is None or spec.loader is None:
        raise AgentPackageLoadError(f"Could not load {run_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    run_fn = getattr(module, "run", None)
    if not callable(run_fn):
        raise AgentPackageMissingRunError("run.py must define run()")
    return run_fn
