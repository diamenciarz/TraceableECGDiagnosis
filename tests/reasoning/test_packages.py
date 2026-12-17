"""One loader for data/reasoning_agents/<name>/run.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from reasoning import packages as packages_mod
from reasoning.packages import (
    AgentPackageMissingRunError,
    AgentPackageNotFoundError,
    load_package_run,
)


def _write_agent(root: Path, name: str, run_py: str) -> None:
    agent = root / name
    agent.mkdir(parents=True, exist_ok=True)
    (agent / "run.py").write_text(run_py, encoding="utf-8")


def test_load_package_run_v8():
    run = load_package_run("V8")
    assert callable(run)


def test_load_package_run_missing_agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(packages_mod, "REASONING_AGENTS_DIR", tmp_path)
    with pytest.raises(AgentPackageNotFoundError):
        load_package_run("missing_agent")


def test_load_package_run_missing_run_callable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(packages_mod, "REASONING_AGENTS_DIR", tmp_path)
    _write_agent(tmp_path, "broken", "VALUE = 1\n")
    with pytest.raises(AgentPackageMissingRunError):
        load_package_run("broken")


def test_load_package_run_exec_error_propagates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(packages_mod, "REASONING_AGENTS_DIR", tmp_path)
    _write_agent(
        tmp_path,
        "explodes",
        "raise RuntimeError('import-time failure')\n",
    )
    with pytest.raises(RuntimeError, match="import-time failure"):
        load_package_run("explodes")


