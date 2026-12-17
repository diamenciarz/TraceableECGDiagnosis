"""Evaluation test hygiene: agent registry overrides must not leak across tests."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from app.evaluation_agents import set_agent_versions_path
from ecgpipeline.paths import AGENT_VERSIONS_PATH


@pytest.fixture(autouse=True)
def _reset_agent_versions_path() -> None:
    yield
    set_agent_versions_path(None)


@pytest.fixture
def sta272_agent_registry(tmp_path: Path) -> Path:
    """Copy of agent_versions.json for registry-mutating tests."""
    path = tmp_path / "agent_versions.json"
    shutil.copyfile(AGENT_VERSIONS_PATH, path)
    set_agent_versions_path(path)
    try:
        yield path
    finally:
        set_agent_versions_path(None)
