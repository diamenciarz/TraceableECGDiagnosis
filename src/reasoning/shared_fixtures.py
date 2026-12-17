"""Repo-root shared fixtures used by Python and the viewer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "fixtures"


def load_shared_fixture(name: str) -> Any:
    """Load a JSON file from the repo-root ``fixtures/`` directory."""
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))
