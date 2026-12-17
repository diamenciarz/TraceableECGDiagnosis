"""Package and generated-data paths for the mapping agent."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from ecgpipeline.paths import GENERATED_ROOT, REPO_ROOT

AGENT_NAME = "V2"
MAPPING_AGENTS_ROOT = REPO_ROOT / "data" / "mapping_agents"
CACHE_DIR = GENERATED_ROOT / "mapping_extraction_cache"
RUNS_DIR = GENERATED_ROOT / "mapping_runs"
RESOLUTION_CACHE_DIR = GENERATED_ROOT / "mapping_resolution_cache"
LEAD_RUNS_DIR = GENERATED_ROOT / "mapping_lead_runs"
REVIEWS_DIR = GENERATED_ROOT / "mapping_reviews"
# Same run-record filename the shared cost writer uses.


def package_dir(agent_name: str = AGENT_NAME) -> Path:
    return MAPPING_AGENTS_ROOT / str(agent_name or AGENT_NAME).strip()


def load_package_config(agent_name: str = AGENT_NAME) -> dict[str, Any]:
    path = package_dir(agent_name) / "config.yaml"
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    return dict(loaded) if isinstance(loaded, dict) else {}
