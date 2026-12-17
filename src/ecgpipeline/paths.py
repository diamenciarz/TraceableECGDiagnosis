"""Single source of truth for ECGPipeline data locations.

Every other package imports from here (or honors the same env vars).
Relative env values are resolved against the repo root, not the process cwd,
so notebooks in ``notebooks/<phase>/`` still find ``data/``.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# src/ecgpipeline/paths.py → src → repo
REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_env() -> None:
    env_path = REPO_ROOT / ".env"
    if env_path.is_file():
        load_dotenv(env_path, override=False)


def load_project_env() -> None:
    """Load the repo ``.env`` without overriding variables already set in the process."""
    _load_env()


_load_env()


def resolve_repo_path(value: str | Path | None, default: Path) -> Path:
    """Resolve an env/default path against REPO_ROOT when it is not absolute."""
    if value is None or str(value).strip() == "":
        path = default
    else:
        path = Path(str(value).strip().strip('"').strip("'")).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def repo_relative(path: Path | str) -> str:
    """Posix path relative to REPO_ROOT, or an absolute posix path if outside the repo."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _env_path(name: str, default: Path) -> Path:
    return resolve_repo_path(os.environ.get(name, ""), default)


DATA_ROOT = _env_path("DATA_ROOT", REPO_ROOT / "data")
LITERATURE_ROOT = _env_path("DOCUMENTS_ROOT", DATA_ROOT / "literature")
GRAPH_BUILDING_ROOT = _env_path("GRAPH_BUILDING_ROOT", DATA_ROOT / "graph_building")
AGENTS_DIR = _env_path("AGENTS_DIR", GRAPH_BUILDING_ROOT / "agents")
REASONING_AGENTS_DIR = _env_path("REASONING_AGENTS_DIR", DATA_ROOT / "reasoning_agents")
RUNS_DIR = _env_path("GRAPH_ROOT", GRAPH_BUILDING_ROOT / "runs")
EVAL_DATA = _env_path("EVAL_DATA", DATA_ROOT / "evaluation")
PROCESSED_ROOT = _env_path("ECG_SIGNAL_ROOT", EVAL_DATA / "processed")
UPLOADED_ROOT = _env_path(
    "UPLOADED_SIGNAL_ROOT",
    DATA_ROOT / "uploaded",
)
DATASETS_ROOT = _env_path("DATASETS_ROOT", DATA_ROOT / "datasets")
SPLITS_ROOT = _env_path("SPLITS_ROOT", DATA_ROOT / "splits")
GENERATED_ROOT = _env_path("GENERATED_ROOT", DATA_ROOT / "generated")
AGENT_VERSIONS_PATH = _env_path("AGENT_VERSIONS_PATH", REPO_ROOT / "agent_versions.json")
STAFF_CACHE = _env_path("STAFF_CACHE", DATA_ROOT / "staff_III")
LOGS_DIR = _env_path("LOGS_DIR", REPO_ROOT / "logs")

# Aliases used by existing Graph Visualizer modules
BACKEND_ROOT = REPO_ROOT
DOCUMENTS_ROOT = LITERATURE_ROOT
GRAPH_ROOT = RUNS_DIR
SIGNAL_DIR = PROCESSED_ROOT
SAVE_SIGNAL_DIR = UPLOADED_ROOT

# Builtin default record: first processed PTB-XL file in this checkout.
DEFAULT_SIGNAL_NAME = Path("ptb_xl/00400_hr")

# Files inside uploaded/<patient>/<name>/.
UPLOADED_SIGNAL_FILENAME = "signal.npy"
UPLOADED_LABEL_FILENAME = "label.json"
UPLOADED_CONTEXT_FILENAME = "context.txt"
UPLOADED_CONTEXT_ORIGINAL_FILENAME = "context.txt.original"


def ensure_repo_cwd() -> Path:
    """Make the process cwd the repo root (notebooks live in phase subfolders)."""
    os.chdir(REPO_ROOT)
    return REPO_ROOT
