from __future__ import annotations

from pathlib import Path

from ecgpipeline.paths import (
    BACKEND_ROOT,
    DEFAULT_SIGNAL_NAME,
    LITERATURE_ROOT,
    LOGS_DIR,
    PROCESSED_ROOT,
    RUNS_DIR,
    UPLOADED_ROOT,
)

# Repo root. Cache paths are ``BACKEND_ROOT / data / generated / ...``.
RUN_DIR = RUNS_DIR

# Builtin ECG recordings (read-only evaluation corpus).
SIGNAL_DIR = PROCESSED_ROOT
# User uploads: data/uploaded/<dataset>/{signals,labels}/
SAVE_SIGNAL_DIR = UPLOADED_ROOT

GRAPH_ROOT = RUNS_DIR
BOOK_DOCUMENTS_FILENAME = Path("book_documents.jsonl")
DOCUMENTS_ROOT = LITERATURE_ROOT


def default_builtin_signal_root() -> Path:
    return PROCESSED_ROOT

GRAPH_NAME = Path("Graph.graphml")

__all__ = [
    "BACKEND_ROOT",
    "BOOK_DOCUMENTS_FILENAME",
    "DEFAULT_SIGNAL_NAME",
    "DOCUMENTS_ROOT",
    "GRAPH_NAME",
    "GRAPH_ROOT",
    "LOGS_DIR",
    "RUN_DIR",
    "SAVE_SIGNAL_DIR",
    "SIGNAL_DIR",
]
