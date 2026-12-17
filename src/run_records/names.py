"""File names for one run's records. The same names are used for KB builds and evaluations."""

from __future__ import annotations

from pathlib import Path

MANIFEST_FILENAME = "run_manifest.json"
RUN_LOG_FILENAME = "run_log.jsonl"
WORKERS_LOG_FILENAME = "workers.jsonl"
COST_LOG_FILENAME = "cost.jsonl"
STEPS_DIRNAME = "steps"  # work/steps/<step_id>/{messages,record}.jsonl (Case B item 8)
STEP_MESSAGES_FILENAME = "messages.jsonl"
STEP_RECORD_FILENAME = "record.jsonl"
CONTEXT_OFFLOAD_LOG_FILENAME = "context_offload.jsonl"
SEARCH_LOG_FILENAME = "search_log.jsonl"
PROVENANCE_FILENAME = "provenance.json"
PROGRESS_FILENAME = "progress.json"
CONTINUATION_FILENAME = "continuation.json"
LOCK_FILENAME = ".run_records.lock"

RECORDS_SCHEMA_VERSION = 2

SEARCH_TOOLS = frozenset(
    {
        "find_exact_text",
        "find_sections_mentioning",
        "find_sections_about",
        "find_sections",
    }
)
SEARCH_METHODS = frozenset({"exact_match", "closest_match", "meaning_match", "keyword_only"})


def manifest_path(run_dir: Path) -> Path:
    return Path(run_dir) / MANIFEST_FILENAME


def run_log_path(run_dir: Path) -> Path:
    return Path(run_dir) / RUN_LOG_FILENAME


def search_log_path(run_dir: Path) -> Path:
    return Path(run_dir) / SEARCH_LOG_FILENAME


def provenance_path(run_dir: Path) -> Path:
    return Path(run_dir) / PROVENANCE_FILENAME
