"""Versioned run state for diagnosis reasoning (STA-113 / R3)."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from graph_building.run_state import (
    AgentRunState,
    PersistOutcome,
    StoreSpec,
    _acquire_run_pid,
    _release_run_pid,
    _run_key,
    _utc_now,
    dumps_json,
    loads_json,
)
from run_records.log_streams import (
    ExecutionLogCursor,
    LOG_STREAM_EXECUTION,
    LOG_STREAM_RUN,
    RunLogs,
)
from reasoning.paths import REASONING_PID_FILENAME
from run_records.names import RUN_LOG_FILENAME

CASE_STORE = "case"
LEDGER_STORE = "ledger"
EVIDENCE_STORE = "evidence"
REPORT_STORE = "report"
CHECKS_STORE = "checks"
MEMORY_STORE = "memory"
TASKS_STORE = "tasks"
UNLOCKED_TOOLS_STORE = "unlocked_tools"
OVERRIDES_STORE = "overrides"
QUALIFIER_FACTS_STORE = "qualifier_facts"
FROZEN_STORE = "frozen"
WIKI_GENERATED_STORE = "wiki_generated"
CONTEXT_TABS_STORE = "context_tabs"

LEDGER_ROWS_KEY = "rows"
EVIDENCE_ITEMS_KEY = "items"

_REGISTRY_LOCK = threading.Lock()
_REGISTRY: dict[str, ReasoningRunState] = {}


def _stem(filename: str) -> str:
    return Path(filename).stem


def _blank_case() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "candidates": [],
        "beat_index": {},
        "evaluability": {},
        "fingerprints": {},
    }


def _blank_ledger() -> dict[str, Any]:
    return {"schema_version": 1, LEDGER_ROWS_KEY: {}}


def _blank_evidence() -> dict[str, Any]:
    return {"schema_version": 1, EVIDENCE_ITEMS_KEY: {}}


def _blank_report() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "sections": {},
        "decision_changes": [],
        "submitted": False,
        "incomplete": False,
    }


def _blank_checks() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "by_evidence_id": {},
        "by_embed": {},
        "failures": [],
        "warnings": [],
        "last": None,
    }


def _blank_memory() -> dict[str, Any]:
    return {"memory": []}


def _blank_tasks() -> dict[str, Any]:
    return {"tasks": []}


def _blank_unlocked_tools() -> dict[str, Any]:
    return {"skills": [], "tools": []}


def _blank_overrides() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "entries": [],
        "effects": [],
        "summary": "",
        "finished": False,
        "reran": False,
    }


def _blank_qualifier_facts() -> dict[str, Any]:
    return {"schema_version": 1, "facts": {}}


def _blank_frozen() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "frozen": False,
        "pending": [],
        "reeval": {"signal_check": False, "trees": {}},
        "case": None,
        "overrides": None,
        "facts": None,
    }


def _blank_wiki_generated() -> dict[str, Any]:
    return {"schema_version": 1, "blocks": {}}


def _blank_context_tabs() -> dict[str, Any]:
    return {"schema_version": 1, "tabs": []}


def reasoning_stores() -> dict[str, StoreSpec]:
    """Store registry for a reasoning run (no builder graph or workers)."""
    return {
        CASE_STORE: StoreSpec(
            name=CASE_STORE,
            stem=_stem("case.json"),
            blank=_blank_case,
            serializer=dumps_json,
            loader=loads_json,
        ),
        LEDGER_STORE: StoreSpec(
            name=LEDGER_STORE,
            stem=_stem("diagnosis_ledger.json"),
            rows_key=LEDGER_ROWS_KEY,
            blank=_blank_ledger,
            serializer=dumps_json,
            loader=loads_json,
        ),
        EVIDENCE_STORE: StoreSpec(
            name=EVIDENCE_STORE,
            stem=_stem("evidence.json"),
            rows_key=EVIDENCE_ITEMS_KEY,
            blank=_blank_evidence,
            serializer=dumps_json,
            loader=loads_json,
        ),
        REPORT_STORE: StoreSpec(
            name=REPORT_STORE,
            stem=_stem("report_sections.json"),
            blank=_blank_report,
            serializer=dumps_json,
            loader=loads_json,
        ),
        CHECKS_STORE: StoreSpec(
            name=CHECKS_STORE,
            stem=_stem("checks.json"),
            blank=_blank_checks,
            serializer=dumps_json,
            loader=loads_json,
        ),
        MEMORY_STORE: StoreSpec(
            name=MEMORY_STORE,
            stem=_stem("memory.json"),
            blank=_blank_memory,
            serializer=dumps_json,
            loader=loads_json,
        ),
        TASKS_STORE: StoreSpec(
            name=TASKS_STORE,
            stem=_stem("tasks.json"),
            blank=_blank_tasks,
            serializer=dumps_json,
            loader=loads_json,
        ),
        UNLOCKED_TOOLS_STORE: StoreSpec(
            name=UNLOCKED_TOOLS_STORE,
            stem=_stem("unlocked_tools.json"),
            blank=_blank_unlocked_tools,
            serializer=dumps_json,
            loader=loads_json,
        ),
        OVERRIDES_STORE: StoreSpec(
            name=OVERRIDES_STORE,
            stem=_stem("overrides.json"),
            blank=_blank_overrides,
            serializer=dumps_json,
            loader=loads_json,
        ),
        QUALIFIER_FACTS_STORE: StoreSpec(
            name=QUALIFIER_FACTS_STORE,
            stem=_stem("qualifier_facts.json"),
            blank=_blank_qualifier_facts,
            serializer=dumps_json,
            loader=loads_json,
        ),
        FROZEN_STORE: StoreSpec(
            name=FROZEN_STORE,
            stem=_stem("frozen.json"),
            blank=_blank_frozen,
            serializer=dumps_json,
            loader=loads_json,
        ),
        WIKI_GENERATED_STORE: StoreSpec(
            name=WIKI_GENERATED_STORE,
            stem=_stem("wiki_generated.json"),
            blank=_blank_wiki_generated,
            serializer=dumps_json,
            loader=loads_json,
        ),
        CONTEXT_TABS_STORE: StoreSpec(
            name=CONTEXT_TABS_STORE,
            stem=_stem("context_tabs.json"),
            blank=_blank_context_tabs,
            serializer=dumps_json,
            loader=loads_json,
        ),
    }


REASONING_STORES: dict[str, StoreSpec] = reasoning_stores()

REASONING_LOG_STREAMS = (LOG_STREAM_RUN, LOG_STREAM_EXECUTION)


class ReasoningRunLogs(RunLogs):
    """Append-only logs for reasoning runs.

    The lead's turn rows live in the lead's step record (``work/steps/lead/record.jsonl``);
    money is the ``model_call`` rows of the step records. There is no ``execution_log.jsonl``
    and no per-run ``cost.jsonl``.
    """

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self._locks = {name: threading.Lock() for name in REASONING_LOG_STREAMS}
        self.execution = ExecutionLogCursor()
        self._restore_execution_cursor()

    def path_for(self, stream: str) -> Path:
        if stream == LOG_STREAM_RUN:
            return self.run_dir / RUN_LOG_FILENAME
        if stream == LOG_STREAM_EXECUTION:
            from ecgpipeline.step_records import execution_log_path

            return execution_log_path(self.step_work_dir())
        raise KeyError(f"unknown log stream {stream!r}")

    def step_work_dir(self) -> Path:
        """A reasoning run's step records live in the run's own ``work`` folder: ``run_dir`` is it."""
        return self.run_dir


class ReasoningRunState(AgentRunState):
    """In-memory source of truth for one diagnosis reasoning run."""

    def __init__(
        self,
        run_dir: Path,
        *,
        stores: Mapping[str, StoreSpec] | None = None,
        lock_filename: str | None = None,
    ) -> None:
        super().__init__(
            run_dir,
            stores=stores or REASONING_STORES,
            lock_filename=lock_filename or REASONING_PID_FILENAME,
        )
        self.logs = ReasoningRunLogs(self.run_dir)

    @classmethod
    def load(
        cls,
        run_dir: Path,
        *,
        register: bool = True,
        acquire_lock: bool = True,
        log_resume: bool = True,
    ) -> ReasoningRunState:
        """Read the newest complete manifest, or start empty."""
        if acquire_lock:
            _acquire_run_pid(run_dir, REASONING_PID_FILENAME, occupant="reasoning")
        state = cls(run_dir)
        loaded = state.persister.load_latest()
        resumed_version: int | None = None
        if loaded is not None:
            version, store_values, manifest = loaded
            state.version = int(version)
            resumed_version = int(version)
            state.stores.update(store_values)
            files = manifest.get("files")
            if isinstance(files, dict):
                state._manifest_files = {
                    name: dict(meta)
                    for name, meta in files.items()
                    if isinstance(meta, dict)
                }
            for name in store_values:
                state._persisted_at[name] = state.version
                state._changed_at[name] = state.version
        if log_resume and resumed_version is not None:
            state.logs.append(
                LOG_STREAM_RUN,
                {
                    "event": "resumed_from",
                    "version": resumed_version,
                    "at": _utc_now(),
                },
            )
        if register:
            bind_reasoning_run_state(state)
        return state

    @classmethod
    def for_run(cls, run_dir: Path) -> ReasoningRunState:
        key = _run_key(run_dir)
        with _REGISTRY_LOCK:
            existing = _REGISTRY.get(key)
            if existing is not None:
                return existing
        return cls.load(run_dir, register=True)


def peek_reasoning_run_state(run_dir: Path) -> ReasoningRunState | None:
    with _REGISTRY_LOCK:
        return _REGISTRY.get(_run_key(run_dir))


def bind_reasoning_run_state(state: ReasoningRunState) -> ReasoningRunState:
    with _REGISTRY_LOCK:
        _REGISTRY[_run_key(state.run_dir)] = state
    return state


def discard_reasoning_run_state(run_dir: Path) -> None:
    from reasoning.worker_wait import forget_worker_wait

    _release_run_pid(run_dir, REASONING_PID_FILENAME)
    forget_worker_wait(run_dir)
    with _REGISTRY_LOCK:
        _REGISTRY.pop(_run_key(run_dir), None)


def persist_reasoning_run(
    run_dir: Path,
    *,
    label: str | None = None,
    crash_after_files: int | None = None,
) -> PersistOutcome:
    return ReasoningRunState.for_run(run_dir).persist(
        label=label,
        crash_after_files=crash_after_files,
    )
