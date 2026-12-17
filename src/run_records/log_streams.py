"""Append-only JSONL log streams for one run directory."""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from run_records.names import (
    CONTEXT_OFFLOAD_LOG_FILENAME,
    RUN_LOG_FILENAME,
    WORKERS_LOG_FILENAME,
)

# The lead's turn rows and every model call are step records (``work/steps/<step_id>/record.jsonl``,
# written by ecgpipeline.step_records). The execution stream appends to the lead's record; there is no
# cost stream and no ``execution_log.jsonl`` / ``cost.jsonl`` in a builder run folder.
LOG_STREAM_RUN = "run_log"
LOG_STREAM_WORKERS = "workers"
LOG_STREAM_EXECUTION = "execution_log"
LOG_STREAM_OFFLOAD = "context_offload"

LOG_STREAM_FILES: dict[str, str | None] = {
    LOG_STREAM_RUN: RUN_LOG_FILENAME,
    LOG_STREAM_WORKERS: WORKERS_LOG_FILENAME,
    LOG_STREAM_EXECUTION: None,
    LOG_STREAM_OFFLOAD: CONTEXT_OFFLOAD_LOG_FILENAME,
}

_LOGS_LOCK = threading.Lock()
_LOGS: dict[str, RunLogs] = {}


class LogStreamError(KeyError):
    """A log stream name is not registered."""


@dataclass
class ExecutionLogCursor:
    """In-memory checkpoint/turn of the lead's step record (restored once at load)."""

    checkpoint_index: int = 0
    turn: int = -1
    turn_open: bool = False
    llm_opened: bool = False

    def current_turn(self) -> tuple[int, int]:
        return self.checkpoint_index, self.turn

    def apply_row(self, row: dict[str, Any]) -> None:
        if not isinstance(row, dict):
            return
        try:
            index = int(row.get("checkpoint_index") or 0)
        except (TypeError, ValueError):
            index = 0
        if str(row.get("kind") or "") == "checkpoint":
            self.checkpoint_index = index + 1
            self.turn = -1
            self.turn_open = False
            return
        self.checkpoint_index = index
        try:
            self.turn = int(row.get("turn"))
        except (TypeError, ValueError):
            self.turn = -1
        self.turn_open = False

    def open_turn(self) -> int:
        self.turn += 1
        self.turn_open = True
        return self.turn


class RunLogs:
    """Append-only run logs: one lock per stream, never ``RunState.lock``."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self._locks = {name: threading.Lock() for name in LOG_STREAM_FILES}
        self.execution = ExecutionLogCursor()
        self._restore_execution_cursor()

    def path_for(self, stream: str) -> Path:
        try:
            name = LOG_STREAM_FILES[stream]
        except KeyError as exc:
            raise LogStreamError(f"unknown log stream {stream!r}") from exc
        if name is None:
            from ecgpipeline.step_records import execution_log_path

            return execution_log_path(self.step_work_dir())
        return self.run_dir / name

    def step_work_dir(self) -> Path:
        """Folder whose ``steps/`` holds this run's step records (a standalone builder run: ``<run>/work``)."""
        from ecgpipeline.step_records import standalone_work_dir

        return standalone_work_dir(self.run_dir)

    def append(self, stream: str, row: Mapping[str, Any]) -> dict[str, Any]:
        payload = dict(row)
        if stream == LOG_STREAM_EXECUTION:
            # The lead's turn rows are rows of its step record: the one step-record writer appends them.
            from ecgpipeline.step_records import EXECUTION_STEP_ID, append_record_row

            append_record_row(self.step_work_dir(), EXECUTION_STEP_ID, payload)
            return payload
        lock = self._locks[stream]
        path = self.path_for(stream)
        line = json.dumps(payload, ensure_ascii=False, default=str) + "\n"
        with lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(line)
        return payload

    def _restore_execution_cursor(self) -> None:
        path = self.path_for(LOG_STREAM_EXECUTION)
        if not path.is_file():
            return
        last: dict[str, Any] | None = None
        try:
            with path.open("r", encoding="utf-8") as handle:
                for raw in handle:
                    line = raw.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    # Step-record rows (model_call, worker_event, ...) share the lead's record file.
                    if isinstance(row, dict) and "checkpoint_index" in row:
                        last = row
        except OSError:
            return
        if last is not None:
            self.execution.apply_row(last)


def _run_logs_key(run_dir: Path) -> str:
    return str(Path(run_dir).resolve())


def get_run_logs(run_dir: Path) -> RunLogs:
    """Return the shared ``RunLogs`` for this run directory (one lock set per run)."""
    key = _run_logs_key(run_dir)
    with _LOGS_LOCK:
        logs = _LOGS.get(key)
        if logs is None:
            logs = RunLogs(Path(run_dir))
            _LOGS[key] = logs
        return logs
