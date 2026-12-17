"""Per-step audit records: ``<work>/steps/<step_id>/{messages,record}.jsonl`` (Case B item 8).

One writer, one location. Every reasoning step (lead, mapping worker and lead,
signal check, tree and qualifier workers, context tabs, delineation, rules,
report, fallback, finalize, judge) writes here:

* ``messages.jsonl``: append-only transcript. Every Human / AI / Tool / System
  message, including the provider's reasoning text on the AI message.
* ``record.jsonl``: append-only events ``started``, ``model_call``, ``tool_call``,
  ``tool_result``, ``retry``, ``error``, ``finished``, and on the builder lead
  ``citation_audit`` (the end-of-build check of ``add_citation`` commits).

Every ``model_call`` carries the ``call_id`` of its row in the job ledger
(``runs/<job>/cost.jsonl``); the ledger stays the money file.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ecgpipeline.atomic_io import append_text
from ecgpipeline.jsonl import read_jsonl_dicts
from ecgpipeline.worker_threads import worker_dir_name, worker_id_from_dir_name

logger = logging.getLogger(__name__)

STEPS_DIRNAME = "steps"
MESSAGES_FILENAME = "messages.jsonl"
RECORD_FILENAME = "record.jsonl"
WORK_DIRNAME = "work"
TIMINGS_FILENAME = "timings.jsonl"
TIMING_FIELDS = ("step", "parent", "record_id", "start", "end", "duration_s", "status", "cache_hit")

MODEL_CALL_FIELDS = (
    "ts_start",
    "ts_end",
    "step_id",
    "model",
    "prompt_tokens",
    "completion_tokens",
    "reasoning_tokens",
    "cached_tokens",
    "cache_write_tokens",
    "cost_usd",
    "cache_hit",
    "call_id",
    "retries",
    "error",
)

_LOCK = threading.RLock()
_SEEN_MESSAGES: dict[Path, set[str]] = {}
_SEEN_CALLS: dict[Path, set[str]] = {}
_RETRIES: dict[str, int] = {}
_STARTED: dict[tuple[Path, str], str] = {}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def steps_root(run_dir: Path | str | None) -> Path | None:
    """``<attempt>/work/steps`` for a run folder inside ``work/``; else ``<run_dir>/steps``."""
    if run_dir is None or not str(run_dir).strip():
        return None
    base = Path(run_dir)
    for candidate in (base, *base.parents):
        if candidate.name == WORK_DIRNAME:
            return candidate / STEPS_DIRNAME
    return base / STEPS_DIRNAME


def standalone_work_dir(run_dir: Path | str) -> Path:
    """``<run_dir>/work``: the folder whose ``steps/`` holds a standalone graph-builder run's records.

    Pass it as the ``run_dir`` of every step-record call of that run, so its steps live in
    ``<run_dir>/work/steps`` and its rows' ``source`` is ``.``.
    """
    return Path(run_dir) / WORK_DIRNAME


def in_job_work(run_dir: Path | str | None) -> bool:
    """True when ``run_dir`` sits under an attempt ``work/`` folder."""
    if run_dir is None or not str(run_dir).strip():
        return False
    base = Path(run_dir)
    return any(candidate.name == WORK_DIRNAME for candidate in (base, *base.parents))


def step_dir(run_dir: Path | str, step_id: str) -> Path:
    root = steps_root(run_dir)
    assert root is not None
    return root / worker_dir_name(str(step_id or "").strip() or "step")


def messages_path(run_dir: Path | str, step_id: str) -> Path:
    return step_dir(run_dir, step_id) / MESSAGES_FILENAME


def record_path(run_dir: Path | str, step_id: str) -> Path:
    return step_dir(run_dir, step_id) / RECORD_FILENAME


def source_of(run_dir: Path | str) -> str:
    """The run folder a row came from, relative to the folder that holds ``steps/`` (``reasoning``, ``judge``, ...)."""
    root = steps_root(run_dir)
    assert root is not None
    try:
        rel = Path(run_dir).relative_to(root.parent).as_posix()
    except ValueError:
        return Path(run_dir).name
    return rel or "."


def _slug(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(text or "")).strip("_")


def step_id_for(
    agent_id: str | None,
    *,
    role: str | None = None,
    worker_kind: str | None = None,
    run_dir: Path | str | None = None,
) -> str:
    """Stable, Windows-safe step id for an agent id (``:`` becomes ``%3A`` on disk)."""
    agent = str(agent_id or "").strip()
    if agent == "mapping-lead":
        return "mapping_lead"
    if agent.startswith("document:"):
        return "mapping:" + "".join(
            ch if ch.isalnum() else "_" for ch in agent[len("document:") :]
        )
    if agent.startswith("signal_check:") or worker_kind == "signal_check":
        return "signal_check"
    if agent.startswith("qualifier_eval:"):
        return "qualifier:" + agent.split(":", 1)[1]
    if str(role or "") in {"lead", "builder"} and agent not in {"mapping-lead"}:
        return "lead"
    if agent:
        return agent
    if run_dir:
        return Path(run_dir).name or "step"
    return "step"


# --- message serialisation -------------------------------------------------


def reasoning_text(message: Any) -> str:
    """Provider reasoning / thinking text carried on an AI message. Never invented."""
    kwargs = getattr(message, "additional_kwargs", None)
    if not isinstance(kwargs, Mapping):
        kwargs = message.get("additional_kwargs") if isinstance(message, Mapping) else None
    parts: list[str] = []

    def add(value: Any) -> None:
        if isinstance(value, str):
            text = value.strip()
            if text and text not in parts:
                parts.append(text)
        elif isinstance(value, Mapping):
            for key in ("text", "summary", "content", "thinking", "reasoning"):
                if key in value:
                    add(value[key])
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            for item in value:
                add(item)

    if isinstance(kwargs, Mapping):
        for key in ("reasoning_content", "reasoning", "thinking", "reasoning_details"):
            add(kwargs.get(key))
    content = getattr(message, "content", None)
    if isinstance(content, list):
        for block in content:
            if isinstance(block, Mapping) and str(block.get("type") or "") in {"reasoning", "thinking"}:
                add(block)
    return "\n".join(parts)


def _message_key(item: Mapping[str, Any]) -> str:
    ident = ""
    kwargs = item.get("kwargs")
    if isinstance(kwargs, Mapping):
        ident = str(kwargs.get("id") or "")
    ident = ident or str(item.get("id") or "")
    if ident and not isinstance(item.get("id"), list):
        return "id:" + ident
    blob = json.dumps(item, sort_keys=True, ensure_ascii=False, default=str)
    return "h:" + hashlib.sha1(blob.encode("utf-8")).hexdigest()


def serialize_message(message: Any) -> dict[str, Any] | None:
    """One transcript line: LangChain ``dumpd`` form, plus top-level ``reasoning`` when present."""
    from langchain_core.load import dumpd
    from langchain_core.messages import BaseMessage

    if isinstance(message, BaseMessage):
        if str(getattr(message, "type", "") or "").lower() in {"remove", "remover"}:
            return None
        item = dumpd(message)
        if not isinstance(item, dict):
            return None
        text = reasoning_text(message)
        if text:
            item["reasoning"] = text
        return item
    if isinstance(message, Mapping):
        item = dict(message)
        if "reasoning" not in item:
            text = reasoning_text(item)
            if text:
                item["reasoning"] = text
        return item
    return None


def _seen_set(registry: dict[Path, set[str]], path: Path, loader) -> set[str]:
    seen = registry.get(path)
    if seen is None:
        seen = loader(path)
        registry[path] = seen
    return seen


def _load_seen_messages(path: Path) -> set[str]:
    seen: set[str] = set()
    for row in read_jsonl_dicts(path):
        row = {key: value for key, value in row.items() if key != "at"}
        seen.add(_message_key(row))
    return seen


def append_messages(run_dir: Path | str, step_id: str, messages: Any) -> int:
    """Append messages the step has not recorded yet. Returns how many lines were written."""
    if messages is None:
        return 0
    items = messages if isinstance(messages, (list, tuple)) else [messages]
    path = messages_path(run_dir, step_id)
    written = 0
    with _LOCK:
        seen = _seen_set(_SEEN_MESSAGES, path, _load_seen_messages)
        for message in items:
            item = serialize_message(message)
            if item is None:
                continue
            key = _message_key(item)
            if key in seen:
                continue
            seen.add(key)
            append_text(path, json.dumps({"at": now_iso(), **item}, ensure_ascii=False, default=str))
            written += 1
    return written


def load_messages(run_dir: Path | str, step_id: str) -> list[dict[str, Any]]:
    return read_jsonl_dicts(messages_path(run_dir, step_id))


# --- record.jsonl ----------------------------------------------------------


def write_record(run_dir: Path | str, step_id: str, kind: str, **fields: Any) -> dict[str, Any]:
    """Append one record event."""
    row: dict[str, Any] = {"kind": kind, "step_id": step_id, "ts": now_iso()}
    row.update({key: value for key, value in fields.items() if value is not None or key in {"error"}})
    with _LOCK:
        append_text(record_path(run_dir, step_id), json.dumps(row, ensure_ascii=False, default=str))
    return row


def append_record_row(run_dir: Path | str, step_id: str, row: Mapping[str, Any]) -> None:
    """Append one row exactly as given (the lead's turn rows keep their own shape)."""
    with _LOCK:
        append_text(record_path(run_dir, step_id), json.dumps(dict(row), ensure_ascii=False, default=str))


def load_records(run_dir: Path | str, step_id: str) -> list[dict[str, Any]]:
    return read_jsonl_dicts(record_path(run_dir, step_id))


def note_retry(call_id: str | None) -> None:
    if call_id:
        with _LOCK:
            _RETRIES[call_id] = _RETRIES.get(call_id, 0) + 1


def record_retry(run_dir: Path | str, step_id: str, call_id: str | None, **fields: Any) -> None:
    note_retry(call_id)
    write_record(run_dir, step_id, "retry", call_id=call_id, **fields)


def record_model_call(
    run_dir: Path | str,
    step_id: str,
    row: Mapping[str, Any],
    *,
    ts_start: str | None = None,
) -> dict[str, Any] | None:
    """One ``model_call`` for one ledger row. Idempotent per ``call_id`` within a step."""
    from run_records.money import row_cost_usd

    call_id = str(row.get("call_id") or "") or None
    path = record_path(run_dir, step_id)
    with _LOCK:
        if call_id:
            seen = _seen_set(
                _SEEN_CALLS,
                path,
                lambda p: {
                    str(item.get("call_id"))
                    for item in read_jsonl_dicts(p)
                    if item.get("kind") == "model_call" and item.get("call_id")
                },
            )
            if call_id in seen:
                return None
            seen.add(call_id)
        retries = _RETRIES.pop(call_id, 0) if call_id else 0
    end = now_iso()
    cached = int(row.get("cached_tokens") or 0)
    usd = row_cost_usd(dict(row))
    return write_record(
        run_dir,
        step_id,
        "model_call",
        ts_start=str(ts_start or row.get("ts_start") or end),
        ts_end=end,
        model=str(row.get("model") or ""),
        prompt_tokens=int(row.get("prompt_tokens") or 0),
        completion_tokens=int(row.get("completion_tokens") or 0),
        reasoning_tokens=int(row.get("reasoning_tokens") or 0),
        cached_tokens=cached,
        cache_write_tokens=int(row.get("cache_write_tokens") or 0),
        cost_usd=usd,
        cache_hit=cached > 0,
        response_sha256=row.get("response_sha256") or None,
        call_id=call_id,
        retries=retries,
        error=row.get("error"),
        embedding=True if "embedding" in {str(row.get("kind") or ""), str(row.get("category") or "")} else None,
        turn=row.get("turn"),
        tool_names=row.get("tool_names") or None,
        source=source_of(run_dir),
        ledger_row=dict(row),
    )


def mark_started(run_dir: Path | str, step_id: str, **fields: Any) -> bool:
    """``started`` once per step per process (idempotent)."""
    key = (steps_root(run_dir) or Path("."), step_id)
    with _LOCK:
        if key in _STARTED:
            return False
        existing = [item for item in load_records(run_dir, step_id) if item.get("kind") == "started"]
        ts = now_iso()
        _STARTED[key] = ts
        if existing:
            return False
    write_record(run_dir, step_id, "started", ts_start=ts, **fields)
    return True


def started_at(run_dir: Path | str, step_id: str) -> str | None:
    key = (steps_root(run_dir) or Path("."), step_id)
    with _LOCK:
        if key in _STARTED:
            return _STARTED[key]
    for item in load_records(run_dir, step_id):
        if item.get("kind") == "started":
            return str(item.get("ts_start") or item.get("ts") or "") or None
    return None


def summarize_calls(run_dir: Path | str, step_id: str) -> dict[str, Any]:
    """Totals over the step's ``model_call`` rows."""
    calls = [item for item in load_records(run_dir, step_id) if item.get("kind") == "model_call"]
    usd_values = [item.get("cost_usd") for item in calls if item.get("cost_usd") is not None]
    out: dict[str, Any] = {
        "n_model_calls": len(calls),
        "prompt_tokens": sum(int(item.get("prompt_tokens") or 0) for item in calls),
        "completion_tokens": sum(int(item.get("completion_tokens") or 0) for item in calls),
        "reasoning_tokens": sum(int(item.get("reasoning_tokens") or 0) for item in calls),
        "cached_tokens": sum(int(item.get("cached_tokens") or 0) for item in calls),
        "cache_write_tokens": sum(int(item.get("cache_write_tokens") or 0) for item in calls),
        "cost_usd": round(sum(float(value) for value in usd_values), 8) if usd_values else None,
        "retries": sum(int(item.get("retries") or 0) for item in calls),
        "cache_hit": any(bool(item.get("cache_hit")) for item in calls),
    }
    models = [str(item.get("model")) for item in calls if item.get("model")]
    out["model"] = models[-1] if models else None
    return out


def mark_finished(run_dir: Path | str, step_id: str, *, status: str = "ok", **fields: Any) -> dict[str, Any]:
    """``finished`` with the step's timing and its ``model_call`` totals."""
    start = started_at(run_dir, step_id)
    end = now_iso()
    body = summarize_calls(run_dir, step_id)
    body.update({key: value for key, value in fields.items() if value is not None})
    return write_record(
        run_dir,
        step_id,
        "finished",
        ts_start=start or end,
        ts_end=end,
        status=status,
        error=fields.get("error"),
        **{key: value for key, value in body.items() if key != "error"},
    )


@contextmanager
def code_step(run_dir: Path | str, step_id: str, **started: Any) -> Iterator[dict[str, Any]]:
    """Record ``started`` / ``finished`` (and ``error``) around a step.

    The body fills the yielded dict; its entries land on ``finished``.
    """
    mark_started(run_dir, step_id, **started)
    outcome: dict[str, Any] = {}
    try:
        yield outcome
    except BaseException as exc:
        write_record(run_dir, step_id, "error", error=f"{type(exc).__name__}: {exc}")
        mark_finished(run_dir, step_id, status="error", error=f"{type(exc).__name__}: {exc}", **outcome)
        raise
    else:
        mark_finished(run_dir, step_id, **outcome)


# --- wall-clock timings (STA-500) -------------------------------------------
#
# ``timings.jsonl`` is the paper-facing pipeline timeline: one append-only row per
# finished span, written by ``timed`` and nowhere else. The folder it lands in is
# the scope's folder (a job folder, or a live case session's folder); worker threads
# inherit the scope because they run in copied contexts.

_TIMINGS_DIR: contextvars.ContextVar[Path | None] = contextvars.ContextVar("step_timings_dir", default=None)
_TIMINGS_RECORD: contextvars.ContextVar[str] = contextvars.ContextVar("step_timings_record", default="")
_TIMINGS_SPAN: contextvars.ContextVar["TimedSpan | None"] = contextvars.ContextVar("step_timings_span", default=None)


def timings_path(folder: Path | str) -> Path:
    return Path(folder) / TIMINGS_FILENAME


def read_timings(folder: Path | str) -> list[dict[str, Any]]:
    path = timings_path(folder)
    return read_jsonl_dicts(path) if path.exists() else []


@contextmanager
def timings_scope(folder: Path | str | None, *, record_id: str = "") -> Iterator[None]:
    """Send every ``timed`` span opened inside (and in threads copied from here) to ``<folder>/timings.jsonl``."""
    dir_token = _TIMINGS_DIR.set(Path(folder) if folder is not None and str(folder).strip() else None)
    record_token = _TIMINGS_RECORD.set(str(record_id or ""))
    span_token = _TIMINGS_SPAN.set(None)
    try:
        yield
    finally:
        _TIMINGS_SPAN.reset(span_token)
        _TIMINGS_RECORD.reset(record_token)
        _TIMINGS_DIR.reset(dir_token)


class TimedSpan:
    """One open span. ``finish`` is idempotent: the first call writes the row."""

    def __init__(
        self,
        step: str,
        *,
        parent: str | None,
        record_id: str,
        cache_hit: bool | None,
        folder: Path | None,
        bind: bool = True,
    ) -> None:
        self.step = str(step)
        self.parent = parent
        self.record_id = record_id
        self.cache_hit = cache_hit
        self.status = "ok"
        self._folder = folder
        self._start = now_iso()
        self._t0 = time.perf_counter()
        self._closed = False
        # A span closed from another context (a later tool call) must not bind the opener's context.
        self._token = _TIMINGS_SPAN.set(self) if bind else None

    @property
    def closed(self) -> bool:
        return self._closed

    def finish(self, status: str | None = None) -> None:
        if self._closed:
            return
        self._closed = True
        duration = round(time.perf_counter() - self._t0, 6)
        end = now_iso()
        if self._token is not None:
            try:
                _TIMINGS_SPAN.reset(self._token)
            except ValueError:
                pass
        if status:
            self.status = status
        if self._folder is None:
            return
        _append_timing(
            self._folder,
            step=self.step,
            parent=self.parent,
            record_id=self.record_id,
            start=self._start,
            end=end,
            duration_s=duration,
            status=self.status,
            cache_hit=self.cache_hit,
        )


def _append_timing(folder: Path, **row: Any) -> None:
    body = {key: row.get(key) for key in TIMING_FIELDS}
    try:
        append_text(timings_path(folder), json.dumps(body, ensure_ascii=False))
    except Exception as exc:
        # A locked, missing, or full timings.jsonl must never abort the run or
        # replace the step's own exception (Mike, PR 398).
        logger.warning("dropped timings.jsonl row for step %s: %s", body.get("step"), exc)


_INHERIT: Any = object()


def open_span(
    step: str,
    *,
    parent: Any = _INHERIT,
    record_id: str | None = None,
    cache_hit: bool | None = None,
    folder: Path | str | None = None,
    bind: bool = True,
) -> TimedSpan:
    """Open a span without a ``with`` block; the caller must ``finish`` it. Prefer ``timed``.

    ``bind=False`` keeps the span out of the context, for one that opens and closes in different calls.
    """
    enclosing = _TIMINGS_SPAN.get()
    if parent is _INHERIT:
        parent = enclosing.step if enclosing is not None else None
    target = Path(folder) if folder is not None and str(folder).strip() else _TIMINGS_DIR.get()
    return TimedSpan(
        step,
        parent=parent,
        record_id=str(record_id) if record_id is not None else _TIMINGS_RECORD.get(),
        cache_hit=cache_hit,
        folder=target,
        bind=bind,
    )


@contextmanager
def timed(
    step: str,
    *,
    parent: Any = _INHERIT,
    record_id: str | None = None,
    cache_hit: bool | None = None,
    folder: Path | str | None = None,
) -> Iterator[TimedSpan]:
    """The one wall-clock manager. Appends ``{step, parent, record_id, start, end, duration_s, status, cache_hit}``.

    ``start``/``end`` are ``now_iso()`` stamps and ``duration_s`` comes from ``perf_counter``.
    The row is written in ``finally``, so a failed or cancelled span still closes with
    ``status="error"``. ``parent`` defaults to the enclosing span's step. Outside a
    ``timings_scope`` (and without ``folder``) the span times but writes nothing.
    """
    span = open_span(step, parent=parent, record_id=record_id, cache_hit=cache_hit, folder=folder)
    try:
        yield span
    except BaseException:
        span.finish("error")
        raise
    finally:
        span.finish()


def set_cache_hit(value: bool | None) -> None:
    """Let a producer report the innermost open span's cache outcome (no-op outside a span)."""
    span = _TIMINGS_SPAN.get()
    if span is not None:
        span.cache_hit = value


def mark(
    step: str,
    *,
    parent: Any = _INHERIT,
    record_id: str | None = None,
    folder: Path | str | None = None,
) -> None:
    """A zero-length span: ``start == end`` and ``duration_s == 0``."""
    enclosing = _TIMINGS_SPAN.get()
    if parent is _INHERIT:
        parent = enclosing.step if enclosing is not None else None
    target = Path(folder) if folder is not None and str(folder).strip() else _TIMINGS_DIR.get()
    if target is None:
        return
    stamp = now_iso()
    _append_timing(
        target,
        step=str(step),
        parent=parent,
        record_id=str(record_id) if record_id is not None else _TIMINGS_RECORD.get(),
        start=stamp,
        end=stamp,
        duration_s=0,
        status="ok",
        cache_hit=None,
    )


# --- worker lifecycle events ----------------------------------------------

WORKER_EVENT_KIND = "worker_event"
EXECUTION_STEP_ID = "lead"


def write_worker_event(
    run_dir: Path | str, step_id: str, worker_id: str, event: str, payload: Mapping[str, Any], *, ts: str | None = None
) -> None:
    """One worker lifecycle event (``started``, ``turn``, ``question``, ``result``, ...) in the step's record."""
    write_record(run_dir, step_id, WORKER_EVENT_KIND, worker_id=worker_id, event=event, payload=dict(payload), ts=ts)


def worker_events_by_worker(run_dir: Path | str) -> dict[str, list[dict[str, Any]]]:
    """Every worker's lifecycle events under ``steps/``, keyed by worker id."""
    out: dict[str, list[dict[str, Any]]] = {}
    for step_id in list_steps(run_dir):
        for row in load_records(run_dir, step_id):
            if "event" not in row or not row.get("worker_id"):
                continue
            payload = row.get("payload") if isinstance(row.get("payload"), Mapping) else {}
            out.setdefault(str(row["worker_id"]), []).append(
                {"at": row.get("ts"), "kind": row.get("event"), **payload}
            )
    return out


def worker_events(run_dir: Path | str, step_id: str) -> list[dict[str, Any]]:
    """The step's lifecycle events as ``{"at", "kind", **payload}``, oldest first."""
    out: list[dict[str, Any]] = []
    for row in load_records(run_dir, step_id):
        if "event" not in row:
            continue
        payload = row.get("payload") if isinstance(row.get("payload"), Mapping) else {}
        out.append({"at": row.get("ts"), "kind": row.get("event"), **payload})
    return out


def execution_log_path(run_dir: Path | str) -> Path:
    """The lead's turn rows (system, task, tool_call, tool_result, checkpoint, ...) live in the lead's record."""
    return record_path(run_dir, EXECUTION_STEP_ID)


def execution_rows(run_dir: Path | str) -> list[dict[str, Any]]:
    """The lead's turn rows (rows that carry a ``checkpoint_index``), in file order."""
    return [row for row in load_records(run_dir, EXECUTION_STEP_ID) if "checkpoint_index" in row]


def export_run_steps(run_dir: Path | str, dest: Path | str) -> None:
    """Copy the steps that paid for model calls in ``run_dir`` into ``dest/steps``, so the copy reads as a run of its own."""
    root = steps_root(run_dir)
    if root is None or not root.is_dir():
        return
    source = source_of(run_dir)
    for step_id in list_steps(run_dir):
        rows = load_records(run_dir, step_id)
        if not any(row.get("kind") == "model_call" and row.get("source") == source for row in rows):
            continue
        for row in rows:
            if row.get("source") == source:
                row = {**row, "source": "."}
            append_text(record_path(dest, step_id), json.dumps(row, ensure_ascii=False, default=str))
        messages = messages_path(run_dir, step_id)
        if messages.is_file():
            append_text(messages_path(dest, step_id), messages.read_text(encoding="utf-8").rstrip("\n"))


def cost_rows(run_dir: Path | str) -> list[dict[str, Any]]:
    """Ledger-shaped rows of every ``model_call`` that ran in ``run_dir``, oldest first."""
    root = steps_root(run_dir)
    if root is None or not root.is_dir():
        return []
    source = source_of(run_dir)
    rows: list[dict[str, Any]] = []
    for step_id in list_steps(run_dir):
        for item in load_records(run_dir, step_id):
            ledger = item.get("ledger_row")
            if item.get("kind") == "model_call" and item.get("source") == source and isinstance(ledger, Mapping):
                rows.append(dict(ledger))
    rows.sort(key=lambda row: str(row.get("at") or row.get("ts_start") or ""))
    return rows


# --- readers ---------------------------------------------------------------


def list_steps(run_dir: Path | str) -> list[str]:
    root = steps_root(run_dir)
    if root is None or not root.is_dir():
        return []
    return [worker_id_from_dir_name(path.name) for path in sorted(root.iterdir()) if path.is_dir()]


def timing_table(run_dir: Path | str, ledger_rows: Sequence[Mapping[str, Any]] | None = None) -> list[dict[str, Any]]:
    """One row per step: start, end, seconds, model calls, cost. A direct projection of ``record.jsonl``.

    ``ledger_rows`` (the job ledger) supplies the money column by ``call_id`` when given.
    """
    from run_records.money import row_cost_usd

    money: dict[str, float] = {}
    for row in ledger_rows or ():
        call_id = str(row.get("call_id") or "")
        usd = row_cost_usd(dict(row)) if row.get("kind") != "retry" else None
        if call_id and usd is not None:
            money[call_id] = money.get(call_id, 0.0) + float(usd)
    table: list[dict[str, Any]] = []
    for step_id in list_steps(run_dir):
        records = load_records(run_dir, step_id)
        started = next((r for r in records if r.get("kind") == "started"), {})
        finished = next((r for r in reversed(records) if r.get("kind") == "finished"), {})
        calls = [r for r in records if r.get("kind") == "model_call"]
        usd = (
            round(sum(money.get(str(c.get("call_id")), 0.0) for c in calls), 8)
            if ledger_rows is not None
            else summarize_calls(run_dir, step_id)["cost_usd"]
        )
        table.append(
            {
                "step_id": step_id,
                "ts_start": started.get("ts_start") or finished.get("ts_start"),
                "ts_end": finished.get("ts_end"),
                "status": finished.get("status"),
                "n_model_calls": len(calls),
                "cost_usd": usd,
            }
        )
    return table
