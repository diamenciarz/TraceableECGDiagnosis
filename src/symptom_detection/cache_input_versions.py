"""Current versions of declared cache inputs.

Caches that list an input in ``CACHE_INPUTS`` read that input here. This owner
holds the KB id (from a graph path, and from a cache file) and a per-signal
context generation that ``signal_context_changed`` advances. A run (and any
analysis job) records ``current()`` for the inputs its caches declare; writes
go through ``write_if_current`` and are skipped if any recorded input changed.

Generations are in-memory. A process restart already ends running runs, and
``signal_context_changed`` already deleted the on-disk caches, so a persisted
generation is not required to keep a stale finish from coming back.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any, Callable, Iterable, Iterator, TypeVar

KB_HASH = "kb_hash"
KB_ID = "kb_id"
SIGNAL_CONTEXT = "signal_context"

INPUTS_CHANGED_REASON = "inputs changed"

_KB_HASH_FOR: Callable[..., Any] | None = None
_REGISTERED_CACHES: Callable[..., Any] | None = None
_KB_HASH_WRITABLE: Callable[..., Any] | None = None
_MARK_KB_DELETED: Callable[..., Any] | None = None
_STOP_REASONING_RUN: Callable[..., Any] | None = None
_DROP_JOB: Callable[..., Any] | None = None


def bind_app_layer(
    *,
    kb_hash_for: Callable[..., Any] | None = None,
    registered_caches: Callable[..., Any] | None = None,
    kb_hash_writable: Callable[..., Any] | None = None,
    mark_kb_deleted: Callable[..., Any] | None = None,
    stop_reasoning_run: Callable[..., Any] | None = None,
    drop_job: Callable[..., Any] | None = None,
) -> None:
    """Bind app-layer helpers. Omit a name to leave its previous binding."""
    global _KB_HASH_FOR
    global _REGISTERED_CACHES
    global _KB_HASH_WRITABLE
    global _MARK_KB_DELETED
    global _STOP_REASONING_RUN
    global _DROP_JOB
    if kb_hash_for is not None:
        _KB_HASH_FOR = kb_hash_for
    if registered_caches is not None:
        _REGISTERED_CACHES = registered_caches
    if kb_hash_writable is not None:
        _KB_HASH_WRITABLE = kb_hash_writable
    if mark_kb_deleted is not None:
        _MARK_KB_DELETED = mark_kb_deleted
    if stop_reasoning_run is not None:
        _STOP_REASONING_RUN = stop_reasoning_run
    if drop_job is not None:
        _DROP_JOB = drop_job


def _require(resolver: Callable[..., Any] | None, name: str) -> Callable[..., Any]:
    if resolver is None:
        raise TypeError(f"{name} resolver is required")
    return resolver


def _bound_kb_hash_for() -> Callable[..., Any]:
    return _require(_KB_HASH_FOR, "kb_hash_for")


def _bound_registered_caches() -> Callable[..., Any]:
    return _require(_REGISTERED_CACHES, "registered_caches")


def _bound_kb_hash_writable() -> Callable[..., Any]:
    return _require(_KB_HASH_WRITABLE, "kb_hash_writable")


def _bound_mark_kb_deleted() -> Callable[..., Any]:
    return _require(_MARK_KB_DELETED, "mark_kb_deleted")


def _bound_stop_reasoning_run() -> Callable[..., Any]:
    return _require(_STOP_REASONING_RUN, "stop_reasoning_run")


def _bound_drop_job() -> Callable[..., Any]:
    return _require(_DROP_JOB, "drop_job")

_T = TypeVar("_T")

_LOCK = threading.Lock()
_CONTEXT_GENERATIONS: dict[tuple[str, str], int] = {}
_JOBS: list["InputSnapshot"] = []
_BOUND: ContextVar["InputSnapshot | None"] = ContextVar(
    "cache_input_snapshot",
    default=None,
)


def _safe_piece(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(value))
    return cleaned.strip("_") or "unknown"


def _kb_folder(graph_path: str) -> str:
    """Path-safe folder ``{run}_{checkpoint}_{graphstem}`` (missing parts omitted)."""
    path = Path(str(graph_path).replace("\\", "/"))
    parts = path.parts
    graph_stem = path.stem or "graph"
    run = ""
    checkpoint = ""
    if "checkpoints" in parts:
        index = parts.index("checkpoints")
        run = parts[index - 1] if index > 0 else ""
        checkpoint = parts[index + 1] if index + 1 < len(parts) else ""
    elif len(parts) >= 2:
        run = parts[-2]
    pieces = [piece for piece in (run, checkpoint, graph_stem) if piece]
    return _safe_piece("_".join(pieces)) if pieces else "unknown"


def kb_id(graph_path: str) -> str:
    """KB id for this graph path. Empty path has no id."""
    cleaned = str(graph_path or "").strip()
    if not cleaned:
        return ""
    return _kb_folder(cleaned)


def kb_dir(graph_path: str) -> str:
    """Directory name a cache that declares ``kb_id`` uses for this graph path."""
    return kb_id(graph_path) or _kb_folder(graph_path)


def kb_id_from_record(payload: dict[str, Any] | None) -> str | None:
    """KB id stored on a cache file, or inferred from ``graph_path``.

    ``None`` means the file has no KB id. Callers hide that file and leave it
    on disk.
    """
    if not isinstance(payload, dict):
        return None
    stored = str(payload.get("kb_id") or "").strip()
    if stored:
        return stored
    graph_path = str(payload.get("graph_path") or "").strip()
    if graph_path:
        return kb_id(graph_path)
    return None


def patient_id_from_signal(signal_id: str) -> str:
    """Patient id encoded in an uploaded signal id (``uploaded:<patient>/<name>``)."""
    from symptom_detection.signal_catalog import decode_signal_id

    try:
        _kind, dataset, _name = decode_signal_id(signal_id)
    except Exception:
        text = str(signal_id or "")
        if ":" not in text:
            return ""
        rest = text.split(":", 1)[1]
        return rest.split("/", 1)[0]
    return str(dataset or "")


def current(
    *,
    graph_path: str = "",
    patient_id: str = "",
    signal_id: str = "",
) -> dict[str, str]:
    """Current versions this owner holds.

    Caches that declare ``kb_id`` use that entry. When ``patient_id`` and
    ``signal_id`` are given, the per-signal context generation is included.
    """
    versions = {KB_ID: kb_id(graph_path)}
    if graph_path:
        try:
            versions[KB_HASH] = _bound_kb_hash_for()(graph_path)
        except TypeError:
            raise
        except Exception:
            versions[KB_HASH] = ""
    ident = str(patient_id or "").strip()
    recording = str(signal_id or "").strip()
    if ident and recording:
        with _LOCK:
            generation = int(_CONTEXT_GENERATIONS.get((ident, recording), 0))
        versions[SIGNAL_CONTEXT] = str(generation)
    return versions


def _versioned_inputs() -> frozenset[str]:
    found: set[str] = set()
    for cache in _bound_registered_caches()():
        found |= set(cache.inputs) & {SIGNAL_CONTEXT, KB_ID, KB_HASH}
    return frozenset(found)


@dataclass(frozen=True)
class InputSnapshot:
    """Versions of declared cache inputs recorded when a job started."""

    versions: dict[str, str]
    cache_inputs: frozenset[str]
    patient_id: str
    signal_id: str
    graph_path: str
    kb_generation: int
    kb_hash: str
    kind: str
    run_id: str


def still_current(snapshot: InputSnapshot | None) -> bool:
    """True when every recorded version still matches ``current()``."""
    if snapshot is None:
        return True
    now = current(
        graph_path=snapshot.graph_path,
        patient_id=snapshot.patient_id,
        signal_id=snapshot.signal_id,
    )
    for key, value in snapshot.versions.items():
        if now.get(key) != value:
            return False
    if KB_HASH in snapshot.cache_inputs or KB_HASH in snapshot.versions:
        ident = str(snapshot.kb_hash or snapshot.versions.get(KB_HASH) or "")
        if ident:
            if not _bound_kb_hash_writable()(ident):
                return False
    return True


def write_allowed(cache_inputs: Iterable[str], kb_hash: str = "") -> bool:
    """The same predicate ``write_if_current`` uses before it calls ``write``."""
    snapshot = _BOUND.get()
    declared = frozenset(cache_inputs)
    ident = str(kb_hash or "").strip()
    if not ident and snapshot is not None:
        ident = str(snapshot.kb_hash or snapshot.versions.get(KB_HASH) or "")
    if ident and (KB_HASH in declared or KB_ID in declared) and not _bound_kb_hash_writable()(ident):
        return False
    if snapshot is None:
        return True
    if not (declared & {SIGNAL_CONTEXT, KB_ID, KB_HASH}):
        return True
    return still_current(snapshot)


def write_if_current(
    cache_inputs: Iterable[str],
    write: Callable[[], _T],
    kb_hash: str = "",
) -> _T | None:
    """Run ``write`` unless the bound job's recorded inputs have changed.

    A cache write is refused when its ``kb_hash`` was deleted, including after
    a process restart (the deleted-hash set is on disk).
    """
    if not write_allowed(cache_inputs, kb_hash):
        return None
    return write()


@contextmanager
def bound_job(snapshot: InputSnapshot | None) -> Iterator[InputSnapshot | None]:
    """Bind a job's recorded versions for this thread's cache writes."""
    token = _BOUND.set(snapshot)
    try:
        yield snapshot
    finally:
        _BOUND.reset(token)


def job_for_run(run_id: str) -> InputSnapshot | None:
    wanted = str(run_id or "")
    if not wanted:
        return None
    with _LOCK:
        for snapshot in _JOBS:
            if snapshot.run_id == wanted:
                return snapshot
    return None


def job_still_current(run_id: str = "") -> bool:
    snapshot = _BOUND.get()
    if snapshot is None:
        snapshot = job_for_run(run_id)
    return still_current(snapshot)


def registered_jobs() -> tuple[InputSnapshot, ...]:
    with _LOCK:
        return tuple(_JOBS)


def record_job(
    *,
    kind: str,
    run_id: str,
    graph_path: str = "",
    patient_id: str = "",
    signal_id: str = "",
    cache_inputs: Iterable[str] | None = None,
) -> InputSnapshot:
    """Record the versions of declared inputs at job start."""
    inputs = frozenset(cache_inputs) if cache_inputs is not None else _versioned_inputs()
    ident = str(patient_id or "").strip() or patient_id_from_signal(signal_id)
    recording = str(signal_id or "").strip()
    graph = str(graph_path or "").strip()
    now = current(graph_path=graph, patient_id=ident, signal_id=recording)
    versions = {key: now[key] for key in inputs if key in now}
    if graph and KB_ID in now:
        versions[KB_ID] = now[KB_ID]
    snapshot = InputSnapshot(
        versions=versions,
        cache_inputs=frozenset(inputs),
        patient_id=ident,
        signal_id=recording,
        graph_path=graph,
        kb_generation=0,
        kb_hash=str(now.get(KB_HASH) or ""),
        kind=str(kind or ""),
        run_id=str(run_id or ""),
    )
    unregister_job(snapshot.run_id)
    with _LOCK:
        _JOBS.append(snapshot)
    return snapshot


def unregister_job(run_id: str = "", snapshot: InputSnapshot | None = None) -> None:
    wanted = snapshot.run_id if snapshot is not None else str(run_id or "")
    if not wanted:
        return
    with _LOCK:
        _JOBS[:] = [item for item in _JOBS if item.run_id != wanted]


def _jobs_depending_on_signal(patient_id: str, signal_id: str) -> list[InputSnapshot]:
    ident = str(patient_id or "").strip()
    recording = str(signal_id or "").strip()
    found: list[InputSnapshot] = []
    with _LOCK:
        jobs = list(_JOBS)
    for snapshot in jobs:
        if SIGNAL_CONTEXT not in snapshot.versions and SIGNAL_CONTEXT not in snapshot.cache_inputs:
            continue
        if snapshot.patient_id == ident and snapshot.signal_id == recording:
            found.append(snapshot)
    return found


def _jobs_depending_on_kb(ident: str) -> list[InputSnapshot]:
    wanted = str(ident or "").strip()
    if not wanted:
        return []
    found: list[InputSnapshot] = []
    with _LOCK:
        jobs = list(_JOBS)
    for snapshot in jobs:
        if (
            KB_ID not in snapshot.versions
            and KB_ID not in snapshot.cache_inputs
            and KB_HASH not in snapshot.versions
            and KB_HASH not in snapshot.cache_inputs
        ):
            continue
        if kb_id(snapshot.graph_path) == wanted or snapshot.kb_hash == wanted:
            found.append(snapshot)
    return found


def _stop_jobs(snapshots: list[InputSnapshot], *, drop_analysis_signal: str = "") -> None:
    reasoning_ids = [
        snapshot.run_id
        for snapshot in snapshots
        if snapshot.kind == "reasoning" and snapshot.run_id
    ]
    analysis_signals = [
        snapshot.signal_id
        for snapshot in snapshots
        if snapshot.kind == "analysis" and snapshot.signal_id
    ]
    if drop_analysis_signal:
        analysis_signals.append(str(drop_analysis_signal))
    seen_runs: set[str] = set()
    if reasoning_ids:
        stop_reasoning_run = _bound_stop_reasoning_run()
        for run_id in reasoning_ids:
            if run_id in seen_runs:
                continue
            seen_runs.add(run_id)
            try:
                stop_reasoning_run(run_id, mode="immediate", reason=INPUTS_CHANGED_REASON)
            except Exception:
                continue
    seen_signals: set[str] = set()
    if analysis_signals:
        drop_job = _bound_drop_job()
        for signal_id in analysis_signals:
            if not signal_id or signal_id in seen_signals:
                continue
            seen_signals.add(signal_id)
            drop_job(signal_id)


def invalidate_signal_context(patient_id: str, signal_id: str) -> None:
    """Advance this case's context generation and stop jobs that depend on it."""
    ident = str(patient_id or "").strip()
    recording = str(signal_id or "").strip()
    if not ident or not recording:
        return
    key = (ident, recording)
    with _LOCK:
        _CONTEXT_GENERATIONS[key] = int(_CONTEXT_GENERATIONS.get(key, 0)) + 1
    _stop_jobs(_jobs_depending_on_signal(ident, recording), drop_analysis_signal=recording)


def invalidate_kb(graph_path: str) -> None:
    """Stop jobs for this KB id. Callers: delete, or in-place overwrite of the same file.

    Publish as Active only switches which KB is stored; it must not call this.
    The deleted-hash set is restart-safe: a later write with that kb_hash is refused.
    """
    ident = kb_id(graph_path)
    if not ident:
        return
    jobs = _jobs_depending_on_kb(ident)
    hashed = ""
    try:
        hashed = _bound_kb_hash_for()(graph_path)
    except TypeError:
        raise
    except Exception:
        hashed = ""
    if hashed:
        extra = _jobs_depending_on_kb(hashed)
        seen = {id(item) for item in jobs}
        for item in extra:
            if id(item) not in seen:
                jobs.append(item)
                seen.add(id(item))
        try:
            _bound_mark_kb_deleted()(hashed)
        except TypeError:
            raise
        except Exception:
            pass
    _stop_jobs(jobs)


def reset_for_tests() -> None:
    """Drop in-memory generations and job records. Tests only."""
    with _LOCK:
        _CONTEXT_GENERATIONS.clear()
        _JOBS.clear()
    _BOUND.set(None)


__all__ = [
    "INPUTS_CHANGED_REASON",
    "InputSnapshot",
    "KB_HASH",
    "KB_ID",
    "SIGNAL_CONTEXT",
    "bind_app_layer",
    "bound_job",
    "current",
    "invalidate_kb",
    "invalidate_signal_context",
    "job_for_run",
    "job_still_current",
    "kb_dir",
    "kb_id",
    "kb_id_from_record",
    "patient_id_from_signal",
    "record_job",
    "registered_jobs",
    "reset_for_tests",
    "still_current",
    "unregister_job",
    "write_if_current",
]
