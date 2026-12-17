"""Simulated live ECG: a growing append-only buffer, replay or device input, SSE.

Open choices stay parameters. Defaults that the spec proposed are named
``DEFAULT_*`` below; the rest are this module's own choices and are listed
the same way so a caller can override every one of them.
"""

from __future__ import annotations

import asyncio
import json
import secrets
import threading
import time
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

from fastapi import HTTPException, status

from symptom_detection.analysis_window import (
    ANALYSIS_WINDOW_SECONDS,
    DELINEATION_EDGE_PAD_SECONDS,
    merge_ranges,
    samples_for_seconds,
    slot_bounds,
    subtract_covered,
    window_payload,
)
from symptom_detection.delineation_cache import beat_r_peak_sample, get_cache, save_cache
from app.signal_sources import source_for
from symptom_detection.signal_catalog import LABEL_FILENAME, SIGNAL_FILENAME, encode_signal_id, find_record
from app.signal_labels import labels_for_reasoning, recording_from_mapping
from ecgpipeline.signal_labels import parse_signal_labels
from ecgpipeline.atomic_io import write_atomic, write_text_atomic

# Spec proposal: 2 s chunks.
DEFAULT_CHUNK_SECONDS = 2.0
# Per-run V10 budget when /run omits cost_limit_usd (the UI default).
DEFAULT_LIVE_COST_LIMIT_USD = 2.0
# The live slot grid uses this length. Production default is 10 s.
DEFAULT_WINDOW_SECONDS = ANALYSIS_WINDOW_SECONDS
# Accepted by the API. Scheduling follows completed slots, not this timer.
DEFAULT_REASONING_INTERVAL_SECONDS = 10.0
# Decided 2026-10-23: demo replay stays at 1× real time (STA-34).
DEFAULT_SPEED = 1.0
# Spec left the cap undecided. Default off: math and reasoning both continue.
DEFAULT_TOKEN_CAP: int | None = None
# Own choice: scrolling plot. Sweep is the other mode the viewer can select.
DEFAULT_PLOT_MODE = "scroll"
LIVE_DATASET = "live"

BeatFn = Callable[[int, int], list]
EvaluateFn = Callable[["LiveSession", int, int], dict[str, Any]]
ReasoningRunner = Callable[[dict[str, Any]], dict[str, Any]]
Clock = Callable[[], float]
Sleeper = Callable[[float], None]

_ROOT_OVERRIDE: Path | None = None
_SESSIONS: dict[str, "LiveSession"] = {}
_REGISTRY_LOCK = threading.Lock()


def set_live_root(path: Path | None) -> None:
    """Point session buffers somewhere other than ``data/uploaded/live`` (tests)."""
    global _ROOT_OVERRIDE
    _ROOT_OVERRIDE = path


def live_root() -> Path:
    if _ROOT_OVERRIDE is not None:
        return Path(_ROOT_OVERRIDE)
    from app.config import settings

    return settings.uploaded_signal_root_resolved / LIVE_DATASET


def clear_sessions() -> None:
    with _REGISTRY_LOCK:
        sessions = list(_SESSIONS.values())
        _SESSIONS.clear()
    for session in sessions:
        try:
            session.stop()
        finally:
            session.close()


def get_live_session(session_id: str) -> "LiveSession":
    with _REGISTRY_LOCK:
        session = _SESSIONS.get(str(session_id))
    if session is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown live session '{session_id}'")
    return session


def _register(session: "LiveSession") -> None:
    with _REGISTRY_LOCK:
        _SESSIONS[session.id] = session


def _new_id() -> str:
    return secrets.token_hex(4)


def resolve_record_id(record: str) -> str:
    text = str(record or "").strip()
    if not text:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="record is required")
    if ":" in text:
        return text
    if "/" not in text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="record must be a signal id or dataset/name",
        )
    return f"uploaded:{text}"


def reasoning_labels(labels: dict[str, Any] | None) -> dict[str, Any]:
    """User-facing markers removed. This is what a live reasoning run may see."""
    return labels_for_reasoning(labels)


def format_sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, separators=(',', ':'), ensure_ascii=False)}\n\n"


async def iter_sse_log(
    since: int,
    pull: Callable[[int], tuple[dict[str, Any] | None, bool]],
):
    """Resume an event log by ``since`` (last applied ``seq``).

    When the payload carries ``seq``, the cursor jumps to it. Pruning live
    deltas shifts list indexes, so a dense ``cursor += 1`` would skip or repeat.
    Case events set ``seq`` to the list index plus one, so this stays aligned.
    """
    cursor = max(0, int(since))
    while True:
        payload, finished = pull(cursor)
        if payload is not None:
            seq = payload.get("seq") if isinstance(payload, dict) else None
            if isinstance(seq, int) and not isinstance(seq, bool) and seq > cursor:
                cursor = seq
            else:
                cursor += 1
            yield format_sse(payload)
            continue
        if finished:
            return
        await asyncio.sleep(0.05)


def chunk_array(
    channels: list[str],
    *,
    data: dict[str, list[float]] | None = None,
    samples: list[list[float]] | None = None,
) -> np.ndarray:
    """Build a ``(channels, samples)`` chunk. Either a lead map or a matrix."""
    import numpy as np

    if data:
        rows: list[list[float]] = []
        width: int | None = None
        for name in channels:
            if name not in data:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Chunk is missing channel '{name}'",
                )
            column = [float(value) for value in data[name]]
            if width is None:
                width = len(column)
            elif len(column) != width:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Chunk channels must have the same length",
                )
            rows.append(column)
        if not width:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Chunk has no samples")
        return np.asarray(rows, dtype=np.float32)
    if samples:
        array = np.asarray(samples, dtype=np.float32)
        if array.ndim != 2 or array.size == 0:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Chunk samples must be a 2-D matrix")
        if array.shape[0] != len(channels) and array.shape[1] == len(channels):
            array = array.T
        if array.shape[0] != len(channels):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Chunk has {array.shape[0]} channels, session has {len(channels)}",
            )
        return array
    raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Chunk is empty")


class LiveClock:
    """Wall clock. Tests pass a clock whose ``sleep`` does not block for real."""

    def monotonic(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        time.sleep(max(0.0, float(seconds)))


class ReasoningScheduler:
    """Token cap for live reasoning. The session decides when a run starts."""

    def __init__(
        self,
        runner: ReasoningRunner | None,
        token_cap: int | None,
    ) -> None:
        self.runner = runner
        self.token_cap = None if token_cap is None else int(token_cap)
        self.tokens_used = 0

    def cap_reached(self) -> bool:
        return self.token_cap is not None and self.tokens_used >= self.token_cap

    def request(self, window: dict[str, Any]) -> dict[str, Any]:
        """Run once for the window the session already chose."""
        if self.runner is None or self.cap_reached():
            return {"tokens": 0, "paused": "token_cap"} if self.cap_reached() else {"tokens": 0}
        result = self.runner(window)
        if not isinstance(result, dict):
            result = {}
        tokens = int(result.get("tokens") or 0)
        self.tokens_used += max(0, tokens)
        return result


class _Frozen:
    """Samples copied under the session lock. Later appends are not in this pass."""

    def __init__(self, n: int, channels: dict[str, Any]) -> None:
        self.n = int(n)
        self.channels = channels


class LiveSource(ABC):
    """Something that appends chunks into a :class:`LiveSession`."""

    @abstractmethod
    def append(self, chunk: np.ndarray) -> dict[str, Any]:
        """Append one ``(channels, samples)`` chunk and return the SSE payload."""


class ReplaySource(LiveSource):
    """Append ``chunk_seconds`` of a recording every ``chunk_seconds / speed``."""

    def __init__(
        self,
        recording: np.ndarray,
        sampling_rate: int,
        chunk_seconds: float,
        speed: float,
        on_chunk: Callable[[np.ndarray], dict[str, Any]],
        clock: LiveClock | None = None,
        on_exhausted: Callable[[], None] | None = None,
    ) -> None:
        import numpy as np

        self.recording = np.asarray(recording)
        self.sampling_rate = int(sampling_rate)
        self.chunk_seconds = float(chunk_seconds)
        self.speed = float(speed) if float(speed) > 0 else DEFAULT_SPEED
        self.chunk_samples = samples_for_seconds(self.chunk_seconds, self.sampling_rate)
        self.interval_seconds = self.chunk_seconds / self.speed
        self._on_chunk = on_chunk
        self._on_exhausted = on_exhausted
        self.clock = clock or LiveClock()
        self.cursor = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def append(self, chunk: np.ndarray) -> dict[str, Any]:
        import numpy as np

        return self._on_chunk(np.asarray(chunk))

    def next_chunk(self) -> np.ndarray | None:
        total = int(self.recording.shape[1]) if self.recording.ndim == 2 else 0
        if self.cursor >= total:
            return None
        end = min(total, self.cursor + self.chunk_samples)
        chunk = self.recording[:, self.cursor:end]
        self.cursor = end
        return chunk

    def _exhausted(self) -> None:
        callback = self._on_exhausted
        if callback is not None:
            callback()

    def step(self) -> dict[str, Any] | None:
        chunk = self.next_chunk()
        if chunk is None:
            self._exhausted()
            return None
        payload = self.append(chunk)
        total = int(self.recording.shape[1]) if self.recording.ndim == 2 else 0
        if self.cursor >= total:
            self._exhausted()
        return payload

    def start(self) -> None:
        if self._thread is not None:
            return

        def loop() -> None:
            next_at = self.clock.monotonic()
            while not self._stop.is_set():
                now = self.clock.monotonic()
                if now < next_at:
                    self.clock.sleep(min(0.05, next_at - now))
                    continue
                payload = self.step()
                next_at += self.interval_seconds
                if payload is None:
                    break

        self._thread = threading.Thread(target=loop, name="live-replay", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5.0)


class DeviceSource(LiveSource):
    """Chunks posted to ``POST /api/live/{id}/chunks``."""

    def __init__(self, on_chunk: Callable[[np.ndarray], dict[str, Any]]) -> None:
        self._on_chunk = on_chunk

    def append(self, chunk: np.ndarray) -> dict[str, Any]:
        import numpy as np

        return self._on_chunk(np.asarray(chunk))


class LiveSession:
    """Growing buffer under ``<root>/<id>/``.

    Ingest only appends samples in memory. A worker delineates each due window
    once, folds the pending windows into one evaluation, and publishes that
    together with one ``.npy`` snapshot.
    """

    def __init__(
        self,
        session_id: str,
        root: Path,
        *,
        sampling_rate: int,
        channels: list[str],
        source_kind: str,
        markers: dict[str, Any] | None = None,
        source_signal_id: str = "",
        speed: float = DEFAULT_SPEED,
        chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
        window_seconds: float = DEFAULT_WINDOW_SECONDS,
        reasoning_interval_seconds: float = DEFAULT_REASONING_INTERVAL_SECONDS,
        token_cap: int | None = DEFAULT_TOKEN_CAP,
        plot_mode: str = DEFAULT_PLOT_MODE,
        graph_path: str | None = None,
        strategy: str | None = None,
        patient_id: str = "",
        signal_root: Path | None = None,
        uploaded_root: Path | None = None,
        graph_root: Path | None = None,
        beat_fn: BeatFn | None = None,
        evaluate_fn: EvaluateFn | None = None,
        reasoning_runner: ReasoningRunner | None = None,
        reasoning_auto: bool = True,
        plot_interval_seconds: float | None = None,
    ) -> None:
        import numpy as np

        self.id = str(session_id)
        self.root = Path(root)
        self.directory = self.root / self.id
        self.fs = int(sampling_rate)
        self.channels = [str(name) for name in channels]
        self.source_kind = source_kind
        self.source_signal_id = source_signal_id
        self.speed = float(speed)
        self.chunk_seconds = float(chunk_seconds)
        self.window_seconds = float(window_seconds)
        self.plot_mode = plot_mode if plot_mode in {"scroll", "sweep"} else DEFAULT_PLOT_MODE
        self.graph_path = str(graph_path or "").strip()
        self.strategy = str(strategy or "").strip()
        self.patient_id = str(patient_id or "")
        self.signal_root = Path(signal_root) if signal_root is not None else self.root.parent
        self.uploaded_root = Path(uploaded_root) if uploaded_root is not None else self.root.parent
        self.graph_root = Path(graph_root) if graph_root is not None else self.root
        self.beat_fn = beat_fn
        self.evaluate_fn = evaluate_fn
        self.reasoning_runner = reasoning_runner
        self.reasoning_auto = bool(reasoning_auto)
        self.cost_limit_usd: float = DEFAULT_LIVE_COST_LIMIT_USD
        self.plot_interval_seconds = (
            self.chunk_seconds if plot_interval_seconds is None else float(plot_interval_seconds)
        )
        self.content_identity = f"live1:{uuid.uuid4()}"
        parsed = markers or {}
        self.regions = list(parsed.get("regions") or [])
        self.events = list(parsed.get("events") or [])
        self.territories = list(parsed.get("territories") or [])
        self.n_samples = 0
        self.n_flushed = 0
        self.flushed_seq = 0
        self.analysed_end = 0
        self.status = "running"
        self.last_window: dict[str, Any] | None = None
        self.last_ranking: list[dict[str, Any]] = []
        self.last_timeline: dict[str, Any] | None = None
        self.last_slot_snapshots: list[dict[str, Any]] = []
        self.last_run_end_sample: int | None = None
        self.last_reasoning_run_id: str | None = None
        self.events_log: list[dict[str, Any]] = []
        self._covered: list[tuple[int, int]] = []
        self._failed: list[tuple[int, int]] = []
        self._memory = np.zeros((len(self.channels), 0), dtype=np.float32)
        self._lock = threading.RLock()
        self._source: LiveSource | None = None
        self._next_seq = 1
        self._last_plot_at: float | None = None
        self._sealed = False
        self._final_ok = False
        self._terminal = "stopped"
        self._closed = threading.Event()
        self._wake = threading.Event()
        self._idle = threading.Event()
        self._idle.set()
        self._pass_running = False
        self._run_in_flight = False
        self._inflight_run_id: str | None = None
        self._inflight_end = 0
        self._start_failed = False
        self._commit_pending_start = False
        self._deferred = False
        self._awaiting_lock = False
        self._cap_latched = False
        self._listener: Callable[[str, str], None] | None = None
        self.npy_writes = 0
        self.delineation_calls = 0
        self.reasoning_starts = 0
        self.window_samples = samples_for_seconds(self.window_seconds, self.fs)
        self.pad_samples = samples_for_seconds(DELINEATION_EDGE_PAD_SECONDS, self.fs)
        dispatch: ReasoningRunner | None = None
        if reasoning_runner is not None or self.graph_path:
            dispatch = self._dispatch_reasoning
        self.scheduler = ReasoningScheduler(dispatch, token_cap)
        self._write_initial()
        self._listen()
        self._worker = threading.Thread(target=self._loop, name=f"live-{self.id}", daemon=True)
        self._worker.start()

    @property
    def signal_id(self) -> str:
        return encode_signal_id("uploaded", LIVE_DATASET, self.id)

    def _strategy_name(self) -> str:
        if self.strategy:
            return self.strategy
        from symptom_detection.delineation_runtime import resolve_delineator

        resolved = resolve_delineator(None)
        self.strategy = resolved.strategy
        return self.strategy

    @property
    def npy_path(self) -> Path:
        return self.directory / SIGNAL_FILENAME

    @property
    def label_path(self) -> Path:
        return self.directory / LABEL_FILENAME

    def attach_source(self, source: LiveSource) -> None:
        self._source = source

    def start(self) -> None:
        source = self._source
        if isinstance(source, ReplaySource):
            source.start()

    def stop(self) -> dict[str, Any]:
        return self._seal(join_source=True, terminal="stopped")

    def seal_from_source(self) -> None:
        """Replay hit EOF. Do not join the replay thread from itself."""
        self._seal(join_source=False, terminal="finished")

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        self._wake.set()
        worker = getattr(self, "_worker", None)
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=5.0)
        listener = self._listener
        self._listener = None
        if listener is not None:
            from app.reasoning_service import remove_run_finished_listener

            remove_run_finished_listener(listener)

    def append(self, chunk: np.ndarray) -> dict[str, Any]:
        source = self._source
        if source is None:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Live session has no source")
        return source.append(chunk)

    def ingest(self, chunk: np.ndarray) -> dict[str, Any]:
        """Append samples in memory. No file and no cache access."""
        import numpy as np

        with self._lock:
            if self._sealed or self.status not in {"running"}:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Live session is {self.status}",
                )
            array = np.asarray(chunk, dtype=np.float32)
            if array.ndim != 2 or array.shape[0] != len(self.channels):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Expected shape ({len(self.channels)}, samples)",
                )
            if array.shape[1] == 0:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Chunk has no samples")
            start = int(self._memory.shape[1])
            self._memory = np.concatenate([self._memory, array], axis=1)
            self.n_samples = int(self._memory.shape[1])
            end = self.n_samples
            payload = self._maybe_delta(start, end, array)
            self._wake.set()
            return payload

    def wait_idle(self, timeout: float = 30.0) -> bool:
        """Block until the worker has applied the samples ingested so far."""
        deadline = time.monotonic() + float(timeout)
        self._wake.set()
        while time.monotonic() < deadline:
            with self._lock:
                quiet = self._idle.is_set() and not self._wake.is_set() and not self._pass_running
            if quiet:
                return True
            time.sleep(0.01)
        return False

    def public_state(self) -> dict[str, Any]:
        with self._lock:
            return self._state_unlocked()

    def set_reasoning_auto(self, enabled: bool) -> dict[str, Any]:
        with self._lock:
            self._refresh_cap()
            if not self._cap_latched:
                self.reasoning_auto = bool(enabled)
                if self.reasoning_auto:
                    self._commit_pending_start = True
        self._wake.set()
        return self.public_state()

    def user_labels(self) -> dict[str, Any]:
        """Full companion JSON, including markers. For the user, not the agent."""
        try:
            raw = json.loads(self.label_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw = {}
        return raw if isinstance(raw, dict) else {}

    @property
    def covered_ranges(self) -> list[tuple[int, int]]:
        return list(self._covered)

    def run_ready(self) -> bool:
        from reasoning.run_scope import live_run_ready

        return live_run_ready(
            covered_ranges=self._covered,
            sampling_rate=self.fs,
            last_run_end_sample=self.last_run_end_sample,
            reasoning_running=self._run_in_flight,
            analysed_end=self.analysed_end,
            failed_ranges=self._failed,
            allow_partial=False,
            window_seconds=self.window_seconds,
        )

    def request_reasoning(
        self,
        window: dict[str, Any] | None = None,
        cost_limit_usd: float | None = None,
    ) -> dict[str, Any]:
        """Start one run for the committed watermark. ``window`` is not a second scope.

        ``cost_limit_usd`` is the per-run budget handed to V10 (default: the session's
        budget, 2.0 USD). It stays the session budget for later automatic runs.
        """
        del window
        if cost_limit_usd is not None:
            self.cost_limit_usd = float(cost_limit_usd)
        return self._start_reasoning(auto=False, allow_partial=False)

    def reasoning_request(self, window: dict[str, Any]) -> dict[str, Any]:
        """Payload handed to the reasoning runner. Markers are already removed."""
        from reasoning.run_scope import ranges_payload

        previous = int(self.last_run_end_sample or 0)
        return {
            "signal_id": self.signal_id,
            "window": window,
            "labels": reasoning_labels(self.user_labels()),
            "ranking": [dict(item) for item in self.last_ranking],
            "covered_ranges": ranges_payload(self._covered),
            "failed_ranges": ranges_payload(self._failed),
            "previous_run_id": self.last_reasoning_run_id,
            "new_range": {"start_sample": previous, "end_sample": int(self.analysed_end)},
            "analysed_end": int(self.analysed_end),
            "reasoning_auto": self.reasoning_auto,
            "cost_limit_usd": self.cost_limit_usd,
        }

    def _dispatch_reasoning(self, window: dict[str, Any]) -> dict[str, Any]:
        request = self.reasoning_request(window)
        runner = self.reasoning_runner
        if runner is None:
            if not self.graph_path:
                return {"tokens": 0}
            runner = _default_reasoning_runner
        result = runner(request)
        return result if isinstance(result, dict) else {}

    def _listen(self) -> None:
        from app.reasoning_service import add_run_finished_listener

        def _callback(run_id: str, status_text: str) -> None:
            self._on_run_finished(run_id, status_text)

        self._listener = _callback
        add_run_finished_listener(_callback)

    def _on_run_finished(self, run_id: str, status_text: str) -> None:
        if self._closed.is_set():
            return
        status_text = str(status_text or "failed")
        from app.reasoning_service import run_session_key

        key = run_session_key(run_id)
        with self._lock:
            # A run belongs to this session when its session_key matches.
            # An injected runner has no key; only an id already stored for
            # this start counts, so a foreign finish during the start window
            # is not claimed.
            if key:
                own = self._run_in_flight and key == self.id
            else:
                own = (
                    self._run_in_flight
                    and self._inflight_run_id is not None
                    and self._inflight_run_id == str(run_id)
                )
            if own:
                self._inflight_run_id = str(run_id)
                self.last_reasoning_run_id = str(run_id)
                self._account_tokens(str(run_id))
                if status_text == "stopped":
                    self.reasoning_auto = False
                    self._start_failed = False
                elif status_text == "completed":
                    self.last_run_end_sample = int(self._inflight_end)
                    self._start_failed = False
                else:
                    self._start_failed = True
                self._run_in_flight = False
                self._awaiting_lock = False
                self._append_event(self._reasoning_event(status_text, str(run_id)))
            elif self._awaiting_lock or self._deferred:
                self._deferred = False
                self._commit_pending_start = True
        self._wake.set()

    def _account_tokens(self, run_id: str) -> None:
        from app.reasoning_service import run_token_total

        try:
            tokens = int(run_token_total(run_id))
        except Exception:
            tokens = 0
        if tokens > 0:
            self.scheduler.tokens_used += tokens
        self._refresh_cap()

    def _refresh_cap(self) -> None:
        if self.scheduler.cap_reached():
            self._cap_latched = True

    def _maybe_delta(self, start: int, end: int, array: Any) -> dict[str, Any]:
        now = time.monotonic()
        due = self._last_plot_at is None or self.plot_interval_seconds <= 0 or (
            now - self._last_plot_at
        ) >= self.plot_interval_seconds
        base = self._view_payload()
        if not due:
            base["kind"] = "ack"
            return base
        samples = {
            name: [float(value) for value in array[index].tolist()]
            for index, name in enumerate(self.channels)
        }
        event = {
            "kind": "delta",
            "start_sample": int(start),
            "end_sample": int(end),
            "samples": samples,
            "ranking": [dict(item) for item in self.last_ranking],
            "covered_ranges": base["covered_ranges"],
            "event_markers": base["event_markers"],
            "timeline_delta": base["timeline_delta"],
            "samples_written": self.n_samples,
            "n_flushed": self.n_flushed,
            "window": self.last_window,
            "new_beats": [],
            "status": self.status,
            "reasoning_auto": self.reasoning_auto,
        }
        if self.last_timeline is not None:
            event["timeline"] = self.last_timeline
        self._append_event(event)
        self._last_plot_at = now
        return dict(event)

    def _view_payload(self) -> dict[str, Any]:
        from reasoning.diagnosis_timeline import timeline_delta
        from reasoning.run_scope import ranges_payload

        current = self.last_timeline or {
            "n_samples": self.n_samples,
            "heartbeats": [],
            "diagnoses": [],
            "values": {},
        }
        return {
            "id": self.id,
            "signal_id": self.signal_id,
            "samples_written": self.n_samples,
            "window": self.last_window,
            "new_beats": [],
            "ranking": [dict(item) for item in self.last_ranking],
            "timeline_delta": timeline_delta(self.last_timeline, current),
            "event_markers": self._visible_markers(),
            "covered_ranges": ranges_payload(self._covered),
            "status": self.status,
            "reasoning_auto": self.reasoning_auto,
            "tokens_used": self.scheduler.tokens_used,
            "token_cap": self.scheduler.token_cap,
        }

    def _visible_markers(self) -> list[dict[str, Any]]:
        return [dict(event) for event in self.events]

    def _due_end(self, n: int) -> int:
        if self.window_samples <= 0 or int(n) <= self.pad_samples:
            return 0
        return ((int(n) - self.pad_samples) // self.window_samples) * self.window_samples

    def _slots_covering(self, start: int, end: int, n: int) -> list[tuple[int, int]]:
        if end <= start or self.window_samples <= 0:
            return []
        first = int(start) // self.window_samples
        last = (int(end) - 1) // self.window_samples
        found: list[tuple[int, int]] = []
        for slot in range(first, last + 1):
            slot_start, slot_end = slot_bounds(slot, n, self.fs, self.window_seconds)
            if slot_end <= slot_start:
                continue
            found.append((int(slot_start), int(slot_end)))
        return found

    def _loop(self) -> None:
        while not self._closed.is_set():
            self._idle.set()
            self._wake.wait()
            if self._closed.is_set():
                break
            self._idle.clear()
            while not self._closed.is_set():
                self._wake.clear()
                try:
                    self._turn()
                except Exception as exc:
                    self._note_pass_failure(self._sealed, exc)
                if not self._wake.is_set():
                    break
        self._idle.set()

    def _turn(self) -> None:
        with self._lock:
            final = bool(self._sealed and not self._final_ok)
            skip = bool(self._final_ok)
        if not skip:
            self._run_pass(final=final)
        with self._lock:
            autostart_final = bool(self._sealed and self._final_ok)
        self._maybe_autostart(final=autostart_final)

    def _plan(self, final: bool) -> tuple[_Frozen, list[tuple[int, int]], int] | None:
        import numpy as np

        with self._lock:
            if self._final_ok:
                return None
            n = int(self._memory.shape[1])
            target = n if final else self._due_end(n)
            target = max(0, min(n, int(target)))
            fresh = self._slots_covering(self.analysed_end, target, n) if target > self.analysed_end else []
            interiors: list[tuple[int, int]] = []
            seen: set[tuple[int, int]] = set()
            for start, end in list(self._failed) + fresh:
                pair = (int(start), int(end))
                if pair[1] <= pair[0] or pair in seen:
                    continue
                seen.add(pair)
                interiors.append(pair)
            if not interiors:
                if final:
                    self._final_ok = True
                    self.status = self._terminal
                return None
            channels = {
                name: np.array(self._memory[index, :n], dtype=np.float32, copy=True)
                for index, name in enumerate(self.channels)
            }
            return _Frozen(n, channels), interiors, target

    def _run_pass(self, *, final: bool) -> None:
        with self._lock:
            self._pass_running = True
        try:
            plan = self._plan(final)
            if plan is None:
                return
            frozen, interiors, target = plan
            try:
                self._flush_npy(frozen)
                outcome = self._evaluate(frozen, interiors)
                self._store_caches(outcome)
            except Exception as exc:
                self._note_pass_failure(final, exc)
                return
            self._commit(frozen, target, outcome, final)
        finally:
            with self._lock:
                self._pass_running = False

    def _flush_npy(self, frozen: _Frozen) -> None:
        import numpy as np

        stacked = np.stack([np.asarray(frozen.channels[name], dtype=np.float32) for name in self.channels], axis=0)
        self._save_array(stacked)
        self.npy_writes += 1

    def _evaluate(self, frozen: _Frozen, interiors: list[tuple[int, int]]) -> dict[str, Any]:
        if self.beat_fn is not None or self.evaluate_fn is not None:
            return self._evaluate_injected(frozen, interiors)
        return self._evaluate_real(frozen, interiors)

    def _open_cache(self, n_samples: int):
        mtime = float(self.npy_path.stat().st_mtime) if self.npy_path.is_file() else 0.0
        return get_cache(
            self.signal_id,
            self._strategy_name(),
            source_mtime=mtime,
            n_samples=int(n_samples),
            append_only=True,
            content_hash=self.content_identity,
            source_for=self._bound_source_for,
        )

    def _cache(self):
        return self._open_cache(self.n_flushed or self.n_samples)

    def _bound_source_for(self, sid: Any, **kwargs: Any):
        return source_for(
            sid,
            signal_root=kwargs.get("signal_root", self.signal_root),
            uploaded_root=kwargs.get("uploaded_root", self.uploaded_root),
            datasets_root=kwargs.get("datasets_root"),
        )

    def _evaluate_injected(self, frozen: _Frozen, interiors: list[tuple[int, int]]) -> dict[str, Any]:
        cache = self._open_cache(frozen.n)
        failed: list[dict[str, Any]] = []
        added: list[dict[str, Any]] = []
        ranking = [dict(item) for item in self.last_ranking]
        known = {int(peak) for peak in cache.all_r_peaks()}
        for start, end in interiors:
            try:
                if cache.uncovered(int(start), int(end)):
                    self.delineation_calls += 1
                    beats = list(self.beat_fn(int(start), int(end)) or []) if self.beat_fn is not None else []
                    cache.add_beats(beats, int(start), int(end))
                if self.evaluate_fn is not None:
                    result = self.evaluate_fn(self, int(start), int(end)) or {}
                    ranking = [
                        dict(item)
                        for item in (result.get("ranking") or [])
                        if isinstance(item, dict)
                    ]
                for beat in cache.beats:
                    peak = beat_r_peak_sample(beat)
                    if peak is None or int(peak) in known:
                        continue
                    if int(start) <= int(peak) < int(end):
                        added.append(
                            {
                                "start_sample": int(beat.boundary.start),
                                "end_sample": int(beat.boundary.end),
                                "r_peak": int(peak),
                            }
                        )
                        known.add(int(peak))
            except Exception as exc:
                failed.append(
                    {
                        "start_sample": int(start),
                        "end_sample": int(end),
                        "error": str(exc),
                    }
                )
        return {"ranking": ranking, "added": added, "failed": failed, "cache": cache, "rule_entry": None, "slots": []}

    def _evaluate_real(self, frozen: _Frozen, interiors: list[tuple[int, int]]) -> dict[str, Any]:
        import numpy as np

        from symptom_detection.delineation_runtime import get_delineator
        from symptom_detection.rule_cache import get_rule_cache
        from symptom_detection.rule_cache import patient_values_key
        from symptom_detection.signal_eval import (
            SpanSnapshot,
            evaluate_window_span,
            rule_patient,
            scripts_hash_for_graph,
        )

        cache = self._open_cache(frozen.n)
        delineator, strategy = get_delineator(self.strategy or None)
        self.strategy = strategy
        session = self

        class _Counting:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            def delineate(self, payload: Any) -> Any:
                session.delineation_calls += 1
                return self._inner.delineate(payload)

            def __getattr__(self, name: str) -> Any:
                return getattr(self._inner, name)

        graph = self._graph_file()
        diagnosis_names = _diagnosis_names(graph)
        subject: dict[str, Any] | None = None
        quotes: dict[str, str] | None = None
        rule_entry = None
        if graph is not None and graph.is_file():
            owner, subject = rule_patient(
                self.signal_id,
                self.graph_path,
                self.signal_root,
                self.uploaded_root,
            )
            from app.patient_assignment_cache import cached_patient_quote_lookup

            quotes = cached_patient_quote_lookup(self.graph_path, owner, self.signal_id)
            rule_entry = get_rule_cache(
                self.signal_id,
                self.graph_path,
                float(graph.stat().st_mtime),
                cache,
                strategy,
                scripts_hash=scripts_hash_for_graph(graph),
                patient_id=owner or self.patient_id,
                patient_values_key=patient_values_key(subject),
                append_only=True,
            )
        snapshot = SpanSnapshot(
            signal_id=self.signal_id,
            sampling_rate=self.fs,
            lead_names=list(self.channels),
            channels={name: np.asarray(frozen.channels[name], dtype=np.float64) for name in self.channels},
            n_samples=frozen.n,
            source_path=self.npy_path,
            content_hash=self.content_identity,
            strategy=strategy,
        )
        span = (min(start for start, _end in interiors), max(end for _start, end in interiors))
        slots, ranking, added, failed = evaluate_window_span(
            snapshot,
            span,
            list(interiors),
            _Counting(delineator),
            {"delineation": cache, "rules": None if rule_entry is None else rule_entry.store},
            graph if graph is not None and graph.is_file() else None,
            subject,
            slot_seconds=self.window_seconds,
            patient_quote_lookup=quotes,
            combine_slots=_combine_slot_snapshots(),
            rank_slots=lambda rules, peaks: _rank_slots(rules, peaks, diagnosis_names),
        )
        return {
            "ranking": ranking,
            "added": added,
            "failed": failed,
            "cache": cache,
            "rule_entry": rule_entry,
            "slots": slots,
        }

    def _graph_file(self) -> Path | None:
        if not self.graph_path:
            return None
        direct = Path(self.graph_path)
        if direct.is_file():
            return direct
        rooted = self.graph_root / self.graph_path
        if rooted.is_file():
            return rooted
        return direct

    def _store_caches(self, outcome: dict[str, Any]) -> None:
        cache = outcome.get("cache")
        if cache is not None:
            save_cache(
                self.signal_id,
                self._strategy_name(),
                cache,
                content_hash=self.content_identity,
                source_for=self._bound_source_for,
            )
        entry = outcome.get("rule_entry")
        if entry is None or not self.graph_path:
            return
        from symptom_detection.rule_cache import run_key_from_graph_path, save_rule_cache

        entry.n_samples = int(getattr(cache, "n_samples", 0) or 0)
        entry.source_mtime = float(self.npy_path.stat().st_mtime) if self.npy_path.is_file() else 0.0
        save_rule_cache(self.signal_id, run_key_from_graph_path(self.graph_path), entry)

    def _commit(self, frozen: _Frozen, target: int, outcome: dict[str, Any], final: bool) -> None:
        from reasoning.diagnosis_timeline import build_diagnosis_timeline, timeline_delta
        from reasoning.run_scope import ranges_payload

        cache = outcome["cache"]
        failed = [dict(item) for item in outcome.get("failed") or []]
        failed_pairs = [(int(item["start_sample"]), int(item["end_sample"])) for item in failed]
        published: list[tuple[int, int]] = []
        for start, end in list(getattr(cache, "covered_ranges", []) or []):
            published.extend(subtract_covered((int(start), int(end)), failed_pairs))
        ranking = [dict(item) for item in (outcome.get("ranking") or []) if isinstance(item, dict)]
        rule_entry = outcome.get("rule_entry")
        store = None if rule_entry is None else rule_entry.store
        timeline = build_diagnosis_timeline(
            n_samples=int(frozen.n),
            delineation=cache,
            rule_store=store,
            ranking=ranking,
        )
        timeline["failed_windows"] = failed
        with self._lock:
            self._covered = merge_ranges(published)
            self._failed = failed_pairs
            self.analysed_end = max(int(self.analysed_end), int(target))
            self.n_flushed = int(frozen.n)
            self.last_ranking = ranking
            self.last_slot_snapshots = list(outcome.get("slots") or [])
            if self.last_slot_snapshots:
                first = int(self.last_slot_snapshots[0].get("start_sample") or 0)
                last = int(self.last_slot_snapshots[-1].get("end_sample") or frozen.n)
                self.last_window = window_payload(first, last, frozen.n, self.fs)
            delta = timeline_delta(self.last_timeline, timeline)
            self.last_timeline = timeline
            if final and failed_pairs:
                self.status = "flush_failed"
                self._final_ok = False
            elif final:
                self.status = self._terminal
                self._final_ok = True
            self._commit_pending_start = True
            event = {
                "kind": "result",
                "samples_written": self.n_samples,
                "n_flushed": self.n_flushed,
                "window": self.last_window,
                "ranking": ranking,
                "new_beats": list(outcome.get("added") or []),
                "failed_windows": failed,
                "timeline_delta": delta,
                "timeline": timeline,
                "covered_ranges": ranges_payload(self._covered),
                "analysed_end": self.analysed_end,
                "event_markers": self._visible_markers(),
                "status": self.status,
                "reasoning_auto": self.reasoning_auto,
                "tokens_used": self.scheduler.tokens_used,
                "token_cap": self.scheduler.token_cap,
            }
            stored = self._append_event(event)
            self.flushed_seq = int(stored["seq"])
            self._prune_deltas()
            self._write_label()

    def _note_pass_failure(self, final: bool, exc: BaseException) -> None:
        with self._lock:
            if final and not self._final_ok:
                self.status = "flush_failed"
            self._append_event(
                {
                    "kind": "error",
                    "message": str(exc),
                    "status": self.status,
                    "samples_written": self.n_samples,
                    "n_flushed": self.n_flushed,
                }
            )

    def _prune_deltas(self) -> None:
        kept: list[dict[str, Any]] = []
        for event in self.events_log:
            if str(event.get("kind") or "") == "delta" and int(event.get("end_sample") or 0) <= self.n_flushed:
                continue
            kept.append(event)
        self.events_log = kept

    def _maybe_autostart(self, *, final: bool) -> None:
        with self._lock:
            self._refresh_cap()
            if self._cap_latched or not self.reasoning_auto or self._run_in_flight:
                return
            if self._start_failed and not self._commit_pending_start:
                return
            if not self._ready_unlocked(allow_partial=final):
                return
            self._commit_pending_start = False
        self._start_reasoning(auto=True, allow_partial=final)

    def _ready_unlocked(self, *, allow_partial: bool) -> bool:
        from reasoning.run_scope import live_run_ready

        return live_run_ready(
            covered_ranges=self._covered,
            sampling_rate=self.fs,
            last_run_end_sample=self.last_run_end_sample,
            reasoning_running=False,
            analysed_end=self.analysed_end,
            failed_ranges=self._failed,
            allow_partial=allow_partial,
            window_seconds=self.window_seconds,
        )

    def _start_reasoning(self, *, auto: bool, allow_partial: bool) -> dict[str, Any]:
        with self._lock:
            self._refresh_cap()
            if self._run_in_flight:
                if auto:
                    return self._state_unlocked()
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Live reasoning is not ready: the analysed stretch still has gaps or the previous run is too recent",
                )
            if self._cap_latched or self.scheduler.cap_reached():
                self._cap_latched = True
                if auto:
                    return self._state_unlocked()
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Live reasoning token cap is reached")
            if not self._ready_unlocked(allow_partial=allow_partial):
                if auto:
                    return self._state_unlocked()
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Live reasoning is not ready: the analysed stretch still has gaps or the previous run is too recent",
                )
            self._run_in_flight = True
            self._awaiting_lock = True
            self._inflight_run_id = None
            self._inflight_end = int(self.analysed_end)
            self._commit_pending_start = False
            self.reasoning_starts += 1
            window = window_payload(
                0 if self.last_run_end_sample is None else int(self.last_run_end_sample),
                int(self.analysed_end),
                max(self.n_samples, int(self.analysed_end)),
                self.fs,
            )
        try:
            result = self.scheduler.request(window)
        except HTTPException as exc:
            with self._lock:
                self._run_in_flight = False
                self._awaiting_lock = False
                self.reasoning_starts = max(0, self.reasoning_starts - 1)
                if exc.status_code == status.HTTP_409_CONFLICT:
                    self._deferred = True
                else:
                    self._start_failed = True
                    self._append_event({"kind": "error", "message": str(exc.detail), "status": self.status})
            if auto and exc.status_code == status.HTTP_409_CONFLICT:
                return self.public_state()
            if auto:
                return self.public_state()
            raise
        if not isinstance(result, dict):
            result = {}
        with self._lock:
            if not self._run_in_flight:
                state = self._state_unlocked()
                state["reasoning"] = result
                return state
            self._awaiting_lock = False
            if result.get("paused") == "token_cap":
                self._cap_latched = True
                self._run_in_flight = False
                self.reasoning_starts = max(0, self.reasoning_starts - 1)
                return self._state_unlocked()
            run_id = str(result.get("id") or "")
            run_status = str(result.get("status") or "")
            if run_id and run_status not in {"completed", "failed", "stopped"}:
                self._inflight_run_id = run_id
                self.last_reasoning_run_id = run_id
                self._append_event(self._reasoning_event(run_status or "running", run_id))
                state = self._state_unlocked()
                state["reasoning"] = result
                return state
            self._run_in_flight = False
            if run_id:
                self.last_reasoning_run_id = run_id
            if run_status == "stopped":
                self.reasoning_auto = False
                self._start_failed = False
            elif run_status == "failed":
                self._start_failed = True
            else:
                self.last_run_end_sample = int(self._inflight_end)
                self._start_failed = False
            self._refresh_cap()
            self._append_event(self._reasoning_event(run_status or "completed", run_id))
            state = self._state_unlocked()
            state["reasoning"] = result
            return state

    def _reasoning_event(self, status_text: str, run_id: str) -> dict[str, Any]:
        return {
            "kind": "reasoning",
            "status": status_text,
            "run_id": run_id,
            "reasoning_auto": self.reasoning_auto,
            "reasoning_paused": self._paused_unlocked(),
            "tokens_used": self.scheduler.tokens_used,
            "last_run_end_sample": self.last_run_end_sample,
        }

    def _paused_unlocked(self) -> str | None:
        self._refresh_cap()
        if self._cap_latched:
            return "token_cap"
        if not self.reasoning_auto:
            return "off"
        return None

    def _state_unlocked(self) -> dict[str, Any]:
        from reasoning.run_scope import ranges_payload

        return {
            "id": self.id,
            "signal_id": self.signal_id,
            "status": self.status,
            "source": self.source_kind,
            "samples_written": self.n_samples,
            "n_flushed": self.n_flushed,
            "flushed_seq": self.flushed_seq,
            "analysed_end": self.analysed_end,
            "sampling_rate": self.fs,
            "channels": list(self.channels),
            "speed": self.speed,
            "chunk_seconds": self.chunk_seconds,
            "window_seconds": self.window_seconds,
            "reasoning_interval_seconds": self.window_seconds,
            "window": self.last_window,
            "ranking": [dict(item) for item in self.last_ranking],
            "timeline": self.last_timeline,
            "event_markers": self._visible_markers(),
            "tokens_used": self.scheduler.tokens_used,
            "token_cap": self.scheduler.token_cap,
            "reasoning_auto": self.reasoning_auto,
            "reasoning_paused": self._paused_unlocked(),
            "plot_mode": self.plot_mode,
            "append_only": True,
            "seq": int(self.events_log[-1]["seq"]) if self.events_log else 0,
            "source_signal_id": self.source_signal_id,
            "content_identity": self.content_identity,
            "covered_ranges": ranges_payload(self._covered),
            "failed_windows": [
                {"start_sample": int(start), "end_sample": int(end)} for start, end in self._failed
            ],
            "last_run_end_sample": self.last_run_end_sample,
            "last_reasoning_run_id": self.last_reasoning_run_id,
            "run_ready": self.run_ready(),
        }

    def _append_event(self, payload: dict[str, Any]) -> dict[str, Any]:
        event = dict(payload)
        event["id"] = self.id
        event["signal_id"] = self.signal_id
        event["seq"] = self._next_seq
        self._next_seq += 1
        self.events_log.append(event)
        return event

    def _seal(self, *, join_source: bool, terminal: str) -> dict[str, Any]:
        with self._lock:
            if self._closed.is_set():
                return self._state_unlocked()
            if self._final_ok:
                return self._state_unlocked()
            if not self._sealed:
                self._sealed = True
                self._terminal = terminal
            if self.status in {"running", "flush_failed"}:
                self.status = "stopping"
        if join_source:
            source = self._source
            if source is not None and hasattr(source, "stop"):
                source.stop()
        self._wake.set()
        self._wait_settled()
        return self.public_state()

    def _wait_settled(self, timeout: float = 120.0) -> bool:
        deadline = time.monotonic() + float(timeout)
        while time.monotonic() < deadline:
            with self._lock:
                if self._final_ok or self.status == "flush_failed":
                    return True
            self._wake.set()
            time.sleep(0.01)
        return False

    def _write_initial(self) -> None:
        import numpy as np

        self.directory.mkdir(parents=True, exist_ok=True)
        empty = np.zeros((len(self.channels), 0), dtype=np.float32)
        self._save_array(empty)
        self._write_label()

    def _save_array(self, array: np.ndarray) -> None:
        import numpy as np

        data = np.asarray(array, dtype=np.float32)
        write_atomic(self.npy_path, lambda handle: np.save(handle, data))

    def _write_label(self) -> None:
        payload = {
            "dataset": LIVE_DATASET,
            "record_id": self.id,
            "fs": self.fs,
            "n_samples": self.n_flushed,
            "channels": list(self.channels),
            "append_only": True,
            "content_identity": self.content_identity,
            "diagnoses": [],
            "delineation": {},
            "regions": self.regions,
            "events": self.events,
            "territories": self.territories,
            "source_signal_id": self.source_signal_id,
        }
        write_text_atomic(self.label_path, json.dumps(payload, indent=2) + "\n")


def _diagnosis_names(graph: Path | None) -> list[str]:
    if graph is None or not graph.is_file():
        return []
    from symptom_detection.graph_loading import load_graphml

    loaded = load_graphml(graph)
    return [
        str(node)
        for node, data in loaded.nodes(data=True)
        if isinstance(data, dict) and str(data.get("type") or "") == "Diagnosis"
    ]


def _rank_slots(
    rules_payload: dict[str, Any],
    window_peaks: list[int],
    diagnosis_names: list[str],
) -> list[dict[str, Any]]:
    from reasoning.diagnosis_ranking import apply_math_ranking

    visualization = rules_payload.get("visualization") if isinstance(rules_payload, dict) else []
    return apply_math_ranking(visualization or [], window_peaks, diagnosis_names)


def _combine_slot_snapshots():
    from reasoning.diagnosis_timeline import combine_slot_snapshots

    return combine_slot_snapshots


def _default_reasoning_runner(request: dict[str, Any]) -> dict[str, Any]:
    """Production runner. Tests inject their own and never reach this."""
    from app.cache_resolve import scope_delineation_key
    from app.mapping_service import artifact_for_signal
    from app.reasoning_service import start_click_time_reasoning_run
    from reasoning.run_scope import (
        delineation_stamp_from_cache,
        rule_cache_stamp_from_entry,
        snapshot_run_scope,
    )

    session_id = str(request.get("signal_id") or "")
    name = session_id.split("/")[-1]
    session = get_live_session(name)
    if not session.graph_path:
        return {"tokens": 0}
    previous = str(request.get("previous_run_id") or session.last_reasoning_run_id or "")
    cache = session._cache()
    entry = None
    if session.graph_path:
        try:
            from symptom_detection.rule_cache import get_rule_cache

            entry = get_rule_cache(
                session.signal_id,
                session.graph_path,
                0.0,
                cache,
                session._strategy_name(),
                patient_id=session.patient_id,
                append_only=True,
            )
        except Exception:
            entry = None
    scope = snapshot_run_scope(
        covered_ranges=request.get("covered_ranges") or session.covered_ranges,
        delineation_stamp=delineation_stamp_from_cache(
            cache,
            signal_id=session.signal_id,
            strategy=session._strategy_name(),
            delineation_key=scope_delineation_key(session.signal_id, session._strategy_name(), cache),
        ),
        rule_cache_stamp=rule_cache_stamp_from_entry(entry),
        sampling_rate=session.fs,
        previous_run_id=previous,
    )
    if request.get("failed_ranges"):
        scope["failed_ranges"] = list(request.get("failed_ranges") or [])
    if request.get("new_range"):
        scope["new_range"] = dict(request.get("new_range") or {})
    started = start_click_time_reasoning_run(
        graph_path=session.graph_path,
        signal_id=session.signal_id,
        case=None,
        scope=scope,
        previous_run_id=previous,
        graph_root=session.graph_root,
        signal_root=session.signal_root,
        uploaded_root=session.uploaded_root,
        delineation_strategy=session.strategy or None,
        session_key=session.id,
        cost_limit_usd=request.get("cost_limit_usd", session.cost_limit_usd),
        mapping_bundle=artifact_for_signal(
            session.signal_id,
            patient_id=session.patient_id,
            graph_path=str(session.graph_path or ""),
            source_signal_id=str(session.source_signal_id or ""),
        ),
    )
    result = started if isinstance(started, dict) else {}
    log = result.get("log") if isinstance(result, dict) else None
    tokens = 0
    if isinstance(log, dict):
        usage = log.get("usage")
        if isinstance(usage, dict):
            tokens = int(usage.get("total_tokens") or 0)
        elif log.get("total_tokens") is not None:
            tokens = int(log["total_tokens"])
    return {"tokens": tokens, "id": result.get("id"), "status": result.get("status") or "running"}


def _markers_from_raw(raw: dict[str, Any]) -> dict[str, Any]:
    parsed = parse_signal_labels(raw)
    return {
        "regions": parsed.get("regions") or [],
        "events": parsed.get("events") or [],
        "territories": parsed.get("territories") or [],
    }


def _load_source_recording(signal_id: str, signal_root: Path, uploaded_root: Path) -> tuple[Any, int, list[str], dict[str, Any]]:
    import numpy as np

    record = find_record(signal_id, signal_root, uploaded_root)
    raw = json.loads(record.json_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Recording label is not an object")
    fs, channels = recording_from_mapping(raw, record.json_path.name)
    array = np.asarray(np.load(record.npy_path), dtype=np.float32)
    if array.ndim != 2:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Recording is not a 2-D matrix")
    if array.shape[0] != len(channels) and array.shape[1] == len(channels):
        array = array.T
    if array.shape[0] != len(channels):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Recording channel count does not match its label",
        )
    return array, fs, channels, raw


def start_replay_session(
    record: str,
    *,
    signal_root: Path,
    uploaded_root: Path,
    graph_root: Path | None = None,
    speed: float = DEFAULT_SPEED,
    chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
    reasoning_interval_seconds: float = DEFAULT_REASONING_INTERVAL_SECONDS,
    token_cap: int | None = DEFAULT_TOKEN_CAP,
    plot_mode: str = DEFAULT_PLOT_MODE,
    graph_path: str | None = None,
    strategy: str | None = None,
    patient_id: str = "",
    beat_fn: BeatFn | None = None,
    evaluate_fn: EvaluateFn | None = None,
    reasoning_runner: ReasoningRunner | None = None,
    clock: LiveClock | None = None,
    autostart: bool = True,
    root: Path | None = None,
    reasoning_auto: bool = True,
    plot_interval_seconds: float | None = None,
) -> LiveSession:
    signal_id = resolve_record_id(record)
    recording, fs, channels, raw = _load_source_recording(signal_id, signal_root, uploaded_root)
    markers = _markers_from_raw(raw)
    buffer = root or live_root()
    session = LiveSession(
        _new_id(),
        buffer,
        sampling_rate=fs,
        channels=channels,
        source_kind="replay",
        markers=markers,
        source_signal_id=signal_id,
        speed=speed,
        chunk_seconds=chunk_seconds,
        window_seconds=window_seconds,
        reasoning_interval_seconds=reasoning_interval_seconds,
        token_cap=token_cap,
        plot_mode=plot_mode,
        graph_path=graph_path,
        strategy=strategy,
        patient_id=patient_id,
        signal_root=signal_root,
        uploaded_root=buffer.parent,
        graph_root=graph_root,
        beat_fn=beat_fn,
        evaluate_fn=evaluate_fn,
        reasoning_runner=reasoning_runner,
        reasoning_auto=reasoning_auto,
        plot_interval_seconds=plot_interval_seconds,
    )
    source = ReplaySource(
        recording,
        fs,
        chunk_seconds,
        speed,
        session.ingest,
        clock=clock,
        on_exhausted=session.seal_from_source,
    )
    session.attach_source(source)
    _register(session)
    if autostart:
        session.start()
    return session


def start_device_session(
    *,
    sampling_rate: int,
    channels: list[str],
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
    reasoning_interval_seconds: float = DEFAULT_REASONING_INTERVAL_SECONDS,
    token_cap: int | None = DEFAULT_TOKEN_CAP,
    plot_mode: str = DEFAULT_PLOT_MODE,
    graph_path: str | None = None,
    strategy: str | None = None,
    patient_id: str = "",
    chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
    beat_fn: BeatFn | None = None,
    evaluate_fn: EvaluateFn | None = None,
    reasoning_runner: ReasoningRunner | None = None,
    signal_root: Path | None = None,
    uploaded_root: Path | None = None,
    graph_root: Path | None = None,
    root: Path | None = None,
    markers: dict[str, Any] | None = None,
    reasoning_auto: bool = True,
    plot_interval_seconds: float | None = None,
) -> LiveSession:
    if sampling_rate <= 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="fs must be positive")
    if not channels:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="channels are required")
    buffer_root = root or live_root()
    catalog_root = uploaded_root if root is None else buffer_root.parent
    session = LiveSession(
        _new_id(),
        buffer_root,
        sampling_rate=int(sampling_rate),
        channels=list(channels),
        source_kind="device",
        markers=markers,
        speed=1.0,
        chunk_seconds=chunk_seconds,
        window_seconds=window_seconds,
        reasoning_interval_seconds=reasoning_interval_seconds,
        token_cap=token_cap,
        plot_mode=plot_mode,
        graph_path=graph_path,
        strategy=strategy,
        patient_id=patient_id,
        signal_root=signal_root or catalog_root,
        uploaded_root=catalog_root,
        graph_root=graph_root,
        beat_fn=beat_fn,
        evaluate_fn=evaluate_fn,
        reasoning_runner=reasoning_runner,
        reasoning_auto=reasoning_auto,
        plot_interval_seconds=plot_interval_seconds,
    )
    session.attach_source(DeviceSource(session.ingest))
    _register(session)
    return session


async def iter_live_events(session_id: str, since: int = 0):
    """Server-sent events. ``since`` is the last ``seq`` the client already applied."""
    session = get_live_session(session_id)

    def pull(cursor: int) -> tuple[dict[str, Any] | None, bool]:
        with session._lock:
            payload = None
            for event in session.events_log:
                if int(event.get("seq") or 0) > cursor:
                    payload = event
                    break
            finished = session.status in {"stopped", "finished"} and payload is None
        return payload, finished

    async for chunk in iter_sse_log(since, pull):
        yield chunk


def events_since(session_id: str, since: int = 0) -> list[dict[str, Any]]:
    session = get_live_session(session_id)
    cursor = max(0, int(since))
    with session._lock:
        return [dict(item) for item in session.events_log if int(item.get("seq") or 0) > cursor]
