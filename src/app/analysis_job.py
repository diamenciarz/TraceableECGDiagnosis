"""Chunked whole-recording analysis with a RAM cache and async atomic flush.

Long-signal tools need delineation and rule snapshots for the whole recording.
``AnalysisJob`` walks slot-aligned chunks, starting at the selected window and
alternating outward, and reuses the existing window fill and slot materialize
paths. Results stay in the in-memory caches. A flusher writes them about every
30 s (plan decision, Stan) and once at job end, via temp file + rename.
"""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, Callable

from symptom_detection.analysis_window import (
    ANALYSIS_WINDOW_SECONDS,
    clamp_analysis_window,
    merge_ranges,
    samples_for_seconds,
    slot_bounds,
    slot_span_samples,
    slots_overlapping,
)
from symptom_detection.delineation_cache import (
    stamp_usable,
    get_cache,
    save_cache,
)
from symptom_detection.rule_cache import (
    delete_rule_cache,
    get_rule_cache,
    patient_values_key,
    run_key_from_graph_path,
    save_rule_cache,
    stored_stamp_differs,
)
from app import signal_service as signal_svc
from app.graph_service import validate_graph_path
from app.signal_sources import source_for
from symptom_detection.delineation_runtime import resolve_strategy_name
from symptom_detection.signal_eval import (
    append_only_cache_kwargs,
    fill_delineation,
    get_delineator,
    load_signal,
    materialize_slots,
    peaks_from_valid_snapshots,
    recording_sample_count,
    resolve_signal_path,
    rule_patient,
    scripts_hash_for_graph,
    slot_is_cached,
)


def _strategy_name(requested: str | None) -> str:
    """Empty request is the default. An explicit name is the cache key.

    ``neurokit`` and ``ground_truth`` resolve to their canonical strategies.
    Any other explicit name is kept so the job caches under the strategy it
    was started with. ``get_delineator`` still rejects an unknown name when
    it builds the engine.
    """
    text = str(requested or "").strip()
    if not text or text in {"neurokit", "ground_truth"}:
        return resolve_strategy_name(text or None)
    return text


# Measured with scripts/measure_chunk_size.py on uploaded:staff_iii/001a
# (5 min, 1000 Hz, 12-lead). Knee: wall time per recorded second flattened at
# three slot spans while peak RSS was still close to the one-slot baseline.
# See that script's table (copied into the PR).
ANALYSIS_CHUNK_SECONDS = 3 * ANALYSIS_WINDOW_SECONDS

# Plan decision (Stan): flush RAM caches to disk about every 30 s while the job runs.
ANALYSIS_FLUSH_INTERVAL_SECONDS = 30.0

_LOCK = threading.Lock()
_JOBS: dict[str, "AnalysisJob"] = {}
_AUTO_START = True


def set_auto_start(enabled: bool) -> None:
    """Allow tests to keep evaluate from spawning a background job."""
    global _AUTO_START
    _AUTO_START = bool(enabled)


def clear_jobs() -> None:
    with _LOCK:
        jobs = list(_JOBS.values())
        _JOBS.clear()
    for job in jobs:
        job.stop()


def drop_job(signal_id: str) -> None:
    with _LOCK:
        job = _JOBS.pop(str(signal_id), None)
    if job is not None:
        job.stop()


def chunk_sample_count(sampling_rate: int) -> int:
    """Samples in one analysis chunk: a whole number of slot spans."""
    span = slot_span_samples(sampling_rate)
    wanted = samples_for_seconds(ANALYSIS_CHUNK_SECONDS, sampling_rate)
    slots = max(1, int(round(wanted / span))) if span else 1
    return slots * span


def analysis_chunk_ranges(
    n_samples: int,
    chunk_samples: int,
    window_start: int,
    window_end: int,
    slot_span: int,
) -> list[tuple[int, int]]:
    """Partition ``[0, n_samples)`` into slot-aligned chunks, selected window first.

    Order is the aligned window chunk, then the next chunk after it, then the
    next chunk before it, and so on until the recording is covered exactly once.
    """
    n_samples = int(n_samples)
    chunk_samples = int(chunk_samples)
    span = max(1, int(slot_span))
    if n_samples <= 0 or chunk_samples <= 0:
        return []
    start = max(0, min(int(window_start), n_samples))
    stop = max(start, min(int(window_end) if window_end else start, n_samples))
    first_start = (start // span) * span
    if first_start >= n_samples:
        first_start = max(0, ((n_samples - 1) // span) * span)
    window_end_aligned = min(n_samples, ((max(stop - 1, first_start) // span) + 1) * span)
    first_end = min(n_samples, max(first_start + chunk_samples, window_end_aligned))
    if first_end <= first_start:
        return []

    after: list[tuple[int, int]] = []
    cursor = first_end
    while cursor < n_samples:
        nxt = min(n_samples, cursor + chunk_samples)
        after.append((cursor, nxt))
        cursor = nxt

    before: list[tuple[int, int]] = []
    cursor = first_start
    while cursor > 0:
        prev = max(0, cursor - chunk_samples)
        before.append((prev, cursor))
        cursor = prev

    ordered: list[tuple[int, int]] = [(first_start, first_end)]
    index = 0
    while index < len(after) or index < len(before):
        if index < len(after):
            ordered.append(after[index])
        if index < len(before):
            ordered.append(before[index])
        index += 1
    return [(lo, hi) for lo, hi in ordered if hi > lo]


class AnalysisJob:
    def __init__(
        self,
        signal_id: str,
        strategy: str | None,
        graph_relative_path: str,
        patient_values: dict[str, Any] | None,
        start_window: tuple[int | None, int | None],
        *,
        graph_root: Path,
        signal_root: Path,
        uploaded_root: Path,
        default_sampling_rate: int | None = None,
        flush_interval: float | None = None,
        chunk_samples: int | None = None,
        on_chunk: Callable[[int, int], None] | None = None,
    ) -> None:
        self.signal_id = str(signal_id)
        self.strategy = strategy
        self.graph_relative_path = str(graph_relative_path)
        self.patient_values = patient_values
        self.window_start_sample = start_window[0]
        self.window_end_sample = start_window[1]
        self.graph_root = Path(graph_root)
        self.signal_root = Path(signal_root)
        self.uploaded_root = Path(uploaded_root)
        self.default_sampling_rate = default_sampling_rate
        self.flush_interval = (
            ANALYSIS_FLUSH_INTERVAL_SECONDS if flush_interval is None else float(flush_interval)
        )
        self._chunk_samples_override = chunk_samples
        self._on_chunk = on_chunk
        self.covered_ranges: list[tuple[int, int]] = []
        self.done = False
        self.error: str | None = None
        self._stop = threading.Event()
        self._flush_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._cache: Any = None
        self._rule_entry: Any = None
        self._selected_strategy = ""
        self._run_key = ""
        self._n_samples = 0
        self._fs = 0
        self._delineator: Any = None
        self._input_snapshot = None

    def status(self) -> dict[str, Any]:
        with self._flush_lock:
            ranges = list(self.covered_ranges)
            done = bool(self.done)
            error = self.error
        payload: dict[str, Any] = {
            "signal_id": self.signal_id,
            "covered_ranges": signal_svc.cached_rule_ranges_payload(ranges),
            "done": done,
        }
        if error:
            payload["error"] = error
        return payload

    def stop(self) -> None:
        self._stop.set()

    def start(self, *, synchronous: bool = False) -> None:
        if synchronous:
            self.run()
            return
        thread = threading.Thread(target=self.run, name=f"analysis-{self.signal_id}", daemon=True)
        self._thread = thread
        thread.start()

    def run(self) -> None:
        from symptom_detection.cache_input_versions import bound_job, unregister_job

        try:
            with bound_job(self._input_snapshot):
                self._run_chunks()
        except Exception as exc:
            self.error = str(exc)
            self._stop.set()
            try:
                self._flush()
            except Exception:
                pass
            self._mark_done()
        finally:
            unregister_job(snapshot=self._input_snapshot)

    def _run_chunks(self) -> None:
        try:
            if not self._prepare():
                return
            if self._is_complete():
                self._mark_done()
                if self._on_chunk is not None:
                    for start, end in list(self.covered_ranges):
                        if int(end) > int(start):
                            self._on_chunk(int(start), int(end))
                return
            self._delineator, self._selected_strategy = get_delineator(self.strategy)
            flusher: threading.Thread | None = None
            if self.flush_interval > 0:
                flusher = threading.Thread(
                    target=self._flush_loop,
                    name=f"analysis-flush-{self.signal_id}",
                    daemon=True,
                )
                flusher.start()
            try:
                chunk_samples = (
                    int(self._chunk_samples_override)
                    if self._chunk_samples_override
                    else chunk_sample_count(self._fs)
                )
                window_start, window_end = clamp_analysis_window(
                    self.window_start_sample,
                    self.window_end_sample,
                    self._n_samples,
                    self._fs,
                )
                for start, end in analysis_chunk_ranges(
                    self._n_samples,
                    chunk_samples,
                    window_start,
                    window_end,
                    slot_span_samples(self._fs),
                ):
                    if self._stop.is_set():
                        break
                    self._analyze_chunk(start, end)
            finally:
                self._stop.set()
                if flusher is not None:
                    flusher.join()
                self._flush()
                self._mark_done()
        except Exception as exc:
            self.error = str(exc)
            self._stop.set()
            try:
                self._flush()
            except Exception:
                pass
            self._mark_done()

    def _prepare(self) -> bool:
        import numpy as np

        loaded = load_signal(
            signal_id=self.signal_id,
            signal_root=self.signal_root,
            uploaded_root=self.uploaded_root,
            default_sampling_rate=self.default_sampling_rate,
        )
        full_channels = {lead: np.asarray(values) for lead, values in loaded.signal.items()}
        n_samples = recording_sample_count(full_channels)
        fs = int(loaded.sampling_rate)
        selected_strategy = _strategy_name(self.strategy)
        graph_path = validate_graph_path(self.graph_relative_path, self.graph_root)
        source_mtime = 0.0
        source_path: Path | None = None
        try:
            _kind, source_path = resolve_signal_path(
                self.signal_id, self.signal_root, self.uploaded_root
            )
            source_mtime = float(source_path.stat().st_mtime)
        except Exception:
            source_mtime = 0.0
            source_path = None
        stamp = append_only_cache_kwargs(source_path, fs)
        cache = get_cache(
            loaded.signal_id,
            selected_strategy,
            source_mtime=source_mtime,
            n_samples=n_samples,
            source_for=source_for,
            **stamp,
        )
        graph_mtime = 0.0
        try:
            graph_mtime = float(graph_path.stat().st_mtime)
        except OSError:
            graph_mtime = 0.0
        owner_id, subject = rule_patient(
            loaded.signal_id,
            self.graph_relative_path,
            self.signal_root,
            self.uploaded_root,
            self.patient_values,
        )
        values_key = patient_values_key(subject)
        scripts_hash = scripts_hash_for_graph(graph_path)
        if stored_stamp_differs(
            loaded.signal_id,
            self.graph_relative_path,
            owner_id,
            graph_mtime,
            scripts_hash,
        ):
            delete_rule_cache(loaded.signal_id, self.graph_relative_path, owner_id)
        rule_entry = get_rule_cache(
            loaded.signal_id,
            self.graph_relative_path,
            graph_mtime,
            cache,
            selected_strategy,
            scripts_hash=scripts_hash,
            patient_id=owner_id,
            patient_values_key=values_key,
            append_only=bool(stamp["append_only"]),
        )
        if not rule_entry.persist:
            delete_rule_cache(loaded.signal_id, self.graph_relative_path, owner_id)
            rule_entry = get_rule_cache(
                loaded.signal_id,
                self.graph_relative_path,
                graph_mtime,
                cache,
                selected_strategy,
                scripts_hash=scripts_hash,
                patient_id=owner_id,
                patient_values_key=values_key,
                append_only=bool(stamp["append_only"]),
            )
        self._loaded = loaded
        self._full_channels = full_channels
        self._n_samples = n_samples
        self._fs = fs
        self._selected_strategy = selected_strategy
        self._source_mtime = source_mtime
        self._source_path = source_path
        self._graph_path = graph_path
        self._graph_mtime = graph_mtime
        self._owner_id = owner_id
        self._subject = subject
        self._stamp = stamp
        self._scripts_hash = scripts_hash
        self._cache = cache
        self._rule_entry = rule_entry
        self._run_key = run_key_from_graph_path(self.graph_relative_path)
        with self._flush_lock:
            self.covered_ranges = list(cache.covered_ranges)
        return True

    def _is_complete(self) -> bool:
        cache = self._cache
        entry = self._rule_entry
        if cache is None or entry is None:
            return False
        if not stamp_usable(
            cache,
            float(self._source_mtime),
            int(self._n_samples),
            bool(self._stamp.get("append_only")),
        ):
            return False
        if stored_stamp_differs(
            self.signal_id,
            self.graph_relative_path,
            self._owner_id,
            float(self._graph_mtime),
            str(self._scripts_hash or ""),
        ):
            return False
        if cache.uncovered(0, self._n_samples):
            return False
        for slot in slots_overlapping(0, self._n_samples, self._n_samples, self._fs):
            start, end = slot_bounds(slot, self._n_samples, self._fs)
            snap = entry.store.lookup(slot)
            if not slot_is_cached(snap, end):
                return False
        return True

    def _analyze_chunk(self, start: int, end: int) -> None:
        from app.patient_assignment_cache import cached_patient_quote_lookup

        delineator = self._delineator
        selected_strategy = self._selected_strategy
        fill_delineation(
            cache=self._cache,
            delineator=delineator,
            selected_strategy=selected_strategy,
            loaded_signal=self._loaded,
            full_channels=self._full_channels,
            start=start,
            end=end,
            n_samples=self._n_samples,
            fs=self._fs,
            source_path=self._source_path,
            signal_id=self.signal_id,
            persist=False,
        )
        slot_indexes = slots_overlapping(start, end, self._n_samples, self._fs)
        quote_lookup = cached_patient_quote_lookup(
            self.graph_relative_path,
            self._owner_id,
            self.signal_id,
        )
        snaps, _stored_new, _cached = materialize_slots(
            slot_indexes=slot_indexes,
            n_samples=self._n_samples,
            fs=self._fs,
            full_channels=self._full_channels,
            cache=self._cache,
            delineator=delineator,
            loaded_signal=self._loaded,
            graph_path=self._graph_path,
            subject=self._subject,
            patient_quote_lookup=quote_lookup,
            rule_store=self._rule_entry.store,
            kb_stale=False,
        )
        remembered = peaks_from_valid_snapshots(snaps)
        self._rule_entry.remember_peaks(remembered)
        from symptom_detection.delineation_cache import disk_path as delineation_disk_path

        self._rule_entry.delineation_path = str(
            delineation_disk_path(self.signal_id, selected_strategy, source_for=source_for)
        )
        self._rule_entry.source_mtime = float(self._source_mtime)
        self._rule_entry.n_samples = int(self._n_samples)
        with self._flush_lock:
            self.covered_ranges = merge_ranges([*self.covered_ranges, (int(start), int(end))])
        if self._on_chunk is not None:
            self._on_chunk(int(start), int(end))

    def _flush_loop(self) -> None:
        while not self._stop.wait(self.flush_interval):
            self._flush()

    def _flush(self) -> None:
        from symptom_detection.cache_input_versions import bound_job

        with bound_job(self._input_snapshot):
            with self._flush_lock:
                cache = self._cache
                entry = self._rule_entry
                strategy = self._selected_strategy
                run_key = self._run_key
            if cache is not None and strategy:
                save_cache(self.signal_id, strategy, cache, source_for=source_for)
            if entry is not None and run_key:
                save_rule_cache(self.signal_id, run_key, entry)

    def _mark_done(self) -> None:
        with self._flush_lock:
            if self._cache is not None:
                self.covered_ranges = list(self._cache.covered_ranges)
            self.done = True


def start_analysis_job(
    *,
    signal_id: str,
    graph_relative_path: str,
    graph_root: Path,
    signal_root: Path,
    uploaded_root: Path,
    delineation_strategy: str | None = None,
    patient_values: dict[str, Any] | None = None,
    window_start_sample: int | None = None,
    window_end_sample: int | None = None,
    default_sampling_rate: int | None = None,
    flush_interval: float | None = None,
    chunk_samples: int | None = None,
    on_chunk: Callable[[int, int], None] | None = None,
    synchronous: bool = False,
) -> AnalysisJob:
    """Start (or reuse) the whole-recording job for ``signal_id``."""
    with _LOCK:
        existing = _JOBS.get(str(signal_id))
        if existing is not None and not existing.done:
            return existing
        job = AnalysisJob(
            signal_id,
            delineation_strategy,
            graph_relative_path,
            patient_values,
            (window_start_sample, window_end_sample),
            graph_root=graph_root,
            signal_root=signal_root,
            uploaded_root=uploaded_root,
            default_sampling_rate=default_sampling_rate,
            flush_interval=flush_interval,
            chunk_samples=chunk_samples,
            on_chunk=on_chunk,
        )
        _JOBS[str(signal_id)] = job
    from symptom_detection.cache_input_versions import record_job
    from symptom_detection.rule_cache import CACHE_INPUTS as RULE_INPUTS

    job._input_snapshot = record_job(
        kind="analysis",
        run_id=f"analysis:{job.signal_id}",
        graph_path=job.graph_relative_path,
        signal_id=job.signal_id,
        cache_inputs=RULE_INPUTS,
    )
    job.start(synchronous=synchronous)
    return job


def maybe_start_from_evaluate(
    *,
    signal_id: str,
    graph_relative_path: str,
    graph_root: Path,
    signal_root: Path,
    uploaded_root: Path,
    delineation_strategy: str | None,
    patient_values: dict[str, Any] | None,
    window_start_sample: int | None,
    window_end_sample: int | None,
    default_sampling_rate: int | None,
    kb_stale: bool,
) -> AnalysisJob | None:
    if not _AUTO_START or kb_stale:
        return None
    return start_analysis_job(
        signal_id=signal_id,
        graph_relative_path=graph_relative_path,
        graph_root=graph_root,
        signal_root=signal_root,
        uploaded_root=uploaded_root,
        delineation_strategy=delineation_strategy,
        patient_values=patient_values,
        window_start_sample=window_start_sample,
        window_end_sample=window_end_sample,
        default_sampling_rate=default_sampling_rate,
        synchronous=False,
    )


def analysis_status(
    signal_id: str,
    graph_relative_path: str | None,
    delineation_strategy: str | None,
    graph_root: Path,
    signal_root: Path,
    uploaded_root: Path,
) -> dict[str, Any]:
    """Progress for U1a / U7: covered ranges and whether the job is finished."""
    with _LOCK:
        job = _JOBS.get(str(signal_id))
    if job is not None:
        return job.status()
    loaded = load_signal(
        signal_id=signal_id,
        signal_root=signal_root,
        uploaded_root=uploaded_root,
    )
    import numpy as np

    full_channels = {lead: np.asarray(values) for lead, values in loaded.signal.items()}
    n_samples = recording_sample_count(full_channels)
    fs = int(loaded.sampling_rate)
    selected_strategy = _strategy_name(delineation_strategy)
    source_mtime = 0.0
    source_path: Path | None = None
    try:
        _kind, source_path = resolve_signal_path(signal_id, signal_root, uploaded_root)
        source_mtime = float(source_path.stat().st_mtime)
    except Exception:
        source_mtime = 0.0
        source_path = None
    stamp = append_only_cache_kwargs(source_path, fs)
    cache = get_cache(
        loaded.signal_id,
        selected_strategy,
        source_mtime=source_mtime,
        n_samples=n_samples,
        source_for=source_for,
        **stamp,
    )
    ranges = list(cache.covered_ranges)
    done = not cache.uncovered(0, n_samples)
    if graph_relative_path:
        graph_path = validate_graph_path(graph_relative_path, graph_root)
        graph_mtime = 0.0
        try:
            graph_mtime = float(graph_path.stat().st_mtime)
        except OSError:
            graph_mtime = 0.0
        owner_id, subject = rule_patient(
            loaded.signal_id,
            graph_relative_path,
            signal_root,
            uploaded_root,
            None,
        )
        scripts_hash = scripts_hash_for_graph(graph_path)
        entry = get_rule_cache(
            loaded.signal_id,
            graph_relative_path,
            graph_mtime,
            cache,
            selected_strategy,
            scripts_hash=scripts_hash,
            patient_id=owner_id,
            patient_values_key=patient_values_key(subject),
            append_only=bool(stamp["append_only"]),
        )
        if stored_stamp_differs(
            loaded.signal_id,
            graph_relative_path,
            owner_id,
            graph_mtime,
            scripts_hash,
        ):
            done = False
        else:
            for slot in slots_overlapping(0, n_samples, n_samples, fs):
                start, end = slot_bounds(slot, n_samples, fs)
                if not slot_is_cached(entry.store.lookup(slot), end):
                    done = False
                    break
        ranges = list(entry.store.covered_ranges) or ranges
    return {
        "signal_id": str(signal_id),
        "covered_ranges": signal_svc.cached_rule_ranges_payload(ranges),
        "done": bool(done),
    }
