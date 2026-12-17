"""Append-only per-signal delineation cache in absolute sample indices.

Pickles live at ``data/generated/delineation_cache/<key-hash>.pkl``, keyed by
signal content hash and strategy (STA-277). The key, digest, and on-disk path
live here. Eval scripts call ``evaluation.delineation_cache`` load/save helpers,
which use this store. Rule snapshots stay in ``symptom_detection.rule_cache``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import pickle
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Tuple

from symptom_detection.analysis_window import merge_ranges, subtract_covered
from ecgpipeline.atomic_io import cache_write, read_bytes_locked, write_pickle_atomic
from ecgpipeline.content_hash import (
    NO_QRS_STATUS,
    cache_key_hash,
    delineation_key_hash,
    delineation_key_payload,
    expert_delineation_block,
    ground_truth_delineation_hash,
    GROUND_TRUTH_DELINEATORS,
    key_disk_path,
)
from ecgpipeline.paths import GENERATED_ROOT
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord

CACHE_DIR = GENERATED_ROOT / "delineation_cache"
CACHE_NAME = "delineation"
CACHE_INPUTS = frozenset({
    "signal_content",
    "delineation_strategy",
    "fiducial_order",
    "beat_policy",
    "identity_digest",
    "loading",
})
LEGACY_DIR_NAMES = ("delineation_cache",)
GROUND_TRUTH_STRATEGY = "ground_truth"


def loading_for_label(label_path: Any) -> str:
    """``ld1:`` digest of the label.json next to a recording; ``ld1:none`` when unreadable."""
    from delineation.signal_utils import signal_loading_fields
    from ecgpipeline.content_hash import LOADING_NONE, loading_digest

    if label_path is None:
        return LOADING_NONE
    return loading_digest(signal_loading_fields(Path(label_path)))


def delineation_inputs(
    signal_content: str,
    strategy: str,
    ground_truth_block: Any = None,
    identity_digest: str | None = None,
    *,
    loading: str,
) -> dict[str, str]:
    ident = identity_digest
    if ident is None:
        ident = identity_digest_for(strategy, None)
    gt_hash = (
        ground_truth_delineation_hash(ground_truth_block)
        if str(strategy or "") in GROUND_TRUTH_DELINEATORS
        else None
    )
    return delineation_key_payload(
        signal_content,
        strategy,
        loading=loading,
        ground_truth_hash=gt_hash,
        identity_digest=str(ident) if ident else None,
    )


def delineation_key(
    signal_content: str,
    strategy: str,
    ground_truth_block: Any = None,
    identity_digest: str | None = None,
    *,
    loading: str,
) -> str:
    inputs = delineation_inputs(signal_content, strategy, ground_truth_block, identity_digest, loading=loading)
    return delineation_key_hash(
        inputs["signal_content"],
        inputs["strategy"],
        inputs.get("ground_truth_hash"),
        inputs.get("identity_digest"),
        loading=inputs["loading"],
    )


def disk_path_for_key(key: str, *, cache_dir: Path | None = None) -> Path:
    digest = cache_key_hash({"delineation_key": str(key or "")})
    root = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    return key_disk_path(root, digest, ".pkl")


def load_payload(key: str, *, cache_dir: Path | None = None) -> dict[str, Any] | None:
    path = disk_path_for_key(key, cache_dir=cache_dir)
    if not path.is_file():
        return None
    try:
        payload = pickle.loads(read_bytes_locked(path))
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def save_payload(
    key: str,
    payload: dict[str, Any],
    *,
    cache_dir: Path | None = None,
    signal_id: str = "",
    inputs: dict[str, str] | None = None,
) -> dict[str, Any]:
    path = disk_path_for_key(key, cache_dir=cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = dict(payload)
    body["key"] = str(key or "")
    if inputs:
        body["inputs"] = dict(inputs)
    recording = str(signal_id or "").strip()
    if recording:
        body["signal_id"] = recording
    cache_write("delineation_cache", lambda: write_pickle_atomic(path, body))
    return body


def list_entry_paths(*, cache_dir: Path | None = None) -> list[Path]:
    root = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    if not root.is_dir():
        return []
    return sorted(path for path in root.glob("*.pkl") if path.is_file())


# Status returned when a non-flat window still has no detected R-peaks.
DELINEATION_MISSING_STATUS = "delineation missing for this window"
DELINEATION_OK_STATUS = "ok"


def delineation_is_non_evaluable(status: object) -> bool:
    """True for a missing delineation and for a lasting ``no_qrs`` stamp.

    ``no_qrs`` is not a scored empty finding. Callers that used to check only
    the missing string must use this so a no-QRS record is not treated as ok.
    """
    text = str(status or "").strip()
    return text in {DELINEATION_MISSING_STATUS, NO_QRS_STATUS}


def beat_r_peak_sample(beat: HeartbeatRecord) -> int | None:
    for lead in ("II", "V5", "V4", "V3", "V2", "I", "aVF"):
        feats = beat.leads.get(lead) or {}
        sample = _finite_int_sample(feats.get("R_peaks"))
        if sample is not None:
            return sample
    for feats in beat.leads.values():
        sample = _finite_int_sample(feats.get("R_peaks"))
        if sample is not None:
            return sample
    return None


def _finite_int_sample(value: object) -> int | None:
    try:
        sample = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return None
    return sample


def shift_heartbeat(beat: HeartbeatRecord, offset: int, beat_id: int | None = None) -> HeartbeatRecord:
    leads: Dict[str, Dict[str, int]] = {}
    for lead, feats in beat.leads.items():
        shifted: Dict[str, int] = {}
        for key, value in feats.items():
            sample = _finite_int_sample(value)
            if sample is None:
                continue
            shifted[str(key)] = sample + offset
        if shifted:
            leads[str(lead)] = shifted
    shifted_anchor = None
    if beat.anchor is not None:
        shifted_anchor = int(beat.anchor) + int(offset)
    return beat.replace(
        beat_id=int(beat.beat_id if beat_id is None else beat_id),
        boundary=BeatBoundary(int(beat.boundary.start) + offset, int(beat.boundary.end) + offset),
        leads=leads,
        **({} if shifted_anchor is None else {"anchor": shifted_anchor}),
    )


def _beat_slot_sample(beat: HeartbeatRecord) -> int | None:
    """Sample that places a beat in a window. The anchor wins when it is set."""
    if getattr(beat, "anchor", None) is not None:
        return int(beat.anchor)
    return beat_r_peak_sample(beat)


def _r_peak_in_range(beat: HeartbeatRecord, start: int, end: int) -> bool:
    sample = _beat_slot_sample(beat)
    if sample is None:
        center = int(round(beat.boundary.center()))
        return start <= center < end
    return start <= sample < end


def peaks_key(r_peaks: Iterable[int]) -> str:
    return ",".join(str(int(peak)) for peak in sorted(r_peaks))


@dataclass
class SignalDelineationCache:
    covered_ranges: List[Tuple[int, int]] = field(default_factory=list)
    beats: List[HeartbeatRecord] = field(default_factory=list)
    source_mtime: float = 0.0
    n_samples: int = 0
    used_strategy: str = ""
    stamped_strategy: str = ""
    gap_stamps: List[str] = field(default_factory=list)
    delineation_status: str = ""
    no_qrs_ranges: List[Tuple[int, int]] = field(default_factory=list)
    produced_fiducials: Tuple[str, ...] = ()
    lead_status: Dict[str, str] = field(default_factory=dict)
    beat_policy: str = ""
    fiducial_extras: Dict[str, Dict[str, int]] = field(default_factory=dict)
    identity_digest: str = ""
    inference_reason: str = ""

    def record_gap_stamp(self, stamp: str) -> None:
        """Keep every gap's stamp. The last gap must not replace the others."""
        text = str(stamp or "").strip()
        if text:
            self.gap_stamps.append(text)
        unique = {item for item in self.gap_stamps if item}
        self.stamped_strategy = next(iter(unique)) if len(unique) == 1 else ""

    def covers_no_qrs(self, start: int, end: int) -> bool:
        """True when ``[start, end)`` overlaps a span stamped ``no_qrs``."""
        lo = int(start)
        hi = int(end)
        for left, right in self.no_qrs_ranges:
            if max(int(left), lo) < min(int(right), hi):
                return True
        return False

    def note_no_qrs(self, start: int, end: int) -> None:
        """Remember that delineation looked and found no QRS in ``[start, end)``."""
        if int(end) <= int(start):
            return
        self.no_qrs_ranges = merge_ranges([*self.no_qrs_ranges, (int(start), int(end))])
        if not self.beats:
            self.delineation_status = NO_QRS_STATUS

    def absorb_segmentation(self, metadata: Dict[str, Any] | None) -> None:
        """Copy the lasting segmentation stamp off a cleaned signal."""
        meta = metadata if isinstance(metadata, dict) else {}
        produced = meta.get("produced_fiducials")
        if isinstance(produced, (list, tuple)) and produced:
            self.produced_fiducials = tuple(str(key) for key in produced)
        status_map = meta.get("lead_status")
        if isinstance(status_map, dict) and status_map:
            self.lead_status = {str(lead): str(value) for lead, value in status_map.items()}
        policy = str(meta.get("beat_policy") or "").strip()
        if policy:
            self.beat_policy = policy
        extras = meta.get("fiducial_extras")
        if isinstance(extras, dict):
            self.fiducial_extras = {
                str(lead): {str(key): int(count) for key, count in dict(row).items()}
                for lead, row in extras.items()
                if isinstance(row, dict)
            }
        if str(meta.get("delineation_status") or "").strip() == NO_QRS_STATUS:
            self.delineation_status = NO_QRS_STATUS

    def window_r_peaks(self, start: int, end: int) -> List[int]:
        peaks: List[int] = []
        for beat in self.beats:
            if not _r_peak_in_range(beat, start, end):
                continue
            peak = beat_r_peak_sample(beat)
            if peak is not None:
                peaks.append(int(peak))
        return sorted(peaks)

    def uncovered(self, start: int, end: int) -> List[Tuple[int, int]]:
        return subtract_covered((start, end), self.covered_ranges)

    def add_beats(self, beats: List[HeartbeatRecord], interior_start: int, interior_end: int) -> None:
        if interior_end <= interior_start:
            return
        kept = [beat for beat in beats if _r_peak_in_range(beat, interior_start, interior_end)]
        existing_peaks = {
            beat_r_peak_sample(beat)
            for beat in self.beats
            if beat_r_peak_sample(beat) is not None
        }
        for beat in kept:
            r_peak = beat_r_peak_sample(beat)
            if r_peak is not None and r_peak in existing_peaks:
                continue
            self.beats.append(beat)
            if r_peak is not None:
                existing_peaks.add(r_peak)
        if self.beats and self.delineation_status == NO_QRS_STATUS:
            self.delineation_status = ""
        self.beats.sort(key=lambda item: (item.boundary.start, beat_r_peak_sample(item) or 0))
        self.covered_ranges = merge_ranges([*self.covered_ranges, (interior_start, interior_end)])

    def select_window_beats(self, start: int, end: int) -> List[HeartbeatRecord]:
        window_len = int(end) - int(start)
        if window_len <= 0:
            return []

        selected = [beat for beat in self.beats if _r_peak_in_range(beat, start, end)]
        shifted: List[HeartbeatRecord] = []
        for index, beat in enumerate(selected):
            relative = shift_heartbeat(beat, -start, beat_id=index)
            clipped_leads: Dict[str, Dict[str, int]] = {}
            for lead, feats in relative.leads.items():
                kept = {
                    key: sample
                    for key, sample in feats.items()
                    if 0 <= int(sample) < window_len
                }
                if kept:
                    clipped_leads[str(lead)] = kept
            rel_start = max(0, relative.boundary.start)
            rel_end = max(rel_start + 1, min(window_len, relative.boundary.end))
            shifted.append(
                beat.replace(
                    beat_id=index,
                    boundary=BeatBoundary(rel_start, rel_end),
                    leads=clipped_leads,
                )
            )
        return shifted

    def owned_r_peaks(self, slot_start: int, slot_end: int) -> List[int]:
        """Anchors, or R peaks when the anchor is unset, in ``[slot_start, slot_end)``."""
        peaks: List[int] = []
        for beat in self.beats:
            if not _r_peak_in_range(beat, slot_start, slot_end):
                continue
            sample = _beat_slot_sample(beat)
            if sample is not None:
                peaks.append(int(sample))
        return peaks

    def select_owned_beats(
        self,
        slot_start: int,
        slot_end: int,
        measure_start: int,
        measure_end: int,
    ) -> List[HeartbeatRecord]:
        """Beats whose anchor is in the slot, measured on a padded slice.

        Fiducials may sit past the slot edge when they fall inside the measure
        slice. A beat whose R-peak is outside the slot is omitted, so the same
        heartbeat is not counted in two slots. Beat ids restart at 0.
        """
        measure_len = int(measure_end) - int(measure_start)
        if measure_len <= 0 or int(slot_end) <= int(slot_start):
            return []
        selected = [beat for beat in self.beats if _r_peak_in_range(beat, slot_start, slot_end)]
        shifted: List[HeartbeatRecord] = []
        for index, beat in enumerate(selected):
            relative = shift_heartbeat(beat, -int(measure_start), beat_id=index)
            clipped_leads: Dict[str, Dict[str, int]] = {}
            for lead, feats in relative.leads.items():
                kept = {
                    key: sample
                    for key, sample in feats.items()
                    if 0 <= int(sample) < measure_len
                }
                if kept:
                    clipped_leads[str(lead)] = kept
            rel_start = max(0, relative.boundary.start)
            rel_end = max(rel_start + 1, min(measure_len, relative.boundary.end))
            shifted.append(
                beat.replace(
                    beat_id=index,
                    boundary=BeatBoundary(rel_start, rel_end),
                    leads=clipped_leads,
                )
            )
        return shifted

    def all_r_peaks(self) -> List[int]:
        peaks: List[int] = []
        for beat in self.beats:
            peak = beat_r_peak_sample(beat)
            if peak is not None:
                peaks.append(int(peak))
        return sorted(peaks)

    def drop_coverage(self, start: int, end: int) -> None:
        """Remove ``[start, end)`` from ``covered_ranges`` so the span can be re-delineated."""
        leftover: List[Tuple[int, int]] = []
        removed = (int(start), int(end))
        for covered in self.covered_ranges:
            leftover.extend(subtract_covered(covered, [removed]))
        self.covered_ranges = merge_ranges(leftover)

    def drop_past(self, keep_until: int) -> None:
        """Drop coverage and beats at or past ``keep_until`` so that edge can be re-delineated."""
        limit = int(keep_until)
        trimmed: List[Tuple[int, int]] = []
        for start, end in self.covered_ranges:
            if int(start) >= limit:
                continue
            clipped = min(int(end), limit)
            if clipped > int(start):
                trimmed.append((int(start), clipped))
        self.covered_ranges = merge_ranges(trimmed)
        kept: List[HeartbeatRecord] = []
        for beat in self.beats:
            peak = beat_r_peak_sample(beat)
            position = int(peak) if peak is not None else int(beat.boundary.start)
            if position < limit:
                kept.append(beat)
        self.beats = kept

    def accept_growth(self, source_mtime: float, n_samples: int) -> None:
        """Keep a growing append-only recording.

        Covered ranges and beats stay. Live growth uses margin 0, so a beat
        that was delineated is not dropped when the file gets longer.
        A shorter file is not growth.
        """
        new_n = int(n_samples)
        old_n = int(self.n_samples)
        if new_n < old_n:
            raise ValueError("append-only delineation cache cannot shrink")
        self.source_mtime = float(source_mtime)
        self.n_samples = new_n


CACHE: Dict[Tuple[str, str], SignalDelineationCache] = {}
_SIGNAL_FOR_KEY: Dict[Tuple[str, str], str] = {}

# Explicit default: no resolver, and no fallback to path constants.
_SOURCE_FOR: Callable[..., Any] | None = None


def set_source_for(resolver: Callable[..., Any] | None = None) -> None:
    """Bind the signal-source resolver used when a content hash is not passed in.

    Default is explicit ``None``. App-layer callers pass a callable such as
    ``app.signal_sources.source_for``, or pass ``source_for=`` on cache_key,
    disk_path, get_cache, and save_cache.
    """
    global _SOURCE_FOR
    _SOURCE_FOR = resolver


def _bound_source_for(source_for: Callable[..., Any] | None) -> Callable[..., Any]:
    resolver = source_for if source_for is not None else _SOURCE_FOR
    if resolver is None:
        raise TypeError("source_for resolver is required")
    return resolver


def _resolve_content_hash(
    signal_id: str,
    content_hash: str = "",
    *,
    source_for: Callable[..., Any] | None = None,
) -> str:
    cleaned = str(content_hash or "").strip()
    if cleaned:
        return cleaned
    try:
        from ecgpipeline.signal_ids import parse_signal_id

        source_for = _bound_source_for(source_for)
        sid = parse_signal_id(signal_id)
        return str(source_for(sid).content_hash(sid) or "")
    except Exception:
        return "sh1:" + hashlib.sha256(str(signal_id or "").encode("utf-8")).hexdigest()


def _ground_truth_block(
    signal_id: str,
    strategy: str,
    block: Any = None,
    *,
    source_for: Callable[..., Any] | None = None,
) -> Any:
    if str(strategy or "") not in GROUND_TRUTH_DELINEATORS:
        return None
    if block is not None:
        return expert_delineation_block({"delineation": block})
    try:
        from ecgpipeline.signal_ids import parse_signal_id

        source_for = _bound_source_for(source_for)
        sid = parse_signal_id(signal_id)
        source = source_for(sid)
        label_path = getattr(source, "label_path", None)
        path = label_path(sid) if callable(label_path) else None
        if path is None or not Path(path).is_file():
            return None
        import json

        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return expert_delineation_block(raw)
    except Exception:
        return None
    return None


def _loading_for_signal(
    signal_id: str,
    loading: str | None = None,
    *,
    source_for: Callable[..., Any] | None = None,
) -> str:
    """Fresh ``ld1:`` digest of the recording's label.json (no memo).

    An explicit ``loading`` wins. No readable label is ``ld1:none``.
    """
    from ecgpipeline.content_hash import LOADING_NONE

    if loading:
        return str(loading)
    try:
        from ecgpipeline.signal_ids import parse_signal_id

        resolver = _bound_source_for(source_for)
        sid = parse_signal_id(signal_id)
        label_path = getattr(resolver(sid), "label_path", None)
        path = label_path(sid) if callable(label_path) else None
    except Exception:
        return LOADING_NONE
    return loading_for_label(path)


def _resolve_key(
    signal_id: str,
    strategy: str,
    *,
    content_hash: str = "",
    ground_truth_block: Any = None,
    source_for: Callable[..., Any] | None = None,
    identity_digest: str | None = None,
    loading: str | None = None,
) -> dict[str, Any]:
    """The one place a delineation key is resolved from a signal id.

    Every reader and writer here goes through it, so the key, the stored
    inputs and the disk path cannot drift apart.
    """
    digest = _resolve_content_hash(signal_id, content_hash, source_for=source_for)
    gt = _ground_truth_block(signal_id, strategy, ground_truth_block, source_for=source_for)
    ident = identity_digest_for(strategy, identity_digest)
    token = _loading_for_signal(signal_id, loading, source_for=source_for)
    inputs = delineation_inputs(digest, strategy, gt, ident, loading=token)
    key = delineation_key(digest, strategy, gt, ident, loading=token)
    return {
        "key": key,
        "inputs": inputs,
        "content_hash": digest,
        "ground_truth_block": gt,
        "identity_digest": ident,
        "loading": token,
    }


def is_unknown_identity(value: Any) -> bool:
    """``unknown:<ExceptionName>`` is a failure note, never a cache identity."""
    return str(value or "").strip().startswith("unknown:")


def identity_digest_for(strategy: str, explicit: str | None = None) -> str:
    """Digest threaded into the delineation key. An explicit value is not recomputed.

    An ``unknown:<ExceptionName>`` token is not an identity and is rejected.
    """
    if explicit is not None:
        text = str(explicit)
        if is_unknown_identity(text):
            raise ValueError(text)
        return text
    from delineation.openecg_pin import current_identity

    try:
        return str(current_identity(strategy).get("digest") or "")
    except Exception:
        return ""


def cache_key(
    signal_id: str,
    strategy: str,
    *,
    content_hash: str = "",
    ground_truth_block: Any = None,
    source_for: Callable[..., Any] | None = None,
    identity_digest: str | None = None,
    loading: str | None = None,
) -> Tuple[str, str]:
    resolved = _resolve_key(
        signal_id,
        strategy,
        content_hash=content_hash,
        ground_truth_block=ground_truth_block,
        source_for=source_for,
        identity_digest=identity_digest,
        loading=loading,
    )
    return (resolved["key"], str(strategy))


def disk_path(
    signal_id: str,
    strategy: str,
    *,
    content_hash: str = "",
    ground_truth_block: Any = None,
    source_for: Callable[..., Any] | None = None,
    identity_digest: str | None = None,
    loading: str | None = None,
) -> Path:
    key, _strategy = cache_key(
        signal_id,
        strategy,
        content_hash=content_hash,
        ground_truth_block=ground_truth_block,
        source_for=source_for,
        identity_digest=identity_digest,
        loading=loading,
    )
    return disk_path_for_key(key, cache_dir=CACHE_DIR)


def _disk_path(signal_id: str, strategy: str) -> Path:
    return disk_path(signal_id, strategy)


def _beats_from_payload(raw_beats: Any) -> List[HeartbeatRecord]:
    beats: List[HeartbeatRecord] = []
    if not isinstance(raw_beats, list):
        return beats
    for item in raw_beats:
        if isinstance(item, HeartbeatRecord):
            beats.append(item)
            continue
        if not isinstance(item, dict):
            continue
        boundary = item.get("boundary")
        if isinstance(boundary, BeatBoundary):
            start, end = boundary.start, boundary.end
        elif isinstance(boundary, dict):
            start, end = int(boundary.get("start", 0)), int(boundary.get("end", 0))
        else:
            continue
        leads = item.get("leads") or {}
        if not isinstance(leads, dict):
            leads = {}
        raw_anchor = item.get("anchor", None)
        anchor = None if raw_anchor is None else int(raw_anchor)
        beats.append(
            HeartbeatRecord(
                beat_id=int(item.get("beat_id", 0)),
                boundary=BeatBoundary(int(start), int(end)),
                leads={str(lead): dict(feats) for lead, feats in leads.items() if isinstance(feats, dict)},
                baseline_fallback=str(item.get("baseline_fallback") or ""),
                anchor=anchor,
            )
        )
    return beats


def _load_disk_cache(
    signal_id: str,
    strategy: str,
    source_mtime: float,
    n_samples: int,
    *,
    append_only: bool = False,
    content_hash: str = "",
    ground_truth_block: Any = None,
    source_for: Callable[..., Any] | None = None,
    identity_digest: str | None = None,
    loading: str | None = None,
) -> SignalDelineationCache | None:
    if is_unknown_identity(identity_digest):
        return None
    resolved = _resolve_key(
        signal_id,
        strategy,
        content_hash=content_hash,
        ground_truth_block=ground_truth_block,
        source_for=source_for,
        identity_digest=identity_digest,
        loading=loading,
    )
    ident = resolved["identity_digest"]
    payload = load_payload(resolved["key"], cache_dir=CACHE_DIR)
    if not isinstance(payload, dict):
        return None
    stored_mtime = float(payload.get("source_mtime") or 0)
    stored_n = int(payload.get("n_samples") or 0)
    entry = SignalDelineationCache(
        covered_ranges=[(int(a), int(b)) for a, b in payload.get("covered_ranges") or []],
        beats=_beats_from_payload(payload.get("beats")),
        source_mtime=stored_mtime,
        n_samples=stored_n,
        used_strategy=str(payload.get("used_strategy") or ""),
        stamped_strategy=str(payload.get("stamped_strategy") or ""),
        gap_stamps=[str(item) for item in (payload.get("gap_stamps") or []) if str(item)],
        delineation_status=str(payload.get("delineation_status") or ""),
        no_qrs_ranges=[(int(a), int(b)) for a, b in payload.get("no_qrs_ranges") or []],
        produced_fiducials=tuple(str(key) for key in (payload.get("produced_fiducials") or ())),
        lead_status={
            str(lead): str(value)
            for lead, value in dict(payload.get("lead_status") or {}).items()
        },
        beat_policy=str(payload.get("beat_policy") or ""),
        fiducial_extras={
            str(lead): {str(key): int(count) for key, count in dict(row).items()}
            for lead, row in dict(payload.get("fiducial_extras") or {}).items()
            if isinstance(row, dict)
        },
        identity_digest=str(payload.get("identity_digest") or ""),
        inference_reason=str(payload.get("inference_reason") or ""),
    )
    if is_unknown_identity(entry.identity_digest) or is_unknown_identity(ident):
        return None
    used = str(entry.used_strategy or "")
    if used and used != str(strategy or ""):
        return None
    if ident and entry.identity_digest and entry.identity_digest != ident:
        return None
    if not entry.gap_stamps and entry.stamped_strategy:
        entry.gap_stamps = [entry.stamped_strategy]
    same_stamp = stored_mtime == float(source_mtime) and stored_n == int(n_samples)
    if same_stamp or (stored_mtime == 0 and stored_n == 0):
        return entry
    if float(source_mtime) == 0.0:
        return entry
    # A non-append recording that changed length or mtime is a different file.
    if not append_only or stored_n > int(n_samples):
        return None
    entry.accept_growth(source_mtime, n_samples)
    return entry


def save_cache(
    signal_id: str,
    strategy: str,
    entry: SignalDelineationCache,
    *,
    content_hash: str = "",
    ground_truth_block: Any = None,
    source_for: Callable[..., Any] | None = None,
    identity_digest: str | None = None,
    loading: str | None = None,
) -> None:
    if is_unknown_identity(identity_digest) or is_unknown_identity(getattr(entry, "identity_digest", "")):
        return
    resolved = _resolve_key(
        signal_id,
        strategy,
        content_hash=content_hash,
        ground_truth_block=ground_truth_block,
        source_for=source_for,
        identity_digest=identity_digest,
        loading=loading,
    )
    ident = resolved["identity_digest"]
    if ident and not entry.identity_digest:
        entry.identity_digest = ident
    inputs = resolved["inputs"]
    key = resolved["key"]
    payload = {
        "source_mtime": entry.source_mtime,
        "n_samples": entry.n_samples,
        "covered_ranges": list(entry.covered_ranges),
        "beats": [asdict(beat) for beat in entry.beats],
        "used_strategy": str(entry.used_strategy or ""),
        "stamped_strategy": str(entry.stamped_strategy or ""),
        "gap_stamps": list(entry.gap_stamps or []),
        "delineation_status": str(entry.delineation_status or ""),
        "no_qrs_ranges": [list(pair) for pair in entry.no_qrs_ranges],
        "produced_fiducials": list(entry.produced_fiducials),
        "lead_status": dict(entry.lead_status),
        "beat_policy": str(entry.beat_policy or ""),
        "fiducial_extras": {
            lead: dict(row) for lead, row in entry.fiducial_extras.items()
        },
        "identity_digest": str(entry.identity_digest or ident),
        "inference_reason": str(entry.inference_reason or ""),
    }
    save_payload(key, payload, cache_dir=CACHE_DIR, signal_id=signal_id, inputs=inputs)
    mem_key = (key, str(strategy))
    CACHE[mem_key] = entry
    _SIGNAL_FOR_KEY[mem_key] = str(signal_id)


def get_cache(
    signal_id: str,
    strategy: str,
    source_mtime: float = 0.0,
    n_samples: int = 0,
    *,
    append_only: bool = False,
    content_hash: str = "",
    ground_truth_block: Any = None,
    source_for: Callable[..., Any] | None = None,
    identity_digest: str | None = None,
    loading: str | None = None,
) -> SignalDelineationCache:
    """Return the delineation cache for this signal content, strategy, and identity.

    Lookup is by content hash, so the same bytes under two ids share an entry.
    Append-only records still accept a growing sample count in memory.
    A different identity digest is a miss. An ``unknown:`` token is never a hit.
    """
    if is_unknown_identity(identity_digest):
        return SignalDelineationCache(n_samples=int(n_samples), source_mtime=float(source_mtime))
    resolved = _resolve_key(
        signal_id,
        strategy,
        content_hash=content_hash,
        ground_truth_block=ground_truth_block,
        source_for=source_for,
        identity_digest=identity_digest,
        loading=loading,
    )
    digest, gt, ident = resolved["content_hash"], resolved["ground_truth_block"], resolved["identity_digest"]
    key = (resolved["key"], str(strategy))
    source_mtime = float(source_mtime)
    n_samples = int(n_samples)
    entry = CACHE.get(key)
    if entry is not None and stamp_usable(entry, source_mtime, n_samples, append_only):
        if entry.source_mtime != source_mtime or entry.n_samples != n_samples:
            if append_only:
                entry.accept_growth(source_mtime, n_samples)
        _SIGNAL_FOR_KEY[key] = str(signal_id)
        return entry
    disk = _load_disk_cache(
        signal_id,
        strategy,
        source_mtime,
        n_samples,
        append_only=append_only,
        content_hash=digest,
        ground_truth_block=gt,
        source_for=source_for,
        identity_digest=ident,
        loading=resolved["loading"],
    )
    if disk is not None:
        CACHE[key] = disk
        _SIGNAL_FOR_KEY[key] = str(signal_id)
        return disk
    if _has_delineation(entry):
        _SIGNAL_FOR_KEY[key] = str(signal_id)
        return entry
    fresh = SignalDelineationCache(source_mtime=source_mtime, n_samples=n_samples, identity_digest=ident)
    CACHE[key] = fresh
    _SIGNAL_FOR_KEY[key] = str(signal_id)
    return fresh


def lookup_cache(
    signal_id: str,
    strategy: str,
    *,
    identity_digest: str | None = None,
    content_hash: str = "",
    ground_truth_block: Any = None,
    source_for: Callable[..., Any] | None = None,
    loading: str | None = None,
) -> SignalDelineationCache | None:
    """Read a populated entry. A miss does not insert an empty cache object."""
    if is_unknown_identity(identity_digest):
        return None
    try:
        resolved = _resolve_key(
            signal_id,
            strategy,
            content_hash=content_hash,
            ground_truth_block=ground_truth_block,
            source_for=source_for,
            identity_digest=identity_digest,
            loading=loading,
        )
    except ValueError:
        return None
    digest, gt, ident = resolved["content_hash"], resolved["ground_truth_block"], resolved["identity_digest"]
    key = (resolved["key"], str(strategy))
    entry = CACHE.get(key)
    if _has_delineation(entry):
        return entry
    disk = _load_disk_cache(
        signal_id,
        strategy,
        0.0,
        0,
        content_hash=digest,
        ground_truth_block=gt,
        source_for=source_for,
        identity_digest=ident,
        loading=resolved["loading"],
    )
    if _has_delineation(disk):
        CACHE[key] = disk
        _SIGNAL_FOR_KEY[key] = str(signal_id)
        return disk
    return None


def _has_delineation(entry: SignalDelineationCache | None) -> bool:
    """True when the entry recorded beats, coverage, or a no-QRS span."""
    if entry is None:
        return False
    return bool(entry.beats or entry.covered_ranges or entry.no_qrs_ranges)


def stamp_usable(
    entry: SignalDelineationCache,
    source_mtime: float,
    n_samples: int,
    append_only: bool,
) -> bool:
    if float(source_mtime) == 0.0:
        return True
    if entry.source_mtime == float(source_mtime) and entry.n_samples == int(n_samples):
        return True
    if not append_only:
        return False
    return int(entry.n_samples) <= int(n_samples)


def clear_cache() -> None:
    CACHE.clear()


class NotRecorded:
    """A run that did not record which delineator produced its beats."""

    status = "not_recorded"
    reason = "delineation not recorded"

    def __init__(self) -> None:
        self.beats: list[Any] = []
        self.covered_ranges: list[tuple[int, int]] = []


def _recorded_fields(run: Any) -> tuple[str, str, str]:
    sources: list[Any] = [run]
    if isinstance(run, dict):
        for key in ("delineation_stamp", "run_scope", "scope"):
            nested = run.get(key)
            if isinstance(nested, dict):
                sources.append(nested)
                stamp = nested.get("delineation_stamp")
                if isinstance(stamp, dict):
                    sources.append(stamp)
    signal_id = ""
    strategy = ""
    digest = ""
    for source in sources:
        if not isinstance(source, dict):
            continue
        signal_id = signal_id or str(source.get("signal_id") or "")
        strategy = strategy or str(source.get("delineation_strategy") or "")
        digest = digest or str(source.get("delineator_identity_digest") or source.get("identity_digest") or "")
    return signal_id, strategy, digest


def recorded_identity(run: Any) -> tuple[str, str, str] | NotRecorded:
    """Signal, strategy, and identity digest the run recorded.

    A missing signal, a missing strategy, or a missing digest is not recorded.
    An empty strategy is not recorded. Callers must not substitute ``None``.
    """
    signal_id, strategy, digest = _recorded_fields(run)
    signal_id = signal_id.strip()
    strategy = strategy.strip()
    digest = digest.strip()
    if not signal_id or not strategy or not digest or is_unknown_identity(digest):
        return NotRecorded()
    return signal_id, strategy, digest


def recorded_delineation(run: Any) -> SignalDelineationCache | NotRecorded:
    """Cache for the strategy and identity the run recorded. Otherwise not recorded.

    This does not resolve the current default and does not call ``get_delineator``.
    """
    signal_id, strategy, digest = _recorded_fields(run)
    if not signal_id or not strategy or not digest or is_unknown_identity(digest):
        return NotRecorded()
    entry = lookup_cache(signal_id, strategy, identity_digest=digest)
    if not _has_delineation(entry):
        return NotRecorded()
    if entry.identity_digest and entry.identity_digest != digest:
        return NotRecorded()
    return entry


def cached_entry_for_signal(signal_id: str) -> SignalDelineationCache | None:
    """Display-only listing of a populated entry for ``signal_id``.

    Readers that decide what a run shows use ``recorded_delineation`` instead.
    """
    recording = str(signal_id or "").strip()
    if not recording:
        return None
    for key, stored in list(_SIGNAL_FOR_KEY.items()):
        if str(stored) != recording:
            continue
        entry = CACHE.get(key)
        if entry is not None and entry.beats:
            return entry
    return None


def cached_signal_ids() -> set[str]:
    """Signal ids stored inside content-hash delineation entries (display only)."""
    ids = {str(value) for value in _SIGNAL_FOR_KEY.values() if value}
    if CACHE_DIR.exists():
        for path in list_entry_paths(cache_dir=CACHE_DIR):
            try:
                import pickle

                with path.open("rb") as handle:
                    payload = pickle.load(handle)
            except Exception:
                continue
            if isinstance(payload, dict) and payload.get("signal_id"):
                ids.add(str(payload["signal_id"]))
    return ids


def delete_delineation_files(signal_id: str) -> int:
    """Remove on-disk delineation pickles whose stored signal id matches."""
    recording = str(signal_id or "")
    removed = 0
    if CACHE_DIR.exists():
        for path in list_entry_paths(cache_dir=CACHE_DIR):
            try:
                import pickle

                with path.open("rb") as handle:
                    payload = pickle.load(handle)
            except Exception:
                continue
            if not isinstance(payload, dict) or str(payload.get("signal_id") or "") != recording:
                continue
            try:
                path.unlink()
                removed += 1
            except OSError:
                continue
    stale = [key for key, stored in _SIGNAL_FOR_KEY.items() if stored == recording]
    for key in stale:
        CACHE.pop(key, None)
        _SIGNAL_FOR_KEY.pop(key, None)
    return removed
