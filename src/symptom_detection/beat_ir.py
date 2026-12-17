"""Heartbeat-grouped intermediate representation for delineation.

Raw delineators return per-lead feature arrays that may contain NaNs (one row
per consensus QRS) or ragged finite lists (GroundTruthLudb). This module:

1. Builds one beat per consensus QRS anchor. Cuts use OpenECG's inclusive-end
   midpoint arithmetic. There is no T–P boundary.
2. Assigns fiducials by index when the adapter is aligned to that anchor list,
   or by ``associate_to_anchors`` when each lead has its own list.
3. Flattens back to legacy lead→feature→int[] for the public API.

Feature key names match delineator output (``P_peaks``, ``R_onsets``, …).
``mean_RR`` is stored on the IR root, not inside each beat.

``qrs_anchored_spans`` copies OpenECG's inclusive end. ``BeatBoundary`` is
documented half-open. Adapters store the returned pair as-is and do not add 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Sequence

from ecgpipeline.content_hash import BEAT_POLICY, NO_QRS_STATUS

# Re-export the layer-0 policy so cache modules and adapters share one string.
__all__ = ["BEAT_POLICY", "NO_QRS_STATUS"]

# Fiducial keys that are sample indices (not scalars like mean_RR).
FIDUCIAL_KEYS: tuple[str, ...] = (
    "P_peaks",
    "P2_peaks",
    "Q_peaks",
    "R_peaks",
    "S_peaks",
    "T_peaks",
    "T2_peaks",
    "P_onsets",
    "P_offsets",
    "R_onsets",
    "R_offsets",
    "T_onsets",
    "T_offsets",
)

def is_finite_fiducial(value: Any) -> bool:
    """True when ``value`` is a finite sample index (not None/NaN/inf)."""
    import numpy as np

    if value is None:
        return False
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(number))


def _finite_samples(raw: Any) -> np.ndarray:
    import numpy as np

    if raw is None:
        return np.array([], dtype=float)
    try:
        arr = np.asarray(raw, dtype=float).ravel()
    except (TypeError, ValueError):
        return np.array([], dtype=float)
    if arr.size == 0:
        return np.array([], dtype=float)
    return arr[np.isfinite(arr)]


@dataclass(frozen=True)
class BeatBoundary:
    """Half-open sample interval ``[start, end)`` covering one heartbeat."""

    start: int
    end: int

    def contains(self, sample: float | int) -> bool:
        s = float(sample)
        # A zero-width edge span is one sample. The stored end is that sample.
        if self.start == self.end:
            return s == float(self.start)
        return self.start <= s < self.end

    def center(self) -> float:
        return 0.5 * (self.start + self.end)


LeadBeatFeatures = Dict[str, int | float]


@dataclass
class HeartbeatRecord:
    beat_id: int
    boundary: BeatBoundary
    leads: Dict[str, LeadBeatFeatures] = field(default_factory=dict)
    # OpenEcg stamps ``qrs_onset`` here. It is kept as provenance only: ST
    # deviation uses one baseline rule for every delineator (STA-380) and does
    # not branch on this flag.
    baseline_fallback: str = ""
    # Consensus QRS sample that identifies the beat. None only on records built
    # before this field existed. A new delineation sets it. Do not invent one.
    anchor: int | None = None

    def replace(
        self,
        *,
        beat_id: int | None = None,
        boundary: BeatBoundary | None = None,
        leads: Dict[str, LeadBeatFeatures] | None = None,
        anchor: int | None = None,
    ) -> "HeartbeatRecord":
        return HeartbeatRecord(
            beat_id=self.beat_id if beat_id is None else int(beat_id),
            boundary=self.boundary if boundary is None else boundary,
            leads=self.leads if leads is None else leads,
            baseline_fallback=str(self.baseline_fallback or ""),
            anchor=self.anchor if anchor is None else int(anchor),
        )


@dataclass
class DelineationIR:
    beats: List[HeartbeatRecord]
    lead_names: List[str]
    fs: int
    signal_length: int
    per_lead_mean_rr: Dict[str, float] = field(default_factory=dict)
    # Optional global mean RR in samples (median of per-lead when available).
    mean_rr_samples: float = float("nan")
    # Adapter-declared fiducial keys. Absent keys on a delineated lead are missing.
    produced_fiducials: tuple[str, ...] = ()
    # ``delineated`` (searched) or ``failed`` (the delineator returned nothing).
    lead_status: Dict[str, str] = field(default_factory=dict)
    beat_policy: str = ""
    # ``no_qrs`` when the record has no consensus anchor. Empty means the
    # delineation produced beats, or the status was not stamped.
    delineation_status: str = ""
    # Extras kept out of a beat by ``associate_to_anchors``, per lead and key.
    # Empty when nothing was left over. Counts are not silent drops.
    fiducial_extras: Dict[str, Dict[str, int]] = field(default_factory=dict)

    def beat_ids(self) -> List[int]:
        return [b.beat_id for b in self.beats]

    def get_beat(self, beat_id: int) -> HeartbeatRecord | None:
        for beat in self.beats:
            if beat.beat_id == beat_id:
                return beat
        return None

    def feature_on_lead(self, beat_id: int, lead: str, feature: str) -> int | None:
        beat = self.get_beat(beat_id)
        if beat is None:
            return None
        lead_feats = beat.leads.get(lead)
        if not lead_feats:
            return None
        value = lead_feats.get(feature)
        return int(value) if value is not None else None


# P goes to the next anchor. T goes to the previous anchor. QRS goes to the nearest.
# Order only: no duration window and no numeric tolerance.
_P_FAMILY = ("P_onsets", "P_peaks", "P_offsets", "P2_peaks")
_T_FAMILY = ("T_onsets", "T_peaks", "T_offsets", "T2_peaks")
_QRS_NEAREST = ("Q_peaks", "R_onsets", "R_peaks", "R_offsets", "S_peaks")


def _float_array(raw: Any):
    import numpy as np

    if raw is None:
        return np.array([], dtype=float)
    try:
        return np.asarray(raw, dtype=float).ravel()
    except (TypeError, ValueError):
        return np.array([], dtype=float)


def finite_r_peaks(raw: Any) -> list[int]:
    """Finite R samples in time order. NaN holes are not beats."""
    values = [
        int(round(float(value)))
        for value in _float_array(raw).tolist()
        if is_finite_fiducial(value)
    ]
    return sorted(values)


def qrs_anchored_spans(anchors: Sequence[int], signal_length: int) -> list[tuple[int, int]]:
    """Inclusive-end spans. OpenECG's cut arithmetic, copied as written.

    ``cuts = int(round((anchors[i] + anchors[i + 1]) / 2.0))``
    ``starts = [0] + cuts``
    ``ends = cuts + [max(signal_len - 1, 0)]``

    The end sample is inclusive, matching OpenECG's stored span end.
    ``BeatBoundary`` is documented half-open (``contains`` uses ``end`` as exclusive).
    Callers store these pairs on ``BeatBoundary`` without adding or subtracting 1,
    so a byte comparison with OpenECG still sees the same end. Empty anchors return
    no spans. The caller stamps ``no_qrs`` and returns zero beats. This function
    does not invent a whole-signal beat.
    """
    signal_len = int(signal_length)
    last = max(signal_len - 1, 0)
    if not anchors:
        return []
    points = [int(anchor) for anchor in anchors]
    cuts = [
        int(round((points[index] + points[index + 1]) / 2.0))
        for index in range(len(points) - 1)
    ]
    starts = [0] + cuts
    ends = cuts + [last]
    return list(zip(starts, ends))


def beat_index_for_sample(beats: Sequence[Any], sample: int) -> int | None:
    """Index of the beat that owns ``sample``.

    Stored ends are OpenECG's inclusive ends. A shared cut belongs to the
    later beat. A zero-width span owns its one sample. The last beat owns
    its stored end, which half-open ``BeatBoundary.contains`` does not include
    when the span has a non-zero width.
    """
    point = int(sample)
    rows: list[tuple[int, int]] = []
    for beat in beats:
        boundary = getattr(beat, "boundary", None)
        if boundary is None and isinstance(beat, tuple) and len(beat) == 2:
            rows.append((int(beat[0]), int(beat[1])))
            continue
        if boundary is None:
            continue
        rows.append((int(boundary.start), int(boundary.end)))
    for index, (start, end) in enumerate(rows):
        if start == end and point == start:
            return index
        later = rows[index + 1][0] if index + 1 < len(rows) else None
        if start <= point < end:
            return index
        if later is None and point == end:
            return index
    return None


def consensus_anchors(
    features: Mapping[str, Mapping[str, Any]],
    vote_leads: Sequence[str] | None = None,
) -> list[int]:
    """One consensus R per beat. Empty when no lead has an R peak.

    Leads in ``vote_leads`` vote when any of them has an R peak. Otherwise every
    lead votes, which is what the old R-midpoint fallback did when the priority
    set was empty. Among the voting leads, the beat count is the majority R
    count. Anchor ``i`` is the median of those equal-length lists at index ``i``.
    A lead whose R count differs is not indexed, so unequal lists cannot raise
    ``IndexError``.
    """
    import numpy as np

    names = [str(lead) for lead in (vote_leads or []) if lead in features]
    pool = names or [str(lead) for lead in features]
    series = {lead: finite_r_peaks((features.get(lead) or {}).get("R_peaks")) for lead in pool}
    series = {lead: peaks for lead, peaks in series.items() if peaks}
    if not series and names:
        series = {
            str(lead): finite_r_peaks((feats or {}).get("R_peaks"))
            for lead, feats in features.items()
        }
        series = {lead: peaks for lead, peaks in series.items() if peaks}
    if not series:
        return []
    order = [lead for lead in pool if lead in series]
    order.extend(lead for lead in series if lead not in order)
    counts = {lead: len(series[lead]) for lead in order}
    freq: Dict[int, int] = {}
    for count in counts.values():
        freq[count] = freq.get(count, 0) + 1
    target = max(freq, key=freq.get)
    chosen = [lead for lead in order if counts[lead] == target]
    stacked = np.stack([np.asarray(series[lead], dtype=float) for lead in chosen], axis=0)
    return [
        int(round(float(np.median(stacked[:, index]))))
        for index in range(stacked.shape[1])
    ]


def _count_extra(extras: Dict[str, int], key: str, count: int) -> None:
    if count > 0:
        extras[key] = extras.get(key, 0) + int(count)


def associate_to_anchors(
    samples_by_key: Mapping[str, Sequence[int]],
    anchors: Sequence[int],
) -> tuple[list[dict[str, int]], dict[str, int]]:
    """Assign one lead's independent fiducial lists to consensus anchors.

    P-family samples go to the next anchor (the first anchor strictly after the
    sample). When several of one key fall before the same QRS, the last sample
    is kept and the earlier ones are counted. T-family samples go to the previous
    anchor (the last anchor strictly before the sample). When several fall after
    the same QRS, the earliest is kept and the later ones are counted. Q, R
    onset, R, R offset and S go to the nearest anchor. A distance tie keeps the
    earlier anchor. Two samples on one anchor keep the closer sample, then the
    earlier sample. Samples with no legal anchor are counted and not stored.
    The rule has no numeric constant.
    """
    points = [int(anchor) for anchor in anchors]
    per_beat: list[dict[str, int]] = [{} for _ in points]
    extras: Dict[str, int] = {}
    if not points:
        for key, samples in samples_by_key.items():
            finite = [int(sample) for sample in samples]
            _count_extra(extras, str(key), len(finite))
        return per_beat, extras

    for key, samples in samples_by_key.items():
        name = str(key)
        finite = sorted(int(sample) for sample in samples)
        if not finite:
            continue
        if name in _P_FAMILY:
            groups: Dict[int, list[int]] = {index: [] for index in range(len(points))}
            unassigned = 0
            for sample in finite:
                target = next((index for index, anchor in enumerate(points) if anchor > sample), None)
                if target is None:
                    unassigned += 1
                else:
                    groups[target].append(sample)
            for index, group in groups.items():
                if not group:
                    continue
                per_beat[index][name] = group[-1]
                _count_extra(extras, name, len(group) - 1)
            _count_extra(extras, name, unassigned)
        elif name in _T_FAMILY:
            groups = {index: [] for index in range(len(points))}
            unassigned = 0
            for sample in finite:
                target = None
                for index, anchor in enumerate(points):
                    if anchor < sample:
                        target = index
                    else:
                        break
                if target is None:
                    unassigned += 1
                else:
                    groups[target].append(sample)
            for index, group in groups.items():
                if not group:
                    continue
                ordered = sorted(group)
                per_beat[index][name] = ordered[0]
                _count_extra(extras, name, len(ordered) - 1)
            _count_extra(extras, name, unassigned)
        elif name in _QRS_NEAREST:
            groups = {index: [] for index in range(len(points))}
            for sample in finite:
                target = min(
                    range(len(points)),
                    key=lambda index: (abs(points[index] - sample), index),
                )
                groups[target].append(sample)
            for index, group in groups.items():
                if not group:
                    continue
                anchor = points[index]
                ordered = sorted(group, key=lambda sample: (abs(sample - anchor), sample))
                per_beat[index][name] = ordered[0]
                _count_extra(extras, name, len(ordered) - 1)
        else:
            _count_extra(extras, name, len(finite))
    return per_beat, extras


def features_are_index_aligned(
    features: Mapping[str, Mapping[str, Any]],
    n_anchors: int,
) -> bool:
    """True when every present fiducial array is empty or one slot per anchor."""
    if n_anchors <= 0:
        return True
    for feats in features.values():
        if not isinstance(feats, Mapping):
            continue
        for key, values in feats.items():
            if key not in FIDUCIAL_KEYS:
                continue
            size = int(_float_array(values).size)
            if size not in (0, n_anchors):
                return False
    return True


def beats_from_aligned_features(
    features: Mapping[str, Mapping[str, Any]],
    spans: Sequence[tuple[int, int]],
    anchors: Sequence[int],
    *,
    baseline_fallback: str = "",
) -> list[HeartbeatRecord]:
    """One beat per anchor. Fiducial ``i`` belongs to anchor ``i``. NaN is absent."""
    flag = str(baseline_fallback or "")
    records: list[HeartbeatRecord] = []
    for index, (start, end) in enumerate(spans):
        anchor = int(anchors[index]) if index < len(anchors) else None
        heartbeat = HeartbeatRecord(
            beat_id=index,
            boundary=BeatBoundary(int(start), int(end)),
            leads={},
            baseline_fallback=flag,
            anchor=anchor,
        )
        for lead, feats in features.items():
            if not isinstance(feats, Mapping):
                continue
            lead_peaks: Dict[str, int] = {}
            for feature_name, values in feats.items():
                if feature_name not in FIDUCIAL_KEYS:
                    continue
                arr = _float_array(values)
                if index >= arr.size:
                    continue
                value = arr[index]
                if is_finite_fiducial(value):
                    lead_peaks[str(feature_name)] = int(round(float(value)))
            if lead_peaks:
                heartbeat.leads[str(lead)] = lead_peaks
        records.append(heartbeat)
    return records


def beats_from_associated_features(
    features: Mapping[str, Mapping[str, Any]],
    spans: Sequence[tuple[int, int]],
    anchors: Sequence[int],
    *,
    baseline_fallback: str = "",
) -> tuple[list[HeartbeatRecord], Dict[str, Dict[str, int]]]:
    """Ground-truth style lists: order-only association, extras counted."""
    per_lead: Dict[str, list[dict[str, int]]] = {}
    extras: Dict[str, Dict[str, int]] = {}
    for lead, feats in features.items():
        if not isinstance(feats, Mapping):
            continue
        samples: Dict[str, list[int]] = {}
        for key, values in feats.items():
            if key not in FIDUCIAL_KEYS:
                continue
            finite = [
                int(round(float(value)))
                for value in _float_array(values).tolist()
                if is_finite_fiducial(value)
            ]
            if finite:
                samples[str(key)] = finite
        assigned, extra = associate_to_anchors(samples, anchors)
        per_lead[str(lead)] = assigned
        if extra:
            extras[str(lead)] = dict(extra)
    flag = str(baseline_fallback or "")
    records: list[HeartbeatRecord] = []
    for index, (start, end) in enumerate(spans):
        leads: Dict[str, LeadBeatFeatures] = {}
        for lead, rows in per_lead.items():
            row = rows[index] if index < len(rows) else {}
            if row:
                leads[lead] = dict(row)
        records.append(
            HeartbeatRecord(
                beat_id=index,
                boundary=BeatBoundary(int(start), int(end)),
                leads=leads,
                baseline_fallback=flag,
                anchor=int(anchors[index]),
            )
        )
    return records, extras


def missing_fiducials(ir: "DelineationIR", beat: HeartbeatRecord, lead: str) -> list[str]:
    """Declared keys absent on a delineated lead. Empty when the lead failed.

    A failed lead is reported as failed. It is not a list of missing waves.
    An unknown lead status returns an empty list rather than a guessed one.
    """
    if ir.lead_status.get(str(lead)) != "delineated":
        return []
    present = set((beat.leads.get(str(lead)) or {}).keys())
    return [key for key in ir.produced_fiducials if key not in present]


def _vote_leads_for(names: Sequence[str]) -> list[str]:
    """NeuroKit's priority order, without importing the delineator at load time."""
    from delineation.delineation_models.neurokit_base import NeuroKitDelineator

    priority = list(NeuroKitDelineator.R_VOTE_LEAD_PRIORITY)
    chosen = [lead for lead in priority if lead in names]
    return chosen or [str(lead) for lead in names]


def _produced_keys(features: Mapping[str, Mapping[str, Any]]) -> tuple[str, ...]:
    seen: set[str] = set()
    for feats in features.values():
        if isinstance(feats, Mapping):
            seen.update(str(key) for key in feats if key in FIDUCIAL_KEYS)
    return tuple(key for key in FIDUCIAL_KEYS if key in seen)


def _extract_mean_rr(lead_params: Mapping[str, Any]) -> float:
    raw = lead_params.get("mean_RR")
    if raw is None:
        return float("nan")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return float("nan")
    import numpy as np

    return value if np.isfinite(value) else float("nan")


def build_delineation_ir(
    delineations: Mapping[str, Mapping[str, Any]],
    fs: int,
    signal_length: int | None = None,
    lead_names: Sequence[str] | None = None,
) -> DelineationIR:
    """Build heartbeat-grouped IR from raw delineator output."""
    import numpy as np

    if lead_names is None:
        names = list(delineations.keys())
    else:
        names = list(lead_names)

    if signal_length is None:
        # Infer a conservative length from the maximum finite fiducial.
        max_sample = 0
        for lead_params in delineations.values():
            for key in FIDUCIAL_KEYS:
                samples = _finite_samples(lead_params.get(key))
                if samples.size:
                    max_sample = max(max_sample, int(np.nanmax(samples)) + 1)
        signal_length = max(max_sample, 1)

    anchors = consensus_anchors(delineations, _vote_leads_for(names))
    produced = _produced_keys(delineations)
    lead_status = {lead: "delineated" for lead in names}
    per_lead_mean_rr: Dict[str, float] = {}
    for lead in names:
        rr = _extract_mean_rr(delineations.get(lead, {}))
        if np.isfinite(rr):
            per_lead_mean_rr[lead] = float(rr)
    rr_values = list(per_lead_mean_rr.values())
    mean_rr_samples = float(np.median(rr_values)) if rr_values else float("nan")
    if not anchors:
        return DelineationIR(
            beats=[],
            lead_names=names,
            fs=int(fs),
            signal_length=int(signal_length),
            per_lead_mean_rr=per_lead_mean_rr,
            mean_rr_samples=mean_rr_samples,
            produced_fiducials=produced,
            lead_status=lead_status,
            beat_policy=BEAT_POLICY,
            delineation_status=NO_QRS_STATUS,
        )

    spans = qrs_anchored_spans(anchors, int(signal_length))
    extras: Dict[str, Dict[str, int]] = {}
    if features_are_index_aligned(delineations, len(anchors)):
        beats = beats_from_aligned_features(delineations, spans, anchors)
    else:
        beats, extras = beats_from_associated_features(delineations, spans, anchors)

    return DelineationIR(
        beats=beats,
        lead_names=names,
        fs=int(fs),
        signal_length=int(signal_length),
        per_lead_mean_rr=per_lead_mean_rr,
        mean_rr_samples=mean_rr_samples,
        produced_fiducials=produced,
        lead_status=lead_status,
        beat_policy=BEAT_POLICY,
        delineation_status="",
        fiducial_extras=extras,
    )


def build_ir_from_heartbeat_records(
    heartbeats: Sequence[HeartbeatRecord],
    fs: int,
    lead_names: Sequence[str] | None = None,
    signal_length: int | None = None,
    *,
    produced_fiducials: Sequence[str] | None = None,
    lead_status: Mapping[str, str] | None = None,
    beat_policy: str | None = None,
    delineation_status: str | None = None,
    fiducial_extras: Mapping[str, Mapping[str, int]] | None = None,
) -> DelineationIR:
    """Construct DelineationIR from already heartbeat-grouped delineation output."""
    import numpy as np

    beats = list(heartbeats)

    if lead_names is None:
        ordered: Dict[str, None] = {}
        for beat in beats:
            for lead in beat.leads.keys():
                ordered.setdefault(str(lead), None)
        names = list(ordered.keys())
    else:
        names = list(lead_names)

    if signal_length is None:
        signal_length = max((int(beat.boundary.end) for beat in beats), default=1)

    per_lead_mean_rr: Dict[str, float] = {}
    for lead in names:
        r_samples: List[int] = []
        for beat in beats:
            feats = beat.leads.get(lead) or {}
            if "R_peaks" in feats and is_finite_fiducial(feats["R_peaks"]):
                r_samples.append(int(feats["R_peaks"]))
        if len(r_samples) >= 2:
            rr = np.diff(np.asarray(r_samples, dtype=float))
            if rr.size:
                med = float(np.median(rr))
                if np.isfinite(med) and med > 0:
                    per_lead_mean_rr[lead] = med

    rr_values = list(per_lead_mean_rr.values())
    mean_rr_samples = float(np.median(rr_values)) if rr_values else float("nan")

    status = "" if delineation_status is None else str(delineation_status)
    return DelineationIR(
        beats=beats,
        lead_names=names,
        fs=int(fs),
        signal_length=int(signal_length),
        per_lead_mean_rr=per_lead_mean_rr,
        mean_rr_samples=mean_rr_samples,
        produced_fiducials=tuple(produced_fiducials or ()),
        lead_status=dict(lead_status or {}),
        beat_policy=BEAT_POLICY if beat_policy is None else str(beat_policy),
        delineation_status=status,
        fiducial_extras={
            str(lead): {str(key): int(count) for key, count in dict(row).items()}
            for lead, row in dict(fiducial_extras or {}).items()
        },
    )


def flatten_delineation_ir(ir: DelineationIR) -> Dict[str, Dict[str, List[int]]]:
    """Legacy API shape: lead → feature → sorted finite sample indices."""
    out: Dict[str, Dict[str, List[int]]] = {lead: {} for lead in ir.lead_names}
    collectors: Dict[str, Dict[str, List[int]]] = {
        lead: {key: [] for key in FIDUCIAL_KEYS} for lead in ir.lead_names
    }
    for beat in ir.beats:
        for lead, feats in beat.leads.items():
            if lead not in collectors:
                collectors[lead] = {key: [] for key in FIDUCIAL_KEYS}
                out.setdefault(lead, {})
            for key, sample in feats.items():
                if not is_finite_fiducial(sample):
                    continue
                if key in collectors[lead]:
                    collectors[lead][key].append(int(sample))
                else:
                    collectors[lead].setdefault(key, []).append(int(sample))

    for lead, feature_map in collectors.items():
        payload: Dict[str, List[int]] = {}
        for key, values in feature_map.items():
            if values:
                payload[key] = sorted(set(values))
        out[lead] = payload
    return out


def r_peaks_for_lead(ir: DelineationIR, lead: str) -> List[tuple[int, int]]:
    """Return ``(beat_id, r_sample)`` for beats that have R_peaks on ``lead``."""
    pairs: List[tuple[int, int]] = []
    for beat in ir.beats:
        feats = beat.leads.get(lead) or {}
        if "R_peaks" in feats and is_finite_fiducial(feats["R_peaks"]):
            pairs.append((beat.beat_id, int(feats["R_peaks"])))
    return pairs


def lead_has_features(
    heartbeat: HeartbeatRecord,
    lead: str,
    required_features: Iterable[str],
) -> bool:
    """True when ``lead`` has every required fiducial as a finite sample index."""
    feats = heartbeat.leads.get(lead) or {}
    return all(name in feats and is_finite_fiducial(feats[name]) for name in required_features)


def rr_interval_samples(heartbeats: Sequence[HeartbeatRecord]) -> Any:
    """RR lengths in samples. Anchored beats use the anchor; otherwise lead II R peaks.

    This does not construct a delineator and does not read the OpenECG pin.
    """
    import numpy as np

    records = list(heartbeats)
    anchored = [beat for beat in records if getattr(beat, "anchor", None) is not None]
    if len(anchored) == len(records) and len(anchored) >= 2:
        values = np.asarray([int(beat.anchor) for beat in records], dtype=float)
        return np.diff(values)
    pairs = consecutive_r_peak_pairs(records, lead="II")
    if not pairs:
        return np.asarray([], dtype=float)
    r_current = np.asarray([pair[1] for pair in pairs], dtype=float)
    r_next = np.asarray([pair[2] for pair in pairs], dtype=float)
    return (r_next - r_current).astype(float)


def consecutive_r_peak_pairs(
    heartbeats: Sequence[HeartbeatRecord],
    lead: str = "II",
) -> List[tuple[int, int, int]]:
    """``(beat_id, r_current, r_next)`` for consecutive beats with finite R on ``lead``."""
    pairs: List[tuple[int, int, int]] = []
    for i in range(len(heartbeats) - 1):
        current = heartbeats[i]
        nxt = heartbeats[i + 1]
        if not lead_has_features(current, lead, ("R_peaks",)):
            continue
        if not lead_has_features(nxt, lead, ("R_peaks",)):
            continue
        r_current = int(current.leads[lead]["R_peaks"])
        r_next = int(nxt.leads[lead]["R_peaks"])
        pairs.append((current.beat_id, r_current, r_next))
    return pairs


def iter_complete_beats(
    ir: DelineationIR,
    lead: str,
    required_features: Iterable[str],
) -> List[tuple[int, LeadBeatFeatures]]:
    """Beats on ``lead`` that contain all ``required_features`` as finite samples."""
    required = tuple(required_features)
    complete: List[tuple[int, LeadBeatFeatures]] = []
    for beat in ir.beats:
        if lead_has_features(beat, lead, required):
            feats = beat.leads.get(lead) or {}
            complete.append((beat.beat_id, feats))
    return complete
