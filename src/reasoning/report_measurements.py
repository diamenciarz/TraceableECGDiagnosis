"""Code-owned Measurements table and Within-normal-limits line (STA-132 / STA-356).

Adult reference intervals follow the AHA/ACCF/HRS measurement conventions
cited by the V5 report skill (Mason et al. 2007; Kligfield et al. 2007).
The numbers are this package's working ranges, not copied guideline text.

Measurement rows are computed from the case delineation via
``compute_ecg_metrics`` and the report-only axis/rhythm helpers. Rule-trace
features are not the source for this table (STA-356). QTc uses the builtin
``qtc_bazett`` metric as-is (units are STA-355). Implausible interval values
are flagged before normal/abnormal classification (STA-357).
"""

from __future__ import annotations

import logging
from typing import Any, Mapping, Sequence

import numpy as np

from reasoning.case_id import signal_id_of
from delineation.delineation_utils import BASELINE_FALLBACK_QRS_ONSET
from symptom_detection.beat_ir import HeartbeatRecord
from symptom_detection.delineation_cache import beat_r_peak_sample
from symptom_detection.ecg_features import (
    NUMERICAL_METRICS,
    VECTOR_METRICS,
    compute_ecg_metrics,
    unit_for_feature,
)
from symptom_detection.report_metrics import (
    MIXED_P_LABEL,
    SINUS_RHYTHM_LABEL,
    frontal_qrs_axis_degrees,
    p_precedes_qrs,
    rhythm_inputs,
)

NOT_MEASURED = "not measured"
NOT_COMPUTED = "not computed by the pipeline"

# (label, unit, low inclusive or None, high inclusive or None, high_exclusive)
MEASUREMENT_SPECS: tuple[dict[str, Any], ...] = (
    {
        "id": "rate",
        "label": "rate",
        "metric": "heart_rate",
        "aliases": ("heart_rate", "hr"),
        "unit": "bpm",
        "low": 60.0,
        "high": 100.0,
        "high_exclusive": False,
        # Kligfield et al. 2007 Part I Circulation 115:1306–1324 — 0.5 Hz ↔ 30 bpm.
        "plaus_low": 30.0,
        # Mason et al. 2007 Part II Circulation 115:1325–1332 Table 4 code 401 — HR >100 bpm is a
        # significant rhythm change; 200 bpm is the adult measured-rate plausibility ceiling here.
        "plaus_high": 200.0,
    },
    {
        "id": "rhythm",
        "label": "rhythm",
        "metric": None,
        "aliases": ("rhythm",),
        "unit": "",
        "low": None,
        "high": None,
        "high_exclusive": False,
    },
    {
        "id": "PR",
        "label": "PR",
        "metric": "pr_interval",
        "aliases": ("pr_interval", "PR_interval"),
        "unit": "ms",
        "low": 120.0,
        "high": 200.0,
        "high_exclusive": False,
        # Mason et al. 2007 Part II statement 80 Short PR interval — below the 120 ms normal floor.
        "plaus_low": 80.0,
        # Mason et al. 2007 Part II statements 82–88 — marked PR prolongation in AV block.
        "plaus_high": 500.0,
    },
    {
        "id": "QRS",
        "label": "QRS",
        "metric": "qrs_duration",
        "aliases": ("qrs_duration", "QRS_duration"),
        "unit": "ms",
        "low": None,
        "high": 120.0,
        "high_exclusive": True,
        # Kligfield et al. 2007 Part I — CSE 6 ms wave-recognition limit; fused QRS plausibility floor.
        "plaus_low": 40.0,
        # Mason et al. 2007 Part II statements 104–107 — complete BBB / IVCD durations.
        "plaus_high": 200.0,
    },
    {
        "id": "QT",
        "label": "QT",
        "metric": "qt_interval",
        "aliases": ("qt_interval", "QT_interval"),
        "unit": "ms",
        "low": 350.0,
        "high": 450.0,
        "high_exclusive": False,
        # Kligfield et al. 2007 Part I — QT must exceed QRS; 200 ms lower plausibility at extreme rates.
        "plaus_low": 200.0,
        # Mason et al. 2007 Part II statement 148 Prolonged QT interval.
        "plaus_high": 600.0,
    },
    {
        "id": "QTc",
        "label": "QTc",
        "metric": "qtc_bazett",
        "aliases": ("qtc_bazett", "qtc_fridericia", "QTc_Bazett", "QTc_Fridericia", "qtc"),
        "unit": "ms",
        "low": None,
        # No general normal limit is stored in the KB or copied from a cited
        # source. Mason et al. 2007 Part II names Prolonged QT interval without
        # a millisecond cut-off. Diagnosis-specific KB formulas are not used
        # as a normal-range high for this row.
        "high": None,
        "high_exclusive": True,
        # Mason et al. 2007 Part II statement 149 Short QT interval — syndromic short QT above ~250 ms.
        "plaus_low": 250.0,
        # Mason et al. 2007 Part II Table 4 code 404 — prolonged QT/QTc repolarization change.
        "plaus_high": 600.0,
    },
    {
        "id": "axis",
        "label": "axis",
        "metric": None,
        "aliases": ("qrs_axis", "heart_axis", "axis"),
        "unit": "deg",
        # Normal mean frontal QRS axis −30° to +90°: Surawicz et al.
        # Circulation 2009;119:e235-e240 (AHA/ACCF/HRS Part III).
        "low": -30.0,
        "high": 90.0,
        "high_exclusive": False,
    },
)

# Report-only "implausible" bounds (STA-475 D13), keyed by spec id: (low, high).
# Every constant below is an ENGINEERING choice, not a physiological fact. The
# reason for the new ones is a margin above reported clinical extremes, so a rare
# but real tracing (PR 704 ms in AV block, QTc 816 ms, QRS 250 ms, HR 25 bpm in
# marked bradycardia) is not marked implausible. ``plaus_low`` / ``plaus_high`` on
# MEASUREMENT_SPECS stay as they are for the signal-check routing (R1).
REPORT_HR_FLOOR_BPM = 15.0  # engineering: margin below reported clinical extremes
REPORT_PR_HIGH_MS = 1000.0  # engineering: margin above reported clinical extremes
REPORT_QRS_HIGH_MS = 400.0  # engineering: margin above reported clinical extremes
REPORT_QTC_HIGH_MS = 900.0  # engineering: margin above reported clinical extremes
REPORT_QT_ABSOLUTE_CAP_MS = 1000.0  # engineering: margin above reported clinical extremes
# Engineering choices that keep today's numbers (own constants, not plaus_*):
REPORT_HR_HIGH_BPM = 200.0
REPORT_PR_LOW_MS = 80.0
REPORT_QRS_LOW_MS = 40.0
REPORT_QT_LOW_MS = 200.0
REPORT_QTC_LOW_MS = 250.0

REPORT_IMPOSSIBLE_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "rate": (REPORT_HR_FLOOR_BPM, REPORT_HR_HIGH_BPM),
    "PR": (REPORT_PR_LOW_MS, REPORT_PR_HIGH_MS),
    "QRS": (REPORT_QRS_LOW_MS, REPORT_QRS_HIGH_MS),
    "QT": (REPORT_QT_LOW_MS, REPORT_QT_ABSOLUTE_CAP_MS),
    "QTc": (REPORT_QTC_LOW_MS, REPORT_QTC_HIGH_MS),
}

STATUS_NORMAL = "normal"
STATUS_ABNORMAL = "abnormal"
STATUS_NOT_MEASURED = "not_measured"
STATUS_NOT_COMPUTED = "not_computed"
STATUS_NOT_ASSESSED = "not_assessed"
STATUS_NEEDS_SOURCE = "needs_source"
STATUS_IMPLAUSIBLE = "implausible"

CUTOFF_NEEDS_SOURCE = "cut-off needs a source"

_PREFERRED_LEADS = ("II", "I", "aVF", "V2", "V5", "V1", "V3", "V4", "V6", "III", "aVL", "aVR")


def median_of(nums: Sequence[float]) -> float | None:
    """The one statistic that stands for a feature in the report (median)."""
    values = [
        float(item)
        for item in nums
        if isinstance(item, (int, float)) and not isinstance(item, bool)
    ]
    if not values:
        return None
    values.sort()
    return values[len(values) // 2]


def feature_display_value(payload: Mapping[str, Any] | None) -> float | None:
    """Median of a resolved feature payload, including a ``by_lead`` fallback."""
    if not isinstance(payload, Mapping):
        return None
    value = payload.get("median")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    by_lead = payload.get("by_lead") if isinstance(payload.get("by_lead"), dict) else {}
    for row in by_lead.values():
        if not isinstance(row, dict):
            continue
        nested = row.get("median")
        if isinstance(nested, (int, float)) and not isinstance(nested, bool):
            return float(nested)
    return None


def _aliases_of(spec: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(str(item).lower() for item in (spec.get("aliases") or ()) if str(item).strip())


def _stem_matches(stem: str, ident: str, aliases: Sequence[str]) -> bool:
    stem_l = str(stem or "").lower()
    ident_l = str(ident or "").lower()
    for alias in aliases:
        if stem_l == alias or ident_l == alias:
            return True
        if stem_l.startswith(f"{alias}_") or ident_l.startswith(f"{alias}_"):
            return True
    return False


def value_in_normal_range(value: float, spec: Mapping[str, Any]) -> bool:
    low = spec.get("low")
    high = spec.get("high")
    exclusive = bool(spec.get("high_exclusive"))
    if low is not None and value < float(low):
        return False
    if high is not None:
        bound = float(high)
        if exclusive and value >= bound:
            return False
        if not exclusive and value > bound:
            return False
    return True


def value_in_plausible_range(value: float, spec: Mapping[str, Any]) -> bool:
    """Physiologic plausibility band (``plaus_low`` / ``plaus_high``) when present."""
    plaus_low = spec.get("plaus_low")
    plaus_high = spec.get("plaus_high")
    if plaus_low is None and plaus_high is None:
        return True
    if plaus_low is not None and value < float(plaus_low):
        return False
    if plaus_high is not None and value > float(plaus_high):
        return False
    return True


def _measurement_problem_phrases(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    phrases: list[str] = []
    for row in rows:
        if str(row.get("status") or "") != STATUS_IMPLAUSIBLE:
            continue
        label = str(row.get("label") or "").strip()
        display = str(row.get("display") or "").strip()
        unit = str(row.get("unit") or "").strip()
        text = f"{label} {display}".strip()
        if unit:
            text = f"{text} {unit}"
        phrases.append(f"{text} (implausible)")
    return phrases


def _as_floats(raw: Any) -> list[float]:
    if raw is None:
        return []
    if isinstance(raw, bool):
        return []
    if isinstance(raw, (int, float)):
        value = float(raw)
        return [value] if np.isfinite(value) else []
    try:
        arr = np.asarray(raw, dtype=float).ravel()
    except (TypeError, ValueError):
        return []
    return [float(item) for item in arr.tolist() if np.isfinite(item)]


def _available_leads(signal: Mapping[str, Any], heartbeats: Sequence[HeartbeatRecord]) -> list[str]:
    channels = signal.get("channels") if isinstance(signal.get("channels"), Mapping) else {}
    beat_leads: set[str] = set()
    for beat in heartbeats:
        beat_leads.update(str(lead) for lead in beat.leads)
    present = {str(lead) for lead in channels if str(lead) in beat_leads}
    ordered = [lead for lead in _PREFERRED_LEADS if lead in present]
    extra = sorted(lead for lead in present if lead not in set(ordered))
    return ordered + extra


def _window_samples(case: Mapping[str, Any], fs: float) -> tuple[int, int] | None:
    recording = case.get("recording") if isinstance(case.get("recording"), Mapping) else {}
    start_s = recording.get("window_start_s")
    end_s = recording.get("window_end_s")
    if start_s is None or end_s is None or fs <= 0:
        return None
    try:
        start = int(float(start_s) * float(fs))
        end = int(float(end_s) * float(fs))
    except (TypeError, ValueError):
        return None
    if end <= start:
        return None
    return start, end


def _beat_in_window(beat: HeartbeatRecord, start: int, end: int) -> bool:
    peak = beat_r_peak_sample(beat)
    if peak is None:
        center = int(round(beat.boundary.center()))
        return start <= center < end
    return start <= int(peak) < end


def _load_signal_for_case(signal_id: str) -> dict[str, Any] | None:
    try:
        from reasoning.seed import _settings
        from symptom_detection.signal_eval import load_agent_signal

        settings = _settings()
        loaded = load_agent_signal(
            signal_id,
            settings.signal_root_resolved,
            settings.uploaded_signal_root_resolved,
        )
    except Exception:
        return None
    channels = getattr(loaded, "signal", None)
    fs = getattr(loaded, "sampling_rate", None)
    if not isinstance(channels, Mapping) or not fs:
        return None
    return {"sampling_rate": int(fs), "channels": dict(channels)}


def consumed_delineation_beats(case: Mapping[str, Any]) -> list[HeartbeatRecord] | None:
    """Beats of the delineation artifact the run consumed (``selected_delineation``), else None.

    An evaluation run reads these, never the global delineation cache: the report shows the
    beats the run reasoned on, whatever the cache state.
    """
    selected = case.get("selected_delineation")
    if not isinstance(selected, Mapping) or not selected.get("digest"):
        return None
    from symptom_detection.delineation_selection import beat_from_canonical

    return [
        beat_from_canonical(row)
        for row in selected.get("beats") or []
        if isinstance(row, Mapping)
    ]


def resolve_report_waveform(
    case: Mapping[str, Any],
    *,
    signal: Mapping[str, Any] | None = None,
    heartbeats: Sequence[HeartbeatRecord] | None = None,
    entries: Sequence[Mapping[str, Any]] = (),
) -> tuple[Mapping[str, Any] | None, list[HeartbeatRecord]]:
    """Signal + heartbeats for the measurement table, independent of rule traces."""
    if signal is not None and heartbeats is not None:
        return signal, list(heartbeats)
    injected = case.get("measurement_waveform")
    if isinstance(injected, Mapping):
        inj_signal = injected.get("signal")
        inj_beats = injected.get("heartbeats")
        if inj_signal is not None and inj_beats is not None:
            return inj_signal, list(inj_beats)
    signal_id = signal_id_of(case)
    if not signal_id:
        return None, []
    consumed = consumed_delineation_beats(case)
    if consumed is not None:
        beats = consumed
    else:
        from symptom_detection.delineation_cache import NotRecorded, recorded_delineation

        found = recorded_delineation(case)
        entry = None if isinstance(found, NotRecorded) else found
        beats = list(entry.beats) if entry is not None else []
    from reasoning import effective_beats

    beats = [
        item.payload
        for item in effective_beats.effective_beat_list(
            [(effective_beats.beat_peak(beat), beat) for beat in sorted(beats, key=lambda b: b.boundary.start)],
            entries,
        )
    ]
    if not beats:
        return None, []
    loaded = _load_signal_for_case(signal_id)
    if loaded is None:
        return None, []
    window = _window_samples(case, float(loaded["sampling_rate"]))
    if window is not None:
        start, end = window
        beats = [beat for beat in beats if _beat_in_window(beat, start, end)]
    if not beats:
        return loaded, []
    return loaded, beats


def _empty_row(spec: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": spec["id"],
        "label": spec["label"],
        "unit": str(spec.get("unit") or ""),
        "value": None,
        "n": 0,
        "display": NOT_COMPUTED,
        "status": STATUS_NOT_COMPUTED,
        "leads": [],
    }


def value_within_report_bounds(value: float, spec: Mapping[str, Any]) -> bool:
    """Report-only bound (STA-475 D13): False only outside the engineering margin.

    ``plaus_low`` / ``plaus_high`` stay for the signal-check routing. The report
    reads ``REPORT_IMPOSSIBLE_BOUNDS`` instead (engineering constants, a margin
    beyond reported clinical extremes, not physiological facts).
    """
    bounds = REPORT_IMPOSSIBLE_BOUNDS.get(str(spec.get("id") or ""))
    if bounds is None:
        return True
    low, high = bounds
    if low is not None and value < low:
        return False
    if high is not None and value > high:
        return False
    return True


def _status_for_value(value: float, spec: Mapping[str, Any]) -> str:
    if not value_within_report_bounds(value, spec):
        return STATUS_IMPLAUSIBLE
    if value_in_normal_range(value, spec):
        return STATUS_NORMAL
    return STATUS_ABNORMAL


def _sourced_cutoff_note(spec: Mapping[str, Any], value: float, status: str) -> tuple[str, str, Any, str, str]:
    """Classify a numeric row from the spec bounds only.

    A spec with neither ``low`` nor ``high`` has no cited/KB cut-off, so the
    row is ``needs_source`` (unless already implausible). A ``cutoff_source``
    on the spec is shown with the bound; no measurement id is special-cased.
    """
    unit = str(spec.get("unit") or "")
    source = str(spec.get("cutoff_source") or "").strip()
    low = spec.get("low")
    high = spec.get("high")
    display = f"{value:g}"
    if low is None and high is None:
        if status == STATUS_IMPLAUSIBLE:
            return status, display, None, source, ""
        note = CUTOFF_NEEDS_SOURCE
        return STATUS_NEEDS_SOURCE, f"{display} ({note})", None, source, note
    if source and high is not None:
        note = f"cut-off {float(high):g} {unit} ({source})".strip()
        return status, f"{display} ({note})", high, source, note
    if source and low is not None:
        note = f"cut-off {float(low):g} {unit} ({source})".strip()
        return status, f"{display} ({note})", low, source, note
    return status, display, high, source, ""


def _lead_independent_metric(spec: Mapping[str, Any]) -> bool:
    """True when the metric ignores lead (``NUMERICAL_METRICS`` / RR-based)."""
    metric = str(spec.get("metric") or "").strip().lower()
    return bool(metric) and metric in NUMERICAL_METRICS


def _interval_row(
    spec: Mapping[str, Any],
    signal: Mapping[str, Any],
    heartbeats: Sequence[HeartbeatRecord],
    metric_results: Mapping[tuple[str, str], Mapping[str, Any]],
) -> dict[str, Any]:
    metric = str(spec.get("metric") or "")
    unit = str(spec.get("unit") or "")
    leads = _available_leads(signal, heartbeats)
    lead_rows: list[dict[str, Any]] = []
    all_values: list[float] = []
    per_lead = not _lead_independent_metric(spec)
    for lead in leads:
        payload = metric_results.get((lead, metric))
        if not isinstance(payload, Mapping):
            continue
        values = _as_floats(payload.get("number") if "number" in payload else payload.get("values"))
        if not values:
            continue
        median = median_of(values)
        if median is None:
            continue
        if per_lead:
            lead_rows.append(
                {
                    "lead": lead,
                    "value": median,
                    "n": len(values),
                    "unit": unit,
                    "id": f"{metric}_{lead}",
                }
            )
        all_values.extend(values)
    overall = median_of(all_values)
    if overall is None:
        return _empty_row(spec)
    status = _status_for_value(overall, spec)
    status, display, cutoff, cutoff_source, cutoff_note = _sourced_cutoff_note(spec, overall, status)
    return {
        "id": spec["id"],
        "label": spec["label"],
        "unit": unit,
        "value": overall,
        "n": len(all_values),
        "display": display,
        "status": status,
        "leads": lead_rows,
        "cutoff": cutoff,
        "cutoff_source": cutoff_source,
        "cutoff_note": cutoff_note,
    }


def _axis_row(
    spec: Mapping[str, Any],
    signal: Mapping[str, Any],
    heartbeats: Sequence[HeartbeatRecord],
) -> dict[str, Any]:
    raw = frontal_qrs_axis_degrees(signal, heartbeats)
    if raw is None or not np.isfinite(raw):
        return _empty_row(spec)
    value = float(round(raw))
    status = _status_for_value(value, spec)
    status, display, cutoff, cutoff_source, cutoff_note = _sourced_cutoff_note(spec, value, status)
    return {
        "id": spec["id"],
        "label": spec["label"],
        "unit": str(spec.get("unit") or "deg"),
        "value": value,
        "n": len(heartbeats),
        "display": display,
        "status": status,
        "leads": [],
        "cutoff": cutoff,
        "cutoff_source": cutoff_source,
        "cutoff_note": cutoff_note,
    }


def _qrs_onset_fallback(signal: Mapping[str, Any], heartbeats: Sequence[HeartbeatRecord]) -> bool:
    if any(str(getattr(beat, "baseline_fallback", "") or "") == BASELINE_FALLBACK_QRS_ONSET for beat in heartbeats):
        return True
    metadata = signal.get("metadata") if isinstance(signal.get("metadata"), Mapping) else {}
    if isinstance(metadata, Mapping) and str(metadata.get("baseline_fallback") or "") == BASELINE_FALLBACK_QRS_ONSET:
        return True
    return False


def _p_flags_by_lead(heartbeats: Sequence[HeartbeatRecord]) -> dict[str, list[bool | None]]:
    leads: list[str] = []
    seen: set[str] = set()
    for beat in heartbeats:
        for lead in beat.leads:
            name = str(lead)
            if name not in seen:
                seen.add(name)
                leads.append(name)
    return {lead: [p_precedes_qrs(beat, lead) for beat in heartbeats] for lead in leads}


def _rhythm_display_for_missing_p(
    payload: Mapping[str, Any],
    signal: Mapping[str, Any],
    heartbeats: Sequence[HeartbeatRecord],
) -> tuple[str, str] | None:
    """Report-only: tell delineator P misses apart from P absence.

    Returns ``(display, status)`` when the row must not be called abnormal,
    otherwise ``None`` so the existing rhythm_inputs label is kept.
    """
    label = str(payload.get("label") or "")
    if label == SINUS_RHYTHM_LABEL:
        return None
    n = len(heartbeats)
    if n <= 0:
        return None
    chosen = str(payload.get("lead") or "")
    by_lead = _p_flags_by_lead(heartbeats)
    rhythm_flags = by_lead.get(chosen) or []
    missing_on_rhythm = [index for index, flag in enumerate(rhythm_flags) if flag is False]
    present_elsewhere = any(
        any(flags[index] is True for lead, flags in by_lead.items() if lead != chosen and index < len(flags))
        for index in missing_on_rhythm
    )
    fallback = _qrs_onset_fallback(signal, heartbeats)
    any_p = any(flag is True for flags in by_lead.values() for flag in flags)
    if not missing_on_rhythm and any_p:
        return None
    if present_elsewhere or fallback:
        k = len(missing_on_rhythm)
        why: list[str] = []
        if present_elsewhere:
            why.append("P present on other leads")
        if fallback:
            why.append(f"delineator baseline_fallback={BASELINE_FALLBACK_QRS_ONSET}")
        reason = "; ".join(why)
        display = f"P not detected on {k} of {n} beats"
        if reason:
            display = f"{display} ({reason})"
        return display, STATUS_NOT_ASSESSED
    if not any_p and not fallback:
        regular = bool(payload.get("rr_regular"))
        prefix = "regular" if regular else "irregular"
        return f"{prefix}; P absent", STATUS_ABNORMAL
    if label == MIXED_P_LABEL and not present_elsewhere and not fallback:
        return None
    return None


def _rhythm_row(
    spec: Mapping[str, Any],
    signal: Mapping[str, Any],
    heartbeats: Sequence[HeartbeatRecord],
) -> dict[str, Any]:
    try:
        fs = float(signal.get("sampling_rate"))
    except (TypeError, ValueError):
        return _empty_row(spec)
    payload = rhythm_inputs(heartbeats, fs)
    if not payload:
        return _empty_row(spec)
    label = str(payload.get("label") or "")
    if not label:
        return _empty_row(spec)
    status = STATUS_NORMAL if label == SINUS_RHYTHM_LABEL else STATUS_ABNORMAL
    display = label
    override = _rhythm_display_for_missing_p(payload, signal, heartbeats)
    if override is not None:
        display, status = override
    return {
        "id": spec["id"],
        "label": spec["label"],
        "unit": "",
        "value": None,
        "n": int(payload.get("n") or 0),
        "display": display,
        "status": status,
        "leads": [],
        "p_before_each_qrs": bool(payload.get("p_before_each_qrs")),
        "rr_regular": bool(payload.get("rr_regular")),
    }


def _metric_key_map() -> dict[str, str]:
    keys: dict[str, str] = {}
    for name in list(NUMERICAL_METRICS) + list(VECTOR_METRICS):
        text = str(name)
        keys[text.lower()] = text
    return keys


def _covered_measurement_ids() -> set[str]:
    covered: set[str] = set()
    for spec in MEASUREMENT_SPECS:
        covered.add(str(spec.get("id") or "").lower())
        metric = spec.get("metric")
        if metric:
            covered.add(str(metric).lower())
        for alias in spec.get("aliases") or ():
            covered.add(str(alias).lower())
    return covered


def _feature_refs_for_evaluated_diagnoses(case: Mapping[str, Any]) -> list[str]:
    """Signal-derived feature names that present or evaluated diagnoses depend on."""
    from reasoning.case_builder import MATH_STATUS_PENDING, candidate_math_status
    from reasoning.case_reads import case_reads, diagnosis_rule_ids
    from reasoning.preclose import _expression_cutoffs

    reads = case_reads(dict(case))
    diagnoses = reads.get("diagnoses") if isinstance(reads.get("diagnoses"), dict) else {}
    rules = reads.get("rules") if isinstance(reads.get("rules"), dict) else {}
    found: list[str] = []
    seen: set[str] = set()
    for dx_id, row in diagnoses.items():
        status = candidate_math_status(case, str(dx_id))
        ledger_status = str((row or {}).get("status") or "").strip().lower()
        evaluated = bool(status) and status != MATH_STATUS_PENDING
        if not evaluated and ledger_status not in {"present", "absent", "undetermined"}:
            continue
        for rule_id in diagnosis_rule_ids(dict(case), str(dx_id)):
            rule = rules.get(rule_id) if isinstance(rules.get(rule_id), dict) else {}
            formula = str((rule or {}).get("formula") or "")
            for name, _op, _cut in _expression_cutoffs(formula):
                text = str(name or "").strip()
                if text and text not in seen:
                    seen.add(text)
                    found.append(text)
            for trace in (rule or {}).get("triggered_symptoms") or []:
                if not isinstance(trace, dict):
                    continue
                node = str(trace.get("node_name") or "").strip()
                if node and node not in seen:
                    seen.add(node)
                    found.append(node)
    return found


def extra_measurement_specs(case: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One generic spec per KB-dependent metric not already in MEASUREMENT_SPECS."""
    from reasoning.case_reads import split_feature_id

    extras: list[dict[str, Any]] = []
    seen: set[str] = set()
    covered = _covered_measurement_ids()
    metrics = _metric_key_map()
    for name in _feature_refs_for_evaluated_diagnoses(case):
        stem, _lead = split_feature_id(name)
        key = str(stem or name).strip()
        if not key or key.lower() in covered or key.lower() in seen:
            continue
        metric = metrics.get(key.lower())
        if metric is None:
            continue
        seen.add(key.lower())
        extras.append(
            {
                "id": metric,
                "label": metric.replace("_", " "),
                "metric": metric,
                "aliases": (metric, key, name),
                "unit": unit_for_feature(metric) or "",
                "low": None,
                "high": None,
                "high_exclusive": False,
            }
        )
    return extras


logger = logging.getLogger(__name__)

STAMP_MISSING_TEXT = "delineation stamp missing"


def _not_recorded_text(case: Mapping[str, Any]) -> str:
    """Why the table has no beats.

    A case that already holds beats (``beat_index.count > 0`` and
    ``delineation_status == "ok"``) but has no delineation stamp is a seed bug.
    It is logged as an error and shown as ``STAMP_MISSING_TEXT``, never as
    "delineation not recorded". A stamp whose cache entry is gone is named
    (signal, strategy, digest).
    """
    from symptom_detection.delineation_cache import NotRecorded, recorded_identity

    index = case.get("beat_index") if isinstance(case.get("beat_index"), Mapping) else {}
    evaluability = case.get("evaluability") if isinstance(case.get("evaluability"), Mapping) else {}
    try:
        count = int(index.get("count") or 0)
    except (TypeError, ValueError):
        count = 0
    identity = recorded_identity(case)
    if isinstance(identity, NotRecorded):
        if count > 0 and str(evaluability.get("delineation_status") or "") == "ok":
            logger.error(
                "case has %d beats and delineation_status ok but no delineation stamp; the seed must write it",
                count,
            )
            return f"{STAMP_MISSING_TEXT}: the case has {count} beats but no recorded delineation"
        return NotRecorded.reason
    signal_id, strategy, digest = identity
    return f"{NotRecorded.reason}: no cache entry for signal {signal_id}, strategy {strategy}, digest {digest}"


def collect_measurement_rows(
    case: Mapping[str, Any],
    *,
    signal: Mapping[str, Any] | None = None,
    heartbeats: Sequence[HeartbeatRecord] | None = None,
    entries: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Named measurements plus generic rows for KB-dependent signal features."""
    extras = extra_measurement_specs(case)
    specs = list(MEASUREMENT_SPECS) + extras
    from symptom_detection.delineation_cache import NotRecorded, recorded_delineation

    waveform, beats = resolve_report_waveform(case, signal=signal, heartbeats=heartbeats, entries=entries)
    recorded = None if consumed_delineation_beats(case) is not None else recorded_delineation(case)
    if signal is None and heartbeats is None and isinstance(recorded, NotRecorded) and not beats:
        text = _not_recorded_text(case)
        rows = [_empty_row(spec) for spec in specs]
        for row in rows:
            row["display"] = text
        return rows
    if waveform is None or not beats:
        return [_empty_row(spec) for spec in specs]
    leads = _available_leads(waveform, beats)
    requested: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for spec in specs:
        metric = spec.get("metric")
        if not metric:
            continue
        chosen = [leads[0]] if leads and _lead_independent_metric(spec) else leads
        for lead in chosen:
            pair = (lead, str(metric))
            if pair in seen:
                continue
            seen.add(pair)
            requested.append(pair)
    try:
        metric_results = compute_ecg_metrics(waveform, list(beats), requested) if requested else {}
    except Exception:
        metric_results = {}
    rows: list[dict[str, Any]] = []
    for spec in specs:
        ident = str(spec["id"])
        if ident == "rhythm":
            rows.append(_rhythm_row(spec, waveform, beats))
        elif ident == "axis":
            rows.append(_axis_row(spec, waveform, beats))
        else:
            rows.append(_interval_row(spec, waveform, beats, metric_results))
    return rows


def render_within_normal_limits_line(rows: Sequence[Mapping[str, Any]]) -> str:
    """Computed WNL line. Uncomputed items are named; abnormal and implausible items are omitted."""
    normal = [str(row.get("label") or "") for row in rows if row.get("status") == STATUS_NORMAL]
    missing = [
        str(row.get("label") or "")
        for row in rows
        if row.get("status") in {STATUS_NOT_COMPUTED, STATUS_NOT_MEASURED}
    ]
    not_assessed = [
        f"{row.get('label')} ({row.get('display')})"
        for row in rows
        if row.get("status") == STATUS_NOT_ASSESSED and str(row.get("label") or "").strip()
    ]
    needs_source = [
        str(row.get("label") or "")
        for row in rows
        if row.get("status") == STATUS_NEEDS_SOURCE
    ]
    problems = _measurement_problem_phrases(rows)
    normal = [name for name in normal if name]
    missing = [name for name in missing if name]
    needs_source = [name for name in needs_source if name]
    if normal:
        head = "Within normal limits: " + ", ".join(normal)
    else:
        head = "Within normal limits: none"
    tail = f"{head}."
    extras: list[str] = []
    if missing:
        extras.append(f"Not computed by the pipeline: {', '.join(missing)}")
    if not_assessed:
        extras.append(f"Not assessed: {', '.join(not_assessed)}")
    if needs_source:
        extras.append(f"Cut-off needs a source: {', '.join(needs_source)}")
    if extras:
        tail = f"{head}. {'. '.join(extras)}."
    if problems:
        tail = f"{tail[:-1]} Measurement problems: {', '.join(problems)}."
    return tail


def render_measurements_table(rows: Sequence[Mapping[str, Any]], *, beats: int) -> str:
    """Fixed named-row table. Missing values are ``not computed by the pipeline``."""
    del beats
    lines = [
        "| Measurement | Lead | Value | Unit | n |",
        "|---|---|---|---|---:|",
    ]
    any_row = False
    for row in rows:
        leads = row.get("leads") if isinstance(row.get("leads"), list) else []
        if leads:
            for lead_row in leads:
                if not isinstance(lead_row, dict):
                    continue
                any_row = True
                lead = str(lead_row.get("lead") or "")
                value = lead_row.get("value")
                display = f"{value:g}" if isinstance(value, (int, float)) else NOT_COMPUTED
                unit = str(lead_row.get("unit") or row.get("unit") or "")
                n = lead_row.get("n") or ""
                lines.append(
                    f"| {row.get('label')} | {lead} | {display} | {unit} | {n} |"
                )
            note = str(row.get("cutoff_note") or "").strip()
            if note:
                any_row = True
                lines.append(
                    f"| {row.get('label')} |  | {note} | {row.get('cutoff_source') or ''} |  |"
                )
            continue
        any_row = True
        lines.append(
            f"| {row.get('label')} |  | {row.get('display') or NOT_COMPUTED} | {row.get('unit') or ''} | {row.get('n') or ''} |"
        )
    if not any_row:
        return "No measurement rows."
    return "\n".join(lines)


def build_measurement_sections(
    case: Mapping[str, Any],
    *,
    beats: int,
    signal: Mapping[str, Any] | None = None,
    heartbeats: Sequence[HeartbeatRecord] | None = None,
    entries: Sequence[Mapping[str, Any]] = (),
) -> tuple[dict[str, Any], dict[str, Any]]:
    rows = collect_measurement_rows(case, signal=signal, heartbeats=heartbeats, entries=entries)
    named_ids = {str(spec["id"]) for spec in MEASUREMENT_SPECS}
    named_rows = [row for row in rows if str(row.get("id") or "") in named_ids]
    wnl = {
        "owner": "code",
        "title": "Within normal limits",
        "body": render_within_normal_limits_line(named_rows),
        "fold_target": "measurements",
        "open": False,
        "items": [
            {
                "id": row["id"],
                "label": row["label"],
                "status": row["status"],
                "display": row["display"],
            }
            for row in named_rows
        ],
    }
    measurements = {
        "owner": "code",
        "title": "Measurements",
        "body": render_measurements_table(rows, beats=beats),
        "folds": [],
        "open": False,
        "items": list(rows),
    }
    return wnl, measurements
