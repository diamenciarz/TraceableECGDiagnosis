"""Code checks that run before the signal-check agent.

``SIGNAL_CHECKS`` is the one table of routing bounds. A flag only routes the
signal-check agent to something worth a look; it never gates and it never changes
the report's own ``implausible`` status. Interval and rate bounds are imported
from ``MEASUREMENT_SPECS`` (``plaus_low`` / ``plaus_high``), not restated.

A check that cannot run is itself a flag (``check_unavailable``): when code cannot
look, the agent looks. Nothing here raises to the phase.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from reasoning.case_reads import case_reads, split_feature_id
from reasoning.refs import canonicalize_lead, compact_ordinals
from reasoning.report_measurements import MEASUREMENT_SPECS, _aliases_of, _stem_matches
from reasoning.run_state import CASE_STORE, ReasoningRunState
from symptom_detection.ecg_features import MM_PER_MV

STATUS_ENGINEERING = "engineering"
STATUS_DERIVED = "derived"
CHECK_STATUSES = (STATUS_ENGINEERING, STATUS_DERIVED)

KIND_RANGE = "range"
KIND_CROSS_LEAD = "cross_lead"
KIND_DELINEATION = "delineation"
KIND_UNAVAILABLE = "check_unavailable"

AMPLITUDE_LIMIT_MV = 5.0
LIMB_TOLERANCE_MV = 0.075
_MS_PER_MINUTE = 60_000.0

_BAD = (TypeError, ValueError, KeyError, AttributeError, IndexError, OSError, ArithmeticError)

_ARTIFACT_BY_RUN: dict[str, Mapping[str, Any]] = {}


def _spec(spec_id: str) -> Mapping[str, Any]:
    for spec in MEASUREMENT_SPECS:
        if spec["id"] == spec_id:
            return spec
    raise KeyError(spec_id)


def _plaus_row(check_id: str, spec_id: str, reason: str) -> dict[str, Any]:
    spec = _spec(spec_id)
    return {
        "id": check_id,
        "kind": KIND_RANGE,
        "feature": spec_id,
        "unit": spec["unit"],
        "low": spec["plaus_low"],
        "high": spec["plaus_high"],
        "source": f"MEASUREMENT_SPECS[{spec_id}] plaus_low/plaus_high (imported, not restated)",
        "status": STATUS_ENGINEERING,
        "reason": reason,
    }


_RATE = _spec("rate")

# One row per check. Bounds in the first five rows and in delin.rr come from the
# imported ``plaus_*`` constants; 5 mV and 0.075 mV are the only numbers written here.
SIGNAL_CHECKS: tuple[dict[str, Any], ...] = (
    _plaus_row("range.rate", "rate", "A window-mean rate outside the plausibility band may be an interval error or an extreme rhythm."),
    _plaus_row("range.pr", "PR", "A PR outside the band is usually a P-wave fiducial error."),
    _plaus_row("range.qrs", "QRS", "A QRS duration outside the band is usually a QRS onset or offset error."),
    _plaus_row("range.qt", "QT", "A QT outside the band is usually a T-end fiducial error."),
    _plaus_row("range.qtc", "QTc", "A QTc outside the band may be a QT or RR error."),
    {
        "id": "range.amplitude",
        "kind": KIND_RANGE,
        "feature": "unit mm or mV",
        "unit": "mV",
        "low": None,
        "high": AMPLITUDE_LIMIT_MV,
        "source": (
            "Engineering plausibility limit: about the +-5 mV input range of a diagnostic ECG front end "
            "(IEC 60601-2-25:2011 clause 201.12.4.107.2, secondary sources; the clause text was not read). "
            "A minimum guaranteed linear range, far above any real J-point deviation."
        ),
        "status": STATUS_ENGINEERING,
        "reason": "An amplitude above 5 mV (50 mm) is an artefact or a unit error.",
    },
    {
        "id": "xlead.limb",
        "kind": KIND_CROSS_LEAD,
        "feature": "II-(I+III)",
        "unit": "mV",
        "low": None,
        "high": LIMB_TOLERANCE_MV,
        "source": (
            "Engineering tolerance, about 15 times the cleaned Einthoven residual measured on the demo slices "
            "(2.0 to 5.2 uV). Detects limb channels that do not obey the identity (label swap, per-lead processing, "
            "separate gain, clipping); it is not a test of electrode reversal."
        ),
        "status": STATUS_ENGINEERING,
        "reason": "Limb channels that break II = I + III were not recorded together.",
    },
    {
        "id": "delin.rr",
        "kind": KIND_DELINEATION,
        "feature": "RR",
        "unit": "ms",
        "low": _MS_PER_MINUTE / float(_RATE["plaus_high"]),
        "high": _MS_PER_MINUTE / float(_RATE["plaus_low"]),
        "source": "range.rate bounds converted to RR (60000 / bpm)",
        "status": STATUS_DERIVED,
        "reason": "An RR outside the rate band means a missed or spurious R peak, or real SVT, flutter, pauses or AV block; that costs one agent run.",
    },
    {
        "id": "delin.lead_status",
        "kind": KIND_DELINEATION,
        "feature": "lead_status",
        "unit": "",
        "low": None,
        "high": None,
        "source": "The delineation artifact's per-lead status; anything but 'delineated' means that lead has no fiducials.",
        "status": STATUS_ENGINEERING,
        "reason": "A lead that was not delineated cannot be measured.",
    },
    {
        "id": "delin.no_qrs",
        "kind": KIND_DELINEATION,
        "feature": "no_qrs_ranges",
        "unit": "",
        "low": None,
        "high": None,
        "source": "The delineation artifact's no_qrs_ranges, or evaluability.delineation_status == no_qrs.",
        "status": STATUS_ENGINEERING,
        "reason": "Stretches with no detectable QRS leave rules unevaluable.",
    },
    {
        "id": "delin.status",
        "kind": KIND_DELINEATION,
        "feature": "delineation_status",
        "unit": "",
        "low": None,
        "high": None,
        "source": "evaluability.delineation_status on the case store (ok / no_qrs / missing).",
        "status": STATUS_ENGINEERING,
        "reason": "Delineation did not finish cleanly.",
    },
)


def _row(check_id: str) -> Mapping[str, Any] | None:
    for row in SIGNAL_CHECKS:
        if row["id"] == check_id:
            return row
    return None


# --- the delineation artifact -------------------------------------------------


def bind_selected_delineation(run_dir: Path | str, artifact: Mapping[str, Any]) -> None:
    """Remember the delineation artifact a run consumed, keyed by its digest.

    The seed calls this with the artifact it was given. The checks read it back by
    the digest the case names; a run that was never given one has none.
    """
    _ARTIFACT_BY_RUN[str(Path(run_dir).resolve())] = dict(artifact)


def selected_delineation_artifact(state: ReasoningRunState, case: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The artifact named by ``case.selected_delineation.digest``, or ``None``."""
    selected = case.get("selected_delineation") if isinstance(case.get("selected_delineation"), Mapping) else {}
    digest = str(selected.get("digest") or "").strip()
    if not digest:
        return None
    artifact = _ARTIFACT_BY_RUN.get(str(Path(state.run_dir).resolve()))
    if artifact is None or str(artifact.get("digest") or "") != digest:
        return None
    return artifact


# --- flag construction ----------------------------------------------------------


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def _round(value: float, digits: int = 3) -> float:
    return round(float(value), digits)


def _limit(row: Mapping[str, Any], *, unit: str | None = None, low: Any = None, high: Any = None) -> dict[str, Any]:
    return {
        "low": row.get("low") if low is None else low,
        "high": row.get("high") if high is None else high,
        "unit": row.get("unit") if unit is None else unit,
        "status": row.get("status"),
        "source": row.get("source"),
    }


def unavailable_flag(check_id: str, why: str) -> dict[str, Any]:
    row = _row(check_id)
    return {
        "id": f"{check_id}:unavailable",
        "check": check_id,
        "kind": KIND_UNAVAILABLE,
        "feature": row.get("feature") if row else None,
        "lead": None,
        "beats": None,
        "message": f"{check_id} could not run: {why}. The agent looks instead.",
    }


def _features(case: Mapping[str, Any]) -> dict[str, Any]:
    reads = case_reads(dict(case))
    features = reads.get("features") if isinstance(reads.get("features"), dict) else {}
    return features


def _feature_values(row: Mapping[str, Any]) -> dict[int, float]:
    out: dict[int, float] = {}
    raw = row.get("values")
    if not isinstance(raw, Mapping):
        return out
    for key, value in raw.items():
        number = _num(value)
        if number is None:
            continue
        out[int(key)] = number
    return out


def _loose_values(row: Mapping[str, Any]) -> list[float]:
    """Numbers of a feature row that carry no beat id (STA-464 ``unattributed_values``)."""
    raw = row.get("unattributed_values")
    if not isinstance(raw, list):
        return []
    return [number for number in (_num(value) for value in raw) if number is not None]


def _row_stem(node_id: str, row: Mapping[str, Any]) -> str:
    return str(row.get("stem") or split_feature_id(str(row.get("id") or node_id))[0] or node_id)


def _row_lead(row: Mapping[str, Any]) -> str | None:
    lead = row.get("lead")
    return canonicalize_lead(str(lead)) if lead else None


def _check_range(row: Mapping[str, Any], case: Mapping[str, Any]) -> list[dict[str, Any]]:
    spec = _spec(str(row["feature"]))
    aliases = _aliases_of(spec)
    low, high = row.get("low"), row.get("high")
    groups: dict[str | None, dict[int, float]] = {}
    loose: dict[str | None, list[float]] = {}
    for node_id, feat in _features(case).items():
        if not isinstance(feat, Mapping):
            continue
        ident = str(feat.get("id") or node_id)
        stem = _row_stem(node_id, feat)
        if not (_stem_matches(stem, ident, aliases) or _stem_matches(stem, stem, aliases)):
            continue
        for ordinal, value in _feature_values(feat).items():
            if (low is not None and value < float(low)) or (high is not None and value > float(high)):
                groups.setdefault(_row_lead(feat), {})[ordinal] = value
        for value in _loose_values(feat):
            if (low is not None and value < float(low)) or (high is not None and value > float(high)):
                loose.setdefault(_row_lead(feat), []).append(value)
    flags = []
    for lead in sorted(set(groups) | set(loose), key=lambda item: (item is None, item or "")):
        flags.append(
            _range_flag(
                row, case, lead, groups.get(lead, {}), spec_unit=str(row["unit"]), shown_limit=_limit(row), loose=loose.get(lead, [])
            )
        )
    return flags


def _check_amplitude(row: Mapping[str, Any], case: Mapping[str, Any]) -> list[dict[str, Any]]:
    limit_mv = float(row["high"])
    groups: dict[tuple[str | None, str, str], dict[int, float]] = {}
    loose: dict[tuple[str | None, str, str], list[float]] = {}
    for node_id, feat in _features(case).items():
        if not isinstance(feat, Mapping):
            continue
        unit = str(feat.get("unit") or "").strip()
        if unit not in {"mm", "mV"}:
            continue
        for value in _loose_values(feat):
            mv = value / MM_PER_MV if unit == "mm" else value
            if abs(mv) > limit_mv:
                loose.setdefault((_row_lead(feat), unit, str(feat.get("id") or node_id)), []).append(value)
        for ordinal, value in _feature_values(feat).items():
            mv = value / MM_PER_MV if unit == "mm" else value
            if abs(mv) > limit_mv:
                key = (_row_lead(feat), unit, str(feat.get("id") or node_id))
                groups.setdefault(key, {})[ordinal] = value
    flags = []
    for key in sorted(set(groups) | set(loose), key=lambda item: (item[0] or "", item[2])):
        lead, unit, ident = key
        limit = limit_mv * MM_PER_MV if unit == "mm" else limit_mv
        shown = _limit(row, unit=unit, low=None, high=limit)
        flags.append(
            _range_flag(row, case, lead, groups.get(key, {}), spec_unit=unit, shown_limit=shown, feature=ident, loose=loose.get(key, []))
        )
    return flags


def _range_flag(
    row: Mapping[str, Any],
    case: Mapping[str, Any],
    lead: str | None,
    beats: Mapping[int, float],
    *,
    spec_unit: str,
    shown_limit: Mapping[str, Any],
    feature: str | None = None,
    loose: Sequence[float] = (),
) -> dict[str, Any]:
    """One range flag. ``loose`` are out-of-range values with no beat id: flagged, never binned to a beat."""
    ordinals = sorted(beats)
    name = feature or str(row["feature"])
    where = f"lead {lead} " if lead else ""
    high, low = shown_limit.get("high"), shown_limit.get("low")
    if not ordinals:
        worst_value = max(loose, key=abs)
        bound = (
            f"above the {float(high):g} {spec_unit} limit"
            if high is not None and abs(worst_value) > float(high)
            else f"below the {float(low):g} {spec_unit} limit"
        )
        slug = (lead or "all") if feature is None else f"{feature}"
        return {
            "id": f"{row['id']}:{slug}",
            "check": row["id"],
            "kind": KIND_RANGE,
            "feature": name,
            "lead": lead,
            "beats": "all",
            "observed": {"value": _round(worst_value, 3), "beat": None, "unit": spec_unit, "by_beat": {}, "unattributed": [_round(v, 3) for v in loose]},
            "limit": dict(shown_limit),
            "inputs": {"median": _round(statistics.median(loose), 3), "n_flagged": len(loose)},
            "message": f"{name} {where}has a value with no beat id of {_round(worst_value, 3):g} {spec_unit}, {bound}"
            + (f" ({len(loose)} values flagged)" if len(loose) > 1 else ""),
        }
    worst = max(ordinals, key=lambda o: abs(beats[o]))
    if high is not None and abs(beats[worst]) > float(high):
        bound = f"above the {float(high):g} {spec_unit} limit"
    else:
        bound = f"below the {float(low):g} {spec_unit} limit"
    slug = (lead or "all") if feature is None else f"{feature}"
    shown = {str(o): _round(beats[o], 3) for o in ordinals}
    return {
        "id": f"{row['id']}:{slug}",
        "check": row["id"],
        "kind": KIND_RANGE,
        "feature": name,
        "lead": lead,
        "beats": compact_ordinals(ordinals),
        "observed": {"value": _round(beats[worst], 3), "beat": worst, "unit": spec_unit, "by_beat": shown},
        "limit": dict(shown_limit),
        "inputs": {"median": _round(statistics.median(beats.values()), 3), "n_flagged": len(ordinals)},
        "message": f"{name} {where}beat {worst} is {_round(beats[worst], 3):g} {spec_unit}, {bound}"
        + (f" ({len(ordinals)} beats flagged)" if len(ordinals) > 1 else ""),
    }


def _rr_pairs(case: Mapping[str, Any]) -> tuple[list[tuple[int, int]], int]:
    index = case.get("beat_index") if isinstance(case.get("beat_index"), Mapping) else {}
    mapping = index.get("peak_to_ordinal") if isinstance(index.get("peak_to_ordinal"), Mapping) else {}
    selected = case.get("selected_delineation") if isinstance(case.get("selected_delineation"), Mapping) else {}
    recording = case.get("recording") if isinstance(case.get("recording"), Mapping) else {}
    fs = int(selected.get("fs") or recording.get("fs") or 0)
    if fs <= 0:
        raise ValueError("no sampling rate on the case")
    ordered = sorted(((int(ordinal), int(peak)) for peak, ordinal in mapping.items()))
    return ordered, fs


def _check_rr(row: Mapping[str, Any], case: Mapping[str, Any]) -> list[dict[str, Any]]:
    ordered, fs = _rr_pairs(case)
    rr: list[tuple[int, int, int, int, float]] = []
    for (a, peak_a), (b, peak_b) in zip(ordered, ordered[1:]):
        rr.append((a, b, peak_a, peak_b, (peak_b - peak_a) * 1000.0 / fs))
    low, high = float(row["low"]), float(row["high"])
    hits = [item for item in rr if item[4] < low or item[4] > high]
    if not hits:
        return []

    def neighbours(position: int) -> list[float]:
        found = []
        if position > 0:
            found.append(round(rr[position - 1][4]))
        if position + 1 < len(rr):
            found.append(round(rr[position + 1][4]))
        return found

    pairs = []
    for position, item in enumerate(rr):
        if item in hits:
            a, b, peak_a, peak_b, ms = item
            pairs.append(
                {
                    "beats": [a, b],
                    "rr_ms": round(ms),
                    "r_peak_samples": [peak_a, peak_b],
                    "neighbour_rr_ms": neighbours(position),
                }
            )
    worst = max(pairs, key=lambda item: max(low - item["rr_ms"], item["rr_ms"] - high))
    slug = "+".join(f"b{p['beats'][0]}-b{p['beats'][1]}" for p in pairs)
    bound = f"below the {low:g} ms floor" if worst["rr_ms"] < low else f"above the {high:g} ms ceiling"
    return [
        {
            "id": f"delin.rr:{slug}",
            "check": row["id"],
            "kind": KIND_DELINEATION,
            "feature": "RR",
            "lead": None,
            "beats": "; ".join(f"{p['beats'][0]}-{p['beats'][1]}" for p in pairs),
            "observed": {
                "rr_ms": worst["rr_ms"],
                "r_peak_samples": worst["r_peak_samples"],
                "fs": fs,
                "pairs": pairs,
            },
            "limit": _limit(row, low=low, high=high),
            "inputs": {"neighbour_rr_ms": worst["neighbour_rr_ms"]},
            "message": (
                f"RR between beats {worst['beats'][0]} and {worst['beats'][1]} is {worst['rr_ms']} ms "
                f"({round(_MS_PER_MINUTE / worst['rr_ms'])} bpm), {bound}"
                + (f"; {len(pairs)} intervals flagged" if len(pairs) > 1 else "")
            ),
        }
    ]


def _status_of(case: Mapping[str, Any]) -> str:
    evaluability = case.get("evaluability") if isinstance(case.get("evaluability"), Mapping) else {}
    return str(evaluability.get("delineation_status") or "").strip()


def _artifact_cache(state: ReasoningRunState, case: Mapping[str, Any]) -> Any:
    from symptom_detection.delineation_selection import cache_from_selection, has_selection

    artifact = selected_delineation_artifact(state, case)
    if artifact is None or not has_selection(artifact):
        raise LookupError("the delineation artifact named by case.selected_delineation.digest is not available")
    return cache_from_selection(artifact)


def _check_lead_status(row: Mapping[str, Any], case: Mapping[str, Any], cache: Any) -> list[dict[str, Any]]:
    bad = {str(lead): str(value) for lead, value in dict(cache.lead_status or {}).items() if str(value) != "delineated"}
    if not bad:
        return []
    return [
        {
            "id": "delin.lead_status:" + "+".join(sorted(bad)),
            "check": row["id"],
            "kind": KIND_DELINEATION,
            "feature": "lead_status",
            "lead": ", ".join(sorted(bad)),
            "beats": None,
            "observed": {"lead_status": dict(sorted(bad.items()))},
            "limit": {"expected": "delineated", "status": row["status"], "source": row["source"]},
            "inputs": {"lead_status": dict(sorted(dict(cache.lead_status).items()))},
            "message": "Lead(s) not delineated: " + ", ".join(f"{lead} ({value})" for lead, value in sorted(bad.items())),
        }
    ]


def _check_no_qrs(row: Mapping[str, Any], case: Mapping[str, Any], cache: Any) -> list[dict[str, Any]]:
    ranges = [[int(a), int(b)] for a, b in (getattr(cache, "no_qrs_ranges", None) or [])] if cache is not None else []
    status = _status_of(case)
    if not ranges and status != "no_qrs":
        return []
    return [_no_qrs_flag(row, ranges, status)]


def _no_qrs_flag(row: Mapping[str, Any], ranges: list[list[int]], status: str) -> dict[str, Any]:
    text = (
        "No QRS in sample range(s) " + ", ".join(f"{a}-{b}" for a, b in ranges)
        if ranges
        else "Delineation found no QRS in the window"
    )
    return {
        "id": "delin.no_qrs:window",
        "check": row["id"],
        "kind": KIND_DELINEATION,
        "feature": "no_qrs_ranges",
        "lead": None,
        "beats": None,
        "observed": {"no_qrs_ranges": ranges, "delineation_status": status},
        "limit": {"status": row["status"], "source": row["source"]},
        "inputs": {},
        "message": text,
    }


def _check_status(row: Mapping[str, Any], case: Mapping[str, Any], covered_by_no_qrs: bool) -> list[dict[str, Any]]:
    status = _status_of(case)
    if status == "ok" or covered_by_no_qrs:
        return []
    return [
        {
            "id": f"delin.status:{status or 'missing'}",
            "check": row["id"],
            "kind": KIND_DELINEATION,
            "feature": "delineation_status",
            "lead": None,
            "beats": None,
            "observed": {"delineation_status": status},
            "limit": {"expected": "ok", "status": row["status"], "source": row["source"]},
            "inputs": {},
            "message": f"Delineation status is {status or 'missing'}, not ok",
        }
    ]


def _limb_residuals(window: Any) -> dict[str, dict[str, Any]]:
    worst: dict[str, dict[str, Any]] = {}
    for slot in window.slots:
        channels = {canonicalize_lead(str(k)): np.asarray(v, dtype=float) for k, v in slot.cleaned.items()}
        needed = {"I", "II", "III", "aVR", "aVL", "aVF"}
        if not needed <= set(channels):
            raise LookupError("the recording does not carry the six limb leads")
        i, ii, iii = channels["I"], channels["II"], channels["III"]
        identities = {
            "II-(I+III)": ii - (i + iii),
            "aVR+(I+II)/2": channels["aVR"] + (i + ii) / 2.0,
            "aVL-(I-III)/2": channels["aVL"] - (i - iii) / 2.0,
            "aVF-(II+III)/2": channels["aVF"] - (ii + iii) / 2.0,
        }
        for name, residual in identities.items():
            if not residual.size:
                continue
            at = int(np.argmax(np.abs(residual)))
            size = float(abs(residual[at]))
            if name not in worst or size > worst[name]["residual_mv"]:
                worst[name] = {"residual_mv": size, "sample": int(slot.measure_start) + at}
    if "II-(I+III)" not in worst:
        raise LookupError("no cleaned samples to check")
    return worst


def _check_limb(row: Mapping[str, Any], window: Any) -> list[dict[str, Any]]:
    worst = _limb_residuals(window)
    main = worst["II-(I+III)"]
    if main["residual_mv"] <= float(row["high"]):
        return []
    return [
        {
            "id": "xlead.limb:limb-leads",
            "check": row["id"],
            "kind": KIND_CROSS_LEAD,
            "feature": "II-(I+III)",
            "lead": "I, II, III",
            "beats": None,
            "observed": {"residual_mv": _round(main["residual_mv"], 4), "sample": main["sample"]},
            "limit": _limit(row),
            "inputs": {
                "residuals": {
                    name: {"residual_mv": _round(item["residual_mv"], 4), "sample": item["sample"]}
                    for name, item in worst.items()
                }
            },
            "message": (
                f"Limb leads break II = I + III: max residual {_round(main['residual_mv'], 4):g} mV at sample "
                f"{main['sample']}, above the {row['high']:g} mV tolerance"
            ),
        }
    ]


# --- the runner -------------------------------------------------------------------


def run_checks(state: ReasoningRunState) -> tuple[list[dict[str, Any]], int]:
    """Run every ``SIGNAL_CHECKS`` row. Returns ``(flags, number of checks run)``."""
    from reasoning.rerun import load_rerun_window

    case = state.read().payload(CASE_STORE)
    flags: list[dict[str, Any]] = []
    run = 0
    cache_box: dict[str, Any] = {}

    def need_cache() -> Any:
        if "cache" not in cache_box:
            try:
                cache_box["cache"] = _artifact_cache(state, case)
            except _BAD + (LookupError,) as exc:
                cache_box["cache"] = exc
        found = cache_box["cache"]
        if isinstance(found, BaseException):
            raise found
        return found

    covered = {"no_qrs": False}

    def delin_no_qrs(row: Mapping[str, Any]) -> list[dict[str, Any]]:
        status = _status_of(case)
        if status == "no_qrs":
            covered["no_qrs"] = True
            return [_no_qrs_flag(row, _ranges_or_empty(cache_box), status)]
        out = _check_no_qrs(row, case, need_cache())
        covered["no_qrs"] = bool(out)
        return out

    runners: dict[str, Callable[[Mapping[str, Any]], list[dict[str, Any]]]] = {
        "range.rate": lambda row: _check_range(row, case),
        "range.pr": lambda row: _check_range(row, case),
        "range.qrs": lambda row: _check_range(row, case),
        "range.qt": lambda row: _check_range(row, case),
        "range.qtc": lambda row: _check_range(row, case),
        "range.amplitude": lambda row: _check_amplitude(row, case),
        "xlead.limb": lambda row: _check_limb(row, _require_window(load_rerun_window(state))),
        "delin.rr": lambda row: _check_rr(row, case),
        "delin.lead_status": lambda row: _check_lead_status(row, case, need_cache()),
        "delin.no_qrs": delin_no_qrs,
        "delin.status": lambda row: _check_status(row, case, covered["no_qrs"]),
    }
    for row in SIGNAL_CHECKS:
        run += 1
        runner = runners.get(str(row["id"]))
        try:
            if runner is None:
                raise LookupError(f"no runner for {row['id']}")
            flags.extend(runner(row))
        except _BAD + (LookupError, ImportError) as exc:
            flags.append(unavailable_flag(str(row["id"]), str(exc) or type(exc).__name__))
    return flags, run


def _ranges_or_empty(box: Mapping[str, Any]) -> list[list[int]]:
    cache = box.get("cache")
    if cache is None or isinstance(cache, BaseException):
        return []
    return [[int(a), int(b)] for a, b in (getattr(cache, "no_qrs_ranges", None) or [])]


def _require_window(window: Any) -> Any:
    if window is None:
        raise LookupError("no cleaned signal window for this run")
    return window


# --- what the agent receives ------------------------------------------------------


def flagged_feature_rows(case: Mapping[str, Any], flags: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Feature rows for the flagged stems on the flagged leads and their neighbours."""
    from reasoning.signal_check import neighbouring_leads

    wanted: dict[str, set[str] | None] = {}
    for flag in flags:
        if flag.get("kind") != KIND_RANGE or not flag.get("feature"):
            continue
        stem = split_feature_id(str(flag["feature"]))[0] or str(flag["feature"])
        lead = flag.get("lead")
        leads = None if not lead else {canonicalize_lead(str(lead)), *neighbouring_leads(str(lead))}
        previous = wanted.get(stem, set())
        wanted[stem] = None if (leads is None or previous is None) else previous | leads
    if not wanted:
        return []
    rows: list[dict[str, Any]] = []
    by_stem: dict[str, list[dict[str, Any]]] = {}
    for node_id, feat in _features(case).items():
        if not isinstance(feat, Mapping):
            continue
        stem = _row_stem(node_id, feat)
        if stem not in wanted:
            continue
        lead = _row_lead(feat)
        allowed = wanted[stem]
        if allowed is not None and lead is not None and lead not in allowed:
            continue
        numbers = list(_feature_values(feat).values())
        payload = {
            "id": str(feat.get("id") or node_id),
            "stem": stem,
            "lead": lead,
            "unit": str(feat.get("unit") or ""),
            "n": len(numbers),
            "median": statistics.median(numbers) if numbers else None,
            "min": min(numbers) if numbers else None,
            "max": max(numbers) if numbers else None,
        }
        rows.append(payload)
        by_stem.setdefault(stem, []).append(payload)
    from reasoning.signal_check import neighbouring_leads as _neighbours

    for payload in rows:
        lead = payload.get("lead")
        neighbours: dict[str, Any] = {}
        if lead:
            stem_rows = {item["lead"]: item for item in by_stem.get(payload["stem"], []) if item.get("lead")}
            for other in _neighbours(str(lead)):
                match = stem_rows.get(other)
                if match is not None:
                    neighbours[other] = {k: match[k] for k in ("median", "min", "max", "n")}
        payload["neighbours"] = neighbours
    return rows


def flags_message(case: Mapping[str, Any], flags: Sequence[Mapping[str, Any]], concern: str = "") -> str:
    """The agent's first message: every flag, grouped by cause, plus the inputs they depend on."""
    from reasoning.case_reads import window_ordinals

    ordered = sorted(flags, key=lambda flag: (str(flag.get("check") or ""), str(flag.get("id") or "")))
    body = {
        "analysable_beats": window_ordinals(dict(case)),
        "flags": ordered,
        "features": flagged_feature_rows(case, ordered),
    }
    if ordered:
        head = (
            f"Code flagged {len(ordered)} input(s). Review only these. Fix a fiducial when the waveform shows the "
            "label is on the wrong sample; override a feature value when the signal path cannot recompute it; "
            "flag a beat as artifact when the delineation put a beat where there is no QRS. "
            "Then finish_signal_check."
        )
    else:
        head = (
            "Code flagged nothing on this record. The lead asked you to look at something specific; the concern "
            "follows the data. Then finish_signal_check."
        )
    text = f"{head}\n\n{json.dumps(body, ensure_ascii=False, sort_keys=True)}"
    if concern.strip():
        text += f"\n\nLead's concern: {concern.strip()}"
    return text


def reconcile_flags(
    before: Sequence[Mapping[str, Any]],
    after: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """After the agent's rerun: each earlier flag is resolved or still open; any new flag is kept."""
    still = {str(flag.get("id")) for flag in after}
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for flag in before:
        item = dict(flag)
        item["resolved"] = str(flag.get("id")) not in still
        out.append(item)
        seen.add(str(flag.get("id")))
    for flag in after:
        if str(flag.get("id")) not in seen:
            out.append(dict(flag))
    return out
