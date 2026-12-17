"""label.json schema, parser and validator (kernel).

The viewer and evaluation only understand the categories in
``JSON_Interface.md``. Dataset-specific keys are ignored by the parser and
reported as warnings by the validator.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

MUST_NOT_CALL_GROUP = "must_not_call"

ARTERY_LEADS: dict[str, tuple[str, ...]] = {
    "LAD": ("V1", "V2", "V3", "V4", "I", "aVL"),
    "RCA": ("II", "III", "aVF"),
    "LCX": ("I", "aVL", "V5", "V6"),
    "LM": ("I", "aVL", "V1", "V2", "V3", "V4", "V5", "V6", "aVR"),
}

DELINEATION_FEATURES: tuple[str, ...] = (
    "P_onsets",
    "P_peaks",
    "P_offsets",
    "Q_peaks",
    "R_onsets",
    "R_peaks",
    "R_offsets",
    "S_peaks",
    "T_onsets",
    "T_peaks",
    "T_offsets",
    "P2_peaks",
    "T2_peaks",
)

LABEL_COLOR_PALETTE: tuple[str, ...] = (
    "#c0392b",
    "#2980b9",
    "#27ae60",
    "#8e44ad",
    "#d35400",
    "#16a085",
    "#2c3e50",
    "#e67e22",
    "#1abc9c",
    "#9b59b6",
    "#c0396b",
    "#2471a3",
)

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_REPLAY_KEYS = frozenset({"events", "regions", "territories"})

LABEL_SCHEMA: dict[str, Any] = {
    "keys": {
        "fs": "integer",
        "channels": "string[]",
        "n_samples": "integer",
        "units": "string",
        "dataset": "string",
        "record_id": "string",
        "subject": "object",
        "documents": "document[]",
        "diagnoses": "diagnosis[]",
        "delineation": "object",
        "ground_truth": "object",
    },
    "types": {
        "document": {"name": "string", "link": "string"},
        "diagnosis": {
            "id": "string",
            "label": "string",
            "group": "string",
            "likelihood": "number",
        },
        "event": {
            "id": "string",
            "label": "string",
            "sample": "integer",
            "color": "string",
        },
        "region": {
            "id": "string",
            "label": "string",
            "start_sample": "integer",
            "end_sample": "integer",
            "leads": "string[]|null",
            "color": "string",
            "group": "string",
        },
        "territory": {
            "id": "string",
            "artery": "string",
            "leads": "string[]",
            "label": "string",
            "start_sample": "integer",
            "end_sample": "integer",
        },
        "ground_truth": {
            "events": "event[]",
            "regions": "region[]",
            "territories": "territory[]",
        },
    },
    "features": DELINEATION_FEATURES,
    "arteries": ARTERY_LEADS,
    "example": {
        "dataset": "staff_iii",
        "record_id": "039c",
        "fs": 1000,
        "n_samples": 759492,
        "channels": [
            "I",
            "II",
            "III",
            "aVR",
            "aVL",
            "aVF",
            "V1",
            "V2",
            "V3",
            "V4",
            "V5",
            "V6",
        ],
        "subject": {"id": "39"},
        "diagnoses": [
            {
                "id": "ASMI",
                "label": "anteroseptal myocardial infarction",
                "group": "MI",
                "likelihood": 100,
            }
        ],
        "delineation": {"II": {"R_peaks": [662, 1342]}},
        "ground_truth": {
            "regions": [
                {
                    "id": "bi1",
                    "label": "balloon inflation",
                    "start_sample": 1,
                    "end_sample": 285000,
                    "color": "#c0392b",
                    "leads": None,
                    "group": "procedure",
                }
            ],
            "events": [
                {
                    "id": "inflate-1",
                    "label": "balloon inflation",
                    "sample": 1,
                    "color": "#c0392b",
                }
            ],
            "territories": [
                {
                    "id": "t-bi1",
                    "artery": "LAD",
                    "label": "mid LAD",
                    "start_sample": 1,
                    "end_sample": 285000,
                }
            ],
        },
    },
}


@dataclass(frozen=True, slots=True)
class Problem:
    path: str
    message: str


def empty_labels() -> dict[str, Any]:
    return {
        "dataset": None,
        "record_id": None,
        "documents": [],
        "diagnoses": [],
        "delineation": {},
        "regions": [],
        "events": [],
        "territories": [],
        "ground_truth": {},
    }


def parse_signal_labels(data: dict[str, Any] | None) -> dict[str, Any]:
    labels = empty_labels()
    if not isinstance(data, dict):
        return labels
    dataset = data.get("dataset")
    if dataset is not None and str(dataset).strip():
        labels["dataset"] = str(dataset).strip()
    record_id = data.get("record_id")
    if record_id is not None and str(record_id).strip():
        labels["record_id"] = str(record_id).strip()
    ground_truth = data.get("ground_truth") if isinstance(data.get("ground_truth"), dict) else {}
    labels["documents"] = _parse_documents(data.get("documents"))
    labels["diagnoses"] = _parse_diagnoses(data.get("diagnoses"))
    labels["delineation"] = _parse_delineation(data.get("delineation"))
    labels["regions"] = _parse_regions(ground_truth.get("regions"))
    labels["events"] = _parse_events(ground_truth.get("events"))
    labels["territories"] = _parse_territories(ground_truth.get("territories"))
    labels["ground_truth"] = _parse_ground_truth(ground_truth)
    _assign_missing_colors(labels["regions"], labels["events"])
    return labels


def validate_signal_labels(
    raw: object,
    channels: list[str] | tuple[str, ...],
    n_samples: int,
) -> tuple[dict[str, Any], list[Problem], list[Problem]]:
    """Parse labels and collect schema problems with JSON paths."""
    labels = parse_signal_labels(raw if isinstance(raw, dict) else None)
    errors: list[Problem] = []
    warnings: list[Problem] = []
    if not isinstance(raw, dict):
        errors.append(Problem(path="", message="labels must be a JSON object"))
        return labels, errors, warnings
    channel_set = {str(name) for name in channels}
    _warn_unknown_keys(raw, LABEL_SCHEMA["keys"], "", warnings)
    _validate_documents(raw.get("documents"), warnings)
    _validate_diagnoses(raw.get("diagnoses"), errors, warnings)
    _validate_delineation(raw.get("delineation"), channel_set, n_samples, errors, warnings)
    ground_truth = raw.get("ground_truth")
    if isinstance(ground_truth, dict):
        _validate_events(ground_truth.get("events"), n_samples, errors, warnings)
        _validate_regions(ground_truth.get("regions"), channel_set, n_samples, errors, warnings)
        _validate_territories(ground_truth.get("territories"), channel_set, n_samples, errors, warnings)
    elif "ground_truth" in raw and ground_truth is not None:
        errors.append(Problem(path="ground_truth", message="must be an object"))
    return labels, errors, warnings


def _parse_ground_truth(raw: dict[str, Any]) -> dict[str, Any]:
    """Scalar annotations for display. Replay markers are parsed on their own keys."""
    parsed: dict[str, Any] = {}
    for key, value in raw.items():
        name = str(key).strip()
        if not name or name in _REPLAY_KEYS:
            continue
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        if isinstance(value, (list, dict, tuple)) and len(value) == 0:
            continue
        parsed[name] = value
    return parsed


def _slug(value: str, fallback: str) -> str:
    slug = _SLUG_RE.sub("_", value.strip().lower()).strip("_")
    return slug or fallback


def _as_int(value: object) -> int | None:
    try:
        if isinstance(value, bool):
            return None
        number = int(round(float(value)))  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return None
    return number


def _as_text(value: object) -> str | None:
    if value is None or isinstance(value, (dict, list, tuple)):
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    text = str(value).strip()
    return text or None


def _parse_likelihood(value: object) -> int | float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if number <= 0:
        return None
    as_int = int(number)
    return as_int if number == as_int else number


def _parse_documents(raw: object) -> list[dict[str, str]]:
    if not isinstance(raw, list):
        return []
    documents: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        link = _as_text(item.get("link"))
        if not link:
            continue
        doc_name = _as_text(item.get("name")) or link.split("/")[-1] or "document"
        documents.append({"name": doc_name, "link": link})
    return documents


def _parse_diagnoses(raw: object) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    diagnoses: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        label = _as_text(item.get("label"))
        if label is None:
            continue
        entry: dict[str, Any] = {
            "id": _as_text(item.get("id")) or _slug(label, f"diagnosis-{index}"),
            "label": label,
        }
        group = _as_text(item.get("group"))
        if group:
            entry["group"] = group
        likelihood = _parse_likelihood(item.get("likelihood"))
        if likelihood is not None:
            entry["likelihood"] = likelihood
        diagnoses.append(entry)
    return diagnoses


def _parse_delineation(raw: object) -> dict[str, dict[str, list[int]]]:
    if not isinstance(raw, dict):
        return {}
    delineation: dict[str, dict[str, list[int]]] = {}
    for lead, features in raw.items():
        lead_name = str(lead).strip()
        if not lead_name or not isinstance(features, dict):
            continue
        parsed_features: dict[str, list[int]] = {}
        for feature, samples in features.items():
            feature_name = str(feature).strip()
            if not feature_name or not isinstance(samples, (list, tuple)):
                continue
            indexes: list[int] = []
            for sample in samples:
                parsed = _as_int(sample)
                if parsed is None or parsed < 0:
                    continue
                indexes.append(parsed)
            if indexes:
                parsed_features[feature_name] = indexes
        if parsed_features:
            delineation[lead_name] = parsed_features
    return delineation


def _parse_lead_list(raw: object) -> list[str] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)):
        return None
    leads = [str(name).strip() for name in raw if str(name).strip()]
    return leads or None


def _parse_regions(raw: object) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    regions: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        label = _as_text(item.get("label"))
        start = _as_int(item.get("start_sample"))
        end = _as_int(item.get("end_sample"))
        if label is None or start is None or end is None or end <= start:
            continue
        region: dict[str, Any] = {
            "id": _as_text(item.get("id")) or _slug(label, f"region-{index}"),
            "label": label,
            "start_sample": start,
            "end_sample": end,
            "leads": _parse_lead_list(item.get("leads")),
        }
        color = _as_text(item.get("color"))
        if color:
            region["color"] = color
        group = _as_text(item.get("group"))
        if group:
            region["group"] = group
        regions.append(region)
    return regions


def _parse_events(raw: object) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    events: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        label = _as_text(item.get("label"))
        sample = _as_int(item.get("sample"))
        if label is None or sample is None or sample < 0:
            continue
        event: dict[str, Any] = {
            "id": _as_text(item.get("id")) or _slug(label, f"event-{index}"),
            "label": label,
            "sample": sample,
        }
        color = _as_text(item.get("color"))
        if color:
            event["color"] = color
        events.append(event)
    return events


def _parse_territories(raw: object) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    territories: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        artery = _as_text(item.get("artery"))
        if artery is None:
            continue
        artery_key = artery.upper()
        leads = _parse_lead_list(item.get("leads"))
        if leads is None:
            leads = list(ARTERY_LEADS.get(artery_key, ()))
        if not leads:
            continue
        territory: dict[str, Any] = {
            "id": _as_text(item.get("id")) or _slug(f"{artery_key}-{index}", f"territory-{index}"),
            "artery": artery_key,
            "leads": leads,
        }
        label = _as_text(item.get("label"))
        if label:
            territory["label"] = label
        start = _as_int(item.get("start_sample"))
        end = _as_int(item.get("end_sample"))
        if start is not None:
            territory["start_sample"] = start
        if end is not None and (start is None or end > start):
            territory["end_sample"] = end
        territories.append(territory)
    return territories


def _assign_missing_colors(regions: list[dict[str, Any]], events: list[dict[str, Any]]) -> None:
    used = {
        str(item.get("color")).strip().lower()
        for item in [*regions, *events]
        if _as_text(item.get("color"))
    }
    palette_index = 0

    def next_color() -> str:
        nonlocal palette_index
        for _ in range(len(LABEL_COLOR_PALETTE)):
            candidate = LABEL_COLOR_PALETTE[palette_index % len(LABEL_COLOR_PALETTE)]
            palette_index += 1
            if candidate.lower() not in used:
                used.add(candidate.lower())
                return candidate
        candidate = LABEL_COLOR_PALETTE[palette_index % len(LABEL_COLOR_PALETTE)]
        palette_index += 1
        return candidate

    for item in [*regions, *events]:
        if not _as_text(item.get("color")):
            item["color"] = next_color()


def _json_path(*parts: str | int) -> str:
    result = ""
    for part in parts:
        if isinstance(part, int):
            result += f"[{part}]"
        elif result:
            result += f".{part}"
        else:
            result = str(part)
    return result


def _warn_unknown_keys(
    raw: dict[str, Any],
    known: dict[str, Any] | tuple[str, ...] | list[str],
    prefix: str,
    warnings: list[Problem],
) -> None:
    names = set(known)
    for key in raw:
        name = str(key)
        if name in names:
            continue
        path = _json_path(prefix, name) if prefix else name
        warnings.append(Problem(path=path, message=f"unknown key {name!r}"))


def _validate_item_list(
    raw: object,
    type_name: str,
    prefix: str,
    warnings: list[Problem],
) -> list[tuple[int, dict[str, Any]]]:
    if not isinstance(raw, list):
        return []
    known = LABEL_SCHEMA["types"][type_name]
    items: list[tuple[int, dict[str, Any]]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        _warn_unknown_keys(item, known, _json_path(prefix, index), warnings)
        items.append((index, item))
    return items


def _validate_documents(raw: object, warnings: list[Problem]) -> None:
    _validate_item_list(raw, "document", "documents", warnings)


def _validate_diagnoses(raw: object, errors: list[Problem], warnings: list[Problem]) -> None:
    items = _validate_item_list(raw, "diagnosis", "diagnoses", warnings)
    expected: dict[str, int] = {}
    blocked: dict[str, int] = {}
    for index, item in items:
        label = _as_text(item.get("label"))
        if label is None:
            continue
        group = _as_text(item.get("group"))
        if group == MUST_NOT_CALL_GROUP:
            blocked[label] = index
        else:
            expected[label] = index
    for label, index in blocked.items():
        if label in expected:
            errors.append(
                Problem(
                    path=_json_path("diagnoses", index, "label"),
                    message="label is in both expected and must-not-call",
                )
            )


def _check_sample(sample: int | None, n_samples: int, path: str, errors: list[Problem]) -> None:
    if sample is None:
        return
    if sample >= n_samples:
        errors.append(
            Problem(path=path, message=f"sample {sample} is at or past n_samples {n_samples}")
        )


def _check_leads(
    leads: list[str] | None,
    channel_set: set[str],
    path: str,
    errors: list[Problem],
) -> None:
    if not leads:
        return
    for lead_index, lead in enumerate(leads):
        if lead not in channel_set:
            errors.append(
                Problem(
                    path=_json_path(path, lead_index),
                    message=f"lead {lead!r} is not in channels",
                )
            )


def _check_span(
    start: int | None,
    end: int | None,
    n_samples: int,
    prefix: str,
    errors: list[Problem],
) -> None:
    if start is not None and end is not None and start >= end:
        errors.append(
            Problem(
                path=_json_path(prefix, "start_sample"),
                message=f"start_sample {start} is at or after end_sample {end}",
            )
        )
    _check_sample(start, n_samples, _json_path(prefix, "start_sample"), errors)
    if end is not None and end > n_samples:
        errors.append(
            Problem(
                path=_json_path(prefix, "end_sample"),
                message=f"end_sample {end} is past n_samples {n_samples}",
            )
        )


def _validate_events(
    raw: object,
    n_samples: int,
    errors: list[Problem],
    warnings: list[Problem],
) -> None:
    for index, item in _validate_item_list(raw, "event", "ground_truth.events", warnings):
        sample = _as_int(item.get("sample"))
        _check_sample(sample, n_samples, _json_path("ground_truth", "events", index, "sample"), errors)


def _validate_regions(
    raw: object,
    channel_set: set[str],
    n_samples: int,
    errors: list[Problem],
    warnings: list[Problem],
) -> None:
    for index, item in _validate_item_list(raw, "region", "ground_truth.regions", warnings):
        prefix = _json_path("ground_truth", "regions", index)
        _check_span(
            _as_int(item.get("start_sample")),
            _as_int(item.get("end_sample")),
            n_samples,
            prefix,
            errors,
        )
        _check_leads(_parse_lead_list(item.get("leads")), channel_set, _json_path(prefix, "leads"), errors)


def _validate_territories(
    raw: object,
    channel_set: set[str],
    n_samples: int,
    errors: list[Problem],
    warnings: list[Problem],
) -> None:
    for index, item in _validate_item_list(raw, "territory", "ground_truth.territories", warnings):
        prefix = _json_path("ground_truth", "territories", index)
        artery = _as_text(item.get("artery"))
        leads = _parse_lead_list(item.get("leads"))
        if artery is not None and artery.upper() not in ARTERY_LEADS and not leads:
            errors.append(
                Problem(
                    path=_json_path(prefix, "artery"),
                    message="unknown artery without leads",
                )
            )
        _check_leads(leads, channel_set, _json_path(prefix, "leads"), errors)
        _check_span(
            _as_int(item.get("start_sample")),
            _as_int(item.get("end_sample")),
            n_samples,
            prefix,
            errors,
        )


def _validate_delineation(
    raw: object,
    channel_set: set[str],
    n_samples: int,
    errors: list[Problem],
    warnings: list[Problem],
) -> None:
    _ = warnings
    if not isinstance(raw, dict):
        return
    for lead, features in raw.items():
        lead_name = str(lead).strip()
        if not lead_name:
            continue
        lead_path = _json_path("delineation", lead_name)
        if lead_name not in channel_set:
            errors.append(Problem(path=lead_path, message=f"lead {lead_name!r} is not in channels"))
        if not isinstance(features, dict):
            continue
        for feature, samples in features.items():
            if not isinstance(samples, (list, tuple)):
                continue
            feature_path = _json_path(lead_path, str(feature))
            for sample_index, sample in enumerate(samples):
                parsed = _as_int(sample)
                _check_sample(parsed, n_samples, _json_path(feature_path, sample_index), errors)
