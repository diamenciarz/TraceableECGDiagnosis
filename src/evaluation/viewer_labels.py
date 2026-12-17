"""Convert evaluation-dataset labels into Graph Visualizer JSON_Interface format."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

from ecgpipeline.signal_labels import ARTERY_LEADS

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slug_id(text: str, fallback: str = "item") -> str:
    slug = _SLUG_RE.sub("_", str(text).strip().lower()).strip("_")
    return slug or fallback


def _text(value: Any) -> str | None:
    if value is None or isinstance(value, (dict, list, tuple)):
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    return text


def _subject_from_mapping(raw: dict[str, Any] | None) -> dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, str] = {}
    for key, value in raw.items():
        name = str(key).strip()
        text = _text(value)
        if name and text is not None:
            out[name] = text
    return out


def _diagnosis(
    label: str,
    group: str | None = None,
    ident: str | None = None,
    likelihood: Any = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "id": ident or slug_id(label),
        "label": label,
    }
    if group:
        item["group"] = group
    if likelihood is not None:
        try:
            number = float(likelihood)
        except (TypeError, ValueError):
            number = None
        if number is not None and number > 0:
            item["likelihood"] = int(number) if number == int(number) else number
    return item


def empty_viewer(
    *,
    dataset: str,
    record_id: str,
    fs: int,
    n_samples: int,
    channels: list[str],
) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "record_id": str(record_id),
        "fs": int(fs),
        "n_samples": int(n_samples),
        "channels": list(channels),
        "diagnoses": [],
        "delineation": {},
        "regions": [],
        "events": [],
        "territories": [],
    }


def diagnoses_from_ludb_map(nested: dict[str, Any] | None) -> list[dict[str, str]]:
    if not isinstance(nested, list) and not isinstance(nested, dict):
        return []
    if isinstance(nested, list):
        out: list[dict[str, str]] = []
        for item in nested:
            if isinstance(item, dict) and _text(item.get("label")):
                out.append(
                    _diagnosis(
                        str(item["label"]),
                        _text(item.get("group")),
                        _text(item.get("id")),
                    )
                )
            elif _text(item):
                out.append(_diagnosis(str(item)))
        return out
    out = []
    for group, values in nested.items():
        if not isinstance(values, (list, tuple)):
            continue
        for value in values:
            label = _text(value)
            if label:
                out.append(_diagnosis(label, str(group)))
    return out


def parse_header_comments(comments: Any) -> dict[str, str]:
    subject: dict[str, str] = {}
    if not isinstance(comments, (list, tuple)):
        return subject
    for raw in comments:
        line = str(raw).strip().lstrip("#").strip()
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip().lower().replace(" ", "_")
        value = value.strip()
        if key and value:
            subject[key] = value
    return subject


def _sec_to_sample(seconds: Any, fs: int, n_samples: int) -> int | None:
    try:
        sample = int(round(float(seconds) * float(fs)))
    except (TypeError, ValueError):
        return None
    return max(0, min(int(n_samples), sample))


def staff_regions_and_territories(
    inflations: list[dict[str, Any]] | None,
    segments: list[dict[str, Any]] | None,
    fs: int,
    n_samples: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    regions: list[dict[str, Any]] = []
    territories: list[dict[str, Any]] = []
    used_segment_names = set()
    for index, inf in enumerate(inflations or []):
        if not isinstance(inf, dict):
            continue
        slot = _text(inf.get("phase_slot")) or f"bi{index + 1}"
        d0 = inf.get("d0_s")
        d1 = inf.get("d1_s")
        d2 = inf.get("d2_s")
        start = _sec_to_sample(d0, fs, n_samples)
        if start is None or d1 is None:
            continue
        try:
            inf_end = _sec_to_sample(float(d0) + float(d1), fs, n_samples)
        except (TypeError, ValueError):
            inf_end = None
        if inf_end is not None and inf_end > start:
            regions.append(
                {
                    "id": f"{slug_id(slot)}-inflation",
                    "label": "balloon inflation",
                    "start_sample": start,
                    "end_sample": inf_end,
                    "leads": None,
                    "group": "procedure",
                }
            )
            used_segment_names.add("inflation")
            rec_end = None
            if d2 is not None:
                try:
                    rec_end = _sec_to_sample(float(d0) + float(d1) + float(d2), fs, n_samples)
                except (TypeError, ValueError):
                    rec_end = None
            if rec_end is not None and rec_end > inf_end:
                regions.append(
                    {
                        "id": f"{slug_id(slot)}-recovery",
                        "label": "balloon recovery",
                        "start_sample": inf_end,
                        "end_sample": rec_end,
                        "leads": None,
                        "group": "procedure",
                    }
                )
            artery = _text(inf.get("occluded_artery"))
            if artery:
                artery_key = artery.upper()
                territory: dict[str, Any] = {
                    "id": f"{slug_id(slot)}-{slug_id(artery)}",
                    "artery": artery_key,
                    "leads": list(ARTERY_LEADS.get(artery_key, ())),
                    "start_sample": start,
                    "end_sample": inf_end,
                }
                raw = _text(inf.get("occluded_artery_raw"))
                if raw:
                    territory["label"] = raw
                territories.append(territory)
    skip_names = {"inflation", "pre_inflation", "post_inflation"} if used_segment_names else set()
    for index, seg in enumerate(segments or []):
        if not isinstance(seg, dict):
            continue
        name = _text(seg.get("name")) or f"segment-{index}"
        if name in skip_names:
            continue
        try:
            start = int(seg.get("start"))
            end = int(seg.get("end"))
        except (TypeError, ValueError):
            continue
        if end <= start:
            continue
        if name == "full_recording" and start == 0 and end >= n_samples:
            continue
        regions.append(
            {
                "id": f"segment-{slug_id(name)}-{index}",
                "label": name.replace("_", " "),
                "start_sample": start,
                "end_sample": end,
                "leads": None,
                "group": "segment",
            }
        )
    return regions, territories


def _partition_subject(raw: dict[str, Any] | None) -> tuple[dict[str, str], dict[str, str]]:
    """Demographics for ``context.txt``. Every other scalar is ground truth.

    Nothing here belongs on ``subject``.
    """
    from kb.qualifier_context import is_patient_context_key

    context: dict[str, str] = {}
    truth: dict[str, str] = {}
    for key, value in _subject_from_mapping(raw).items():
        if is_patient_context_key(key):
            context[key] = value
        else:
            truth[key] = value
    return context, truth


def _attach_context(payload: dict[str, Any], fields: dict[str, str]) -> None:
    if fields:
        payload["context_fields"] = fields


def viewer_ludb_payload(
    *,
    record_id: str,
    fs: int,
    n_samples: int,
    channels: list[str],
    age: Any,
    sex: Any,
    diagnoses: Any,
    delineation: dict[str, Any] | None,
    extra_subject: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = empty_viewer(
        dataset="ludb",
        record_id=record_id,
        fs=fs,
        n_samples=n_samples,
        channels=channels,
    )
    payload["units"] = "mV"
    context, truth = _partition_subject({"age": age, "sex": sex, **(extra_subject or {})})
    _attach_context(payload, context)
    if truth:
        payload["ground_truth"] = truth
    payload["diagnoses"] = diagnoses_from_ludb_map(diagnoses)
    payload["delineation"] = delineation if isinstance(delineation, dict) else {}
    return payload


_STAFF_SUBJECT_DROP = {"patient_id", "phase", "duration_s"}
DEMO_DIFFICULTY_KEY = "demo_difficulty"


def _difficulty_value(value: Any) -> Any:
    if value is None or isinstance(value, (dict, list, tuple)):
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return value


def demo_difficulty_of(label: dict[str, Any] | None) -> Any:
    """``ground_truth.demo_difficulty``, or the same key at the top level."""
    if not isinstance(label, dict):
        return None
    truth = label.get("ground_truth")
    if isinstance(truth, dict):
        stored = _difficulty_value(truth.get(DEMO_DIFFICULTY_KEY))
        if stored is not None:
            return stored
    return _difficulty_value(label.get(DEMO_DIFFICULTY_KEY))


def carry_demo_difficulty(payload: dict[str, Any], previous: dict[str, Any] | None) -> dict[str, Any]:
    """Keep ``ground_truth.demo_difficulty`` when a STAFF rebuild omits it.

    ``viewer_staff_payload`` does not know the demo level. Re-conversion and
    catalog migration copy the key from the label already on disk. A value
    already on ``payload`` wins. Layout migration keeps it through
    ``split_recording_label`` because the key is ground truth.
    """
    if not isinstance(payload, dict) or demo_difficulty_of(payload) is not None:
        return payload
    kept = demo_difficulty_of(previous)
    if kept is None:
        return payload
    truth = payload.get("ground_truth")
    merged = dict(truth) if isinstance(truth, dict) else {}
    merged[DEMO_DIFFICULTY_KEY] = kept
    payload["ground_truth"] = merged
    return payload


def viewer_staff_payload(
    *,
    record_id: str,
    fs: int,
    n_samples: int,
    channels: list[str],
    age: Any = None,
    sex: Any = None,
    inflations: list[dict[str, Any]] | None = None,
    events: list[dict[str, Any]] | None = None,
    segments: list[dict[str, Any]] | None = None,
    header_comments: Any = None,
    **_ignored: Any,
) -> dict[str, Any]:
    payload = empty_viewer(
        dataset="staff_iii",
        record_id=record_id,
        fs=fs,
        n_samples=n_samples,
        channels=channels,
    )
    from kb.qualifier_context import is_patient_context_key

    context = _subject_from_mapping({"age": _age_text(age), "sex": sex})
    comments = parse_header_comments(header_comments)
    truth: dict[str, Any] = {}
    for key, value in comments.items():
        if key in _STAFF_SUBJECT_DROP:
            continue
        if is_patient_context_key(key):
            context.setdefault(key, value)
        else:
            truth.setdefault(key, value)
    _attach_context(payload, context)
    payload["events"] = [
        {
            "id": _text(event.get("id")) or f"event-{index}",
            "label": _text(event.get("label")) or "event",
            "sample": int(event["sample"]),
        }
        for index, event in enumerate(events or [])
        if isinstance(event, dict) and event.get("sample") is not None and _text(event.get("label"))
    ]
    regions, territories = staff_regions_and_territories(inflations, segments, fs, n_samples)
    payload["regions"] = regions
    payload["territories"] = territories
    if payload["events"]:
        truth["events"] = payload["events"]
    if regions:
        truth["regions"] = regions
    if territories:
        truth["territories"] = territories
    if truth:
        payload["ground_truth"] = truth
    return payload


# Longest German PTB-XL report phrases first. Applied after umlaut folding.
_PTBXL_PHRASES: tuple[tuple[str, str], ...] = (
    ("unbestaetigter bericht", "unconfirmed report"),
    ("unbestaetigter be", "unconfirmed report"),
    ("r-s uebergang in v ableitungen nach links verschoben", "R-S transition in the precordial leads shifted to the left"),
    ("t abnorm in inferolateralen ableitungen", "abnormal T waves in the inferolateral leads"),
    ("anterolaterale ischaemie oder linksbelastung", "anterolateral ischemia or left ventricular strain"),
    ("anterolateraler myokardschaden moeglich", "possible anterolateral myocardial damage"),
    ("anteriore ischaemie oder linksbelastung", "anterior ischemia or left ventricular strain"),
    ("laterale ischaemie oder linksbelastung", "lateral ischemia or left ventricular strain"),
    ("unvollstaendiger rechtsschenkelblock", "incomplete right bundle branch block"),
    ("schwierig bestimmbare qrs-achse", "QRS axis difficult to determine"),
    ("chron. anteroseptaler infarkt", "chronic anteroseptal infarct"),
    ("anteroseptaler infarkt", "anteroseptal infarct"),
    ("partieller rechtsschenkelblock", "partial right bundle branch block"),
    ("linksanteriorer hemiblock", "left anterior hemiblock"),
    ("unspezifisches abnormales t", "nonspecific abnormal T wave"),
    ("unspezifisches abnormes t", "nonspecific abnormal T wave"),
    ("periphere niederspannung", "peripheral low voltage"),
    ("wahrscheinlich koronares ekg", "probably coronary ECG"),
    ("tachykardes vorhofflimmern", "tachycardic atrial fibrillation"),
    ("ueberdrehter linkstyp", "extreme left axis deviation"),
    ("warnender schrittmacher", "demand pacemaker"),
    ("kammerhypertrophie", "ventricular hypertrophy"),
    ("linksschenkelblock", "left bundle branch block"),
    ("sinusbradykardie", "sinus bradycardia"),
    ("sinusrhythmus", "sinus rhythm"),
    ("wahrscheinlich alt", "probably old"),
    ("alter unbest.", "age undetermined"),
    ("qrs(t) abnormal pathologisch", "abnormal pathological QRS(T)"),
    ("qrs(t) abnormal", "abnormal QRS(T)"),
    ("qrs(t) abnorm", "abnormal QRS(T)"),
    ("st & t abnormal", "abnormal ST and T"),
    ("st & t abnorm", "abnormal ST and T"),
    ("t abnorm", "abnormal T"),
    ("normales ekg", "normal ECG"),
    ("lagetyp normal", "normal axis"),
    ("mittellagetyp", "intermediate axis"),
    ("a-v block i", "first-degree AV block"),
    ("linkstyp", "left axis"),
    ("pathologisch", "pathological"),
    ("wahrscheinlich", "probably"),
)


def _fold_umlauts(text: str) -> str:
    return (
        text.replace("Ä", "Ae")
        .replace("Ö", "Oe")
        .replace("Ü", "Ue")
        .replace("ä", "ae")
        .replace("ö", "oe")
        .replace("ü", "ue")
        .replace("ß", "ss")
    )


HEART_AXIS_LABEL: dict[str, str] = {
    "MID": "normal (intermediate)",
    "LAD": "left axis deviation",
    "ALAD": "extreme left axis deviation",
    "RAD": "right axis deviation",
    "ARAD": "extreme right axis deviation",
    "AXL": "left axis",
    "AXR": "right axis",
    "SAG": "sagittal (indeterminate)",
}

INFARCT_STAGE_LABEL: dict[str, str] = {
    "Stadium I": "acute (stadium I)",
    "Stadium I-II": "acute (stadium I-II)",
    "Stadium II": "evolving (stadium II)",
    "Stadium II-III": "old (stadium II-III)",
    "Stadium III": "old (stadium III)",
    "unknown": "unknown",
}

_SCP_CATALOG: dict[str, dict[str, str]] | None = None


def scp_catalog() -> dict[str, dict[str, str]]:
    """SCP code → description / class from ``scp_statements.csv``."""
    global _SCP_CATALOG
    if _SCP_CATALOG is not None:
        return _SCP_CATALOG
    from ecgpipeline.paths import EVAL_DATA

    path = EVAL_DATA / "catalogs" / "scp_statements.csv"
    table: dict[str, dict[str, str]] = {}
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            next(reader, None)
            for row in reader:
                if not row or not row[0]:
                    continue
                table[row[0]] = {
                    "description": row[1] if len(row) > 1 else row[0],
                    "diagnostic": row[2] if len(row) > 2 else "",
                    "form": row[3] if len(row) > 3 else "",
                    "rhythm": row[4] if len(row) > 4 else "",
                    "class": row[5] if len(row) > 5 else "",
                    "subclass": row[6] if len(row) > 6 else "",
                }
    _SCP_CATALOG = table
    return table


def _age_text(age: Any) -> str | None:
    try:
        number = float(age)
    except (TypeError, ValueError):
        return _text(age)
    if number != number:
        return None
    return str(int(number)) if number == int(number) else str(number)


def _heart_axis_text(value: Any) -> str | None:
    raw = _text(value)
    if raw is None:
        return None
    return HEART_AXIS_LABEL.get(raw.upper(), raw)


def _infarct_stage_text(value: Any) -> str | None:
    raw = _text(value)
    if raw is None:
        return None
    return INFARCT_STAGE_LABEL.get(raw, raw)


def _scp_group_and_label(code: str) -> tuple[str, str]:
    info = scp_catalog().get(code, {})
    description = info.get("description") or code
    if info.get("diagnostic") in {"1", "1.0"}:
        group = info.get("class") or "diagnostic"
    elif info.get("rhythm") in {"1", "1.0"}:
        group = "rhythm"
    elif info.get("form") in {"1", "1.0"}:
        group = "form"
    else:
        group = "form"
    return group, description


def _human_validated_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return "yes" if value else "no"
    text = _text(value)
    if text is None:
        return None
    lowered = text.lower()
    if lowered in {"true", "1", "yes"}:
        return "yes"
    if lowered in {"false", "0", "no"}:
        return "no"
    return text


def translate_ptbxl_report(report: Any) -> str | None:
    """Translate telegraphic German PTB-XL reports; leave English reports unchanged."""
    text = _text(report)
    if text is None:
        return None
    folded = _fold_umlauts(text)
    lower = folded.lower()
    german_markers = (
        "sinusrhythmus",
        "sinusbradykardie",
        "vorhofflimmern",
        "linkstyp",
        "lagetyp",
        "unbestaetigter",
        "unbestaetigter",
        "ischaemie",
        "infarkt",
        "schenkelblock",
        "niederspannung",
        "schrittmacher",
    )
    if not any(marker in lower for marker in german_markers) and not re.search(r"[äöüÄÖÜß]", text):
        return text
    out = re.sub(r"\s{2,}", ". ", folded)
    for german, english in _PTBXL_PHRASES:
        pattern = re.compile(re.escape(german), re.IGNORECASE)
        out = pattern.sub(english, out)
    out = re.sub(r"\s*4\.46\s*", " ", out)
    out = re.sub(r"\s{2,}", " ", out).strip(" .")
    if out and not out.endswith("."):
        out += "."
    # Capitalize sentence starts after periods.
    parts = [p.strip() for p in out.split(".") if p.strip()]
    out = ". ".join(p[:1].upper() + p[1:] if p else p for p in parts)
    if out and not out.endswith("."):
        out += "."
    return out


def viewer_ptbxl_payload(
    *,
    record_id: str,
    fs: int,
    n_samples: int,
    channels: list[str],
    age: Any = None,
    sex: Any = None,
    sex_label: Any = None,
    report: Any = None,
    heart_axis: Any = None,
    infarction_stadium1: Any = None,
    infarction_stadium2: Any = None,
    validated_by_human: Any = None,
    strat_fold: Any = None,
    scp_codes: dict[str, Any] | None = None,
    height: Any = None,
    weight: Any = None,
    **_ignored: Any,
) -> dict[str, Any]:
    payload = empty_viewer(
        dataset="ptb_xl",
        record_id=record_id,
        fs=fs,
        n_samples=n_samples,
        channels=channels,
    )
    sex_text = _text(sex_label)
    if sex_text is None:
        if sex in (0, "0"):
            sex_text = "male"
        elif sex in (1, "1"):
            sex_text = "female"
        else:
            sex_text = _text(sex)
    _attach_context(
        payload,
        _subject_from_mapping(
            {
                "age": _age_text(age),
                "sex": sex_text,
                "height": height,
                "weight": weight,
            }
        ),
    )
    ground_truth = _subject_from_mapping(
        {
            "report": translate_ptbxl_report(report),
            "heart_axis": _heart_axis_text(heart_axis),
            "infarct_stage": _infarct_stage_text(infarction_stadium1),
            "infarct_stage_2": _infarct_stage_text(infarction_stadium2),
            "human_validated": _human_validated_text(validated_by_human),
        }
    )
    fold = _text(strat_fold)
    if fold is not None:
        # Keep a numeric fold as a number so the index row stays numeric.
        if isinstance(strat_fold, bool):
            ground_truth["strat_fold"] = fold
        elif isinstance(strat_fold, (int, float)) and strat_fold == strat_fold:
            ground_truth["strat_fold"] = int(strat_fold) if float(strat_fold) == int(strat_fold) else strat_fold
        else:
            ground_truth["strat_fold"] = fold
    if ground_truth:
        payload["ground_truth"] = ground_truth
    diagnoses: list[dict[str, Any]] = []
    seen: set[str] = set()
    for code, likelihood in (scp_codes or {}).items():
        ident = _text(code)
        if not ident or ident in seen:
            continue
        seen.add(ident)
        group, label = _scp_group_and_label(ident)
        diagnoses.append(_diagnosis(label, group, ident, likelihood))
    payload["diagnoses"] = diagnoses
    return payload
