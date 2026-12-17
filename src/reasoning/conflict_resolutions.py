"""Clinician conflict resolutions as the reasoning agent sees them.

A mapping conflict that the clinician resolved is a settled fact: the picked
value is *confirmed by the clinician* and every other candidate value is
*superseded*. This module is the one place that knows how to say so. It is
pure: it takes picks plus the review's node rows and returns records, labels
and annotated copies. It reads no store and writes nothing.

Raw data is never changed here. Callers pass copies (the evaluation reviewed
copy, the per-case bundle). The stored artifact, the review snapshot, the picks
file and the audit history keep every candidate and quote. Only the copy the
agent reads is annotated.

Every function is a no-op when there are no resolution records, so a case
without a resolved conflict produces the same agent input as before.
"""

from __future__ import annotations

import copy
from typing import Any, Mapping, Sequence

STATUS_CONFIRMED = "confirmed_by_clinician"
STATUS_SUPERSEDED = "superseded"
CONFIRMED_TEXT = "confirmed by clinician"
RESOLVED_BY = "clinician"
BLOCK_RULE = (
    "Each answer below is a clinician resolution. The confirmed value is established fact. "
    "Any other candidate value for that node is SUPERSEDED: ignore it and do not weigh it as evidence."
)


def same_value(left: Any, right: Any) -> bool:
    if left == right:
        return True
    if isinstance(left, str) and isinstance(right, str):
        return left.strip() == right.strip()
    if isinstance(left, bool) or isinstance(right, bool):
        return False
    try:
        return float(left) == float(right)
    except (TypeError, ValueError):
        return False


def _quotes(row: Mapping[str, Any]) -> list[str]:
    return [str(item) for item in (row.get("quotes") or []) if str(item)]


def _shown(value: Any) -> str:
    return repr(value) if isinstance(value, str) else str(value)


def build_record(pick: Mapping[str, Any], node: Mapping[str, Any] | None) -> dict[str, Any]:
    """One resolution record: who, when, why, confirmed value, superseded candidates."""
    name = str(pick.get("node_name") or "").strip()
    unknown = pick.get("unknown") is True or pick.get("value") is None
    value = None if unknown else pick.get("value")
    candidates = [
        dict(item) for item in ((node or {}).get("candidates") or []) if isinstance(item, Mapping)
    ]
    chosen_id = str(pick.get("candidate_id") or "")
    confirmed: dict[str, Any] | None = None
    if not unknown:
        for item in candidates:
            if chosen_id and str(item.get("candidate_id") or "") == chosen_id:
                confirmed = item
                break
        if confirmed is None:
            confirmed = next((item for item in candidates if same_value(item.get("value"), value)), None)
    superseded: list[dict[str, Any]] = []
    for item in candidates:
        if not unknown and same_value(item.get("value"), value):
            continue
        superseded.append(
            {
                "value": item.get("value"),
                "candidate_id": str(item.get("candidate_id") or ""),
                "quotes": _quotes(item),
            }
        )
    record: dict[str, Any] = {
        "node": name,
        "label": str((node or {}).get("label") or name),
        "status": STATUS_CONFIRMED,
        "resolved_by": RESOLVED_BY,
        "resolved_at": str(pick.get("picked_at") or ""),
        "comment": str(pick.get("comment") or ""),
        "confirmed_value": value,
        "confirmed_unknown": unknown,
        "candidate_id": str((confirmed or {}).get("candidate_id") or chosen_id),
        "confirmed_quotes": _quotes(confirmed or {}),
        "superseded": superseded,
    }
    if confirmed is not None and confirmed.get("spans"):
        record["confirmed_spans"] = list(confirmed.get("spans") or [])
    return record


def confirmed_phrase(record: Mapping[str, Any]) -> str:
    if record.get("confirmed_unknown"):
        return "unknown (the clinician confirmed the value cannot be established)"
    return _shown(record.get("confirmed_value"))


def superseded_label(record: Mapping[str, Any], *, node: bool = True) -> str:
    where = f" ({record.get('node')})" if node else ""
    return f"SUPERSEDED by clinician resolution{where}: confirmed value is {confirmed_phrase(record)}"


def confirmed_label(record: Mapping[str, Any]) -> str:
    return f"{CONFIRMED_TEXT} ({record.get('node')} = {confirmed_phrase(record)})"


def records_from_answers(answers: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in answers or []:
        record = row.get("resolution") if isinstance(row, Mapping) else None
        if isinstance(record, Mapping) and record.get("node"):
            out.append(dict(record))
    return out


def records_for_case(case: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Resolution records of a case by node name. Empty when nothing was resolved."""
    if not isinstance(case, Mapping):
        return {}
    block = case.get("clinician") if isinstance(case.get("clinician"), Mapping) else {}
    found = {str(item["node"]): item for item in records_from_answers(block.get("answers"))}
    if found:
        return found
    reads = case.get("reads") if isinstance(case.get("reads"), Mapping) else {}
    bundle = reads.get("mapping") if isinstance(reads.get("mapping"), Mapping) else {}
    return {
        str(item.get("node")): dict(item)
        for item in (bundle.get("conflict_resolutions") or [])
        if isinstance(item, Mapping) and item.get("node")
    }


def render_answer_lines(row: Mapping[str, Any]) -> list[str] | None:
    """Clinician-block lines for one resolved answer, or None for a legacy answer."""
    record = row.get("resolution")
    if not isinstance(record, Mapping):
        return None
    if record.get("confirmed_unknown"):
        lines = [f"- {row.get('node')}: unknown [CONFIRMED by clinician: the value cannot be established]"]
    else:
        lines = [f"- {row.get('node')}: {_shown(row.get('value'))} [CONFIRMED by clinician]"]
    others = [_shown(item.get("value")) for item in record.get("superseded") or []]
    if others:
        lines.append("  superseded, ignore: " + ", ".join(others))
    return lines


def with_label(text: str, record: Mapping[str, Any] | None, status: str | None) -> str:
    if not isinstance(record, Mapping) or not status:
        return text
    label = superseded_label(record) if status == STATUS_SUPERSEDED else f"[{confirmed_label(record)}]"
    return f"{label}. {text}" if status == STATUS_SUPERSEDED else f"{label} {text}"


def annotate_notes(
    notes: Sequence[Mapping[str, Any]], records: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Copies of the notes. A note that only supports a superseded value gets a ``resolution``."""
    by_node = {str(item.get("node")): item for item in records}
    out: list[dict[str, Any]] = []
    for note in notes:
        row = copy.deepcopy(dict(note))
        mark = _note_resolution(row, by_node, records)
        if mark:
            row["resolution"] = mark
        out.append(row)
    return out


def _note_resolution(
    note: Mapping[str, Any],
    by_node: Mapping[str, Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    subjects = [str(item).strip() for item in (note.get("subject_keys") or []) if str(item).strip()]
    quotes = set(_quotes(note))
    proposed = note.get("proposed_value")
    for record in records:
        node = str(record.get("node"))
        linked = node in subjects
        supports_old = any(quotes & set(item.get("quotes") or []) for item in record.get("superseded") or [])
        supports_new = bool(quotes & set(record.get("confirmed_quotes") or []))
        if not (linked or supports_old or supports_new):
            continue
        status = ""
        if linked and proposed is not None and not record.get("confirmed_unknown"):
            status = STATUS_CONFIRMED if same_value(proposed, record.get("confirmed_value")) else STATUS_SUPERSEDED
        elif supports_old and not supports_new:
            status = STATUS_SUPERSEDED
        elif supports_new and not supports_old:
            status = STATUS_CONFIRMED
        if status:
            return {"node": node, "status": status, "confirmed_value": record.get("confirmed_value")}
    return None


def note_label_text(note: Mapping[str, Any], text: str) -> str:
    mark = note.get("resolution")
    if not isinstance(mark, Mapping):
        return text
    record = {"node": mark.get("node"), "confirmed_value": mark.get("confirmed_value")}
    return with_label(text, record, str(mark.get("status") or ""))


def _label_candidates(
    rows: Any, record: Mapping[str, Any]
) -> list[Any]:
    out: list[Any] = []
    for item in rows or []:
        if not isinstance(item, Mapping):
            out.append(item)
            continue
        row = dict(item)
        if not record.get("confirmed_unknown") and same_value(row.get("value"), record.get("confirmed_value")):
            row["status"] = STATUS_CONFIRMED
            row["status_text"] = CONFIRMED_TEXT
        else:
            row["status"] = STATUS_SUPERSEDED
            row["status_text"] = superseded_label(record, node=False)
        out.append(row)
    return out


def _summary(record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "status": STATUS_CONFIRMED,
        "status_text": confirmed_label(record),
        "resolved_by": record.get("resolved_by"),
        "resolved_at": record.get("resolved_at"),
        "comment": record.get("comment"),
        "confirmed_value": record.get("confirmed_value"),
        "superseded_values": [item.get("value") for item in record.get("superseded") or []],
    }


def _node_of(row: Mapping[str, Any]) -> str:
    return str(row.get("subject_key") or row.get("node_name") or "").strip()


def apply_to_bundle(body: dict[str, Any], records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Annotate a COPY of a mapping bundle in place. No-op without records.

    Raw candidates stay on the copy, each labelled confirmed or superseded. The
    record list itself is attached as ``conflict_resolutions`` for the audit view.
    """
    if not records:
        return body
    by_node = {str(item.get("node")): item for item in records}
    body["conflict_resolutions"] = [dict(item) for item in records]
    if isinstance(body.get("notes"), list):
        body["notes"] = annotate_notes(body["notes"], records)
    assignments: list[Any] = []
    for row in body.get("assignments") or []:
        record = by_node.get(_node_of(row)) if isinstance(row, Mapping) else None
        if record is None:
            assignments.append(row)
            continue
        new = dict(row)
        new["clinician_resolution"] = _summary(record)
        new["status"] = STATUS_CONFIRMED
        if not record.get("confirmed_unknown"):
            new["value"] = record.get("confirmed_value")
            if record.get("confirmed_quotes"):
                new["quotes"] = list(record["confirmed_quotes"])
            if record.get("confirmed_spans"):
                new["spans"] = list(record["confirmed_spans"])
        new["candidates"] = _label_candidates(new.get("candidates"), record)
        assignments.append(new)
    if "assignments" in body:
        body["assignments"] = assignments
    conflicts: list[Any] = []
    for row in body.get("conflicts") or []:
        record = by_node.get(_node_of(row)) if isinstance(row, Mapping) else None
        if record is None:
            conflicts.append(row)
            continue
        new = dict(row)
        new["clinician_resolution"] = _summary(record)
        new["candidates"] = _label_candidates(new.get("candidates"), record)
        conflicts.append(new)
    if "conflicts" in body:
        body["conflicts"] = conflicts
    resolutions: list[Any] = []
    for row in body.get("resolutions") or []:
        record = by_node.get(_node_of(row)) if isinstance(row, Mapping) else None
        if record is None:
            resolutions.append(row)
            continue
        new = dict(row)
        new["clinician_resolution"] = _summary(record)
        new["candidates"] = _label_candidates(new.get("candidates"), record)
        resolutions.append(new)
    if "resolutions" in body:
        body["resolutions"] = resolutions
    projection = body.get("rules_projection")
    if isinstance(projection, Mapping):
        known = {name for name, rec in by_node.items() if not rec.get("confirmed_unknown")}
        projection = dict(projection)
        projection["unknown"] = [item for item in projection.get("unknown") or [] if str(item) not in known]
        alternatives = projection.get("alternatives")
        if isinstance(alternatives, Mapping):
            projection["alternatives"] = {k: v for k, v in alternatives.items() if str(k) not in by_node}
        body["rules_projection"] = projection
    return body


def patient_status(case: Mapping[str, Any] | None, field: str) -> dict[str, Any]:
    """Extra keys for a patient value a clinician confirmed. Empty otherwise."""
    record = records_for_case(case).get(str(field))
    if record is None:
        return {}
    return {"status": CONFIRMED_TEXT, "resolved_by": RESOLVED_BY, "superseded_values": [
        item.get("value") for item in record.get("superseded") or []
    ]}
