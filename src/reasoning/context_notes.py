"""Context notes from the mapping artifact. One source: ``case.reads.mapping``.

Notes are not copied onto a second case key. Delivery is full text. Context
editing may still shorten a worker message; ``read_context_note`` is the
recovery path. There is no hard cap.
"""

from __future__ import annotations

from typing import Any, Mapping

from reasoning.case_id import redact_model_text
from reasoning.case_reads import case_reads


def mapping_bundle(case: Mapping[str, Any] | None) -> dict[str, Any]:
    reads = case_reads(dict(case) if isinstance(case, Mapping) else None)
    bundle = reads.get("mapping")
    return dict(bundle) if isinstance(bundle, dict) else {}


def mapping_notes(case: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    bundle = mapping_bundle(case)
    return [dict(row) for row in (bundle.get("notes") or []) if isinstance(row, dict)]


def note_by_id(case: Mapping[str, Any] | None, note_id: str) -> dict[str, Any] | None:
    wanted = str(note_id or "").strip()
    if wanted.startswith("note:"):
        wanted = wanted.split(":", 1)[1]
    for note in mapping_notes(case):
        if str(note.get("note_id") or "") == wanted:
            return note
    return None


def document_level(note: Mapping[str, Any]) -> bool:
    keys = note.get("subject_keys")
    if not isinstance(keys, list):
        return True
    return not any(str(item).strip() for item in keys)


def patient_input_keys(
    case: Mapping[str, Any] | None,
    diagnosis: str,
    graph: Any = None,
) -> set[str]:
    """Patient inputs of one diagnosis, from the math row and the rule graph."""
    from reasoning.case_builder import missing_patient_for_math

    keys: set[str] = set()
    dx_id = str(diagnosis or "").strip()
    for name in missing_patient_for_math(case, dx_id):
        if name:
            keys.add(name)
    if isinstance(case, Mapping):
        for item in case.get("candidates") or []:
            if not isinstance(item, dict):
                continue
            if str(item.get("id") or "") != dx_id:
                continue
            for name in item.get("missing_patient") or []:
                text = str(name or "").strip()
                if text:
                    keys.add(text)
            for rule_id in item.get("rules") or []:
                keys.update(_patient_keys_of_rule(graph, str(rule_id)))
    reads = case_reads(dict(case) if isinstance(case, Mapping) else None)
    dx = (reads.get("diagnoses") or {}).get(dx_id) if isinstance(reads.get("diagnoses"), dict) else {}
    if isinstance(dx, dict):
        for rule_id in dx.get("rules") or []:
            keys.update(_patient_keys_of_rule(graph, str(rule_id)))
    return keys


def linked_notes(
    case: Mapping[str, Any] | None,
    diagnosis: str,
    graph: Any = None,
) -> list[dict[str, Any]]:
    """Notes whose ``subject_keys`` meet this diagnosis's patient inputs.

    Document-level notes are not included. Those go to every worker, and they
    do not by themselves put a diagnosis in Needs confirmation.
    """
    keys = patient_input_keys(case, diagnosis, graph)
    if not keys:
        return []
    selected: list[dict[str, Any]] = []
    for note in mapping_notes(case):
        subjects = {str(item).strip() for item in (note.get("subject_keys") or []) if str(item).strip()}
        if subjects & keys:
            selected.append(note)
    return selected


def notes_for_diagnosis(
    case: Mapping[str, Any] | None,
    diagnosis: str,
    graph: Any = None,
) -> list[dict[str, Any]]:
    """Linked notes for this diagnosis's patient inputs, plus every document-level note.

    Full records. No truncation and no summary.
    """
    keys = patient_input_keys(case, diagnosis, graph)
    selected: list[dict[str, Any]] = []
    for note in mapping_notes(case):
        subjects = {str(item).strip() for item in (note.get("subject_keys") or []) if str(item).strip()}
        if not subjects or subjects & keys:
            selected.append(note)
    return selected


def render_note(note: Mapping[str, Any]) -> dict[str, Any]:
    """One note as stored. Optional ``why_relevant`` stays its own field."""
    body: dict[str, Any] = {
        "note_id": note.get("note_id") or "",
        "text": note.get("text") or "",
        "quotes": list(note.get("quotes") or []),
        "spans": list(note.get("spans") or []),
        "document_id": note.get("document_id") or "",
        "subject_keys": list(note.get("subject_keys") or []),
        "origin": note.get("origin") or "agent",
    }
    if note.get("why_relevant"):
        body["why_relevant"] = note.get("why_relevant")
    if note.get("proposed_value") is not None:
        body["proposed_value"] = note.get("proposed_value")
    if note.get("tags"):
        body["tags"] = list(note.get("tags") or [])
    if note.get("verdict"):
        body["verdict"] = note.get("verdict")
    if isinstance(note.get("resolution"), Mapping):
        body["resolution"] = dict(note["resolution"])
    return body


def scrub_note(note: Mapping[str, Any], case: Mapping[str, Any] | None) -> dict[str, Any]:
    """Full note with identity redaction on free text. No truncation."""
    body = render_note(note)
    for key in ("text", "why_relevant"):
        if key in body:
            body[key] = redact_model_text(str(body[key]), case)
    if "resolution" in body:
        from reasoning.conflict_resolutions import note_label_text

        body["text"] = note_label_text(body, str(body.get("text") or ""))
    body["quotes"] = [
        redact_model_text(str(quote), case)
        for quote in body.get("quotes") or []
    ]
    return body


def model_note_text(note: Mapping[str, Any], case: Mapping[str, Any] | None) -> str:
    """Full note text and quotes after identity redaction."""
    import json

    raw = json.dumps(scrub_note(note, case), ensure_ascii=False, sort_keys=True)
    return raw


def _patient_keys_of_rule(graph: Any, rule_id: str) -> set[str]:
    keys: set[str] = set()
    if graph is None or not rule_id or not graph.has_node(rule_id):
        return keys
    for source in graph.predecessors(rule_id):
        data = graph.nodes[source]
        if str(data.get("type") or "") != "Patient":
            continue
        keys.add(str(source))
        subject = str(data.get("subject_key") or "").strip()
        if subject:
            keys.add(subject)
    return keys
