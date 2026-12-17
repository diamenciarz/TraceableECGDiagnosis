"""Rules projection and the canonical mapping artifact.

Evaluation uses validated final lead choices: a clear agreement, or the chosen
value of a resolved conflict. Escalated, invalid, and stopped cases are unknown
and do not keep a previous scalar. App review picks are not an input.

The original documents, notes, alternatives, verdicts, and spans stay on the
artifact even when the rules projection omits them.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from ecgpipeline.canonical_json import canonical_json
from ecgpipeline.portable_paths import full_digest
from ecgpipeline.source_ids import assign_document_ids, document_text
from kb.patient_datatypes import ALLOWED_VALUES_ATTR
from mapping.merge import STATUS_CLEAR, STATUS_CONFLICT, MergeResult
from mapping.types import STATUS_READ
from symptom_detection.patient_values import UNAVAILABLE, coerce_patient_value, normalize_patient_datatype

EVALUATION_PROJECTION_POLICY = "evaluation-lead-v1"
PROJECTION_REVISION = "1"
ARTIFACT_SCHEMA = "map-artifact-2"
LEAD_SUCCESS = {"", "cache_hit", "finished", "Finished.", "completed"}


def missing_context_from_assignments(rows: list[dict[str, Any]] | None) -> bool:
    """True when every Patient node is ``not_found`` (legacy rows with no value count)."""
    named = [row for row in (rows or []) if isinstance(row, dict) and str(row.get("node_name") or "").strip()]
    if not named:
        return False
    return all(_is_not_found(row) for row in named)


def _is_not_found(row: dict[str, Any]) -> bool:
    status = str(row.get("status") or "")
    if status == "not_found":
        return True
    if status in {"found", "dropped"}:
        return False
    return row.get("value") is None


def _node_map(nodes: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    out: dict[str, Mapping[str, Any]] = {}
    for node in nodes:
        subject = str(node.get("subject_key") or node.get("node_name") or "").strip()
        if subject:
            out[subject] = node
    return out


def _typecheck(value: Any, node: Mapping[str, Any] | None) -> Any:
    if node is None or value is None:
        return UNAVAILABLE
    coerced = coerce_patient_value(
        value,
        normalize_patient_datatype(node.get("datatype")),
        allowed_values=node.get(ALLOWED_VALUES_ATTR) or node.get("allowed_values"),
        node_id=str(node.get("node_name") or node.get("subject_key") or ""),
    )
    return coerced


def _candidate_values(rows: Sequence[Any]) -> list[Any]:
    values: list[Any] = []
    for row in rows:
        if isinstance(row, Mapping) and row.get("value") is not None:
            values.append(row.get("value"))
    return values


def _chosen_in_candidates(chosen: Any, candidates: Sequence[Any]) -> bool:
    for item in candidates:
        if item == chosen:
            return True
        if isinstance(item, str) and isinstance(chosen, str) and item.strip() == chosen.strip():
            return True
    return False


def project_evaluation_values(
    merged: MergeResult,
    nodes: Sequence[Mapping[str, Any]],
    *,
    workers_complete: bool,
) -> dict[str, Any]:
    """Project rules scalars. Unknown subjects are listed so callers drop stale values."""
    nodes_by_subject = _node_map(nodes)
    resolutions = {
        str(row.get("subject_key") or ""): row
        for row in merged.resolutions
        if isinstance(row, dict) and str(row.get("subject_key") or "")
    }
    values: dict[str, Any] = {}
    unknown: list[str] = []
    alternatives: dict[str, list[Any]] = {}
    lead_reason = str(merged.lead_stopped_reason or "").strip()
    stopped = bool(lead_reason) and lead_reason not in LEAD_SUCCESS
    for assignment in merged.assignments:
        if not isinstance(assignment, dict):
            continue
        subject = str(assignment.get("subject_key") or assignment.get("node_name") or "").strip()
        if not subject:
            continue
        node = nodes_by_subject.get(subject)
        resolution = resolutions.get(subject)
        status = str(assignment.get("status") or "")
        if not workers_complete or (stopped and resolution is None and status == STATUS_CONFLICT):
            unknown.append(subject)
            if assignment.get("candidates"):
                alternatives[subject] = list(assignment.get("candidates") or [])
            continue
        if resolution is None and status == STATUS_CLEAR:
            coerced = _typecheck(assignment.get("value"), node)
            if coerced is UNAVAILABLE:
                unknown.append(subject)
            else:
                values[subject] = coerced
            continue
        if resolution is None:
            unknown.append(subject)
            if assignment.get("candidates"):
                alternatives[subject] = list(assignment.get("candidates") or [])
            continue
        kind = str(resolution.get("status") or "")
        if kind == "clear":
            coerced = _typecheck(resolution.get("value"), node)
            if coerced is UNAVAILABLE:
                unknown.append(subject)
            else:
                values[subject] = coerced
            continue
        if kind == "conflict" and "chosen" in resolution:
            candidates = _candidate_values(resolution.get("candidates") or [])
            coerced = _typecheck(resolution.get("chosen"), node)
            if coerced is UNAVAILABLE or not _chosen_in_candidates(resolution.get("chosen"), candidates):
                unknown.append(subject)
                alternatives[subject] = list(resolution.get("candidates") or [])
            else:
                values[subject] = coerced
            continue
        unknown.append(subject)
        if resolution.get("candidates"):
            alternatives[subject] = list(resolution.get("candidates") or [])
        elif assignment.get("candidates"):
            alternatives[subject] = list(assignment.get("candidates") or [])
    return {
        "policy": EVALUATION_PROJECTION_POLICY,
        "revision": PROJECTION_REVISION,
        "values": values,
        "unknown": sorted(set(unknown)),
        "alternatives": alternatives,
    }


def _worker_payload(result: Any) -> dict[str, Any]:
    if hasattr(result, "to_payload"):
        return dict(result.to_payload())
    return {
        "document_id": getattr(result, "document_id", ""),
        "status": getattr(result, "status", ""),
        "error": getattr(result, "error", None),
    }


def unextracted_stated_values(
    merged: MergeResult,
    *,
    documents: Sequence[Mapping[str, Any]],
    nodes: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Reasons for patient values a document's leading block states and nothing extracted.

    Only the leading run of ``key: value`` lines whose key is a
    ``PATIENT_CONTEXT_KEYS`` member counts, and the key must equal a Patient
    leaf ``subject_key`` or ``node_name``. A candidate, a rejection or a note
    that names the leaf closes the gap. Deterministic, no model.
    """
    from kb.qualifier_context import PATIENT_CONTEXT_KEYS

    leaf_keys: dict[str, set[str]] = {}
    for node in nodes:
        names = {
            str(node.get("subject_key") or "").strip(),
            str(node.get("node_name") or "").strip(),
        } - {""}
        for name in names:
            leaf_keys[name] = names
    addressed: set[str] = set()
    for result in merged.worker_results:
        for row in [*result.candidates, *result.rejections]:
            addressed.update(
                str(row.get(key) or "").strip() for key in ("subject_key", "node_name")
            )
        for note in result.notes:
            addressed.update(str(item).strip() for item in note.get("subject_keys") or [])
    for row in merged.assignments:
        if isinstance(row, dict) and not _is_not_found(row):
            addressed.update(
                str(row.get(key) or "").strip() for key in ("subject_key", "node_name")
            )
    for note in merged.notes:
        if isinstance(note, dict):
            addressed.update(str(item).strip() for item in note.get("subject_keys") or [])
    reasons: list[str] = []
    for document in assign_document_ids([dict(item) for item in documents]):
        label = str(document.get("name") or document.get("document_id") or "").strip()
        for line in document_text(document).splitlines():
            key, sep, value = line.partition(":")
            key = key.strip()
            if not sep or key not in PATIENT_CONTEXT_KEYS or not value.strip():
                break
            names = leaf_keys.get(key)
            if names is None or names & addressed:
                continue
            reasons.append(f"unextracted_stated_value: {key} in {label}")
    return reasons


def build_mapping_artifact(
    merged: MergeResult,
    *,
    documents: Sequence[Mapping[str, Any]],
    nodes: Sequence[Mapping[str, Any]],
    version: str,
    model: str,
    config_digest: str,
    node_projection_digest: str,
    context_fingerprint: str,
    workers_complete: bool,
    lead_invoked: bool,
) -> dict[str, Any]:
    originals = assign_document_ids([dict(item) for item in documents])
    if workers_complete:
        from mapping.troponin_trend import apply_troponin_trend

        apply_troponin_trend(merged.assignments, documents=originals, nodes=nodes)
    projection = project_evaluation_values(merged, nodes, workers_complete=workers_complete)
    lead_reason = str(merged.lead_stopped_reason or "").strip()
    lead_stopped = bool(lead_invoked) and lead_reason not in LEAD_SUCCESS
    incomplete = (not workers_complete) or lead_stopped or any(
        getattr(item, "status", "") != STATUS_READ for item in merged.worker_results
    )
    unextracted = unextracted_stated_values(merged, documents=documents, nodes=nodes)
    # Only a worker that ended without serving every page is "not read"; a
    # transport or provider failure keeps its own reason (worker_failed).
    failed_docs = [
        str(getattr(item, "document_name", "") or getattr(item, "document_id", ""))
        for item in merged.worker_results
        if getattr(item, "status", "") != STATUS_READ
        and str(getattr(item, "error", "") or "").startswith("document_not_read")
    ]
    incomplete = incomplete or bool(unextracted)
    status = "incomplete" if incomplete else "complete"
    artifact = {
        "schema_version": ARTIFACT_SCHEMA,
        "status": status,
        "version": version,
        "model": model,
        "config_digest": config_digest,
        "node_projection_digest": node_projection_digest,
        "context_fingerprint": context_fingerprint,
        "evaluation_projection_policy": EVALUATION_PROJECTION_POLICY,
        "policy_revision": PROJECTION_REVISION,
        "lead_invoked": bool(lead_invoked),
        "documents": originals,
        "worker_results": [_worker_payload(item) for item in merged.worker_results],
        "assignments": list(merged.assignments),
        "conflicts": list(merged.conflicts),
        "notes": list(merged.notes),
        "records": dict(merged.records),
        "resolutions": list(merged.resolutions),
        "note_verdicts": list(merged.note_verdicts),
        "lead_stopped_reason": merged.lead_stopped_reason,
        "incomplete_reasons": [
            *(f"document_not_read: {name}" for name in failed_docs),
            *unextracted,
        ],
        "rules_projection": projection,
        "cache_hit": False,
    }
    artifact["document_digest"] = full_digest({
        "documents": [
            {"document_id": row.get("document_id"), "text": document_text(row)}
            for row in originals
        ],
    })
    artifact["rules_projection_digest"] = full_digest(
        {
            "policy": projection["policy"],
            "revision": projection["revision"],
            "values": projection["values"],
            "unknown": projection["unknown"],
            "evidence": [
                {
                    "subject_key": row.get("subject_key") or row.get("node_name"),
                    "quotes": row.get("quotes"),
                    "spans": row.get("spans"),
                    "status": row.get("status"),
                }
                for row in merged.assignments
                if isinstance(row, dict)
            ],
        }
    )
    artifact["context_digest"] = full_digest(
        {
            "documents": [
                {"document_id": row["document_id"], "text": document_text(row)}
                for row in originals
            ],
            "notes": projection_notes(merged),
            "resolutions": list(merged.resolutions),
            "note_verdicts": list(merged.note_verdicts),
            "context_fingerprint": context_fingerprint,
        }
    )
    artifact["digest"] = full_digest(
        {
            "schema_version": ARTIFACT_SCHEMA,
            "status": status,
            "rules_projection_digest": artifact["rules_projection_digest"],
            "context_digest": artifact["context_digest"],
            "resolutions": artifact["resolutions"],
            "notes": artifact["notes"],
        }
    )
    return artifact


def note_projection_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Full note fields. A note edit changes context, not the rules projection."""
    return {
        "note_id": row.get("note_id"),
        "text": row.get("text") or "",
        "quotes": list(row.get("quotes") or []),
        "spans": list(row.get("spans") or []),
        "document_id": row.get("document_id") or "",
        "why_relevant": row.get("why_relevant") or "",
        "subject_keys": list(row.get("subject_keys") or []),
        "proposed_value": row.get("proposed_value"),
        "tags": list(row.get("tags") or []),
        "origin": row.get("origin") or "agent",
        "verdict": row.get("verdict") or "",
    }


def projection_notes(merged: MergeResult) -> list[dict[str, Any]]:
    return [note_projection_row(row) for row in merged.notes if isinstance(row, dict)]


def artifact_is_intact(payload: Mapping[str, Any]) -> bool:
    """Recompute projection and document digests. A stale stored digest is a miss."""
    if str(payload.get("schema_version") or "") != ARTIFACT_SCHEMA:
        return False
    projection = payload.get("rules_projection")
    assignments = payload.get("assignments")
    documents = payload.get("documents")
    if not isinstance(projection, Mapping) or not isinstance(projection.get("values"), Mapping):
        return False
    if not isinstance(projection.get("unknown"), list) or not isinstance(assignments, list):
        return False
    if not isinstance(documents, list):
        return False
    for row in assignments:
        if not isinstance(row, Mapping):
            return False
        spans = row.get("spans")
        if spans is not None and not isinstance(spans, list):
            return False
        for span in spans or []:
            if not isinstance(span, Mapping):
                return False
    evidence = [
        {
            "subject_key": row.get("subject_key") or row.get("node_name"),
            "quotes": row.get("quotes"),
            "spans": row.get("spans"),
            "status": row.get("status"),
        }
        for row in assignments
        if isinstance(row, Mapping)
    ]
    projection_digest = full_digest({
        "policy": projection.get("policy"),
        "revision": projection.get("revision"),
        "values": projection.get("values"),
        "unknown": projection.get("unknown"),
        "evidence": evidence,
    })
    if str(payload.get("rules_projection_digest") or "") != projection_digest:
        return False
    document_digest = full_digest({
        "documents": [
            {"document_id": row.get("document_id"), "text": document_text(row)}
            for row in documents
            if isinstance(row, Mapping)
        ],
    })
    if str(payload.get("document_digest") or "") != document_digest:
        return False
    notes = payload.get("notes") if isinstance(payload.get("notes"), list) else []
    note_rows = [
        note_projection_row(row)
        for row in notes
        if isinstance(row, Mapping)
    ]
    context_digest = full_digest({
        "documents": [
            {"document_id": row.get("document_id"), "text": document_text(row)}
            for row in documents
            if isinstance(row, Mapping)
        ],
        "notes": note_rows,
        "resolutions": list(payload.get("resolutions") or []),
        "note_verdicts": list(payload.get("note_verdicts") or []),
        "context_fingerprint": str(payload.get("context_fingerprint") or ""),
    })
    if str(payload.get("context_digest") or "") != context_digest:
        return False
    overall = full_digest({
        "schema_version": ARTIFACT_SCHEMA,
        "status": str(payload.get("status") or ""),
        "rules_projection_digest": projection_digest,
        "context_digest": context_digest,
        "resolutions": list(payload.get("resolutions") or []),
        "notes": notes,
    })
    return str(payload.get("digest") or "") == overall


def readable_context_digest(documents: Sequence[Mapping[str, Any]], nodes: Sequence[Mapping[str, Any]], policy: str) -> str:
    originals = assign_document_ids([dict(item) for item in documents])
    return full_digest(
        {
            "documents": [
                {"document_id": row["document_id"], "name": row.get("name"), "text": document_text(row)}
                for row in originals
            ],
            "nodes": [dict(node) for node in nodes],
            "policy": policy,
        }
    )


def config_digest(config: Mapping[str, Any] | None) -> str:
    """Identity of the declarative config. Runtime attachments are not part of it."""
    body = {
        key: value
        for key, value in dict(config or {}).items()
        if not str(key).startswith("_")
    }
    return full_digest(body)


def canonical_blob(payload: Mapping[str, Any]) -> str:
    return canonical_json(dict(payload))
