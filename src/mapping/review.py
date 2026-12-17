"""Clinician mapping review: picks, drafts, staleness, and disk persistence (STA-325 A5)."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Sequence

from ecgpipeline.atomic_io import replace_text
from ecgpipeline.canonical_json import canonical_json
from mapping.merge import MergeResult, note_hash, notes_offered_for_review
from mapping import paths as mapping_paths
from mapping.quotes import document_id_of
from symptom_detection.rule_cache import safe_component

KIND_NODE = "node"
SECTION_ESCALATED = "escalated"
SECTION_DECIDED = "decided"
SECTION_RESOLVED = "resolved"
STATUS_ESCALATED = "escalated"
STATUS_CONFLICT = "conflict"
STATUS_CLEAR = "clear"
STATUS_NO_VALUE = "no_value"
SNAPSHOT_NAME = "snapshot.json"
DRAFT_NAME = "draft.json"
PICKS_NAME = "picks.json"
STAGE_NAME = "stage.json"
NEEDS_RERUN_MESSAGE = "mapping needs re-running"
UNKNOWN_LABEL = "Unknown, leave empty"
STAGE_ACTION_REQUIRED = "action_required"
STAGE_DONE = "done"


def patient_review_dir(patient_id: str, *, root: Path | None = None) -> Path:
    return (Path(root) if root is not None else mapping_paths.REVIEWS_DIR) / safe_component(patient_id)


def review_scope_key(
    *,
    patient_id: str,
    signal_id: str,
    merged: MergeResult,
) -> str:
    """Folder identity for a clinician review, and for a future evaluation host.

    The key is the patient, the signal, and the candidates: sorted
    ``(node_name, candidate_set_hash)`` pairs from
    ``MergeResult.candidate_set_hashes`` (the hashes ``merge.candidate_set_hash``
    already computed) plus each note's ``note_hash``. It does not include the
    mapping model, prompt version, config digest, or artifact id, so a prompt
    or model change keeps picks when the candidates are unchanged.

    A candidate change for any node, or a note-hash change, selects a new
    folder. Picks in the previous folder are not loaded. The per-pick
    ``candidate_set_hash`` check is unchanged and separate: inside one folder,
    a pick whose stored hash does not match that node's snapshot hash is
    flagged stale and cannot be accepted.
    """
    from ecgpipeline.portable_paths import assert_windows_component, full_digest

    digest = full_digest(
        {
            "patient_id": str(patient_id or ""),
            "signal_id": str(signal_id or ""),
            "candidates": _candidate_pairs(merged),
            "note_hashes": _note_hashes(merged),
        }
    )
    assert_windows_component(digest)
    return digest


def _candidate_pairs(merged: MergeResult) -> list[dict[str, str]]:
    """Sorted pairs. The merge map wins; assignments fill in only when it is empty."""
    by_name: dict[str, str] = {}
    source = dict(merged.candidate_set_hashes or {})
    if source:
        items = source.items()
    else:
        items = (
            (
                str(row.get("subject_key") or row.get("node_name") or ""),
                str(row.get("candidate_set_hash") or ""),
            )
            for row in merged.assignments
            if isinstance(row, Mapping)
        )
    for name, digest in items:
        node = str(name or "").strip()
        token = str(digest or "").strip()
        if node and token:
            by_name[node] = token
    return [
        {"node_name": name, "candidate_set_hash": by_name[name]}
        for name in sorted(by_name)
    ]


def _note_hashes(merged: MergeResult) -> list[str]:
    """Stored ``note_hash`` values. A missing one is filled by ``merge.note_hash``."""
    found: set[str] = set()
    for note in merged.notes or []:
        if not isinstance(note, Mapping):
            continue
        token = str(note.get("note_hash") or "").strip()
        if not token:
            token = note_hash(dict(note), {})
        if token:
            found.add(token)
    return sorted(found)


def review_dir_for(patient_id: str, *, root: Path | None = None, scope_id: str = "") -> Path:
    if str(scope_id or "").strip():
        from ecgpipeline.portable_paths import assert_windows_component

        digest = str(scope_id).strip()
        assert_windows_component(digest)
        base = Path(root) if root is not None else mapping_paths.REVIEWS_DIR
        return base / "scope" / digest
    return patient_review_dir(patient_id, root=root)


def review_counts(merged: MergeResult) -> dict[str, int]:
    """Counts shown on the mapping stage while review is open."""
    escalated = 0
    decided = 0
    for row in merged.resolutions:
        if not isinstance(row, dict):
            continue
        status = str(row.get("status") or "")
        if status == STATUS_ESCALATED:
            escalated += 1
        elif status in {STATUS_CONFLICT, STATUS_CLEAR}:
            decided += 1
    return {
        "escalated": escalated,
        "decided": decided,
    }


def needs_review(merged: MergeResult) -> bool:
    counts = review_counts(merged)
    return any(counts[key] for key in ("escalated", "decided"))


def checked_mapping_value(node: Mapping[str, Any], value: Any) -> Any:
    """Coerce a draft or pick to the mapping node's datatype, or refuse it."""
    from kb.patient_datatypes import ALLOWED_VALUES_ATTR
    from symptom_detection.patient_values import UNAVAILABLE, coerce_patient_value

    name = str(node.get("node_name") or node.get("subject_key") or "").strip()
    datatype = node.get("datatype")
    if not str(datatype or "").strip():
        raise ValueError(f"mapping node {name or '?'} has no datatype")
    coerced = coerce_patient_value(
        value,
        datatype,
        allowed_values=node.get(ALLOWED_VALUES_ATTR),
        node_id=name or None,
    )
    if coerced is UNAVAILABLE:
        raise ValueError(f"value {value!r} is not a {datatype} for {name}")
    return coerced


def _nodes_by_name(nodes: Sequence[Mapping[str, Any]] | None) -> dict[str, Mapping[str, Any]]:
    index: dict[str, Mapping[str, Any]] = {}
    for node in nodes or []:
        if not isinstance(node, Mapping):
            continue
        for key in (node.get("node_name"), node.get("subject_key")):
            text = str(key or "").strip()
            if text and text not in index:
                index[text] = node
    return index


def _checked_pick(index: Mapping[str, Mapping[str, Any]], name: str, value: Any) -> Any:
    if not index:
        raise ValueError("no mapping nodes are loaded")
    node = index.get(name)
    if node is None:
        raise ValueError(f"unknown mapping node {name}")
    return checked_mapping_value(node, value)


def rules_values_from_picks(
    picks: Sequence[Mapping[str, Any]] | None,
    nodes: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Confirmed node values only. Notes, deferrals, and raw labs are omitted.

    ``enter`` and ``promote`` are clinician-confirmed. The caller saves them
    with ``provenance="clinician"``.
    """
    values: dict[str, Any] = {}
    index = _nodes_by_name(nodes)
    for row in picks or []:
        if not isinstance(row, Mapping):
            continue
        action = str(row.get("action") or "")
        if action in {"defer", "enter_lab"}:
            continue
        if row.get("unknown") is True:
            continue
        if action == "promote":
            name = str(row.get("node_name") or row.get("subject_key") or "").strip()
            value = row.get("value") if "value" in row and row.get("value") is not None else row.get("proposed_value")
            if name and value is not None:
                values[name] = _checked_pick(index, name, value)
            continue
        if action == "enter":
            name = str(row.get("node_name") or row.get("subject_key") or "").strip()
            if name and row.get("value") is not None:
                values[name] = _checked_pick(index, name, row.get("value"))
            continue
        if str(row.get("kind") or "") != KIND_NODE:
            continue
        name = str(row.get("node_name") or "").strip()
        if not name or row.get("value") is None:
            continue
        values[name] = _checked_pick(index, name, row.get("value"))
    return values


class ReviewedInputs(NamedTuple):
    """What a saved review adds to one mapping projection."""

    values: dict[str, Any]
    review_digest: str
    type_changed: bool


def reviewed_inputs(
    snapshot: Mapping[str, Any] | None,
    picks: Sequence[Mapping[str, Any]] | None,
    projection: Mapping[str, Any] | None,
) -> ReviewedInputs:
    """Reviewed values, the pick digest, and whether a pick no longer fits its node.

    A node pick with ``unknown`` removes the value. A value is coerced to the
    node's datatype from the snapshot. A value the node no longer accepts is
    left as mapped and flagged ``type_changed``. ``picked_at`` and ``blind`` are
    not part of the digest, so re-saving the same answers keeps it. Never raises.
    """
    from ecgpipeline.portable_paths import full_digest

    values: dict[str, Any] = {}
    raw = projection.get("values") if isinstance(projection, Mapping) else None
    if isinstance(raw, Mapping):
        values = dict(raw)
    nodes: dict[str, Mapping[str, Any]] = {}
    if isinstance(snapshot, Mapping):
        for node in snapshot.get("nodes") or []:
            if isinstance(node, Mapping) and str(node.get("node_name") or ""):
                nodes[str(node.get("node_name"))] = node
    type_changed = False
    kept: list[dict[str, Any]] = []
    for row in picks or []:
        if not isinstance(row, Mapping) or str(row.get("kind") or "") != KIND_NODE:
            continue
        name = str(row.get("node_name") or "").strip()
        if not name:
            continue
        clean = {key: row[key] for key in sorted(row) if key not in {"picked_at", "blind", "stale", "current_hash"}}
        kept.append(clean)
        if row.get("unknown") is True or row.get("value") is None:
            values.pop(name, None)
            continue
        node = nodes.get(name)
        if node is None:
            continue
        try:
            values[name] = checked_mapping_value(node, row.get("value"))
        except Exception:
            type_changed = True
    kept.sort(key=lambda item: str(item.get("node_name") or ""))
    return ReviewedInputs(values, full_digest({"picks": kept}), type_changed)


def labs_from_picks(picks: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    """Raw lab rows from ``enter_lab`` picks, marked clinician-entered."""
    rows: list[dict[str, Any]] = []
    for row in picks or []:
        if not isinstance(row, Mapping) or str(row.get("action") or "") != "enter_lab":
            continue
        lab = row.get("lab") if isinstance(row.get("lab"), Mapping) else row
        rows.append(
            {
                "metric": str(lab.get("metric") or "troponin"),
                "value": lab.get("value"),
                "unit": str(lab.get("unit") or ""),
                "url": lab.get("url"),
                "url_unit": str(lab.get("url_unit") or lab.get("unit") or ""),
                "assay": str(lab.get("assay") or ""),
                "time": str(lab.get("time") or lab.get("date") or ""),
                "role": str(lab.get("role") or lab.get("timing") or ""),
                "hours_after_procedure": lab.get("hours_after_procedure"),
                "provenance": "clinician",
            }
        )
    return rows


def deferred_from_picks(picks: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    return [
        dict(row)
        for row in (picks or [])
        if isinstance(row, Mapping) and str(row.get("action") or "") == "defer"
    ]


def unresolved_conflicts_from_picks(
    snapshot: Mapping[str, Any] | None,
    picks: Sequence[Mapping[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Mapping conflicts (two or more candidates) still missing a concrete pick."""
    nodes = [
        row
        for row in ((snapshot or {}).get("nodes") or [])
        if isinstance(row, Mapping)
    ]
    return _unresolved_conflicts(nodes, picks)


def unresolved_conflict_subject_keys(
    snapshot: Mapping[str, Any] | None,
    picks: Sequence[Mapping[str, Any]] | None,
) -> list[str]:
    """Subject keys for conflicts that block Accept (keys only, no patient text)."""
    rows = unresolved_conflicts_from_picks(snapshot, picks)
    return sorted({str(row.get("node_name") or "").strip() for row in rows if str(row.get("node_name") or "").strip()})


def unresolved_conflicts_from_review(
    patient_id: str,
    *,
    root: Path | None = None,
) -> list[dict[str, Any]]:
    """Conflicts left unknown on Accept, read from the patient review folder."""
    ident = str(patient_id or "").strip()
    if not ident:
        return []
    payload = review_payload(ident, root=root)
    if payload.get("needs_rerun"):
        return []
    nodes: list[Mapping[str, Any]] = []
    for key in (SECTION_ESCALATED, SECTION_DECIDED):
        nodes.extend(
            row for row in (payload.get(key) or []) if isinstance(row, Mapping)
        )
    return _unresolved_conflicts(nodes, payload.get("picks"))


def _unresolved_conflicts(
    nodes: Sequence[Mapping[str, Any]],
    picks: Sequence[Mapping[str, Any]] | None,
) -> list[dict[str, Any]]:
    by_name = {
        str(row.get("node_name") or "").strip(): row
        for row in (picks or [])
        if isinstance(row, Mapping)
        and str(row.get("kind") or KIND_NODE) == KIND_NODE
        and str(row.get("node_name") or "").strip()
    }
    conflicts: list[dict[str, Any]] = []
    for node in nodes:
        name = str(node.get("node_name") or node.get("subject_key") or "").strip()
        if not name:
            continue
        values = _unique_candidate_values(node.get("candidates") or [])
        if len(values) < 2:
            continue
        pick = by_name.get(name)
        if pick is None or _pick_is_stale(node, pick):
            unresolved = True
        elif pick.get("unknown") is True or pick.get("value") is None:
            unresolved = True
        else:
            unresolved = False
        if not unresolved:
            continue
        conflicts.append(
            {
                "node_name": name,
                "label": str(node.get("label") or name),
                "values": values,
                "unit": _conflict_unit(node, name),
            }
        )
    return conflicts


def _unique_candidate_values(candidates: Any) -> list[Any]:
    values: list[Any] = []
    seen: set[str] = set()
    if not isinstance(candidates, list):
        return values
    for item in candidates:
        if not isinstance(item, Mapping):
            continue
        value = item.get("value")
        if value is None:
            continue
        key = canonical_json({"value": value})
        if key in seen:
            continue
        seen.add(key)
        values.append(value)
    return values


def _conflict_unit(node: Mapping[str, Any], name: str) -> str:
    for item in node.get("candidates") or []:
        if not isinstance(item, Mapping):
            continue
        unit = str(item.get("unit") or "").strip()
        if unit:
            return unit
    ident = str(name or "").strip().lower()
    if ident.startswith("days_") or ident.endswith("_days") or "days_since" in ident:
        return "days"
    return ""


def publish_review(
    patient_id: str,
    merged: MergeResult,
    nodes: Sequence[Mapping[str, Any]],
    documents: Sequence[Mapping[str, Any]],
    *,
    graph_path: str = "",
    root: Path | None = None,
    scope_id: str = "",
) -> dict[str, Any]:
    """Write the review snapshot. Keep existing picks when hashes still match."""
    ident = str(patient_id or "").strip()
    if not ident:
        return empty_payload()
    if not needs_review(merged):
        if scope_id:
            scoped = review_dir_for(ident, root=root, scope_id=scope_id)
            if scoped.is_dir():
                shutil.rmtree(scoped, ignore_errors=True)
        else:
            delete_patient_review(ident, root=root)
        return empty_payload()
    snapshot = _snapshot_from_merge(ident, merged, nodes, documents, graph_path=graph_path)
    folder = review_dir_for(ident, root=root, scope_id=scope_id)
    folder.mkdir(parents=True, exist_ok=True)
    _write_json(folder / SNAPSHOT_NAME, snapshot)
    draft = _load_json_list(folder / DRAFT_NAME)
    picks = _load_json_list(folder / PICKS_NAME)
    seeded = _seed_draft(snapshot, draft)
    if seeded != draft:
        _write_json(folder / DRAFT_NAME, seeded)
        draft = seeded
    stage = _stage_for(snapshot, draft=draft, picks=picks)
    _write_json(folder / STAGE_NAME, stage)
    return review_payload(ident, root=root, scope_id=scope_id)


def save_draft(
    patient_id: str,
    picks: Sequence[Mapping[str, Any]] | None,
    *,
    root: Path | None = None,
    scope_id: str = "",
    blind: bool = False,
) -> dict[str, Any]:
    ident = str(patient_id or "").strip()
    folder = review_dir_for(ident, root=root, scope_id=scope_id)
    snapshot = _load_json_dict(folder / SNAPSHOT_NAME)
    if not ident or not snapshot:
        return missing_payload()
    stored = _normalize_picks(picks, picked_at=_now(), blind=blind)
    folder.mkdir(parents=True, exist_ok=True)
    _write_json(folder / DRAFT_NAME, stored)
    accepted = _load_json_list(folder / PICKS_NAME)
    stage = _stage_for(snapshot, draft=stored, picks=accepted)
    _write_json(folder / STAGE_NAME, stage)
    return review_payload(ident, root=root, scope_id=scope_id)


def review_mapping_nodes(
    patient_id: str,
    *,
    root: Path | None = None,
    scope_id: str = "",
) -> list[dict[str, Any]]:
    """Nodes stored with the published review. Empty when no review is on disk."""
    folder = review_dir_for(str(patient_id or "").strip(), root=root, scope_id=scope_id)
    snapshot = _load_json_dict(folder / SNAPSHOT_NAME)
    if not isinstance(snapshot, dict):
        return []
    return [dict(row) for row in (snapshot.get("nodes") or []) if isinstance(row, dict)]


def accept_review(
    patient_id: str,
    picks: Sequence[Mapping[str, Any]] | None = None,
    *,
    root: Path | None = None,
    picked_at: str | None = None,
    scope_id: str = "",
    blind: bool = False,
) -> dict[str, Any]:
    ident = str(patient_id or "").strip()
    folder = review_dir_for(ident, root=root, scope_id=scope_id)
    snapshot = _load_json_dict(folder / SNAPSHOT_NAME)
    if not ident or not snapshot:
        return missing_payload()
    stamp = str(picked_at or _now())
    incoming = list(picks) if picks is not None else _load_json_list(folder / DRAFT_NAME)
    stored = _normalize_picks(incoming, picked_at=stamp, blind=blind)
    error = _accept_error(snapshot, stored)
    if error:
        payload = review_payload(ident, root=root, scope_id=scope_id)
        payload["error"] = error
        return payload
    folder.mkdir(parents=True, exist_ok=True)
    _write_json(folder / PICKS_NAME, stored)
    _write_json(folder / DRAFT_NAME, stored)
    stage = {
        "state": STAGE_DONE,
        "accepted": True,
        "counts": dict(snapshot.get("counts") or {}),
        "stale": False,
    }
    _write_json(folder / STAGE_NAME, stage)
    return review_payload(ident, root=root, scope_id=scope_id)


def review_payload(patient_id: str, *, root: Path | None = None, scope_id: str = "") -> dict[str, Any]:
    ident = str(patient_id or "").strip()
    folder = review_dir_for(ident, root=root, scope_id=scope_id)
    snapshot = _load_json_dict(folder / SNAPSHOT_NAME)
    if not ident or not snapshot:
        return missing_payload()
    draft = _load_json_list(folder / DRAFT_NAME)
    picks = _load_json_list(folder / PICKS_NAME)
    annotated_draft = _annotate_picks(snapshot, draft)
    annotated_picks = _annotate_picks(snapshot, picks)
    stale = _has_stale(annotated_draft) or _has_stale(annotated_picks)
    accepted = not stale and not _missing_node_picks(snapshot, picks)
    counts = dict(snapshot.get("counts") or {})
    return {
        "needs_rerun": False,
        "message": "",
        "state": STAGE_DONE if accepted else STAGE_ACTION_REQUIRED,
        "accepted": accepted,
        "stale": stale,
        "counts": counts,
        "escalated": _nodes_in(snapshot, SECTION_ESCALATED),
        "decided": _nodes_in(snapshot, SECTION_DECIDED),
        "resolved": _nodes_in(snapshot, SECTION_RESOLVED),
        "conflicts": _conflict_rows(snapshot),
        "missing_context": _missing_context_or_empty(snapshot.get("missing_context")),
        "documents": list(snapshot.get("documents") or []),
        "draft": annotated_draft,
        "picks": annotated_picks,
        "can_accept": (
            not _missing_node_picks(snapshot, draft)
            and not _has_stale(annotated_draft)
            and not unresolved_conflict_subject_keys(snapshot, draft)
        ),
    }


def mapping_stage_from_disk(
    patient_id: str,
    *,
    root: Path | None = None,
    scope_id: str = "",
) -> dict[str, Any] | None:
    """Rebuild the mapping stage row from the patient review folder."""
    ident = str(patient_id or "").strip()
    if not ident:
        return None
    folder = review_dir_for(ident, root=root, scope_id=scope_id)
    snapshot = _load_json_dict(folder / SNAPSHOT_NAME)
    if not snapshot:
        return None
    payload = review_payload(ident, root=root, scope_id=scope_id)
    counts = dict(payload.get("counts") or {})
    if payload.get("accepted"):
        return {"state": STAGE_DONE, "detail": counts}
    return {"state": STAGE_ACTION_REQUIRED, "detail": counts}


def empty_payload() -> dict[str, Any]:
    return {
        "needs_rerun": False,
        "message": "",
        "state": STAGE_DONE,
        "accepted": True,
        "stale": False,
        "counts": {"escalated": 0, "decided": 0},
        "escalated": [],
        "decided": [],
        "resolved": [],
        "conflicts": [],
        "missing_context": {"note_backed": [], "collapsed": {"count": 0, "items": []}},
        "documents": [],
        "draft": [],
        "picks": [],
        "can_accept": True,
    }


def missing_payload() -> dict[str, Any]:
    payload = empty_payload()
    payload["needs_rerun"] = True
    payload["message"] = NEEDS_RERUN_MESSAGE
    payload["accepted"] = False
    payload["state"] = STAGE_ACTION_REQUIRED
    payload["can_accept"] = False
    return payload


def delete_patient_review(patient_id: str, *, root: Path | None = None) -> int:
    folder = patient_review_dir(patient_id, root=root)
    if not folder.exists():
        return 0
    count = sum(1 for item in folder.rglob("*") if item.is_file()) if folder.is_dir() else 1
    if folder.is_dir():
        shutil.rmtree(folder)
    else:
        folder.unlink()
    return count


def _missing_context_or_empty(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        return {"note_backed": [], "collapsed": {"count": 0, "items": []}}
    note_backed = [dict(item) for item in (raw.get("note_backed") or []) if isinstance(item, Mapping)]
    collapsed = raw.get("collapsed") if isinstance(raw.get("collapsed"), Mapping) else {}
    items = [dict(item) for item in (collapsed.get("items") or []) if isinstance(item, Mapping)]
    count = collapsed.get("count")
    try:
        count_n = int(count) if count is not None else len(items)
    except (TypeError, ValueError):
        count_n = len(items)
    return {"note_backed": note_backed, "collapsed": {"count": count_n, "items": items}}


def _conflict_rows(snapshot: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for section in (SECTION_ESCALATED, SECTION_DECIDED):
        for node in snapshot.get("nodes") or []:
            if isinstance(node, Mapping) and str(node.get("section") or "") == section:
                rows.append(dict(node))
    return rows


def build_missing_context(
    merged: MergeResult,
    nodes: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Note-backed missing fields first. The rest are one collapsed group with a count."""
    from collections import defaultdict

    specs = {
        str(item.get("subject_key") or item.get("node_name") or ""): dict(item)
        for item in nodes
        if isinstance(item, Mapping)
    }
    by_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for note in notes_offered_for_review(merged):
        for key in note.get("subject_keys") or []:
            subject = str(key or "").strip()
            if subject:
                by_subject[subject].append(dict(note))
    note_backed: list[dict[str, Any]] = []
    other: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(subject: str, assignment: Mapping[str, Any], linked: list[dict[str, Any]]) -> None:
        if not subject or subject in seen:
            return
        seen.add(subject)
        spec = specs.get(subject) or {}
        item = {
            "subject_key": subject,
            "node_name": str(assignment.get("node_name") or spec.get("node_name") or subject),
            "label": str(spec.get("label") or assignment.get("label") or subject),
            "datatype": str(spec.get("datatype") or assignment.get("datatype") or "bool"),
            "notes": linked,
            "proposed_value": next(
                (note.get("proposed_value") for note in linked if note.get("proposed_value") is not None),
                None,
            ),
        }
        if linked:
            note_backed.append(item)
        else:
            other.append(item)

    for assignment in merged.assignments:
        if not isinstance(assignment, dict):
            continue
        subject = str(assignment.get("subject_key") or "").strip()
        status = str(assignment.get("status") or "")
        if status in {STATUS_CLEAR, STATUS_CONFLICT} or (
            assignment.get("value") is not None and status != STATUS_NO_VALUE
        ):
            continue
        linked = by_subject.get(subject) or []
        if not linked and not assignment.get("depends_on_procedure"):
            continue
        add(subject, assignment, linked)
    for subject, linked in by_subject.items():
        add(subject, {}, linked)
    return {
        "note_backed": note_backed,
        "collapsed": {"count": len(other), "items": other},
    }


def _snapshot_from_merge(
    patient_id: str,
    merged: MergeResult,
    nodes: Sequence[Mapping[str, Any]],
    documents: Sequence[Mapping[str, Any]],
    *,
    graph_path: str,
) -> dict[str, Any]:
    by_node = {
        str(item.get("subject_key") or item.get("node_name") or ""): dict(item)
        for item in nodes
        if isinstance(item, Mapping)
    }
    conflict_by_subject = {
        str(row.get("subject_key") or ""): row
        for row in merged.conflicts
        if isinstance(row, dict) and str(row.get("subject_key") or "")
    }
    node_rows: list[dict[str, Any]] = []
    for resolution in merged.resolutions:
        if not isinstance(resolution, dict):
            continue
        subject = str(resolution.get("subject_key") or "").strip()
        if not subject:
            continue
        spec = by_node.get(subject) or {}
        section = _section_for(str(resolution.get("status") or ""))
        if not section:
            continue
        conflict = conflict_by_subject.get(subject) or {}
        candidates = _candidates_for(resolution, conflict)
        digest = str(
            resolution.get("candidate_set_hash")
            or merged.candidate_set_hashes.get(subject)
            or ""
        )
        agent_choice = resolution.get("chosen") if "chosen" in resolution else resolution.get("value")
        datatype = str(spec.get("datatype") or "bool")
        row: dict[str, Any] = {
            "kind": KIND_NODE,
            "section": section,
            "node_name": subject,
            "label": str(spec.get("label") or conflict.get("node_name") or subject),
            "datatype": datatype,
            "candidate_set_hash": digest,
            "resolution_status": str(resolution.get("status") or ""),
            "reason": str(resolution.get("reason") or resolution.get("comment") or ""),
            "agent_choice": agent_choice,
            "candidates": candidates,
            "card": _node_card(subject, spec, resolution, candidates),
        }
        if datatype == "enum":
            row["allowed_values"] = list(spec.get("allowed_values") or [])
        node_rows.append(row)
    missing_context = build_missing_context(merged, nodes)
    return {
        "patient_id": patient_id,
        "graph_path": str(graph_path or ""),
        "published_at": _now(),
        "counts": review_counts(merged),
        "nodes": node_rows,
        "missing_context": missing_context,
        "documents": _document_rows(documents),
        "resolutions": [dict(row) for row in merged.resolutions if isinstance(row, dict)],
        "note_verdicts": [dict(row) for row in merged.note_verdicts if isinstance(row, dict)],
    }


def _section_for(status: str) -> str:
    if status == STATUS_ESCALATED:
        return SECTION_ESCALATED
    if status == STATUS_CONFLICT:
        return SECTION_DECIDED
    if status == STATUS_CLEAR:
        return SECTION_RESOLVED
    return ""


def _candidates_for(resolution: Mapping[str, Any], conflict: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = resolution.get("candidates") or conflict.get("candidates") or []
    conflict_rows = [
        item for item in (conflict.get("candidates") or []) if isinstance(item, Mapping)
    ]
    rows: list[dict[str, Any]] = []
    if not isinstance(raw, list):
        return rows
    for index, item in enumerate(raw):
        if not isinstance(item, Mapping):
            continue
        value = item.get("value")
        match = next((row for row in conflict_rows if row.get("value") == value), {})
        quotes = [str(quote) for quote in (item.get("quotes") or match.get("quotes") or []) if str(quote)]
        spans = _span_rows(item.get("spans") or match.get("spans"))
        merged_item = {
            **dict(match),
            **dict(item),
            "quotes": quotes,
            "spans": spans,
        }
        rows.append(
            {
                "candidate_id": _candidate_id(value, index),
                "value": value,
                "quotes": quotes,
                "spans": spans,
                "comment": str(item.get("comment") or match.get("comment") or ""),
                "polarity": str(merged_item.get("polarity") or ""),
                "unit": str(merged_item.get("unit") or ""),
                "measured_date": str(merged_item.get("measured_date") or ""),
                "card": _candidate_card(merged_item, index),
            }
        )
    return rows


def _candidate_id(value: Any, index: int) -> str:
    digest = hashlib.sha256(canonical_json({"value": value, "index": index}).encode("utf-8")).hexdigest()
    return f"cand:{digest[:12]}"


def _candidate_card(item: Mapping[str, Any], index: int) -> dict[str, Any]:
    value = item.get("value")
    return {
        "id": _candidate_id(value, index),
        "kind": "value",
        "node_name": str(item.get("node_name") or item.get("label") or ""),
        "label": str(item.get("label") or item.get("node_name") or ""),
        "value": value,
        "unit": str(item.get("unit") or ""),
        "measured_date": str(item.get("measured_date") or ""),
        "polarity": str(item.get("polarity") or ""),
        "quotes": [str(quote) for quote in item.get("quotes") or [] if str(quote)],
        "spans": _span_rows(item.get("spans")),
        "motivation": str(item.get("comment") or ""),
    }


def _node_card(
    subject: str,
    spec: Mapping[str, Any],
    resolution: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    quotes: list[str] = []
    spans: list[dict[str, Any]] = []
    for item in candidates:
        quotes.extend(str(quote) for quote in item.get("quotes") or [] if str(quote))
        spans.extend(_span_rows(item.get("spans")))
    stored_quotes = resolution.get("quotes")
    if isinstance(stored_quotes, list) and stored_quotes:
        quotes = [str(quote) for quote in stored_quotes if str(quote)]
    return {
        "id": subject,
        "kind": "value",
        "subject_key": subject,
        "node_name": subject,
        "label": str(spec.get("label") or subject),
        "value": resolution.get("chosen") if "chosen" in resolution else resolution.get("value"),
        "quotes": quotes,
        "spans": spans,
        "motivation": str(resolution.get("reason") or resolution.get("comment") or ""),
    }


def _document_rows(documents: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in documents:
        if not isinstance(item, Mapping):
            continue
        doc_id = document_id_of(dict(item))
        rows.append(
            {
                "document_id": doc_id,
                "document_name": str(item.get("name") or doc_id),
                "text": str(item.get("text") or ""),
            }
        )
    return rows


def _span_rows(raw: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not isinstance(raw, list):
        return rows
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        try:
            start = int(item.get("start"))
            end = int(item.get("end"))
        except (TypeError, ValueError):
            continue
        if end <= start:
            continue
        rows.append(
            {
                "doc_id": str(item.get("doc_id") or ""),
                "start": start,
                "end": end,
            }
        )
    return rows


def _seed_draft(snapshot: Mapping[str, Any], existing: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    by_key = {_pick_key(row): dict(row) for row in existing if _pick_key(row)}
    seeded: list[dict[str, Any]] = []
    now = _now()
    for node in snapshot.get("nodes") or []:
        if not isinstance(node, Mapping):
            continue
        key = (KIND_NODE, str(node.get("node_name") or ""))
        previous = by_key.get(key)
        if previous and not _pick_is_stale(node, previous):
            seeded.append(_normalize_pick(previous, picked_at=str(previous.get("picked_at") or now)))
            continue
        if previous:
            seeded.append(_normalize_pick(previous, picked_at=str(previous.get("picked_at") or now)))
            continue
        if node.get("section") in {SECTION_DECIDED, SECTION_RESOLVED} and "agent_choice" in node:
            seeded.append(
                _normalize_pick(
                    {
                        "kind": KIND_NODE,
                        "node_name": node.get("node_name"),
                        "value": node.get("agent_choice"),
                        "unknown": node.get("agent_choice") is None,
                        "candidate_set_hash": node.get("candidate_set_hash"),
                    },
                    picked_at=now,
                )
            )
    return seeded


def _accept_error(snapshot: Mapping[str, Any], picks: Sequence[Mapping[str, Any]]) -> str:
    annotated = _annotate_picks(snapshot, picks)
    if _has_stale(annotated):
        return "stale picks"
    conflict_keys = unresolved_conflict_subject_keys(snapshot, picks)
    if conflict_keys:
        return ", ".join(conflict_keys)
    if _missing_node_picks(snapshot, picks):
        return "every node needs a selection"
    return ""


def _missing_node_picks(snapshot: Mapping[str, Any], picks: Sequence[Mapping[str, Any]]) -> bool:
    selected = {
        str(row.get("node_name") or "")
        for row in picks
        if isinstance(row, Mapping)
        and str(row.get("kind") or "") == KIND_NODE
        and str(row.get("node_name") or "")
        and (row.get("unknown") is True or "value" in row)
        and not _pick_is_stale(_node_by_name(snapshot, str(row.get("node_name") or "")), row)
    }
    needed = {
        str(node.get("node_name") or "")
        for node in snapshot.get("nodes") or []
        if isinstance(node, Mapping) and str(node.get("node_name") or "")
    }
    return not needed.issubset(selected)


def _node_by_name(snapshot: Mapping[str, Any], name: str) -> Mapping[str, Any] | None:
    for node in snapshot.get("nodes") or []:
        if isinstance(node, Mapping) and str(node.get("node_name") or "") == name:
            return node
    return None


def _annotate_picks(
    snapshot: Mapping[str, Any],
    picks: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    by_node = {
        str(node.get("node_name") or ""): node
        for node in snapshot.get("nodes") or []
        if isinstance(node, Mapping)
    }
    rows: list[dict[str, Any]] = []
    for item in picks:
        if not isinstance(item, Mapping):
            continue
        if str(item.get("kind") or "") == "note":
            continue
        row = dict(item)
        current = by_node.get(str(row.get("node_name") or ""))
        row["stale"] = _pick_is_stale(current, row)
        if row["stale"] and current is not None:
            row["current_hash"] = str(
                current.get("candidate_set_hash") or current.get("note_hash") or ""
            )
        rows.append(row)
    return rows


def _pick_is_stale(current: Mapping[str, Any] | None, pick: Mapping[str, Any]) -> bool:
    if current is None:
        return True
    expected = str(current.get("candidate_set_hash") or "")
    stored = str(pick.get("candidate_set_hash") or "")
    return bool(expected) and stored != expected


def _has_stale(picks: Sequence[Mapping[str, Any]]) -> bool:
    return any(row.get("stale") is True for row in picks if isinstance(row, Mapping))


def _stage_for(
    snapshot: Mapping[str, Any],
    *,
    draft: Sequence[Mapping[str, Any]],
    picks: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    annotated_picks = _annotate_picks(snapshot, picks)
    stale = _has_stale(annotated_picks) or _has_stale(_annotate_picks(snapshot, draft))
    accepted = not stale and not _missing_node_picks(snapshot, picks)
    counts = dict(snapshot.get("counts") or {})
    return {
        "state": STAGE_DONE if accepted else STAGE_ACTION_REQUIRED,
        "accepted": accepted,
        "counts": counts,
        "stale": stale,
    }


def _nodes_in(snapshot: Mapping[str, Any], section: str) -> list[dict[str, Any]]:
    return [
        dict(row)
        for row in snapshot.get("nodes") or []
        if isinstance(row, Mapping) and str(row.get("section") or "") == section
    ]


def _normalize_picks(
    rows: Sequence[Mapping[str, Any]] | None,
    *,
    picked_at: str,
    blind: bool = False,
) -> list[dict[str, Any]]:
    stored: list[dict[str, Any]] = []
    for row in rows or []:
        if not isinstance(row, Mapping):
            continue
        normalized = _normalize_pick(row, picked_at=picked_at, blind=blind)
        if normalized is not None:
            stored.append(normalized)
    return stored


def _normalize_pick(
    row: Mapping[str, Any],
    *,
    picked_at: str,
    blind: bool = False,
) -> dict[str, Any] | None:
    """Node picks only. An old note row is dropped, never turned into a node.

    ``blind`` marks a pick made in the evaluation host. It is written only when
    set, so a clinician pick file stays byte-identical.
    """
    if str(row.get("kind") or "") == "note":
        return None
    payload: dict[str, Any] = {
        "kind": KIND_NODE,
        "picked_at": str(row.get("picked_at") or picked_at),
    }
    payload["node_name"] = str(row.get("node_name") or "")
    payload["candidate_set_hash"] = str(row.get("candidate_set_hash") or "")
    unknown = row.get("unknown") is True or row.get("value") is None
    payload["unknown"] = unknown
    payload["value"] = None if unknown else row.get("value")
    if row.get("candidate_id"):
        payload["candidate_id"] = str(row.get("candidate_id"))
    if "comment" in row:
        payload["comment"] = str(row.get("comment") or "")
    if blind:
        payload["blind"] = True
    return payload


def _pick_key(row: Mapping[str, Any]) -> tuple[str, str]:
    if str(row.get("kind") or "") == KIND_NODE:
        return (KIND_NODE, str(row.get("node_name") or ""))
    return ("", "")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, payload: Any) -> None:
    replace_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _load_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return dict(loaded) if isinstance(loaded, dict) else {}


def _load_json_list(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(loaded, list):
        return []
    return [
        dict(item)
        for item in loaded
        if isinstance(item, dict) and str(item.get("kind") or "") != "note"
    ]
