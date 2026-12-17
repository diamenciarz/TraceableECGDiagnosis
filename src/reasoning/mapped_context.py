"""V10 patient context: mapped notes, routed after pre-close.

``mapped_context_only`` is the one switch (V10 ``config.yaml``). The case
store keeps document names and links. Quotes stay on the item for the
Patient Context tab and code-rendered report folds. Model-facing renders
are id, text, why_relevant, resolved links, and unresolved ids.

Every mapped note reaches reasoning. The one exception is a note whose
mapping-artifact ``note_verdicts`` entry says ``unsupported``:
``notes_for_reasoning`` drops those. A missing verdict or ``supported``
is kept. There is no clinician include/exclude step. Routing, by-id
reads, refs, the report, and the cache key all see that set. Notes do
not depend on the review file: a missing or unreadable review still
keeps them. A failed review read still blanks values and supplies the
"review unreadable" clinician block.
"""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from ecgpipeline.canonical_json import canonical_json
from evaluation.plan import V10_REASONING_KEY_FIELDS as V10_KEY_FIELDS
from reasoning.turn_loop import config_flag

NOT_IN_KB = "not in this KB"


def mapped_context_only(source: Mapping[str, Any] | None) -> bool:
    """True for a V10 config or a case stamped at seed."""
    if not isinstance(source, Mapping):
        return False
    if config_flag(source, "mapped_context_only"):
        return True
    return bool(source.get("mapped_context_only"))


def proposal_links(config: Mapping[str, Any] | None) -> bool:
    """V3 mapping: links are proposals and item ids ignore them."""
    return config_flag(config, "proposal_links")


def stamp_case(case: dict[str, Any], config: Mapping[str, Any] | None) -> dict[str, Any]:
    if mapped_context_only(config):
        case["mapped_context_only"] = True
    return case


def strip_document_bodies(case: dict[str, Any]) -> None:
    """Leave names and links. Drop every document body on the case."""
    evaluability = case.get("evaluability")
    if isinstance(evaluability, dict):
        docs = evaluability.get("documents")
        if isinstance(docs, list):
            evaluability["documents"] = [
                {"name": str(item.get("name") or ""), "link": str(item.get("link") or "")}
                for item in docs
                if isinstance(item, dict)
            ]
    reads = case.get("reads")
    if isinstance(reads, dict):
        frozen = reads.get("documents")
        if isinstance(frozen, dict):
            for key, row in list(frozen.items()):
                if not isinstance(row, dict):
                    continue
                frozen[key] = {
                    "document_id": row.get("document_id") or key,
                    "name": row.get("name") or key,
                    "ref": row.get("ref") or "",
                    "link": row.get("link") or "",
                }
        bundle = reads.get("mapping")
        if isinstance(bundle, dict):
            _strip_bundle_documents(bundle)


def _strip_bundle_documents(bundle: dict[str, Any]) -> None:
    docs = bundle.get("documents")
    if not isinstance(docs, list):
        return
    cleaned: list[dict[str, Any]] = []
    for item in docs:
        if not isinstance(item, dict):
            continue
        cleaned.append(
            {
                "document_id": item.get("document_id") or "",
                "name": item.get("name") or item.get("document_name") or "",
                "link": item.get("link") or "",
            }
        )
    bundle["documents"] = cleaned


def notes_for_reasoning(
    notes: Sequence[Mapping[str, Any]] | None,
    note_verdicts: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Notes that reach reasoning.

    Drops a note when the mapping artifact's ``note_verdicts`` says
    ``unsupported``. No verdict, or ``supported``, is kept. Clinician
    picks are not consulted. Callers still pass each kept note through
    ``model_item``.
    """
    blocked: set[str] = set()
    for row in note_verdicts or []:
        if not isinstance(row, Mapping):
            continue
        if str(row.get("verdict") or "").strip() != "unsupported":
            continue
        note_id = str(row.get("note_id") or "").strip()
        if note_id:
            blocked.add(note_id)
    kept: list[dict[str, Any]] = []
    for note in notes or []:
        if not isinstance(note, Mapping):
            continue
        if str(note.get("note_id") or "").strip() in blocked:
            continue
        kept.append(dict(note))
    return kept


_ReviewFn = Any
_AnnFn = Any
_AssignFn = Any
_REVIEW_PAYLOAD: _ReviewFn | None = None
_ANNOTATIONS_DOCUMENT: _AnnFn | None = None
_ASSIGNMENT_CACHE: _AssignFn | None = None


def bind_context_sources(
    *,
    review_payload: Any | None = None,
    annotations_document: Any | None = None,
    assignment_cache: Any | None = None,
) -> None:
    """App installs the review, annotation, and assignment readers.

    Reasoning stays free of mapping and app imports. An unbound reader or a
    reader error blanks reviewed values and supplies the unreadable clinician
    block. Mapped notes still reach the model, except unsupported verdicts.
    A missing review file adds no value overlay and no annotation text.
    """
    global _REVIEW_PAYLOAD, _ANNOTATIONS_DOCUMENT, _ASSIGNMENT_CACHE
    if review_payload is not None:
        _REVIEW_PAYLOAD = review_payload
    if annotations_document is not None:
        _ANNOTATIONS_DOCUMENT = annotations_document
    if assignment_cache is not None:
        _ASSIGNMENT_CACHE = assignment_cache


def _load_review(patient_id: str, scope_id: str = "") -> tuple[str, dict[str, Any]]:
    """Read the saved review. Status is ``ok``, ``missing``, or ``failed``.

    ``missing`` is a patient with no review file. ``failed`` is an unbound
    reader or a read error. Neither status drops mapped notes: every note
    still reaches reasoning except an unsupported verdict. A failed read
    blanks values and supplies the "review unreadable" clinician block.
    """
    ident = str(patient_id or "").strip()
    if not ident:
        return "missing", {}
    if _REVIEW_PAYLOAD is None:
        return "failed", {}
    try:
        payload = _REVIEW_PAYLOAD(ident, scope_id=str(scope_id or ""))
    except Exception:
        return "failed", {}
    if not isinstance(payload, dict) or payload.get("state") == "missing":
        return "missing", {}
    return "ok", payload


def load_review_picks(patient_id: str, scope_id: str = "") -> list[dict[str, Any]]:
    """Saved picks when the review file was read. Missing or failed is empty."""
    status, payload = _load_review(patient_id, scope_id)
    if status != "ok":
        return []
    return [dict(row) for row in (payload.get("picks") or []) if isinstance(row, dict)]


def _escalated_names(payload: Mapping[str, Any] | None) -> list[str]:
    names: list[str] = []
    for row in (payload or {}).get("escalated") or []:
        if isinstance(row, dict) and str(row.get("node_name") or "").strip():
            names.append(str(row.get("node_name")))
    return names


def _escalated_rows(payload: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    return [
        dict(row)
        for row in (payload or {}).get("escalated") or []
        if isinstance(row, dict) and str(row.get("node_name") or "").strip()
    ]


def conflict_answers_from_picks(
    picks: Sequence[Mapping[str, Any]] | None,
    *,
    conflict_nodes: Sequence[str] | None = None,
    nodes: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Value plus comment for escalated nodes only.

    An empty escalated set yields no answers, so a decided override is not a
    conflict answer. An unknown answer is kept, including its comment.
    """
    if conflict_nodes is None:
        return []
    names = {str(item).strip() for item in conflict_nodes if str(item).strip()}
    if not names:
        return []
    from reasoning.conflict_resolutions import build_record

    rows = {
        str(item.get("node_name") or ""): item
        for item in nodes or []
        if isinstance(item, Mapping)
    }
    answers: list[dict[str, Any]] = []
    for row in picks or []:
        if not isinstance(row, Mapping) or str(row.get("kind") or "") != "node":
            continue
        node = str(row.get("node_name") or "").strip()
        if not node or node not in names:
            continue
        unknown = row.get("unknown") is True or row.get("value") is None
        if "value" not in row and "comment" not in row and not unknown:
            continue
        answer = {
            "node": node,
            "value": None if unknown else row.get("value"),
            "comment": str(row.get("comment") or ""),
            "unknown": unknown,
        }
        # A picked escalated node is a resolved conflict: confirmed value, superseded rest.
        answer["resolution"] = build_record(row, rows.get(node))
        answers.append(answer)
    answers.sort(key=lambda item: item["node"])
    return answers


def conflict_node_rows(patient_id: str, scope_id: str = "") -> list[dict[str, Any]]:
    status, payload = _load_review(patient_id, scope_id)
    return _escalated_rows(payload) if status == "ok" else []


def conflict_node_names(patient_id: str, scope_id: str = "") -> list[str]:
    status, payload = _load_review(patient_id, scope_id)
    if status != "ok":
        return []
    return _escalated_names(payload)


def render_clinician_block(
    annotations_text: str,
    answers: Sequence[Mapping[str, Any]] | None,
) -> str:
    from reasoning.conflict_resolutions import BLOCK_RULE, render_answer_lines

    lines = ["Clinician annotations", (annotations_text or "").strip() or "(none)", "Conflict answers"]
    rows = [dict(item) for item in (answers or []) if isinstance(item, Mapping)]
    if not rows:
        lines.append("(none)")
    else:
        if any(isinstance(row.get("resolution"), Mapping) for row in rows):
            lines.append(BLOCK_RULE)
        for row in sorted(rows, key=lambda item: str(item.get("node") or "")):
            unknown = row.get("unknown") is True or row.get("value") is None
            shown = "unknown" if unknown else repr(row.get("value"))
            resolved = render_answer_lines(row)
            if resolved is not None:
                lines.extend(resolved)
            else:
                lines.append(f"- {row.get('node')}: {shown}")
            comment = str(row.get("comment") or "").strip()
            if comment:
                lines.append(f"  comment: {comment}")
    return "\n".join(lines)


def annotations_text_for_signal(signal_id: str) -> str:
    """Uploaded signals only. Dataset ids never get a clinician annotation."""
    text = str(signal_id or "")
    if not text.startswith("uploaded:"):
        return ""
    if _ANNOTATIONS_DOCUMENT is None:
        return ""
    try:
        rendered = _ANNOTATIONS_DOCUMENT(text)
    except Exception:
        return ""
    if not isinstance(rendered, dict):
        return ""
    if str(rendered.get("source") or "") != "annotations" and str(rendered.get("name") or "") != "annotations":
        return ""
    return str(rendered.get("text") or "")


def kb_catalog(graph: Any) -> list[dict[str, str]]:
    if graph is None or not hasattr(graph, "nodes"):
        return []
    rows: list[dict[str, str]] = []
    for node_id, data in graph.nodes(data=True):
        payload = data if isinstance(data, Mapping) else {}
        rows.append(
            {
                "id": str(node_id),
                "name": str(payload.get("Name") or payload.get("name") or node_id),
                "type": str(payload.get("type") or ""),
                "subject_key": str(payload.get("subject_key") or ""),
            }
        )
    rows.sort(key=lambda item: item["id"])
    return rows


def _catalog_index(catalog: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, str]]:
    index: dict[str, dict[str, str]] = {}
    for row in catalog:
        if not isinstance(row, Mapping):
            continue
        ident = str(row.get("id") or "").strip()
        subject = str(row.get("subject_key") or "").strip()
        stored = {
            "id": ident,
            "name": str(row.get("name") or ident),
            "type": str(row.get("type") or ""),
        }
        if ident:
            index[ident] = stored
        if subject and subject not in index:
            index[subject] = {**stored, "id": ident or subject}
    return index


def proposed_link_ids(note: Mapping[str, Any]) -> list[str]:
    raw = note.get("links")
    if not isinstance(raw, list) or not raw:
        raw = note.get("subject_keys") if isinstance(note.get("subject_keys"), list) else []
    found: list[str] = []
    for item in raw:
        if isinstance(item, Mapping):
            text = str(item.get("id") or item.get("node") or "").strip()
        else:
            text = str(item or "").strip()
        if text and text not in found:
            found.append(text)
    return found


def resolve_links(
    note: Mapping[str, Any],
    catalog: Sequence[Mapping[str, Any]] | None,
) -> tuple[list[dict[str, str]], list[str]]:
    index = _catalog_index(catalog or [])
    resolved: list[dict[str, str]] = []
    unresolved: list[str] = []
    for ident in proposed_link_ids(note):
        row = index.get(ident)
        if row is None:
            if ident not in unresolved:
                unresolved.append(ident)
            continue
        chip = {"id": row["id"], "name": row["name"], "type": row["type"]}
        if chip not in resolved:
            resolved.append(chip)
    resolved.sort(key=lambda item: (item["type"], item["id"]))
    return resolved, unresolved


def attach_resolution(note: dict[str, Any], catalog: Sequence[Mapping[str, Any]] | None) -> dict[str, Any]:
    resolved, unresolved = resolve_links(note, catalog)
    note["resolved_links"] = resolved
    note["unresolved_ids"] = unresolved
    return note


def model_item(note: Mapping[str, Any], case: Mapping[str, Any] | None) -> dict[str, Any]:
    """What a V10 model is allowed to see for one mapped note."""
    from reasoning.case_id import redact_model_text

    resolved = [dict(row) for row in (note.get("resolved_links") or []) if isinstance(row, dict)]
    unresolved = [str(item) for item in (note.get("unresolved_ids") or []) if str(item).strip()]
    if not resolved and not unresolved and note.get("links"):
        resolved, unresolved = resolve_links(note, [])
    from reasoning.conflict_resolutions import note_label_text

    body = {
        "id": str(note.get("note_id") or ""),
        "text": note_label_text(note, redact_model_text(str(note.get("text") or ""), case)),
        "why_relevant": redact_model_text(str(note.get("why_relevant") or ""), case),
        "links": [
            {
                "id": str(row.get("id") or ""),
                "name": str(row.get("name") or ""),
                "type": str(row.get("type") or ""),
            }
            for row in resolved
        ],
        "unresolved": unresolved,
    }
    if isinstance(note.get("resolution"), Mapping):
        body["resolution"] = dict(note["resolution"])
    return body


def model_items(case: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    from reasoning.context_notes import mapping_notes

    return [model_item(note, case) for note in mapping_notes(case)]


def link_chips(note: Mapping[str, Any], catalog: Sequence[Mapping[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Review-tab chips: name and type, or ``not in this KB``."""
    resolved = note.get("resolved_links")
    unresolved = note.get("unresolved_ids")
    if not isinstance(resolved, list) or not isinstance(unresolved, list):
        resolved, unresolved = resolve_links(note, catalog)
    chips: list[dict[str, Any]] = []
    for row in resolved:
        if not isinstance(row, dict):
            continue
        chips.append(
            {
                "id": str(row.get("id") or ""),
                "name": str(row.get("name") or row.get("id") or ""),
                "type": str(row.get("type") or ""),
                "unresolved": False,
            }
        )
    for ident in unresolved:
        chips.append({"id": str(ident), "name": NOT_IN_KB, "type": "", "unresolved": True})
    return chips


def math_tree_nodes(graph: Any, diagnosis_id: str) -> set[str]:
    """The diagnosis and the math nodes that feed it (rules, inputs, nested diagnoses)."""
    if graph is None or not hasattr(graph, "has_node") or not graph.has_node(diagnosis_id):
        return set()
    allowed = {"Rule", "ECG", "Patient", "Symptom", "Diagnosis"}
    seen: set[str] = set()
    stack = [str(diagnosis_id)]
    while stack:
        node = stack.pop()
        if node in seen or not graph.has_node(node):
            continue
        seen.add(node)
        for pred in graph.predecessors(node):
            data = graph.nodes[pred]
            if str(data.get("type") or "") in allowed:
                stack.append(str(pred))
    aliases = set(seen)
    for node in seen:
        data = graph.nodes[node]
        subject = str(data.get("subject_key") or "").strip()
        if subject:
            aliases.add(subject)
    return aliases


def _node_type(graph: Any, node_id: str) -> str:
    if graph is None or not graph.has_node(node_id):
        return ""
    return str(graph.nodes[node_id].get("type") or "")


def text_qualifiers(graph: Any) -> list[dict[str, Any]]:
    if graph is None:
        return []
    from kb.qualifier_fields import qualifier_needs_judgement

    rows: list[dict[str, Any]] = []
    for node_id, data in graph.nodes(data=True):
        if str(data.get("type") or "") != "Qualifier":
            continue
        if not qualifier_needs_judgement(graph, str(node_id), dict(data)):
            continue
        from reasoning.qualifier_eval import qualifier_targets

        targets = [str(item) for item in qualifier_targets(graph, str(node_id)) if str(item).strip()]
        rows.append({"id": str(node_id), "targets": targets})
    rows.sort(key=lambda item: item["id"])
    return rows


def _open_diagnoses(case: Mapping[str, Any], ledger: Mapping[str, Any] | None) -> list[str]:
    from reasoning.preclose import STATUS_OPEN
    from reasoning.run_state import LEDGER_ROWS_KEY

    rows = {}
    if isinstance(ledger, Mapping):
        stored = ledger.get(LEDGER_ROWS_KEY)
        if isinstance(stored, dict):
            rows = stored
    chosen: list[str] = []
    candidates = [
        str(item.get("id") or "")
        for item in (case.get("candidates") or [])
        if isinstance(item, dict) and str(item.get("id") or "").strip()
    ]
    if not rows:
        return candidates
    for dx_id in candidates:
        row = rows.get(dx_id) if isinstance(rows.get(dx_id), dict) else {}
        if str(row.get("status") or STATUS_OPEN) == STATUS_OPEN:
            chosen.append(dx_id)
    return chosen


def assign_routing(
    case: dict[str, Any],
    graph: Any,
    ledger: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Static routing for the mapped notes currently on the case.

    A tree worker receives a note whose valid link sits in that diagnosis
    tree. The lead receives, in full, every note that reaches no open tree.
    Text-qualifier evaluators receive notes linked to the qualifier or its
    targets, plus every unlinked note. Unsupported notes are already gone.
    """
    from reasoning.context_notes import mapping_notes

    catalog = kb_catalog(graph)
    notes = []
    for note in mapping_notes(case):
        attach_resolution(note, catalog)
        notes.append(note)
    reads = case.get("reads")
    if isinstance(reads, dict) and isinstance(reads.get("mapping"), dict):
        reads["mapping"]["notes"] = notes
    trees = {
        dx_id: math_tree_nodes(graph, dx_id)
        for dx_id in [
            str(item.get("id") or "")
            for item in (case.get("candidates") or [])
            if isinstance(item, dict) and item.get("id")
        ]
    }
    open_ids = _open_diagnoses(case, ledger)
    qualifiers = text_qualifiers(graph)
    by_tree: dict[str, list[str]] = {dx_id: [] for dx_id in trees}
    by_qualifier: dict[str, list[str]] = {row["id"]: [] for row in qualifiers}
    lead: list[str] = []
    for note in notes:
        note_id = str(note.get("note_id") or "")
        if not note_id:
            continue
        resolved = [row for row in (note.get("resolved_links") or []) if isinstance(row, dict)]
        link_ids = {str(row.get("id") or "") for row in resolved}
        link_ids.discard("")
        unlinked = not proposed_link_ids(note)
        reached_tree = False
        for dx_id, nodes in trees.items():
            if link_ids & nodes:
                by_tree[dx_id].append(note_id)
                if dx_id in open_ids:
                    reached_tree = True
        only_qualifiers = bool(resolved) and all(str(row.get("type") or "") == "Qualifier" for row in resolved)
        if unlinked or not link_ids or only_qualifiers or not reached_tree:
            if note_id not in lead:
                lead.append(note_id)
        for row in qualifiers:
            q_nodes = {row["id"], *row["targets"]}
            if unlinked or (link_ids & q_nodes):
                by_qualifier[row["id"]].append(note_id)
    routing = {
        "by_tree": by_tree,
        "by_qualifier": by_qualifier,
        "lead": lead,
        "open_trees": open_ids,
    }
    case["item_routing"] = routing
    return routing


def _routing(case: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(case, Mapping):
        return {}
    routing = case.get("item_routing")
    return dict(routing) if isinstance(routing, dict) else {}


def _note_index(case: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    from reasoning.context_notes import mapping_notes

    return {str(note.get("note_id") or ""): note for note in mapping_notes(case) if note.get("note_id")}


def _full_ids_for(case: Mapping[str, Any], audience: str, name: str = "") -> list[str]:
    routing = _routing(case)
    if audience == "lead":
        return [str(item) for item in (routing.get("lead") or [])]
    if audience == "tree":
        by_tree = routing.get("by_tree") if isinstance(routing.get("by_tree"), dict) else {}
        return [str(item) for item in (by_tree.get(name) or [])]
    if audience == "qualifier":
        by_q = routing.get("by_qualifier") if isinstance(routing.get("by_qualifier"), dict) else {}
        return [str(item) for item in (by_q.get(name) or [])]
    return []


def _one_line(ids: Sequence[str]) -> str:
    clean = [str(item) for item in ids if str(item).strip()]
    return ", ".join(clean) if clean else "(none)"


def _routed_index(case: Mapping[str, Any]) -> str:
    routing = _routing(case)
    by_tree = routing.get("by_tree") if isinstance(routing.get("by_tree"), dict) else {}
    open_raw = routing.get("open_trees")
    open_ids = {str(item) for item in open_raw} if isinstance(open_raw, list) else None
    parts: list[str] = []
    seen: set[str] = set()
    for dx_id in sorted(by_tree):
        if open_ids is not None and dx_id not in open_ids:
            continue
        for note_id in by_tree.get(dx_id) or []:
            key = f"{note_id}->{dx_id}"
            if key in seen:
                continue
            seen.add(key)
            parts.append(f"{note_id} -> {dx_id}")
    return "; ".join(parts) if parts else "(none)"


def clinician_for_audience(case: Mapping[str, Any] | None, audience: str, name: str = "") -> str:
    if not isinstance(case, Mapping) or not mapped_context_only(case):
        return ""
    from reasoning.case_id import redact_model_text

    block = case.get("clinician") if isinstance(case.get("clinician"), dict) else {}
    annotations = str(block.get("annotations") or "").strip()
    answers = [dict(row) for row in (block.get("answers") or []) if isinstance(row, dict)]
    if audience == "qualifier":
        selected = [
            row
            for row in answers
            if name and (name in set(row.get("qualifiers") or []) or name == str(row.get("node") or ""))
        ]
        # Qualifier evaluators receive answers for their node, not annotations.
        if not selected:
            return ""
        return redact_model_text(render_clinician_block("", selected), case)
    if audience == "tree":
        selected = [row for row in answers if name in set(row.get("trees") or [])]
        return redact_model_text(render_clinician_block(annotations, selected), case)
    return redact_model_text(render_clinician_block(annotations, answers), case)


def delivery_text(case: Mapping[str, Any] | None, audience: str, name: str = "") -> str:
    """Full items for this audience, a one-line index, and the clinician slice.

    Empty when the case is not V10, so V9 worker messages stay unchanged.
    """
    if not isinstance(case, Mapping) or not mapped_context_only(case):
        return ""
    index = _note_index(case)
    full_ids = _full_ids_for(case, audience, name)
    all_ids = [str(note.get("note_id") or "") for note in index.values()]
    withheld = [note_id for note_id in all_ids if note_id not in set(full_ids)]
    lines: list[str] = []
    clinician = clinician_for_audience(case, audience, name)
    if clinician:
        lines.append(clinician)
        lines.append("")
    if audience == "lead":
        lines.append("Patient context items that reach no tree worker:")
    elif audience == "tree":
        lines.append(f"Patient context items for {name}:")
    else:
        lines.append(f"Patient context items for qualifier {name}:")
    if full_ids:
        for note_id in full_ids:
            note = index.get(note_id)
            if note is None:
                continue
            lines.append(json.dumps(model_item(note, case), ensure_ascii=False, sort_keys=True))
    else:
        lines.append("(none)")
    if audience == "lead":
        lines.append("Routed items: " + _routed_index(case))
    lines.append("Also included, read by id: " + _one_line(withheld))
    from reasoning.case_id import redact_model_text

    return redact_model_text("\n".join(lines).strip(), case)


def clinician_from_review(
    picks: Sequence[Mapping[str, Any]] | None,
    conflict_nodes: Sequence[str] | None,
    signal_id: str = "",
    *,
    graph: Any = None,
    annotations: str | None = None,
    nodes: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Conflict answers, annotation text, and the rendered clinician block.

    The one place a clinician block is built from picks. ``conflict_nodes`` is
    the escalated node names. It is passed in, so this never reads a review
    store. ``annotations`` defaults to the signal's own annotation text, which
    is empty for a dataset record.
    """
    answers = conflict_answers_from_picks(picks, conflict_nodes=conflict_nodes, nodes=nodes)
    _tag_answer_routes(answers, graph)
    text = annotations_text_for_signal(signal_id) if annotations is None else str(annotations)
    return {
        "answers": answers,
        "annotations": text,
        "text": render_clinician_block(text, answers),
    }


def prepare_bundle(
    bundle: Mapping[str, Any] | None,
    *,
    config: Mapping[str, Any] | None,
    graph: Any = None,
    signal_id: str = "",
    picks: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Resolve one mapping bundle for a reasoning case.

    Returns the original mapping when the switch is off. V10 keeps every
    mapped note except an unsupported verdict, drops document bodies, and
    stamps link resolution plus the clinician block. A missing or unreadable
    review still keeps those notes. Reviewed values and the clinician block
    still come from the saved picks.
    """
    if not isinstance(bundle, Mapping) or not bundle:
        return None
    body = dict(bundle)
    if not mapped_context_only(config):
        return body
    reviewed = "review_digest" in body and isinstance(body.get("conflict_answers"), list)
    patient_id = str(body.get("patient_id") or "")
    scope_id = str(body.get("scope_id") or "")
    saved: list[dict[str, Any]] = []
    conflict_names: list[str] = []
    conflict_rows: list[dict[str, Any]] = []
    if reviewed:
        pass
    elif picks is not None:
        saved = [dict(row) for row in picks if isinstance(row, Mapping)]
        conflict_rows = conflict_node_rows(patient_id, scope_id)
        conflict_names = [str(row.get("node_name")) for row in conflict_rows]
    else:
        status, payload = _load_review(patient_id, scope_id)
        saved = (
            [dict(row) for row in (payload.get("picks") or []) if isinstance(row, dict)]
            if status == "ok"
            else []
        )
        conflict_names = _escalated_names(payload) if status == "ok" else []
        conflict_rows = _escalated_rows(payload) if status == "ok" else []
    raw_notes = body.get("notes") if isinstance(body.get("notes"), list) else []
    verdicts = body.get("note_verdicts") if isinstance(body.get("note_verdicts"), list) else []
    # Notes do not depend on the review. Unsupported verdicts are the only drop.
    notes = notes_for_reasoning(raw_notes, verdicts)
    catalog = kb_catalog(graph)
    body["notes"] = [attach_resolution(dict(note), catalog) for note in notes]
    _strip_bundle_documents(body)
    if reviewed:
        # An evaluation copy already carries its blind answers. No store is read.
        answers = [dict(row) for row in body["conflict_answers"] if isinstance(row, dict)]
        _tag_answer_routes(answers, graph)
        body["conflict_answers"] = answers
        body["annotations_text"] = str(body.get("annotations_text") or "")
        if not str(body.get("clinician_block") or "").strip():
            body["clinician_block"] = render_clinician_block(body["annotations_text"], answers)
        return body
    clinician = clinician_from_review(saved, conflict_names, signal_id, graph=graph, nodes=conflict_rows)
    body["clinician_block"] = clinician["text"]
    body["conflict_answers"] = clinician["answers"]
    body["annotations_text"] = clinician["annotations"]
    from reasoning.conflict_resolutions import apply_to_bundle, records_from_answers

    apply_to_bundle(body, records_from_answers(clinician["answers"]))
    return body


def _tag_answer_routes(answers: list[dict[str, Any]], graph: Any) -> None:
    qualifiers = text_qualifiers(graph)
    trees = []
    if graph is not None:
        trees = [
            str(node_id)
            for node_id, data in graph.nodes(data=True)
            if str(data.get("type") or "") == "Diagnosis"
        ]
    for row in answers:
        node = str(row.get("node") or "")
        row["trees"] = [dx for dx in trees if node and node in math_tree_nodes(graph, dx)]
        row["qualifiers"] = [
            item["id"]
            for item in qualifiers
            if node and (node == item["id"] or node in set(item["targets"]))
        ]


def install_on_case(
    case: dict[str, Any],
    bundle: Mapping[str, Any] | None,
    *,
    config: Mapping[str, Any] | None,
    graph: Any = None,
    signal_id: str = "",
    picks: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """One entry point for the app case and the evaluation seed."""
    if not isinstance(bundle, Mapping) or not bundle:
        stamp_case(case, config)
        if mapped_context_only(case):
            strip_document_bodies(case)
            _ensure_clinician(case, signal_id, graph, picks)
        return case
    prepared = prepare_bundle(
        bundle,
        config=config,
        graph=graph,
        signal_id=signal_id or str(case.get("signal_id") or ""),
        picks=picks,
    )
    reads = case.setdefault("reads", {})
    if not isinstance(reads, dict):
        reads = {}
        case["reads"] = reads
    if not mapped_context_only(config):
        reads["mapping"] = dict(bundle)
        _copy_bundle_documents(reads, bundle)
        return case
    stamp_case(case, config)
    reads["mapping"] = dict(prepared or {})
    _copy_bundle_documents(reads, prepared or {})
    strip_document_bodies(case)
    case["clinician"] = {
        "annotations": str((prepared or {}).get("annotations_text") or ""),
        "answers": list((prepared or {}).get("conflict_answers") or []),
        "text": str((prepared or {}).get("clinician_block") or ""),
    }
    return case


def _ensure_clinician(
    case: dict[str, Any],
    signal_id: str,
    graph: Any,
    picks: Sequence[Mapping[str, Any]] | None,
) -> None:
    if isinstance(case.get("clinician"), dict) and case["clinician"].get("text"):
        return
    sid = signal_id or str(case.get("signal_id") or "")
    patient = str(case.get("patient_id") or "").strip()
    if not patient and sid:
        try:
            from symptom_detection.cache_input_versions import patient_id_from_signal

            patient = str(patient_id_from_signal(sid) or "").strip()
        except Exception:
            patient = ""
    scope_id = str(case.get("scope_id") or "")
    status, payload = _load_review(patient, scope_id) if patient else ("missing", {})
    if picks is not None:
        saved = [dict(row) for row in picks if isinstance(row, Mapping)]
    elif status == "ok":
        saved = [dict(row) for row in (payload.get("picks") or []) if isinstance(row, dict)]
    else:
        saved = []
    # Escalated rows only. An empty list leaves decided overrides out of the block.
    names = _escalated_names(payload) if status == "ok" else []
    case["clinician"] = clinician_from_review(
        saved, names, sid, graph=graph, nodes=_escalated_rows(payload) if status == "ok" else None
    )


def _copy_bundle_documents(reads: dict[str, Any], bundle: Mapping[str, Any]) -> None:
    from reasoning.refs import SCHEME_DOC, format_ref

    docs = bundle.get("documents") if isinstance(bundle.get("documents"), list) else []
    if not docs:
        return
    frozen = reads.setdefault("documents", {})
    if not isinstance(frozen, dict):
        return
    v10 = mapped_context_only(reads) or any(
        isinstance(item, dict) and "text" not in item for item in docs
    )
    # The case flag lives on the case, not on reads. Callers strip afterwards.
    del v10
    for item in docs:
        if not isinstance(item, dict):
            continue
        ident = str(item.get("document_id") or item.get("name") or "")
        if not ident:
            continue
        row = {
            "document_id": ident,
            "name": str(item.get("name") or item.get("document_name") or ident),
            "ref": format_ref(SCHEME_DOC, ident),
            "link": str(item.get("link") or ""),
        }
        if "text" in item and item.get("text") not in (None, ""):
            row["text"] = item.get("text")
        frozen[ident] = row


def values_rendered(values: Mapping[str, Any] | None) -> str:
    return canonical_json(dict(values or {}))


def items_rendered(items: Sequence[Mapping[str, Any]] | None) -> str:
    rows = [dict(item) for item in (items or []) if isinstance(item, Mapping)]
    rows.sort(key=lambda item: str(item.get("id") or ""))
    return canonical_json(rows)


def values_after_picks(
    values: Mapping[str, Any] | None,
    picks: Sequence[Mapping[str, Any]] | None,
) -> dict[str, Any]:
    """Assignment values after clinician node picks. Unknown drops the value."""
    out = dict(values or {})
    for row in picks or []:
        if not isinstance(row, Mapping) or str(row.get("kind") or "") != "node":
            continue
        name = str(row.get("node_name") or "").strip()
        if not name:
            continue
        if row.get("unknown") is True or row.get("value") is None:
            out.pop(name, None)
            continue
        out[name] = row.get("value")
    return out


def evaluation_visible_digest(bundle: Mapping[str, Any] | None) -> str:
    """Reasoning-stage digest of what a V10 model sees from one mapping artifact.

    Document text and quotes are not part of it, so a document edit that leaves
    the values and the mapped notes unchanged does not move the key. A saved
    review overlays values and supplies the clinician block. Notes come from
    the artifact: every note except an unsupported verdict, including when the
    review is missing or unreadable. An unreadable review blanks values and
    uses the "review unreadable" clinician block. A note edit moves the key
    only through the rendered items.
    """
    from ecgpipeline.content_hash import cache_key_hash

    body = bundle if isinstance(bundle, Mapping) else {}
    projection = body.get("rules_projection") if isinstance(body.get("rules_projection"), Mapping) else {}
    values = dict(projection.get("values") if isinstance(projection.get("values"), Mapping) else {})
    raw_notes = [dict(note) for note in (body.get("notes") or []) if isinstance(note, Mapping)]
    verdicts = [dict(row) for row in (body.get("note_verdicts") or []) if isinstance(row, Mapping)]
    notes = notes_for_reasoning(raw_notes, verdicts)
    supplied = str(body.get("clinician_block") or "").strip()
    patient = str(body.get("patient_id") or "").strip()
    scope_id = str(body.get("scope_id") or "")
    signal_id = str(body.get("signal_id") or "")
    if patient:
        status, payload = _load_review(patient, scope_id)
        if status == "failed":
            values = {}
            if not supplied:
                supplied = "review unreadable"
        elif status == "ok":
            picks = [dict(row) for row in (payload.get("picks") or []) if isinstance(row, dict)]
            values = values_after_picks(values, picks)
            if not supplied:
                supplied = clinician_from_review(
                    picks, _escalated_names(payload), signal_id, nodes=_escalated_rows(payload)
                )["text"]
    items = [model_item(note, {"mapped_context_only": True}) for note in notes]
    return cache_key_hash(
        {
            "values_rendered": json.dumps(values, sort_keys=True, ensure_ascii=False, default=str),
            "items_rendered": json.dumps(items, sort_keys=True, ensure_ascii=False, default=str),
            "clinician_block": supplied if supplied else render_clinician_block("", []),
        }
    )


def v10_key_inputs(
    *,
    values: Mapping[str, Any] | None,
    items: Sequence[Mapping[str, Any]] | None,
    clinician_block: str,
    kb_hash: str,
    model_id: str,
    prompt_version: str,
    labels_digest: str,
    signal_content: str = "",
    delineation_key: str = "",
    strategy: str = "",
    rules_key: str = "",
) -> dict[str, str]:
    """Exactly the fields the V10 reasoning key hashes, plus the selector flag."""
    return {
        "mapped_context_only": "true",
        "signal_content": str(signal_content or ""),
        "delineation_key": str(delineation_key or ""),
        "strategy": str(strategy or ""),
        "values_rendered": values_rendered(values),
        "items_rendered": items_rendered(items),
        "clinician_block": clinician_block if str(clinician_block or "").strip() else render_clinician_block("", []),
        "kb_hash": str(kb_hash or ""),
        "model_id": str(model_id or ""),
        "prompt_version": str(prompt_version or ""),
        "rules_key": str(rules_key or ""),
        "labels_digest": str(labels_digest or ""),
    }


def post_review_values(case: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(case, Mapping):
        return {}
    labels = case.get("labels") if isinstance(case.get("labels"), dict) else {}
    values = labels.get("patient_values") if isinstance(labels.get("patient_values"), dict) else None
    if values is None:
        reads = case.get("reads") if isinstance(case.get("reads"), dict) else {}
        patient = reads.get("patient") if isinstance(reads.get("patient"), dict) else {}
        values = {
            key: row.get("value")
            for key, row in patient.items()
            if isinstance(row, dict) and row.get("present") and "value" in row
        }
    return dict(values or {})


def cache_view(
    signal_id: str,
    graph_path: str = "",
    scope_id: str = "",
    *,
    artifact: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    """Post-review values, rendered mapped notes, and the clinician block.

    Notes come from the mapping artifact, not the review file. Every note
    except an unsupported verdict is kept, including when the review is
    missing or unreadable. A failed read still returns no values and the
    "review unreadable" clinician block. A dataset signal contributes no
    annotation text. ``scope_id`` selects the review folder the case used.
    """
    from pathlib import Path

    patient = ""
    try:
        from symptom_detection.cache_input_versions import patient_id_from_signal

        patient = str(patient_id_from_signal(signal_id) or "")
    except Exception:
        patient = ""
    status, payload = _load_review(patient, scope_id) if patient else ("missing", {})
    source = artifact if isinstance(artifact, Mapping) else {}
    raw_notes = [dict(row) for row in (source.get("notes") or []) if isinstance(row, Mapping)]
    verdicts = [dict(row) for row in (source.get("note_verdicts") or []) if isinstance(row, Mapping)]
    notes = notes_for_reasoning(raw_notes, verdicts)
    graph = None
    catalog: list[dict[str, str]] = []
    path = Path(str(graph_path or ""))
    if path.is_file():
        try:
            import networkx as nx

            graph = nx.read_graphml(path)
            catalog = kb_catalog(graph)
        except Exception:
            graph = None
    items: list[dict[str, Any]] = []
    for note in notes:
        resolved, unresolved = resolve_links(note, catalog)
        stamped = dict(note)
        stamped["resolved_links"] = resolved
        stamped["unresolved_ids"] = unresolved
        items.append(model_item(stamped, {"mapped_context_only": True}))
    if status == "failed":
        return {}, items, "review unreadable"
    picks = [dict(row) for row in (payload.get("picks") or []) if isinstance(row, dict)] if status == "ok" else []
    names = _escalated_names(payload) if status == "ok" else []
    block = clinician_from_review(
        picks, names, signal_id, graph=graph, nodes=_escalated_rows(payload) if status == "ok" else None
    )["text"]
    values: dict[str, Any] = {}
    if patient and graph_path and _ASSIGNMENT_CACHE is not None:
        try:
            loaded = _ASSIGNMENT_CACHE(str(graph_path), patient, signal_id)
        except Exception:
            loaded = None
        if isinstance(loaded, dict):
            for row in loaded.get("assignments") or []:
                if isinstance(row, dict) and row.get("subject_key"):
                    values[str(row.get("subject_key"))] = row.get("value")
    if status == "ok":
        values = values_after_picks(values, picks)
    return values, items, block


def cited_note_ids(evidence: Mapping[str, Any] | None, ledger: Mapping[str, Any] | None) -> dict[str, set[str]]:
    """note ids cited by each frozen diagnosis row."""
    from reasoning.run_state import EVIDENCE_ITEMS_KEY, LEDGER_ROWS_KEY

    items = {}
    if isinstance(evidence, Mapping):
        raw = evidence.get(EVIDENCE_ITEMS_KEY)
        if isinstance(raw, dict):
            items = raw
    rows = {}
    if isinstance(ledger, Mapping):
        raw_rows = ledger.get(LEDGER_ROWS_KEY)
        if isinstance(raw_rows, dict):
            rows = raw_rows
    found: dict[str, set[str]] = {}
    for dx_id, row in rows.items():
        if not isinstance(row, dict):
            continue
        if str(row.get("status") or "") == "open":
            continue
        ids: set[str] = set()
        for eid in row.get("evidence_ids") or []:
            item = items.get(str(eid)) if isinstance(items.get(str(eid)), dict) else {}
            for ref in item.get("refs") or []:
                text = str(ref or "")
                if text.startswith("note:"):
                    ids.add(text.split(":", 1)[1])
        if ids:
            found[str(dx_id)] = ids
    return found


def rerun_extra(
    previous: Mapping[str, Any] | None,
    current: Mapping[str, Any] | None,
    *,
    evidence: Mapping[str, Any] | None = None,
    ledger: Mapping[str, Any] | None = None,
    graph: Any = None,
) -> dict[str, Any]:
    """Trees and evaluators a V10 rerun must reopen besides the math diff."""
    prev = previous if isinstance(previous, Mapping) else {}
    curr = current if isinstance(current, Mapping) else {}
    if not mapped_context_only(curr) and not mapped_context_only(prev):
        return {"diagnoses": [], "qualifiers": [], "reasons": []}
    prev_routing = _routing(prev)
    curr_routing = _routing(curr)
    prev_trees = prev_routing.get("by_tree") if isinstance(prev_routing.get("by_tree"), dict) else {}
    curr_trees = curr_routing.get("by_tree") if isinstance(curr_routing.get("by_tree"), dict) else {}
    diagnoses: set[str] = set()
    reasons: list[str] = []
    for dx_id in set(prev_trees) | set(curr_trees):
        if list(prev_trees.get(dx_id) or []) != list(curr_trees.get(dx_id) or []):
            diagnoses.add(dx_id)
            reasons.append(f"{dx_id}: routed items changed")
    prev_items = {row["id"]: row for row in model_items(prev)}
    curr_items = {row["id"]: row for row in model_items(curr)}
    changed_ids = {
        note_id
        for note_id in set(prev_items) | set(curr_items)
        if prev_items.get(note_id) != curr_items.get(note_id)
    }
    cited = cited_note_ids(evidence, ledger)
    for dx_id, note_ids in cited.items():
        if note_ids & changed_ids or note_ids - set(curr_items):
            diagnoses.add(dx_id)
            reasons.append(f"{dx_id}: cited item excluded, removed, or changed")
    prev_q = prev_routing.get("by_qualifier") if isinstance(prev_routing.get("by_qualifier"), dict) else {}
    curr_q = curr_routing.get("by_qualifier") if isinstance(curr_routing.get("by_qualifier"), dict) else {}
    qualifiers: list[str] = []
    for qid in sorted(set(prev_q) | set(curr_q)):
        if list(prev_q.get(qid) or []) != list(curr_q.get(qid) or []):
            qualifiers.append(qid)
            reasons.append(f"{qid}: qualifier items changed")
            for target in _qualifier_targets(graph, qid):
                diagnoses.add(target)
    prev_clin = prev.get("clinician") if isinstance(prev.get("clinician"), dict) else {}
    curr_clin = curr.get("clinician") if isinstance(curr.get("clinician"), dict) else {}
    if str(prev_clin.get("annotations") or "") != str(curr_clin.get("annotations") or ""):
        for dx_id in set(curr_trees) | set(prev_trees):
            diagnoses.add(dx_id)
        reasons.append("annotations changed")
    prev_answers = {str(row.get("node")): row for row in (prev_clin.get("answers") or []) if isinstance(row, dict)}
    curr_answers = {str(row.get("node")): row for row in (curr_clin.get("answers") or []) if isinstance(row, dict)}
    for node in set(prev_answers) | set(curr_answers):
        left = prev_answers.get(node) or {}
        right = curr_answers.get(node) or {}
        if left.get("value") == right.get("value") and str(left.get("comment") or "") == str(right.get("comment") or ""):
            continue
        for dx_id in right.get("trees") or left.get("trees") or []:
            diagnoses.add(str(dx_id))
        for qid in right.get("qualifiers") or left.get("qualifiers") or []:
            if str(qid) not in qualifiers:
                qualifiers.append(str(qid))
        reasons.append(f"{node}: conflict answer changed")
    return {
        "diagnoses": sorted(item for item in diagnoses if item),
        "qualifiers": qualifiers,
        "reasons": reasons,
    }


def _qualifier_targets(graph: Any, qid: str) -> list[str]:
    if graph is None or not hasattr(graph, "has_node") or not graph.has_node(qid):
        return []
    from reasoning.qualifier_eval import qualifier_targets

    return [str(item) for item in qualifier_targets(graph, qid) if str(item).strip()]


def confirmation_note_ids(case: Mapping[str, Any] | None, diagnosis_id: str, graph: Any = None) -> list[str]:
    """Diagnosis-linked or Patient-linked items for Needs confirmation."""
    from reasoning.context_notes import mapping_notes

    if not mapped_context_only(case):
        return []
    tree = math_tree_nodes(graph, diagnosis_id)
    found: list[str] = []
    for note in mapping_notes(case):
        for row in note.get("resolved_links") or []:
            if not isinstance(row, dict):
                continue
            ident = str(row.get("id") or "")
            kind = str(row.get("type") or "")
            if kind == "Diagnosis" and ident == diagnosis_id:
                found.append(str(note.get("note_id") or ""))
                break
            if kind == "Patient" and ident in tree:
                found.append(str(note.get("note_id") or ""))
                break
    return [item for item in found if item]


def notes_shown_in_report(case: Mapping[str, Any] | None, graph: Any = None) -> set[str]:
    shown: set[str] = set()
    for item in (case or {}).get("candidates") or []:
        if isinstance(item, dict) and item.get("id"):
            shown.update(confirmation_note_ids(case, str(item["id"]), graph))
    return shown


def other_context_notes(
    case: Mapping[str, Any] | None,
    *,
    evidence: Mapping[str, Any] | None = None,
    ledger: Mapping[str, Any] | None = None,
    graph: Any = None,
) -> list[dict[str, Any]]:
    from reasoning.context_notes import mapping_notes

    if not mapped_context_only(case):
        return []
    shown = notes_shown_in_report(case, graph)
    for ids in cited_note_ids(evidence, ledger).values():
        shown.update(ids)
    return [note for note in mapping_notes(case) if str(note.get("note_id") or "") not in shown]
