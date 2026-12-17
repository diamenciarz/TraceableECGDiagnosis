"""STA-323 A3: merge worker outputs, automatic clears, conflict list (no LLM)."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from ecgpipeline.canonical_json import canonical_json
from kb.procedure_findings import procedure_finding_rejection, quotes_state_procedure_finding
from mapping.cache import document_sha256
from mapping.kb import prepare_mapping_nodes
from mapping.candidates import conflict_subject_keys
from mapping.quotes import document_id_of
from mapping.types import CONFLICT_POLARITIES, DocumentResult, STATUS_READ, empty_records


STATUS_CLEAR = "clear"
STATUS_CONFLICT = "conflict"
STATUS_NO_VALUE = "no_value"


@dataclass
class MergeResult:
    """Merged mapping store for rules, context tabs, and the lead (A4)."""

    assignments: list[dict[str, Any]]
    conflicts: list[dict[str, Any]]
    notes: list[dict[str, Any]]
    review_all_items: bool = False
    records: dict[str, list[dict[str, Any]]] = field(default_factory=empty_records)
    candidate_set_hashes: dict[str, str] = field(default_factory=dict)
    worker_results: list[DocumentResult] = field(default_factory=list)
    resolutions: list[dict[str, Any]] = field(default_factory=list)
    note_verdicts: list[dict[str, Any]] = field(default_factory=list)
    lead_run_dir: str = ""
    lead_stopped_reason: str = ""

    def needs_lead(self) -> bool:
        return needs_lead(self)


def needs_lead(merged: MergeResult) -> bool:
    """Lead runs for conflicts and for document-level notes only.

    A note linked to one or more ``subject_keys`` goes out with ``verdict``
    unset. It does not start the lead by itself. V3 (``review_all_items``)
    reviews every item.
    """
    if merged.conflicts:
        return True
    if getattr(merged, "review_all_items", False) and any(
        isinstance(note, dict) and note.get("note_id") for note in merged.notes
    ):
        return True
    return any(document_level_note(note) for note in merged.notes if isinstance(note, dict))


def document_level_note(note: Mapping[str, Any]) -> bool:
    """True when the note is not linked to a Patient node."""
    return not _subject_keys(note)


def notes_offered_for_review(merged: MergeResult) -> list[dict[str, Any]]:
    """Every kept note. A verdict is an attribute and filters nothing.

    Linked notes have no verdict unless a lead row exists. They are not
    marked unsupported. Unsupported verdicts appear only when the lead ran.
    """
    by_id = {
        str(row.get("note_id") or ""): row
        for row in merged.note_verdicts
        if isinstance(row, dict)
    }
    offered: list[dict[str, Any]] = []
    for note in merged.notes:
        if not isinstance(note, dict):
            continue
        row = dict(note)
        verdict = by_id.get(str(note.get("note_id") or ""))
        if isinstance(verdict, dict) and verdict:
            row["verdict"] = str(verdict.get("verdict") or "")
            if verdict.get("reason"):
                row["verdict_reason"] = str(verdict.get("reason") or "")
        offered.append(row)
    return offered


def merge_worker_results(
    results: Sequence[DocumentResult],
    nodes: list[dict[str, Any]],
    *,
    documents: Sequence[dict[str, Any]] | None = None,
    graph: Any = None,
    content_only: bool = False,
) -> MergeResult:
    """Fold spans, mark agreeing nodes clear, and list conflicts for the lead."""
    nodes = prepare_mapping_nodes(nodes, graph)
    doc_hashes = _document_hashes(documents or [])
    raw_candidates = _collect_candidates(results)
    folded = _fold_candidates(raw_candidates, doc_hashes)
    by_subject = _group_by_subject(folded)
    nodes_by_subject = _nodes_by_subject(nodes)
    agent_notes = _fold_notes(_collect_notes(results), doc_hashes, content_only=content_only)
    conflicts = _conflicts_for_lead(by_subject, nodes_by_subject)
    assignments, hashes, rejected = _assignments_for_nodes(nodes, by_subject, doc_hashes)
    # A node with no candidate rows stays without a status. ``no_value`` is only
    # for rows that exist and none of them carry a value (see
    # ``_assignments_for_nodes``). Stamping every empty node made a status
    # assertion true even when the worker never considered the node.
    held = _unrefiled_rejections(_collect_rejections(results), agent_notes)
    backstop = _one_backstop_per_key([*rejected, *held])
    notes = _fold_notes([*agent_notes, *backstop], doc_hashes, content_only=content_only) if backstop else agent_notes
    records = _merge_records(results)
    return MergeResult(
        assignments=assignments,
        conflicts=conflicts,
        notes=notes,
        review_all_items=bool(content_only),
        records=records,
        candidate_set_hashes=hashes,
        worker_results=list(results),
    )


def assignment_cache_payload(merged: MergeResult) -> dict[str, Any]:
    """Shape written through ``patient_assignment_cache`` (assignments + records)."""
    payload: dict[str, Any] = {"assignments": list(merged.assignments)}
    if any(merged.records.get(key) for key in ("labs", "meds", "visits")):
        payload["records"] = {
            "labs": list(merged.records.get("labs") or []),
            "meds": list(merged.records.get("meds") or []),
            "visits": list(merged.records.get("visits") or []),
        }
    return payload


def candidate_set_hash(subject_key: str, candidates: list[dict[str, Any]], doc_hashes: Mapping[str, str]) -> str:
    """Hash candidate contents only (pick key / staleness key for A5)."""
    body = _hash_body(subject_key, candidates, doc_hashes)
    digest = hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()
    return f"csh1:{digest[:16]}"


def note_identity(note: Mapping[str, Any]) -> dict[str, Any]:
    """Content of one kept note. ``note_id`` is the digest of this payload.

    Includes text, quotes, spans, and ``document_id``. ``why_relevant`` stays
    its own optional field and is not folded into ``text``. Review picks key
    on ``note_id``, so an unrelated note does not change this id.
    """
    proposed = note.get("proposed_value", None)
    return {
        "text": str(note.get("text") or ""),
        "quotes": _sorted_strings(note.get("quotes")),
        "spans": _sorted_spans(note.get("spans")),
        "document_id": _note_document_id(note),
        "why_relevant": str(note.get("why_relevant") or ""),
        "subject_keys": _subject_keys(note),
        "proposed_value": proposed,
        "tags": _note_tags(note),
        "origin": str(note.get("origin") or "agent"),
    }


def note_content_digest(note: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(note_identity(note)).encode("utf-8")).hexdigest()


def content_item_identity(note: Mapping[str, Any]) -> dict[str, Any]:
    """V3 id material: text, why it matters, quotes, document, origin.

    Links and spans are not part of the id, so a re-link or a span shift
    keeps an Exclude pick.
    """
    return {
        "text": str(note.get("text") or ""),
        "why_relevant": str(note.get("why_relevant") or ""),
        "quotes": _sorted_strings(note.get("quotes")),
        "document_id": _note_document_id(note),
        "origin": str(note.get("origin") or "agent"),
    }


def note_id_for(note: Mapping[str, Any], *, content_only: bool = False) -> str:
    """Stable content digest. Same kept note, same id, across reruns."""
    if content_only:
        payload = content_item_identity(note)
        digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
        return f"note_{digest[:16]}"
    return f"note_{note_content_digest(note)[:16]}"


def note_hash(note: dict[str, Any], doc_hashes: Mapping[str, str], *, content_only: bool = False) -> str:
    """Cache token for one note. ``doc_hashes`` is accepted for callers; the id is the note content."""
    _ = doc_hashes
    if content_only:
        digest = hashlib.sha256(canonical_json(content_item_identity(note)).encode("utf-8")).hexdigest()
        return f"nth1:{digest[:16]}"
    return f"nth1:{note_content_digest(note)[:16]}"


def _collect_candidates(results: Sequence[DocumentResult]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for result in results:
        if result.status != STATUS_READ:
            continue
        for row in result.candidates:
            if isinstance(row, dict):
                rows.append(dict(row))
    return rows


def _collect_rejections(results: Sequence[DocumentResult]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for result in results:
        if result.status != STATUS_READ:
            continue
        for row in getattr(result, "rejections", None) or []:
            if isinstance(row, dict):
                rows.append(dict(row))
    return rows


def _quote_set(row: Mapping[str, Any]) -> set[str]:
    return {str(item).strip() for item in (row.get("quotes") or []) if str(item).strip()}


def _refiled_as_note(rejection: Mapping[str, Any], notes: Sequence[Mapping[str, Any]]) -> bool:
    """True when an agent note already carries this quote for this subject.

    A note tied to other subjects does not refile this one. A document-level
    note has no subject keys and is delivered with every diagnosis, so the
    same quote there already is the refile. A second gate backstop would
    repeat it. A document-level note with a different quote does not.
    """
    subject = str(rejection.get("subject_key") or "").strip()
    quotes = _quote_set(rejection)
    if not quotes:
        return False
    for note in notes:
        if str(note.get("origin") or "") == "gate_backstop":
            continue
        keys = {str(item).strip() for item in (note.get("subject_keys") or []) if str(item).strip()}
        if subject and keys and subject not in keys:
            continue
        if quotes & _quote_set(note):
            return True
    return False


def _unrefiled_rejections(
    rejections: Sequence[Mapping[str, Any]],
    notes: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    return [dict(row) for row in rejections if not _refiled_as_note(row, notes)]


def _one_backstop_per_key(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One gate_backstop note per subject, covering every unrefiled quote."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        subject = str(row.get("subject_key") or "").strip()
        grouped.setdefault(subject, []).append(dict(row))
    notes: list[dict[str, Any]] = []
    for subject in sorted(grouped):
        items = grouped[subject]
        quotes: list[str] = []
        spans: list[dict[str, Any]] = []
        for item in items:
            for quote in item.get("quotes") or []:
                text = str(quote)
                if text and text not in quotes:
                    quotes.append(text)
            for span in item.get("spans") or []:
                if isinstance(span, dict):
                    spans.append(span)
        base = dict(items[0])
        base["subject_key"] = subject
        base["quotes"] = quotes
        base["spans"] = spans
        if not base.get("gate_reason"):
            base["gate_reason"] = "not current proof"
        notes.append(_gate_note(base))
    return notes


def _collect_notes(results: Sequence[DocumentResult]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for result in results:
        if result.status != STATUS_READ:
            continue
        for row in result.notes:
            if isinstance(row, dict):
                rows.append(dict(row))
    return rows


def _document_hashes(documents: Sequence[dict[str, Any]]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in documents:
        doc_id = document_id_of(item)
        out[doc_id] = document_sha256(str(item.get("text") or ""))
    return out


def _fold_candidates(
    candidates: list[dict[str, Any]],
    doc_hashes: Mapping[str, str],
) -> list[dict[str, Any]]:
    """Merge identical facts (value, polarity, measured_date, unit); keep disagreements separate."""
    _ = doc_hashes
    buckets: dict[tuple[Any, ...], dict[str, Any]] = {}
    order: list[tuple[Any, ...]] = []
    for row in candidates:
        subject = str(row.get("subject_key") or "").strip()
        if not subject:
            continue
        polarity = str(row.get("polarity") or "")
        key = (
            subject,
            row.get("value"),
            polarity,
            str(row.get("measured_date") or "").strip(),
            str(row.get("unit") or "").strip(),
        )
        if key not in buckets:
            buckets[key] = {
                "subject_key": subject,
                "node_name": str(row.get("node_name") or subject),
                "label": str(row.get("label") or row.get("node_name") or subject),
                "value": row.get("value"),
                "polarity": polarity,
                "quotes": [],
                "spans": [],
                "measured_date": str(row.get("measured_date") or "").strip(),
                "unit": str(row.get("unit") or "").strip(),
                "lab": str(row.get("lab") or "").strip(),
            }
            order.append(key)
        target = buckets[key]
        target["quotes"] = _merge_quotes(target["quotes"], row.get("quotes"))
        target["spans"] = _merge_spans(target["spans"], row.get("spans"))
    return [buckets[key] for key in order]


def _group_by_subject(candidates: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        key = str(row.get("subject_key") or "").strip()
        if key:
            grouped[key].append(row)
    return grouped


def _nodes_by_subject(nodes: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_subject: dict[str, dict[str, Any]] = {}
    for node in nodes:
        subject = str(node.get("subject_key") or node.get("node_name") or "").strip()
        if subject:
            by_subject[subject] = node
    return by_subject


def _stated_candidates(
    rows: list[dict[str, Any]],
    node: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    if node is None:
        return list(rows)
    return [row for row in rows if quotes_state_procedure_finding(node, row.get("quotes"))]


def _conflicts_for_lead(
    by_subject: Mapping[str, list[dict[str, Any]]],
    nodes_by_subject: Mapping[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    conflicts: list[dict[str, Any]] = []
    for subject in sorted(by_subject):
        rows = _stated_candidates(by_subject[subject], nodes_by_subject.get(subject))
        if not rows or subject not in conflict_subject_keys(rows):
            continue
        display = str(rows[0].get("node_name") or subject)
        conflicts.append(
            {
                "subject_key": subject,
                "node_name": display,
                "candidates": list(rows),
            }
        )
    return conflicts


def _assignments_for_nodes(
    nodes: list[dict[str, Any]],
    by_subject: Mapping[str, list[dict[str, Any]]],
    doc_hashes: Mapping[str, str],
) -> tuple[list[dict[str, Any]], dict[str, str], list[dict[str, Any]]]:
    assignments: list[dict[str, Any]] = []
    hashes: dict[str, str] = {}
    rejected: list[dict[str, Any]] = []
    for node in nodes:
        subject = str(node.get("subject_key") or node.get("node_name") or "").strip()
        rows = list(by_subject.get(subject) or [])
        row_hash = candidate_set_hash(subject, rows, doc_hashes) if subject else ""
        if subject and row_hash:
            hashes[subject] = row_hash
        base = {**node, "quotes": [], "spans": [], "value": None}
        if row_hash:
            base["candidate_set_hash"] = row_hash
        if not rows:
            assignments.append(base)
            continue
        stated = _stated_candidates(rows, node)
        for row in rows:
            if row not in stated and _is_gate_rejection(node, row):
                rejected.append(_rejection_row(node, row))
        if subject in conflict_subject_keys(stated):
            base["status"] = STATUS_CONFLICT
            base["candidates"] = stated
            assignments.append(base)
            continue
        value_rows = _value_bearing_candidates(stated)
        if not value_rows:
            base["status"] = STATUS_NO_VALUE
            assignments.append(base)
            continue
        base["status"] = STATUS_CLEAR
        base["value"] = value_rows[0].get("value")
        quotes: list[str] = []
        spans: list[dict[str, Any]] = []
        for item in value_rows:
            quotes = _merge_quotes(quotes, item.get("quotes"))
            spans = _merge_spans(spans, item.get("spans"))
        base["quotes"] = quotes
        base["spans"] = spans
        assignments.append(base)
    return assignments, hashes, rejected


def _value_bearing_candidates(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if str(row.get("polarity") or "") in CONFLICT_POLARITIES]


def _fold_notes(
    notes: list[dict[str, Any]],
    doc_hashes: Mapping[str, str],
    *,
    content_only: bool = False,
) -> list[dict[str, Any]]:
    """Drop only exact duplicates. Never overwrite text or ``why_relevant``.

    Two notes with the same spans and different text keep two ids. A second
    copy of an identical note keeps the first ``note_id``. V3 same-id items
    keep the union of their links.
    """
    kept: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for note in notes:
        if not isinstance(note, dict):
            continue
        body = _kept_note(note, doc_hashes, content_only=content_only)
        digest = str(body["note_id"])
        if digest in kept:
            if content_only:
                _union_links(kept[digest], body)
            continue
        kept[digest] = body
        order.append(digest)
    return [kept[key] for key in order]


def _union_links(kept: dict[str, Any], incoming: Mapping[str, Any]) -> None:
    for key in ("links", "subject_keys", "unresolved_ids"):
        merged: list[str] = []
        for item in list(kept.get(key) or []) + list(incoming.get(key) or []):
            text = str(item or "").strip()
            if text and text not in merged:
                merged.append(text)
        if merged:
            kept[key] = merged
    refs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in list(kept.get("link_refs") or []) + list(incoming.get("link_refs") or []):
        if not isinstance(row, dict):
            continue
        ident = str(row.get("id") or "")
        if not ident or ident in seen:
            continue
        seen.add(ident)
        refs.append(dict(row))
    if refs:
        kept["link_refs"] = refs


def _kept_note(
    note: Mapping[str, Any],
    doc_hashes: Mapping[str, str],
    *,
    content_only: bool = False,
) -> dict[str, Any]:
    identity = note_identity(note)
    body: dict[str, Any] = {
        "text": identity["text"],
        "quotes": list(identity["quotes"]),
        "spans": list(identity["spans"]),
        "document_id": identity["document_id"],
        "subject_keys": list(identity["subject_keys"]),
        "tags": list(identity["tags"]),
        "origin": identity["origin"],
    }
    if identity["why_relevant"]:
        body["why_relevant"] = identity["why_relevant"]
    if identity["proposed_value"] is not None:
        body["proposed_value"] = identity["proposed_value"]
    if note.get("verdict"):
        body["verdict"] = note.get("verdict")
    links = [str(item).strip() for item in (note.get("links") or []) if str(item).strip()]
    if links:
        body["links"] = links
    unresolved = [str(item).strip() for item in (note.get("unresolved_ids") or []) if str(item).strip()]
    if unresolved:
        body["unresolved_ids"] = unresolved
    refs = [dict(row) for row in (note.get("link_refs") or []) if isinstance(row, dict)]
    if refs:
        body["link_refs"] = refs
    body["note_id"] = note_id_for(body, content_only=content_only)
    body["note_hash"] = note_hash(body, doc_hashes, content_only=content_only)
    return body


def _gate_note(row: Mapping[str, Any]) -> dict[str, Any]:
    subject = str(row.get("subject_key") or "").strip()
    quotes = _quote_list(row.get("quotes"))
    reason = str(row.get("gate_reason") or "not current proof")
    quoted = " ".join(quotes)
    text = f"Not stored as a value for {subject}. {reason}."
    if quoted:
        text = f"{text} {quoted}"
    note: dict[str, Any] = {
        "text": text,
        "quotes": quotes,
        "spans": _sorted_spans(row.get("spans")),
        "document_id": _note_document_id(row),
        "subject_keys": [subject] if subject else [],
        "origin": "gate_backstop",
        "why_relevant": reason,
    }
    if row.get("value") is not None:
        note["proposed_value"] = row.get("value")
    return note


def _is_gate_rejection(node: Mapping[str, Any] | None, row: Mapping[str, Any]) -> bool:
    if node is None or not node.get("depends_on_procedure"):
        return False
    if str(row.get("polarity") or "") not in CONFLICT_POLARITIES:
        return False
    return procedure_finding_rejection(node, row.get("quotes")) is not None


def _rejection_row(node: Mapping[str, Any], row: Mapping[str, Any]) -> dict[str, Any]:
    copied = dict(row)
    copied["gate_reason"] = procedure_finding_rejection(node, row.get("quotes")) or "not current proof"
    if not copied.get("document_id"):
        spans = _sorted_spans(row.get("spans"))
        if spans:
            copied["document_id"] = spans[0]["doc_id"]
    return copied


def _merge_records(results: Sequence[DocumentResult]) -> dict[str, list[dict[str, Any]]]:
    out = empty_records()
    for result in results:
        if result.status != STATUS_READ:
            continue
        for bucket in ("labs", "meds", "visits"):
            out[bucket].extend(list(result.records.get(bucket) or []))
    return out


def _hash_body(
    subject_key: str,
    candidates: list[dict[str, Any]],
    doc_hashes: Mapping[str, str],
) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    for row in sorted(candidates, key=_candidate_sort_key):
        items.append(
            {
                "node": subject_key,
                "value": row.get("value"),
                "polarity": str(row.get("polarity") or ""),
                "measured_date": str(row.get("measured_date") or "").strip(),
                "unit": str(row.get("unit") or "").strip(),
                "sources": _candidate_sources(row, doc_hashes),
            }
        )
    return {"node": subject_key, "candidates": items}


def _candidate_sources(row: dict[str, Any], doc_hashes: Mapping[str, str]) -> list[dict[str, Any]]:
    spans = _sorted_spans(row.get("spans"))
    by_doc: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
    for span in spans:
        doc_id = str(span.get("doc_id") or "")
        by_doc[doc_id].append(_span_key(span))
    sources: list[dict[str, Any]] = []
    for doc_id in sorted(by_doc):
        sha = doc_hashes.get(doc_id, "")
        span_rows = [
            {"doc_id": doc_id, "start": start, "end": end}
            for doc_id, start, end in sorted(by_doc[doc_id])
        ]
        sources.append({"document_sha256": sha, "spans": span_rows})
    return sources


def _candidate_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        str(row.get("polarity") or ""),
        repr(row.get("value")),
        str(row.get("measured_date") or "").strip(),
        str(row.get("unit") or "").strip(),
        canonical_json(_sorted_spans(row.get("spans"))),
    )


def _merge_quotes(existing: Any, new: Any) -> list[str]:
    return _sorted_strings([*_quote_list(existing), *_quote_list(new)])


def _merge_spans(existing: Any, new: Any) -> list[dict[str, Any]]:
    seen: set[tuple[str, int, int]] = set()
    merged: list[dict[str, Any]] = []
    for span in _sorted_spans(existing) + _sorted_spans(new):
        key = _span_key(span)
        if key in seen:
            continue
        seen.add(key)
        merged.append({"doc_id": key[0], "start": key[1], "end": key[2]})
    return _sorted_spans(merged)


def _sorted_spans(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    spans: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        doc_id = str(item.get("doc_id") or "").strip()
        start = item.get("start")
        end = item.get("end")
        if not doc_id or not isinstance(start, int) or not isinstance(end, int) or end <= start:
            continue
        spans.append({"doc_id": doc_id, "start": start, "end": end})
    return sorted(spans, key=_span_key)


def _span_key(span: dict[str, Any] | tuple[str, int, int]) -> tuple[str, int, int]:
    if isinstance(span, tuple):
        return span
    return (
        str(span.get("doc_id") or ""),
        int(span.get("start") or 0),
        int(span.get("end") or 0),
    )


def _sorted_strings(raw: Any) -> list[str]:
    items = [str(item).strip() for item in _quote_list(raw)]
    return sorted({item for item in items if item})


def _quote_list(raw: Any) -> list[str]:
    if isinstance(raw, str):
        text = raw.strip()
        return [text] if text else []
    if not isinstance(raw, list):
        return []
    return [str(item or "").strip() for item in raw if str(item or "").strip()]


def _note_document_id(note: Mapping[str, Any]) -> str:
    explicit = str(note.get("document_id") or "").strip()
    if explicit:
        return explicit
    spans = _sorted_spans(note.get("spans"))
    if spans:
        return str(spans[0].get("doc_id") or "")
    return ""


def _subject_keys(note: Mapping[str, Any]) -> list[str]:
    raw = note.get("subject_keys")
    if not isinstance(raw, list) or not raw:
        raw = note.get("nodes") if isinstance(note.get("nodes"), list) else []
    keys = [str(item).strip() for item in raw if str(item or "").strip()]
    return sorted(set(keys))


def _note_tags(note: Mapping[str, Any]) -> list[str]:
    raw = note.get("tags")
    if not isinstance(raw, list):
        return []
    return sorted({str(item).strip() for item in raw if str(item or "").strip()})


def _span_document_hashes(spans: Any, doc_hashes: Mapping[str, str]) -> list[str]:
    docs = {str(span.get("doc_id") or "") for span in _sorted_spans(spans)}
    return sorted(doc_hashes.get(doc_id, "") for doc_id in docs if doc_id)
