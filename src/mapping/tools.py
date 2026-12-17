"""Mapping-worker tools: paging read, typed submit_value, records, context notes."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from agent_harness.tool_contracts import ToolContractSpec, ToolOverride
from mapping.paging import page_count, page_slice
from mapping.quotes import document_id_of, quote_not_found_error, resolve_quotes
from mapping.store import ExtractionStore
from mapping.types import POLARITIES
from symptom_detection.patient_values import UNAVAILABLE, coerce_patient_value
from kb.patient_datatypes import ALLOWED_VALUES_ATTR
from kb.procedure_findings import procedure_finding_rejection


def mapping_tool_contract() -> ToolContractSpec:
    return ToolContractSpec(
        tools={
            "submit_context_note": ToolOverride(description=_NOTE_DESCRIPTION),
        }
    )


def make_read_document_tool(store: ExtractionStore, *, page_chars: int) -> Any:
    """Paging ``read_document`` bound to one document (extraction and follow-up)."""
    bound_id = store.document_id
    bound_name = store.document_name
    aliases = {bound_id, bound_name, str(store.document.get("name") or "")}

    @tool("read_document")
    def read_document(doc: str, page: int) -> str:
        """Return one page of this worker's document.

        ``doc`` is the document name or id. ``page`` is 1-based. Page through
        the whole document; later pages stay available after earlier ones are
        offloaded.
        """
        wanted = str(doc or "").strip()
        if wanted not in aliases:
            return (
                f"Error: this worker is bound to {bound_name}, not {wanted or '(empty)'}."
            )
        try:
            index = int(page)
        except (TypeError, ValueError):
            return f"Error: page must be a positive integer, got {page!r}."
        text = str(store.document.get("text") or "")
        total = page_count(text, page_chars)
        body = page_slice(text, index, page_chars)
        if body is None:
            return f"Error: unknown page {index} for {bound_name} (1-{total})."
        store.mark_page_served(index)
        nxt = "" if index >= total else f"\nNext page: {index + 1}"
        return f"Page {index} of {total} for {bound_name}\n\n{body}{nxt}"

    return read_document


def kb_catalog_from_graph(graph: Any) -> list[dict[str, str]]:
    """Node ids the proposal linker may suggest. Not part of the extraction key."""
    if graph is None or not hasattr(graph, "nodes"):
        return []
    rows: list[dict[str, str]] = []
    for node_id, data in graph.nodes(data=True):
        payload = data if isinstance(data, dict) else {}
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


def make_mapping_tools(
    store: ExtractionStore,
    *,
    page_chars: int,
    kb_nodes: list[dict[str, Any]] | None = None,
    proposal_links: bool = False,
) -> list[Any]:
    documents = [store.document]
    bound_id = store.document_id
    bound_name = store.document_name
    read_document = make_read_document_tool(store, page_chars=page_chars)

    @tool("submit_value")
    def submit_value(
        node: str,
        value: Any,
        polarity: str,
        quotes: list[str],
        measured_date: str = "",
        unit: str = "",
        lab: str = "",
    ) -> str:
        """Record one Patient-node value from this document.

        ``node`` is the node id or subject_key. ``polarity`` is asserted (the
        document states it), explicitly_negative (the document denies it), or
        not_mentioned (the document is silent). Quotes are copied from the
        document. Optional ``measured_date``, ``unit``, and ``lab``.
        """
        resolved = store.resolve_node(node)
        if resolved is None:
            return f"Error: unknown Patient node {node!r}. Use a listed node id or subject_key."
        kind = str(resolved.get("datatype") or "").strip()
        pole = str(polarity or "").strip()
        if pole not in POLARITIES:
            return (
                "Error: polarity must be asserted, explicitly_negative, or "
                f"not_mentioned, got {polarity!r}."
            )
        allowed = resolved.get(ALLOWED_VALUES_ATTR)
        coerced = coerce_patient_value(
            value,
            resolved.get("datatype"),
            allowed_values=allowed,
            node_id=str(resolved.get("node_name") or ""),
        )
        if coerced is UNAVAILABLE:
            if kind == "enum":
                return (
                    f"Error: value {value!r} is not in the allowed list "
                    f"{list(allowed or [])} for {resolved['node_name']}."
                )
            return (
                f"Error: value {value!r} is not a {kind or 'bool/number/enum'} "
                f"for {resolved['node_name']}."
            )
        stored_quotes, spans, quote_error = resolve_quotes(quotes, documents)
        if quote_error:
            return quote_error
        if pole != "not_mentioned" and not stored_quotes:
            return quote_not_found_error(bound_name)
        subject_key = str(resolved.get("subject_key") or resolved["node_name"])
        row = {
            "subject_key": subject_key,
            "node_name": str(resolved["node_name"]),
            "label": str(resolved.get("label") or resolved["node_name"]),
            "value": coerced,
            "polarity": pole,
            "quotes": stored_quotes,
            "spans": spans,
            "measured_date": str(measured_date or "").strip(),
            "unit": str(unit or "").strip(),
            "lab": str(lab or "").strip(),
        }
        if pole == "asserted":
            gate = procedure_finding_rejection(resolved, stored_quotes)
            if gate:
                store.add_rejection({**row, "gate_reason": gate})
                return (
                    "Error: this quote is hedged / pre-procedure; file it as a context note "
                    f"linked to {subject_key}. {gate}"
                )
        store.add_candidate(row)
        return f"Recorded {resolved['node_name']}={coerced} ({pole}) under {subject_key}."

    @tool("submit_context_note")
    def submit_context_note(
        text: str,
        quotes: list[str],
        nodes: list[str] | None = None,
        proposed_value: Any = None,
        tags: list[str] | None = None,
        why_relevant: str = "",
    ) -> str:
        """File a context note for a finding that is not current proof.

        Focus on hedged or suspected findings, values from before the
        procedure, plans and pending tests, past episodes, and missing
        records. ``nodes`` links zero or more Patient nodes. ``why_relevant``
        is optional and stays its own field. ``tags`` are optional and never
        replace the text.
        """
        body = str(text or "").strip()
        if not body:
            return "Error: text is required."
        if proposal_links:
            return _submit_proposal_note(
                store,
                documents,
                text=body,
                quotes=quotes,
                nodes=list(nodes or []),
                why_relevant=why_relevant,
                catalog=list(kb_nodes or []),
            )
        stored_quotes, spans, quote_error = resolve_quotes(quotes, documents)
        if quote_error:
            return quote_error
        if not stored_quotes:
            return quote_not_found_error(bound_name)
        subject_keys: list[str] = []
        for raw_node in nodes or []:
            resolved = store.resolve_node(str(raw_node))
            if resolved is None:
                return (
                    f"Error: unknown Patient node {raw_node!r}. "
                    "Use a listed node id or subject_key."
                )
            subject = str(resolved.get("subject_key") or resolved["node_name"])
            if subject not in subject_keys:
                subject_keys.append(subject)
        stored_value = None
        if proposed_value is not None:
            if not subject_keys:
                return "Error: proposed_value needs at least one linked node."
            for subject in subject_keys:
                resolved = store.resolve_node(subject)
                if resolved is None:
                    return f"Error: unknown Patient node {subject!r}."
                allowed = resolved.get(ALLOWED_VALUES_ATTR)
                coerced = coerce_patient_value(
                    proposed_value,
                    resolved.get("datatype"),
                    allowed_values=allowed,
                    node_id=str(resolved.get("node_name") or ""),
                )
                if coerced is UNAVAILABLE:
                    kind = str(resolved.get("datatype") or "").strip()
                    return (
                        f"Error: proposed_value {proposed_value!r} is not a "
                        f"{kind or 'bool/number/enum'} for {resolved.get('node_name')}."
                    )
                stored_value = coerced
        note: dict[str, Any] = {
            "text": body,
            "quotes": stored_quotes,
            "spans": spans,
            "document_id": bound_id,
            "subject_keys": subject_keys,
            "origin": "agent",
        }
        why = str(why_relevant or "").strip()
        if why:
            note["why_relevant"] = why
        if stored_value is not None:
            note["proposed_value"] = stored_value
        clean_tags = [str(item).strip() for item in (tags or []) if str(item or "").strip()]
        if clean_tags:
            note["tags"] = clean_tags
        store.add_note(note)
        linked = f" linked to {', '.join(subject_keys)}" if subject_keys else ""
        return f"Recorded context note{linked}."

    @tool("record_lab")
    def record_lab(metric: str, value: Any, quote: str, unit: str = "", date: str = "") -> str:
        """Record one lab row in the typed record store."""
        return _record_row(
            store,
            documents,
            bucket="labs",
            quote=quote,
            row={
                "metric": str(metric or "").strip(),
                "value": value,
                "unit": str(unit or "").strip(),
                "date": str(date or "").strip(),
            },
            required="metric",
        )

    @tool("record_med")
    def record_med(
        drug: str,
        quote: str,
        dose: str = "",
        start: str = "",
        stop: str = "",
    ) -> str:
        """Record one medication row in the typed record store."""
        return _record_row(
            store,
            documents,
            bucket="meds",
            quote=quote,
            row={
                "drug": str(drug or "").strip(),
                "dose": str(dose or "").strip(),
                "start": str(start or "").strip(),
                "stop": str(stop or "").strip(),
            },
            required="drug",
        )

    @tool("record_visit")
    def record_visit(quote: str, date: str = "", observation: str = "") -> str:
        """Record one visit row in the typed record store."""
        return _record_row(
            store,
            documents,
            bucket="visits",
            quote=quote,
            row={
                "date": str(date or "").strip(),
                "observation": str(observation or "").strip(),
            },
            required="",
        )

    @tool("search_nodes")
    def search_nodes(query: str) -> str:
        """Propose knowledge-base node ids. Any type matches. Unknown ids stay unresolved."""
        import json

        needle = str(query or "").strip().lower()
        if not needle:
            return "Error: query is required."
        hits = []
        for row in kb_nodes or []:
            if not isinstance(row, dict):
                continue
            blob = " ".join(
                str(row.get(key) or "") for key in ("id", "name", "type", "subject_key")
            ).lower()
            if needle in blob:
                hits.append(
                    {
                        "id": str(row.get("id") or ""),
                        "name": str(row.get("name") or ""),
                        "type": str(row.get("type") or ""),
                    }
                )
        return json.dumps({"nodes": hits[:20]}, ensure_ascii=False)

    tools = [
        read_document,
        submit_value,
        submit_context_note,
        record_lab,
        record_med,
        record_visit,
    ]
    if proposal_links:
        tools.append(search_nodes)
    return tools


def _submit_proposal_note(
    store: ExtractionStore,
    documents: list[dict[str, Any]],
    *,
    text: str,
    quotes: list[str],
    nodes: list[str],
    why_relevant: str,
    catalog: list[dict[str, Any]],
) -> str:
    """Keep the item. Unknown link ids are unresolved, not a refusal."""
    stored_quotes, spans, quote_error = resolve_quotes(quotes, documents)
    if quote_error:
        return quote_error
    if not stored_quotes:
        return quote_not_found_error(str(store.document_name or store.document_id))
    index: dict[str, dict[str, Any]] = {}
    for row in catalog:
        if not isinstance(row, dict):
            continue
        ident = str(row.get("id") or "").strip()
        subject = str(row.get("subject_key") or "").strip()
        if ident:
            index[ident] = row
        if subject and subject not in index:
            index[subject] = row
    links: list[str] = []
    link_refs: list[dict[str, str]] = []
    unresolved: list[str] = []
    subject_keys: list[str] = []
    for raw in nodes:
        ident = str(raw or "").strip()
        if not ident or ident in links:
            continue
        links.append(ident)
        row = index.get(ident)
        if row is None:
            unresolved.append(ident)
            continue
        link_refs.append(
            {
                "id": str(row.get("id") or ident),
                "name": str(row.get("name") or ident),
                "type": str(row.get("type") or ""),
            }
        )
        if str(row.get("type") or "") == "Patient":
            subject = str(row.get("subject_key") or row.get("id") or ident)
            if subject not in subject_keys:
                subject_keys.append(subject)
    note: dict[str, Any] = {
        "text": text,
        "quotes": stored_quotes,
        "spans": spans,
        "document_id": store.document_id,
        "subject_keys": subject_keys,
        "links": links,
        "link_refs": link_refs,
        "unresolved_ids": unresolved,
        "origin": "agent",
    }
    why = str(why_relevant or "").strip()
    if why:
        note["why_relevant"] = why
    store.add_note(note)
    if unresolved:
        return (
            "Recorded context note. Unresolved links kept: "
            + ", ".join(unresolved)
            + ". Search again or leave them unresolved. The item was not refused."
        )
    linked = f" linked to {', '.join(links)}" if links else ""
    return f"Recorded context note{linked}."


def _record_row(
    store: ExtractionStore,
    documents: list[dict[str, Any]],
    *,
    bucket: str,
    quote: str,
    row: dict[str, Any],
    required: str,
) -> str:
    if required and not row.get(required):
        return f"Error: {required} is required."
    stored_quotes, spans, quote_error = resolve_quotes(quote, documents)
    if quote_error:
        return quote_error
    if not stored_quotes:
        return quote_not_found_error(document_id_of(store.document))
    payload = dict(row)
    payload["quote"] = stored_quotes[0]
    payload["span"] = spans[0]
    store.add_record(bucket, payload)
    return f"Recorded {bucket[:-1]}."


_NOTE_DESCRIPTION = (
    "File a context note for a finding that is not current proof. Focus on "
    "hedged or suspected findings, values from before the procedure, plans and "
    "pending tests, past episodes, and missing records. Link zero or more "
    "Patient nodes. why_relevant is optional and stays its own field. tags are "
    "optional and never replace the text. When submit_value says a quote is "
    "hedged or pre-procedure, file that quote as a note linked to the named node."
)
