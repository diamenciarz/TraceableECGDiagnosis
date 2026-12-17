"""Graph changes that write one typed history entry when they change the graph.

A failed edit, a rejected proposal, or a no-op is written to the run log and
does not touch node history. Nothing here records an agent or a role.
"""

from __future__ import annotations

import json
from typing import Any

from graph_building.GraphBuilder import (
    CANONICAL_RELATIONSHIPS,
    NODE_NAME_RE,
    GraphBuilder,
    normalize_display_name,
)
from graph_building.global_rules import mark_rule_applied, require_known_rule
from graph_building.history_schema import HistorySchemaError, preview_entry, source_versions_for
from graph_building.node_history import NodeHistoryLog
from kb.quote_spans import (
    copy_stated_figures,
    is_span_payload,
    spans_from,
    union_spans,
)
from graph_building.quote_spans import (
    SPAN_KINDS,
    verify_quote_span,
)
from graph_building.sources import coerce_sources, is_builtin_source, union_sources

_QUOTE_KEYS = ("text", "source_id", "source_version", "section_id", "section")


def _failed(message: str) -> bool:
    text = str(message or "")
    return text.startswith("Error") or text.startswith("ArithmeticError")


def _as_error(detail: str) -> str:
    text = str(detail or "").strip() or "history write failed."
    if text.startswith("Error") or text.startswith("ArithmeticError"):
        return text
    return f"Error: {text}"


def _fail(history: NodeHistoryLog, tool: str, target: str, detail: str) -> str:
    text = _as_error(detail)
    history.note_skipped(tool=tool, target=target, reason="failed", detail=text)
    return text


def _noop(history: NodeHistoryLog, tool: str, target: str, detail: str) -> str:
    text = str(detail or "").strip() or "already in the requested state."
    if not text.startswith("No change"):
        text = f"No change. {text}"
    history.note_skipped(tool=tool, target=target, reason="noop", detail=text)
    return text


def _reject(history: NodeHistoryLog, tool: str, target: str, detail: str) -> str:
    text = str(detail or "").strip() or "proposal rejected."
    if not text.startswith("No change"):
        text = f"No change. {text}"
    history.note_skipped(tool=tool, target=target, reason="rejected", detail=text)
    return text


def _jsonish(value: Any) -> Any:
    if isinstance(value, str):
        text = value.strip()
        if text[:1] in "[{":
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return value
    return value


def _check_in_text(kg: GraphBuilder, quotes: list[dict[str, Any]], *, node: str = "") -> str | None:
    """Verify every span and write the canonical span back onto the same dicts."""
    for quote in quotes:
        result = verify_quote_span(kg.section_record, quote, node=node)
        if isinstance(result, str):
            return result
        quote.clear()
        quote.update(result)
    return None


def _section_ids(quotes: list[dict[str, str]]) -> list[str]:
    return union_sources([quote["section_id"] for quote in quotes])


def _normalize_quote(raw: Any) -> dict[str, Any] | str:
    raw = _jsonish(raw)
    if not isinstance(raw, dict):
        return (
            "Error: cite a finding id from ask_sections. "
            "Do not type offsets or quote text. "
            "Allowed: findings: [\"worker-001/f1\", ...]."
        )
    missing = []
    for key in _QUOTE_KEYS:
        value = raw.get(key)
        if key == "text":
            if not isinstance(value, str) or value == "":
                missing.append(key)
        elif not str(value or "").strip():
            missing.append(key)
    if "start" not in raw or raw.get("start") is None:
        missing.append("start")
    if "end" not in raw or raw.get("end") is None:
        missing.append("end")
    if missing:
        if "source_version" in missing:
            return (
                "Error: quote.source_version is required "
                "(the version field from the literature source.json), not only the section id. "
                f"Missing: {', '.join(missing)}."
            )
        return (
            "Error: quote is missing "
            f"{', '.join(missing)}. "
            "Cite a finding id from ask_sections; code fills the quote text. "
            "Allowed: findings ids from that section."
        )
    start = raw.get("start")
    end = raw.get("end")
    if isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, (int, str)) or not isinstance(end, (int, str)):
        return "Error: quote start and end must be integer character offsets. end is exclusive."
    if isinstance(start, str):
        if not start.strip().lstrip("-").isdigit():
            return "Error: quote start and end must be integer character offsets. end is exclusive."
        start = int(start.strip())
    if isinstance(end, str):
        if not end.strip().lstrip("-").isdigit():
            return "Error: quote start and end must be integer character offsets. end is exclusive."
        end = int(end.strip())
    section_id = str(raw["section_id"]).strip()
    source_id = str(raw["source_id"]).strip()
    if is_builtin_source(section_id) or is_builtin_source(source_id):
        return "Error: typed history quotes cannot use the builtin source."
    quote: dict[str, Any] = {
        "text": raw["text"] if isinstance(raw["text"], str) else str(raw["text"]),
        "source_id": source_id,
        "source_version": str(raw["source_version"]).strip(),
        "section_id": section_id,
        "section": str(raw["section"]).strip(),
        "start": start,
        "end": end,
    }
    if raw.get("span_kind") not in (None, ""):
        kind = str(raw.get("span_kind"))
        if kind not in SPAN_KINDS:
            return (
                f"Error: span_kind {kind!r} is not allowed. "
                f"Allowed: {', '.join(SPAN_KINDS)}. span_kind is set from the section; cite a finding id from ask_sections."
            )
        quote["span_kind"] = kind
    if raw.get("states_certainty") is True:
        quote["states_certainty"] = True
    figures = copy_stated_figures(raw.get("stated_figures"))
    if figures:
        quote["stated_figures"] = figures
    return quote


def _normalize_quotes(raw: Any, *, minimum: int) -> list[dict[str, str]] | str:
    raw = _jsonish(raw)
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        return "Error: quotes must be a list of quote objects."
    quotes: list[dict[str, str]] = []
    for item in raw:
        quote = _normalize_quote(item)
        if isinstance(quote, str):
            return quote
        quotes.append(quote)
    if len(quotes) < minimum:
        return f"Error: at least {minimum} quotes are required."
    return quotes


def _dedupe_quotes(quotes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[Any, ...]] = set()
    out: list[dict[str, Any]] = []
    for quote in quotes:
        key = (quote.get("section_id"), quote.get("start"), quote.get("end"), quote.get("text"))
        if key in seen:
            continue
        seen.add(key)
        out.append(quote)
    return out


def _historical_quotes(kg: GraphBuilder, history: NodeHistoryLog, *nodes: str) -> list[dict[str, Any]]:
    """Span references already stored on the nodes or their low-level events. Excerpt maps are skipped."""
    found: list[dict[str, Any]] = []
    for node in nodes:
        if kg.G.has_node(node):
            found.extend(spans_from(kg.G.nodes[node].get("quote")))
        for event in history.events_for_node(node):
            found.extend(spans_from(event.get("quotes")))
    return found


def _merge_quotes(raw: Any) -> list[dict[str, Any]] | str:
    """Span references only. An excerpt map is an error."""
    raw = _jsonish(raw)
    if isinstance(raw, list) or is_span_payload(raw):
        return _normalize_quotes(raw, minimum=1)
    return (
        "Error: cite a finding id from ask_sections, "
        "or a list of them. Do not pass {source_id: substring}."
    )


def _require_node(kg: GraphBuilder, node: str, tool: str, history: Any = None) -> str | None:
    if not kg.G.has_node(node):
        if history is not None:
            from graph_building.tree_write import draft_only_message

            run_path = getattr(history, "run_path", None)
            draft_error = draft_only_message(run_path, node, kg)
            if draft_error:
                return draft_error
        return f"Error: Node '{node}' does not exist in the graph."
    if kg.is_builtin_node(node):
        return f"Error: '{node}' is a builtin ECG feature node."
    if not node:
        return "Error: node is required."
    return None


def _kind(kg: GraphBuilder, node: str) -> str:
    return str(kg.G.nodes[node].get("type") or "")


def _default_field(kind: str) -> str:
    if kind == "Qualifier":
        return "text"
    if kind in {"Rule", "ECG", "Patient"}:
        return "formula"
    return "description"


def _field_name(kind: str, requested: str) -> str:
    field = str(requested or "").strip()
    if not field:
        return _default_field(kind)
    if field not in {"description", "formula", "text"}:
        return ""
    return field


def _field_value(kg: GraphBuilder, node: str, field: str) -> str:
    return str(kg.G.nodes[node].get(field) or "").strip()


def _source_set(kg: GraphBuilder, node: str) -> set[str]:
    return set(coerce_sources(kg.G.nodes[node].get("sources")))


def _preview(history: NodeHistoryLog, body: dict[str, Any]) -> str | None:
    try:
        preview_entry(body)
    except HistorySchemaError as exc:
        return _fail(history, str(body.get("tool") or ""), str(body.get("node") or ""), f"Error: {exc}")
    return None


def _integrating_sources(existing_sections: set[str], quotes: list[dict[str, Any]]) -> list[str]:
    """Literature sources whose quoted section was not already on the node."""
    seen: set[str] = set()
    out: list[str] = []
    for quote in quotes:
        if str(quote.get("section_id") or "") in existing_sections:
            continue
        source_id = str(quote.get("source_id") or "").strip()
        if not source_id or source_id in seen:
            continue
        seen.add(source_id)
        out.append(source_id)
    return out


def _record(
    history: NodeHistoryLog,
    body: dict[str, Any],
    operations: list[dict[str, Any]],
    undo,
    *,
    credit_sources: list[str] | None = None,
    captured: list[dict[str, Any]] | None = None,
) -> str | None:
    try:
        entry = history.record_entry(body, operations, credit_sources=credit_sources)
    except HistorySchemaError as exc:
        try:
            undo()
        except Exception:
            pass
        return _fail(history, str(body.get("tool") or ""), str(body.get("node") or ""), f"Error: {exc}")
    if captured is not None and isinstance(entry, dict):
        captured.append(entry)
    return None


def _apply(
    kg: GraphBuilder,
    node: str,
    *,
    field: str | None,
    value: str | None,
    sources: list[str],
    quotes: list[dict[str, str]],
    replace_quotes: bool,
    description: str | None = None,
) -> str:
    kwargs: dict[str, Any] = {
        "new_sources": sources,
        "new_quote": list(quotes) if kg.persist_quotes else None,
    }
    if field == "description":
        kwargs["new_description"] = value
    elif field == "formula":
        kwargs["new_formula"] = value
        if description is not None:
            kwargs["new_description"] = description
    elif field == "text":
        kwargs["new_text"] = value
    elif field is not None:
        return f"Error: field must be description, formula, or text, got {field!r}."
    message = kg.modify_node(node, **kwargs)
    if not _failed(message) and kg.persist_quotes and replace_quotes:
        with kg._mutating():
            kg.G.nodes[node]["quote"] = list(quotes)
    return message


def _node_op(
    *,
    op: str,
    node: str,
    thoughts: str,
    quotes: list[dict[str, str]] | dict[str, Any],
    sources: list[str],
    tool: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "op": op,
        "target": "node",
        "node": node,
        "thoughts": thoughts,
        "quotes": quotes if isinstance(quotes, dict) else list(quotes),
        "sources": sources,
        "tool": tool,
        "details": details or {},
    }


def _normalize_outcome(raw: Any, quote_count: int) -> dict[str, Any] | str:
    raw = _jsonish(raw)
    if not isinstance(raw, dict):
        return "Error: outcome must be an object."
    kind = str(raw.get("kind") or "").strip()
    if kind == "rejected":
        return {"kind": "rejected"}
    if kind == "one_kept":
        try:
            index = int(raw.get("quote_index"))
        except (TypeError, ValueError):
            return "Error: outcome.quote_index must be an integer."
        if isinstance(raw.get("quote_index"), bool) or index < 0 or index >= quote_count:
            return "Error: outcome.quote_index is outside quotes."
        criterion = str(raw.get("criterion") or "").strip()
        if not criterion:
            return "Error: outcome.criterion must be non-empty."
        return {"kind": "one_kept", "criterion": criterion, "quote_index": index}
    if kind == "several_kept":
        kept_raw = _jsonish(raw.get("kept"))
        if not isinstance(kept_raw, list) or len(kept_raw) < 2:
            return "Error: several_kept needs at least two kept criteria."
        kept: list[dict[str, Any]] = []
        seen: set[int] = set()
        for item in kept_raw:
            if not isinstance(item, dict):
                return "Error: each kept criterion must be an object."
            try:
                index = int(item.get("quote_index"))
            except (TypeError, ValueError):
                return "Error: kept quote_index must be an integer."
            if isinstance(item.get("quote_index"), bool) or index < 0 or index >= quote_count or index in seen:
                return "Error: kept quote_index values must be distinct and inside quotes."
            criterion = str(item.get("criterion") or "").strip()
            conditions = item.get("conditions")
            if isinstance(conditions, list):
                conditions = ", ".join(str(part).strip() for part in conditions if str(part).strip())
            conditions = str(conditions or "").strip()
            if not criterion or not conditions:
                return "Error: each kept criterion needs a criterion and non-empty conditions."
            seen.add(index)
            kept.append({"criterion": criterion, "conditions": conditions, "quote_index": index})
        shared = {item["criterion"] for item in kept}
        if len(shared) != 1:
            shown = "; ".join(repr(item["criterion"]) for item in kept)
            return (
                "Error: several_kept is only allowed when every kept criterion uses the same "
                "formula and the conditions differ. These criteria do not share one formula: "
                f"{shown}. Split them into separate rules with split_node. "
                "Do not merge different thresholds or formulas into one formula."
            )
        condition_set = [item["conditions"] for item in kept]
        if len(set(condition_set)) != len(condition_set):
            return (
                "Error: several_kept needs different conditions for the same formula. "
                "Use one_kept when only one criterion applies."
            )
        return {"kind": "several_kept", "kept": kept}
    return "Error: outcome.kind must be one_kept, several_kept, or rejected."


def perform_resolve_conflict(
    kg: GraphBuilder,
    history: NodeHistoryLog,
    *,
    node: str,
    quotes: Any,
    outcome: Any,
    reason: str,
    field: str = "",
) -> str:
    tool = "resolve_conflict"
    node = str(node or "").strip()
    why = str(reason or "").strip()
    if not why:
        return _fail(history, tool, node, "Error: reason must be non-empty.")
    missing = _require_node(kg, node, tool, history)
    if missing:
        return _fail(history, tool, node, missing)
    parsed = _normalize_quotes(quotes, minimum=2)
    if isinstance(parsed, str):
        return _fail(history, tool, node, parsed)
    decision = _normalize_outcome(outcome, len(parsed))
    if isinstance(decision, str):
        return _fail(history, tool, node, decision)
    if decision["kind"] == "rejected":
        return _reject(history, tool, node, "The proposal was rejected.")
    mismatch = _check_in_text(kg, parsed, node=node)
    if mismatch:
        return _fail(history, tool, node, mismatch)
    kind = _kind(kg, node)
    chosen = _field_name(kind, field)
    if not chosen:
        return _fail(history, tool, node, "Error: field must be description, formula, or text.")
    extra_description: str | None = None
    if decision["kind"] == "one_kept":
        kept = [parsed[decision["quote_index"]]]
        value = str(decision["criterion"])
    else:
        kept = [parsed[item["quote_index"]] for item in decision["kept"]]
        shared = str(decision["kept"][0]["criterion"])
        stated = "; ".join(
            f"{item['criterion']} when {item['conditions']}" for item in decision["kept"]
        )
        if chosen == "formula":
            value = shared
            extra_description = stated
        else:
            value = stated
    sources = _section_ids(kept)
    same_value = _field_value(kg, node, chosen) == value and _source_set(kg, node) == set(sources)
    if extra_description is not None:
        same_value = same_value and _field_value(kg, node, "description") == extra_description
    if same_value:
        return _noop(history, tool, node, "The node already has this criterion and these sources.")
    credit_sources = _integrating_sources(set(coerce_sources(kg.G.nodes[node].get("sources"))), parsed)
    body = {
        "type": "source_conflict_resolved",
        "tool": tool,
        "node": node,
        "quotes": parsed,
        "source_versions": source_versions_for(parsed),
        "outcome": decision,
        "reason": why,
    }
    preview_error = _preview(history, body)
    if preview_error:
        return preview_error
    previous_value = _field_value(kg, node, chosen)
    previous_sources = coerce_sources(kg.G.nodes[node].get("sources"))
    previous_description = (
        _field_value(kg, node, "description") if extra_description is not None else None
    )
    message = _apply(
        kg,
        node,
        field=chosen,
        value=value,
        sources=sources,
        quotes=kept,
        replace_quotes=True,
        description=extra_description,
    )
    if _failed(message):
        return _fail(history, tool, node, message)

    def undo() -> None:
        _apply(
            kg,
            node,
            field=chosen,
            value=previous_value,
            sources=previous_sources,
            quotes=[],
            replace_quotes=False,
            description=previous_description,
        )

    captured: list[dict[str, Any]] = []
    recorded = _record(
        history,
        body,
        [
            _node_op(
                op="edited",
                node=node,
                thoughts="Updated the criterion.",
                quotes=kept,
                sources=sources,
                tool=tool,
                details={"field": chosen},
            )
        ],
        undo,
        credit_sources=credit_sources,
        captured=captured,
    )
    if recorded is None and captured:
        from graph_building.section_ledger import note_resolved_conflict

        pointer_error = note_resolved_conflict(history.run_path, captured[0])
        if pointer_error:
            return f"{message}\n{pointer_error}"
    return recorded or message


def _with_conditions(criterion: str, conditions: str, field: str) -> str:
    if conditions and field in {"description", "text"}:
        return f"{criterion} when {conditions}"
    return criterion


def _parse_parts(raw: Any, *, kind: str, field: str) -> list[dict[str, str]] | str:
    raw = _jsonish(raw)
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list) or len(raw) < 2:
        return "Error: parts must list at least two nodes."
    parts: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            return "Error: each part must be an object."
        name = str(item.get("node_id") or "").strip()
        display = normalize_display_name(str(item.get("Name") or ""))
        criterion = str(item.get("criterion") or "").strip()
        conditions = str(item.get("conditions") or "").strip()
        part_field = _field_name(kind, str(item.get("field") or field))
        if not NODE_NAME_RE.match(name):
            return (
                f"Error: node name {name!r} must be snake_case "
                "(letters, digits, underscores; start with a letter)."
            )
        if not display:
            return "Error: Name is required on each split node."
        if not criterion:
            return "Error: each split node needs a criterion."
        if not part_field:
            return "Error: field must be description, formula, or text."
        if name in seen:
            return "Error: split node names must be unique."
        seen.add(name)
        parts.append(
            {
                "node_name": name,
                "Name": display,
                "criterion": criterion,
                "conditions": conditions,
                "field": part_field,
                "shown": _with_conditions(criterion, conditions, part_field),
            }
        )
    return parts


def _ecg_type(value: Any) -> type:
    if isinstance(value, type):
        return value
    return {"float": float, "int": int, "str": str, "bool": bool}.get(str(value or "").strip(), float)


def _create_child(
    kg: GraphBuilder,
    parent: str,
    part: dict[str, str],
    sources: list[str],
    quotes: list[dict[str, Any]],
) -> str:
    kind = _kind(kg, parent)
    name = part["node_name"]
    display = part["Name"]
    field = part["field"]
    shown = part["shown"]
    criterion = part["criterion"]
    parent_data = kg.G.nodes[parent]
    if kind == "Diagnosis":
        return kg.define_diagnosis_node(name, shown, sources, quote=quotes, Name=display)
    if kind == "Qualifier":
        activation = str(parent_data.get("activation") or "always")
        text = shown if field == "text" else criterion
        description = shown
        return kg.define_qualifier_node(
            name,
            text,
            sources,
            activation,
            quote=quotes,
            description=description,
            Name=display,
            effect=parent_data.get("effect"),
            condition=parent_data.get("condition"),
            targets=parent_data.get("targets"),
        )
    if kind == "Rule":
        formula = criterion if field == "formula" else str(parent_data.get("formula") or "")
        if not str(formula).strip():
            return "Error: Rule split needs a formula on the original node or as the criterion."
        description = shown if field != "formula" else (
            f"{criterion} when {part['conditions']}" if part["conditions"] else str(parent_data.get("description") or criterion)
        )
        return kg.define_rule_node(name, formula, description, sources, quote=quotes, Name=display)
    if kind == "ECG":
        formula = criterion if field == "formula" else str(parent_data.get("formula") or "")
        if not str(formula).strip():
            return "Error: ECG split needs a formula on the original node or as the criterion."
        description = shown if field == "description" else str(parent_data.get("description") or criterion)
        return kg.define_ecg_node(
            name,
            _ecg_type(parent_data.get("datatype")),
            formula,
            description,
            sources,
            quote=quotes,
            Name=display,
        )
    if kind == "Patient":
        formula = criterion if field == "formula" else str(parent_data.get("formula") or "")
        description = shown if field == "description" else str(parent_data.get("description") or criterion)
        datatype = str(parent_data.get("datatype") or "string")
        subject_key = "" if str(formula).strip() else name
        return kg.define_patient_node(
            name,
            datatype,
            description,
            sources,
            quote=quotes,
            subject_key=subject_key,
            Name=display,
            formula=formula,
            allowed_values=parent_data.get("allowed_values"),
        )
    return f"Error: cannot split a {kind or 'unknown'} node."


def _child_link(kind: str) -> str | None:
    """Edge from each new node back to the original, or None when no pair is legal.

    derived_from is only legal between two ECG nodes or two Patient nodes.
    Rule to Rule uses triggers. Qualifier to Qualifier uses qualifies.
    Diagnosis to Diagnosis uses subtype_of. The new node is the more specific one.
    """
    if kind in {"ECG", "Patient"}:
        return "derived_from"
    if kind == "Rule":
        return "triggers"
    if kind == "Qualifier":
        return "qualifies"
    if kind == "Diagnosis":
        return "subtype_of"
    return None


def _split_matches(kg: GraphBuilder, parent: str, parts: list[dict[str, str]]) -> bool:
    relationship = _child_link(_kind(kg, parent))
    for part in parts:
        if not kg.G.has_node(part["node_name"]):
            return False
        if _field_value(kg, part["node_name"], part["field"]) != part["shown"]:
            return False
        if relationship is None:
            continue
        edge = kg.G.get_edge_data(part["node_name"], parent) or {}
        if edge.get("relationship") != relationship:
            return False
    return True


def perform_split_node(
    kg: GraphBuilder,
    history: NodeHistoryLog,
    *,
    node: str,
    parts: Any,
    quote: Any,
    field: str = "",
) -> str:
    tool = "split_node"
    node = str(node or "").strip()
    missing = _require_node(kg, node, tool, history)
    if missing:
        return _fail(history, tool, node, missing)
    chosen = _field_name(_kind(kg, node), field)
    if not chosen:
        return _fail(history, tool, node, "Error: field must be description, formula, or text.")
    parsed_parts = _parse_parts(parts, kind=_kind(kg, node), field=chosen)
    if isinstance(parsed_parts, str):
        return _fail(history, tool, node, parsed_parts)
    if any(part["node_name"] == node for part in parsed_parts):
        return _fail(history, tool, node, "Error: a split node must be a new id.")
    if chosen == "formula":
        from graph_building.kb_checks import guard_inferred_branches

        for part in parsed_parts:
            branch_error = guard_inferred_branches(kg, node, str(part.get("criterion") or ""), {})
            if branch_error:
                from graph_building.kb_checks import _STALE_VIA_PROPOSE

                if str(branch_error).startswith("inferred_branches is stale"):
                    branch_error = _STALE_VIA_PROPOSE
                return _fail(history, tool, node, f"Error: {branch_error}")
    parsed_quotes = _normalize_quotes(quote, minimum=1)
    if isinstance(parsed_quotes, str):
        return _fail(history, tool, node, parsed_quotes)
    mismatch = _check_in_text(kg, parsed_quotes, node=node)
    if mismatch:
        return _fail(history, tool, node, mismatch)
    names = [part["node_name"] for part in parsed_parts]
    existing = [part for part in parsed_parts if kg.G.has_node(part["node_name"])]
    if existing and len(existing) != len(parsed_parts):
        return _fail(history, tool, node, "Error: some split nodes already exist.")
    if len(existing) == len(parsed_parts):
        if _split_matches(kg, node, parsed_parts):
            return _noop(history, tool, node, "The split nodes already exist.")
        return _fail(history, tool, node, "Error: existing nodes do not match this split.")
    sources = _section_ids(parsed_quotes)
    relationship = _child_link(_kind(kg, node))
    body = {
        "type": "split",
        "tool": tool,
        "node": node,
        "new_nodes": names,
        "quotes": parsed_quotes,
        "source_versions": source_versions_for(parsed_quotes),
    }
    preview_error = _preview(history, body)
    if preview_error:
        return preview_error
    child_quotes = parsed_quotes
    created: list[str] = []
    for part in parsed_parts:
        message = _create_child(kg, node, part, sources, child_quotes)
        if _failed(message):
            for name in reversed(created):
                if kg.G.has_node(name):
                    kg.delete_node(name)
            return _fail(history, tool, node, message)
        created.append(part["node_name"])
        if relationship:
            edge_message = kg.add_or_update_edge(part["node_name"], node, relationship, sources)
            if _failed(edge_message):
                for name in reversed(created):
                    if kg.G.has_node(name):
                        kg.delete_node(name)
                return _fail(history, tool, node, edge_message)
    operations: list[dict[str, Any]] = []
    for part in parsed_parts:
        operations.append(
            _node_op(
                op="created",
                node=part["node_name"],
                thoughts="Split this node.",
                quotes=parsed_quotes,
                sources=sources,
                tool=tool,
                details={"from": node},
            )
        )
        if relationship:
            operations.append(
                {
                    "op": "created",
                    "target": "edge",
                    "node": part["node_name"],
                    "thoughts": "Split this node.",
                    "quotes": child_quotes,
                    "sources": sources,
                    "tool": tool,
                    "details": {"to": node, "relationship": relationship},
                    "edge": {"from": part["node_name"], "to": node, "relationship": relationship},
                }
            )

    def undo() -> None:
        for name in reversed(created):
            if kg.G.has_node(name):
                kg.delete_node(name)

    recorded = _record(history, body, operations, undo)
    if recorded:
        return recorded
    return f"Split '{node}' into {', '.join(names)}."


def perform_add_citation(
    kg: GraphBuilder,
    history: NodeHistoryLog,
    *,
    node: str,
    quote: Any,
) -> str:
    tool = "add_citation"
    node = str(node or "").strip()
    missing = _require_node(kg, node, tool, history)
    if missing:
        return _fail(history, tool, node, missing)
    parsed = _normalize_quotes(quote, minimum=1)
    if isinstance(parsed, str):
        return _fail(history, tool, node, parsed)
    mismatch = _check_in_text(kg, parsed, node=node)
    if mismatch:
        return _fail(history, tool, node, mismatch)
    current = coerce_sources(kg.G.nodes[node].get("sources"))
    new_ids = [item["section_id"] for item in parsed]
    if set(new_ids) <= set(current):
        return _noop(history, tool, node, "Those sections are already cited on the node.")
    sources = union_sources(current, new_ids)
    body = {
        "type": "citation_added",
        "tool": tool,
        "node": node,
        "quotes": parsed,
        "source_versions": source_versions_for(parsed),
    }
    preview_error = _preview(history, body)
    if preview_error:
        return preview_error
    message = _apply(
        kg,
        node,
        field=None,
        value=None,
        sources=sources,
        quotes=parsed,
        replace_quotes=False,
    )
    if _failed(message):
        return _fail(history, tool, node, message)

    def undo() -> None:
        _apply(kg, node, field=None, value=None, sources=current, quotes=[], replace_quotes=False)

    recorded = _record(
        history,
        body,
        [
            _node_op(
                op="edited",
                node=node,
                thoughts="Added a citation without changing the criterion.",
                quotes=parsed,
                sources=new_ids,
                tool=tool,
                details={"sources_only": True},
            )
        ],
        undo,
    )
    return recorded or message


def perform_refine_criterion(
    kg: GraphBuilder,
    history: NodeHistoryLog,
    *,
    node: str,
    field: str,
    old: str,
    new: str,
    quote: Any,
) -> str:
    tool = "refine_criterion"
    node = str(node or "").strip()
    missing = _require_node(kg, node, tool, history)
    if missing:
        return _fail(history, tool, node, missing)
    chosen = _field_name(_kind(kg, node), field)
    if not chosen or not str(field or "").strip():
        return _fail(history, tool, node, "Error: field must be description, formula, or text.")
    updated = str(new or "").strip()
    if not updated:
        return _fail(history, tool, node, "Error: new must be non-empty.")
    current = _field_value(kg, node, chosen)
    previous = str(old or "").strip() or current
    if current == updated:
        return _noop(history, tool, node, "The criterion already has the new value.")
    if current != previous:
        return _fail(history, tool, node, "Error: the current value does not match old.")
    if chosen == "formula":
        from graph_building.kb_checks import guard_inferred_branches

        branch_error = guard_inferred_branches(kg, node, updated, {})
        if branch_error:
            from graph_building.kb_checks import _STALE_VIA_PROPOSE

            if str(branch_error).startswith("inferred_branches is stale"):
                branch_error = _STALE_VIA_PROPOSE
            return _fail(history, tool, node, f"Error: {branch_error}")
    parsed = _normalize_quotes(quote, minimum=1)
    if isinstance(parsed, str):
        return _fail(history, tool, node, parsed)
    mismatch = _check_in_text(kg, parsed, node=node)
    if mismatch:
        return _fail(history, tool, node, mismatch)
    previous_sources = coerce_sources(kg.G.nodes[node].get("sources"))
    sources = union_sources(previous_sources, _section_ids(parsed))
    body = {
        "type": "criterion_refined",
        "tool": tool,
        "node": node,
        "field": chosen,
        "old": previous.strip(),
        "new": updated.strip(),
        "quotes": parsed,
        "source_versions": source_versions_for(parsed),
    }
    preview_error = _preview(history, body)
    if preview_error:
        return preview_error
    message = _apply(
        kg,
        node,
        field=chosen,
        value=updated.strip(),
        sources=sources,
        quotes=parsed,
        replace_quotes=False,
    )
    if _failed(message):
        return _fail(history, tool, node, message)

    def undo() -> None:
        _apply(
            kg,
            node,
            field=chosen,
            value=previous.strip(),
            sources=previous_sources,
            quotes=[],
            replace_quotes=False,
        )

    recorded = _record(
        history,
        body,
        [
            _node_op(
                op="edited",
                node=node,
                thoughts="Refined the criterion.",
                quotes=parsed,
                sources=_section_ids(parsed),
                tool=tool,
                details={"field": chosen},
            )
        ],
        undo,
    )
    return recorded or message


def _replace_section(sources: list[str], old_id: str, new_id: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for source_id in sources:
        chosen = new_id if source_id == old_id else source_id
        if chosen not in seen:
            seen.add(chosen)
            out.append(chosen)
    if new_id not in seen:
        out.append(new_id)
    return out


def perform_supersede_edition(
    kg: GraphBuilder,
    history: NodeHistoryLog,
    *,
    node: str,
    old_quote: Any,
    new_quote: Any,
    wording: str,
) -> str:
    tool = "supersede_edition"
    node = str(node or "").strip()
    missing = _require_node(kg, node, tool, history)
    if missing:
        return _fail(history, tool, node, missing)
    old = _normalize_quote(old_quote)
    if isinstance(old, str):
        return _fail(history, tool, node, old)
    new = _normalize_quote(new_quote)
    if isinstance(new, str):
        return _fail(history, tool, node, new)
    mode = str(wording or "").strip()
    if mode not in {"unchanged", "reworded"}:
        return _fail(history, tool, node, "Error: wording must be unchanged or reworded.")
    if mode == "unchanged" and old["text"] != new["text"]:
        return _fail(history, tool, node, "Error: unchanged edition requires the same quote text.")
    if mode == "reworded" and old["text"] == new["text"]:
        return _fail(history, tool, node, "Error: reworded edition requires a different quote text.")
    mismatch = _check_in_text(kg, [old, new], node=node)
    if mismatch:
        return _fail(history, tool, node, mismatch)
    current = coerce_sources(kg.G.nodes[node].get("sources"))
    old_id = old["section_id"]
    new_id = new["section_id"]
    if old_id not in current and new_id in current:
        return _noop(history, tool, node, "The quote is already on the new source version.")
    if old_id not in current:
        return _fail(history, tool, node, "Error: the old section is not cited on the node.")
    sources = _replace_section(current, old_id, new_id)
    if sources == list(current):
        return _noop(
            history,
            tool,
            node,
            "No change. The citation already points at this source version.",
        )
    quotes = [old, new]
    body = {
        "type": "edition_superseded",
        "tool": tool,
        "node": node,
        "wording": mode,
        "quotes": quotes,
        "source_versions": source_versions_for(quotes),
    }
    preview_error = _preview(history, body)
    if preview_error:
        return preview_error
    message = _apply(
        kg,
        node,
        field=None,
        value=None,
        sources=sources,
        quotes=[new],
        replace_quotes=False,
    )
    if _failed(message):
        return _fail(history, tool, node, message)
    if kg.persist_quotes:
        existing = kg.G.nodes[node].get("quote")
        if is_span_payload(existing):
            kept_spans = [span for span in spans_from(existing) if span.get("section_id") != old_id]
            with kg._mutating():
                kg.G.nodes[node]["quote"] = union_spans(kept_spans, [new])
        else:
            with kg._mutating():
                kg.G.nodes[node]["quote"] = [dict(new)]

    def undo() -> None:
        _apply(kg, node, field=None, value=None, sources=current, quotes=[], replace_quotes=False)

    recorded = _record(
        history,
        body,
        [
            _node_op(
                op="edited",
                node=node,
                thoughts="Moved the quote to a newer source version.",
                quotes=[new],
                sources=[new_id],
                tool=tool,
                details={"wording": mode, "from": old_id},
            )
        ],
        undo,
    )
    return recorded or message


def perform_apply_global_rule(
    kg: GraphBuilder,
    history: NodeHistoryLog,
    *,
    node: str,
    rule_id: str,
    field: str,
    old: str,
    new: str,
    quote: Any,
) -> str:
    tool = "apply_global_rule"
    node = str(node or "").strip()
    rule = str(rule_id or "").strip()
    if not rule:
        return _fail(history, tool, node, "Error: rule_id is required.")
    missing = _require_node(kg, node, tool, history)
    if missing:
        return _fail(history, tool, node, missing)
    chosen = _field_name(_kind(kg, node), field)
    if not chosen or not str(field or "").strip():
        return _fail(history, tool, node, "Error: field must be description, formula, or text.")
    updated = str(new or "").strip()
    if not updated:
        return _fail(history, tool, node, "Error: new must be non-empty.")
    unknown = require_known_rule(history.run_path, rule)
    if unknown:
        return _fail(history, tool, node, unknown)
    current = _field_value(kg, node, chosen)
    previous = str(old or "").strip() or current
    if current == updated:
        return _noop(history, tool, node, "The node already has the value from this rule.")
    if current != previous:
        return _fail(history, tool, node, "Error: the current value does not match old.")
    parsed = _normalize_quotes(quote, minimum=1)
    if isinstance(parsed, str):
        return _fail(history, tool, node, parsed)
    mismatch = _check_in_text(kg, parsed, node=node)
    if mismatch:
        return _fail(history, tool, node, mismatch)
    previous_sources = coerce_sources(kg.G.nodes[node].get("sources"))
    sources = union_sources(previous_sources, _section_ids(parsed))
    body = {
        "type": "global_rule_applied",
        "tool": tool,
        "node": node,
        "rule_id": rule,
        "field": chosen,
        "old": previous,
        "new": updated,
        "quotes": parsed,
        "source_versions": source_versions_for(parsed),
    }
    preview_error = _preview(history, body)
    if preview_error:
        return preview_error
    message = _apply(
        kg,
        node,
        field=chosen,
        value=updated,
        sources=sources,
        quotes=parsed,
        replace_quotes=False,
    )
    if _failed(message):
        return _fail(history, tool, node, message)

    def undo() -> None:
        _apply(
            kg,
            node,
            field=chosen,
            value=previous,
            sources=previous_sources,
            quotes=[],
            replace_quotes=False,
        )

    recorded = _record(
        history,
        body,
        [
            _node_op(
                op="edited",
                node=node,
                thoughts="Applied a global rule.",
                quotes=parsed,
                sources=_section_ids(parsed),
                tool=tool,
                details={"rule_id": rule, "field": chosen},
            )
        ],
        undo,
    )
    if recorded:
        return recorded
    status_error = mark_rule_applied(history.run_path, rule)
    if status_error:
        return status_error
    return message


def perform_link_cross_reference(
    kg: GraphBuilder,
    history: NodeHistoryLog,
    *,
    from_node: str,
    to_node: str,
    relationship: str,
    from_section: Any,
    to_section: Any,
) -> str:
    tool = "link_cross_reference"
    origin = str(from_node or "").strip()
    dest = str(to_node or "").strip()
    relation = str(relationship or "").strip()
    target = f"{origin}->{dest}"
    if not origin or not dest:
        return _fail(history, tool, target, "Error: from and to are required.")
    if relation not in CANONICAL_RELATIONSHIPS:
        return _fail(
            history,
            tool,
            target,
            f"Error: relationship must be one of {sorted(CANONICAL_RELATIONSHIPS)}, got {relation!r}.",
        )
    for name in (origin, dest):
        missing = _require_node(kg, name, tool, history)
        if missing:
            return _fail(history, tool, target, missing)
    left = _normalize_quote(from_section)
    if isinstance(left, str):
        return _fail(history, tool, target, left)
    right = _normalize_quote(to_section)
    if isinstance(right, str):
        return _fail(history, tool, target, right)
    quotes = [left, right]
    mismatch = _check_in_text(kg, quotes, node=origin)
    if mismatch:
        return _fail(history, tool, target, mismatch)
    existing = kg.G.get_edge_data(origin, dest) if kg.G.has_edge(origin, dest) else None
    if existing and str(existing.get("relationship") or "") == relation:
        return _noop(history, tool, target, "That cross-reference edge already exists.")
    sources = _section_ids(quotes)
    body = {
        "type": "edge_from_cross_reference",
        "tool": tool,
        "node": origin,
        "edge": {"from": origin, "to": dest, "relationship": relation},
        "quotes": quotes,
        "source_versions": source_versions_for(quotes),
    }
    preview_error = _preview(history, body)
    if preview_error:
        return preview_error
    message = kg.add_or_update_edge(origin, dest, relation, sources)
    if _failed(message):
        return _fail(history, tool, target, message)
    op_name = "edited" if existing else "created"

    def undo() -> None:
        if existing:
            kg.add_or_update_edge(
                origin,
                dest,
                str(existing.get("relationship") or relation),
                coerce_sources(existing.get("sources")),
            )
        elif kg.G.has_edge(origin, dest):
            with kg._mutating():
                kg.G.remove_edge(origin, dest)

    recorded = _record(
        history,
        body,
        [
            {
                "op": op_name,
                "target": "edge",
                "node": origin,
                "thoughts": "Added an edge from a cross-reference.",
                "quotes": list(quotes),
                "sources": sources,
                "tool": tool,
                "details": {"to": dest, "relationship": relation},
                "edge": {"from": origin, "to": dest, "relationship": relation},
            }
        ],
        undo,
    )
    return recorded or message


def perform_merge(
    kg: GraphBuilder,
    history: NodeHistoryLog,
    *,
    node1: str,
    node2: str,
    new_node_name: str,
    new_description: str,
    thoughts: str,
    quote: Any,
    sources: Any = None,
    Name: str = "",
) -> str:
    tool = "merge_nodes"
    node1 = str(node1 or "").strip()
    node2 = str(node2 or "").strip()
    new_node_name = str(new_node_name or "").strip()
    note = str(thoughts or "").strip()
    target = new_node_name or node1
    if not note:
        return _fail(history, tool, target, "Error: thoughts must be non-empty (how this write used the cited sections).")
    if kg.is_builtin_node(node1) or kg.is_builtin_node(node2):
        return _fail(history, tool, target, "Error: cannot merge builtin ECG feature nodes.")
    supplied = _merge_quotes(quote)
    if isinstance(supplied, str):
        return _fail(history, tool, target, supplied)
    mismatch = _check_in_text(kg, supplied, node=target)
    if mismatch:
        return _fail(history, tool, target, mismatch)
    quotes = _dedupe_quotes(supplied + _historical_quotes(kg, history, node1, node2))
    removed = []
    if node1 != new_node_name:
        removed.append(node1)
    if node2 != new_node_name and node2 not in removed:
        removed.append(node2)
    if not removed:
        return _fail(history, tool, target, "Error: merge needs a node to remove.")
    body = {
        "type": "merged",
        "tool": tool,
        "node": new_node_name,
        "removed_nodes": removed,
        "quotes": quotes,
        "source_versions": source_versions_for(quotes),
    }
    preview_error = _preview(history, body)
    if preview_error:
        return preview_error
    message = kg.merge_nodes(node1, node2, new_node_name, new_description, Name=Name)
    if _failed(message):
        return _fail(history, tool, target, message)
    if not kg.G.has_node(new_node_name):
        return _fail(history, tool, target, "Error: merge did not leave the surviving node.")
    extra_ids = _section_ids(supplied)
    if sources is not None:
        extra_ids = union_sources(extra_ids, sources)
    with kg._mutating():
        survivor = kg.G.nodes[new_node_name]
        survivor["sources"] = union_sources(survivor.get("sources"), extra_ids)
        if kg.persist_quotes:
            survivor["quote"] = union_spans(spans_from(survivor.get("quote")), quotes)
    final_sources = coerce_sources(survivor.get("sources"))
    existed = new_node_name in {node1, node2}
    operations = [
        _node_op(
            op="deleted",
            node=removed_id,
            thoughts="Deleted this node.",
            quotes={},
            sources=[],
            tool=tool,
            details={},
        )
        for removed_id in removed
    ]
    operations.append(
        _node_op(
            op="edited" if existed else "created",
            node=new_node_name,
            thoughts=note,
            quotes=quotes,
            sources=final_sources,
            tool=tool,
            details={"from": [node1, node2]},
        )
    )
    try:
        history.record_entry(body, operations)
    except HistorySchemaError as exc:
        return _fail(history, tool, new_node_name, f"Error: {exc}")
    return message


def perform_delete(kg: GraphBuilder, history: NodeHistoryLog, name: str) -> str:
    tool = "delete_node"
    name = str(name or "").strip()
    if not name or not kg.G.has_node(name):
        missing = _require_node(kg, name, tool, history) if name else "Error: node is required."
        return _fail(history, tool, name, missing or f"Error: Node '{name}' does not exist in the graph.")
    if kg.is_builtin_node(name):
        return _fail(
            history,
            tool,
            name,
            f"Error: '{name}' is a builtin ECG feature. Keep it even if unused.",
        )
    incidents: list[tuple[str, str, str]] = []
    for pred, _, data in kg.G.in_edges(name, data=True):
        incidents.append((str(pred), name, str(data.get("relationship") or data.get("relation") or "")))
    for _, succ, data in kg.G.out_edges(name, data=True):
        incidents.append((name, str(succ), str(data.get("relationship") or data.get("relation") or "")))
    message = kg.delete_node(name)
    if _failed(message):
        return _fail(history, tool, name, message)
    for origin, dest, relation in incidents:
        history.append(
            op="deleted",
            node=name,
            target="edge",
            edge={"from": origin, "to": dest, "relationship": relation},
            thoughts="Deleted this edge.",
            quotes={},
            sources=[],
            tool=tool,
            details={"from": origin, "to": dest, "relationship": relation},
        )
    history.append(
        op="deleted",
        node=name,
        target="node",
        thoughts="Deleted this node.",
        quotes={},
        sources=[],
        tool=tool,
        details={},
    )
    return message


def read_history_text(
    history: NodeHistoryLog,
    target: str,
    *,
    edge_to: str = "",
    include_operations: Any = False,
) -> str:
    try:
        payload = history.read_for_tool(
            target,
            edge_to=edge_to,
            include_operations=include_operations,
        )
    except ValueError as exc:
        return f"Error: {exc}"
    return json.dumps(payload, ensure_ascii=False)
