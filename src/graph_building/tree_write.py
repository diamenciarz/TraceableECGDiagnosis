"""One draft per lead, keyed by node_id, committed only when every check passes.

propose_tree patches the draft then tries to commit it. A failed commit keeps
the draft and lists the problems. view_draft / remove_from_draft / discard_draft
inspect or edit that map. The live graph changes only when the checks pass, in
one RunState transaction.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from graph_building.GraphBuilder import (
    CANONICAL_RELATIONSHIPS,
    DISPLAY_NAME_ATTR,
    NODE_NAME_RE,
    PATIENT_FORMULA_TYPES,
    QUALIFIER_ACTIVATIONS,
    QUALIFIER_LINK_TARGETS,
    RULE_FORMULA_TYPES,
    GraphBuilder,
    formula_variable_names,
    normalize_display_name,
    subtype_of_reason,
)
from kb.qualifier_fields import (
    ALLOWED_CONDITION,
    ALLOWED_EFFECT_OBJECT,
    ALLOWED_TRIGGER_SOURCES,
    field_error,
    hydrate_qualifier,
    infer_activation,
    parse_condition,
    parse_effect,
    parse_targets,
    qualifier_needs_trigger,
    qualifier_trigger_reason,
    qualifies_targets,
)
from graph_building.batch_args import coerce_item_list, coerce_name_list, payload_node_id
from graph_building.dependency_cycles import find_dependency_cycle
from graph_building.content_overlap import overlap_lines_for_written
from graph_building.formula_overlap import format_formula_first_hint, formula_overlap
from graph_building.paths import PENDING_TREE_FILENAME
from graph_building.run_state import (
    PENDING_TREE_SCHEMA,
    PENDING_TREE_STORE,
    get_run_state,
    run_transaction,
    thaw,
)
from graph_building.sources import coerce_sources, union_sources
from kb.quote_spans import spans_from, union_spans
from kb.patient_datatypes import (
    ALLOWED_VALUES_ATTR,
    allowed_values_error,
    patient_datatypes_phrase,
)

_SCHEMA = 3
_RELATIONSHIP_TEXT = "derived_from, triggers, results_in, qualifies, subtype_of"
_ECG_TYPES = {"float": float, "int": int, "str": str, "bool": bool}
_FORMULA_REL = {"ECG": "derived_from", "Patient": "derived_from", "Rule": "triggers"}
_NO_RUN = "Error: the draft is stored on this run. This call has no run directory."
_LIST_KEYS = ("incoming", "outgoing", "remove_edges", "findings", "targets")
_SKIP_MERGE = {"node_id", "new_node_id"}


def _mark(path: str, message: str) -> str:
    text = str(message or "").strip()
    return f"{path} {text}" if text else str(path)


def propose_tree(
    kg: GraphBuilder,
    history: Any,
    run_path: Any,
    nodes: Any,
    *,
    thoughts: str = "",
    extra_problems: list[str] | None = None,
) -> str:
    items = coerce_item_list(nodes, empty_error="Error: pass at least one node.")
    if isinstance(items, str):
        return items
    if run_path is None:
        return _NO_RUN
    call_thoughts = str(thoughts or "").strip()
    extra = [str(item) for item in (extra_problems or []) if str(item).strip()]
    with run_transaction(run_path, "propose_tree") as tx:
        with kg._lock:
            collapsed, collapse_problems = _collapse_call(items)
            collapsed = _items_with_thoughts(collapsed, call_thoughts)
            store = _load_store(run_path)
            patched, patch_problems = _patch_draft(kg, store["draft"], collapsed)
            return _commit(
                kg,
                history,
                run_path,
                patched,
                tool="propose_tree",
                extra_problems=extra + collapse_problems + patch_problems,
                call_thoughts=call_thoughts,
                tx=tx,
            )


def view_draft(kg: GraphBuilder, run_path: Any) -> str:
    if run_path is None:
        return _NO_RUN
    with run_transaction(run_path, "view_draft"):
        with kg._lock:
            store = _load_store(run_path)
            draft = store["draft"]
            if not draft:
                return "Draft is empty."
            problems, _written = _evaluate(kg, list(draft.values()))
            unique = _unique(problems)
            _save_store(run_path, {"draft": draft, "problems": unique})
            lines = [_status_text(draft, unique, kg, written=_written) or "Draft is empty."]
            for name, item in draft.items():
                where = "draft-only" if not kg.G.has_node(name) else "on the graph"
                kind = str(item.get("type") or "")
                if not kind and kg.G.has_node(name):
                    kind = str(kg.G.nodes[name].get("type") or "")
                action = str(item.get("action") or "")
                header = " ".join(part for part in (name, f"[{kind}]" if kind else "", action, where) if part)
                lines.append(header)
                for key in (
                    "Name",
                    "description",
                    "datatype",
                    "formula",
                    "subject_key",
                    "text",
                    "activation",
                    "targets",
                    "effect",
                    "condition",
                    "thoughts",
                ):
                    if key in item and not _field_missing(item, key):
                        lines.append(f"  {key}: {item[key]}")
                for key in _LIST_KEYS:
                    if item.get(key):
                        lines.append(f"  {key}: {json.dumps(item[key], ensure_ascii=False)}")
            if unique:
                lines.append("Problems:")
                lines.extend(f"  {line}" for line in unique)
            return "\n".join(lines)


def remove_from_draft(
    kg: GraphBuilder,
    history: Any,
    run_path: Any,
    node_ids: Any,
    *,
    extra_problems: list[str] | None = None,
) -> str:
    if run_path is None:
        return _NO_RUN
    names = coerce_name_list(node_ids)
    if isinstance(names, str):
        return names
    extra = [str(item) for item in (extra_problems or []) if str(item).strip()]
    with run_transaction(run_path, "remove_from_draft") as tx:
        with kg._lock:
            store = _load_store(run_path)
            draft = {key: dict(value) for key, value in store["draft"].items()}
            missing = [name for name in names if name not in draft]
            if missing:
                available = ", ".join(draft) or "(none)"
                closest = _closest_text(kg.G, missing[0], list(draft))
                return (
                    f"Error: {missing[0]!r} is not in the draft. "
                    f"Draft nodes: {available}. Closest: {closest}."
                )
            dropped = set(names)
            for name in names:
                draft.pop(name, None)
            for item in draft.values():
                _strip_dropped_ends(item, dropped)
            removed = ", ".join(names)
            if not draft:
                _save_store(run_path, {"draft": {}, "problems": []})
                return f"Removed {removed} from the draft. Draft is empty."
            result = _commit(
                kg,
                history,
                run_path,
                draft,
                tool="remove_from_draft",
                extra_problems=extra,
                tx=tx,
            )
            if result.startswith("Nothing written"):
                return f"Removed {removed} from the draft.\n{result}"
            return f"Removed {removed} from the draft.\n{result}"


def discard_draft(kg: GraphBuilder, run_path: Any) -> str:
    if run_path is None:
        return _NO_RUN
    with run_transaction(run_path, "discard_draft"):
        with kg._lock:
            store = _load_store(run_path)
            count = len(store["draft"])
            _save_store(run_path, {"draft": {}, "problems": []})
            if count == 0:
                return "Draft is empty."
            word = "node" if count == 1 else "nodes"
            return f"Discarded the draft ({count} {word})."


def show_subtree(kg: GraphBuilder, node_name: str) -> str:
    name = str(node_name or "").strip()
    if not kg.G.has_node(name):
        return (
            f"Error: node {name!r} does not exist. "
            f"Closest: {_closest_text(kg.G, name, [])}."
        )
    lines: list[str] = []
    _walk(kg.G, name, "", 0, [], lines)
    return "\n".join(lines)


def _commit(
    kg: GraphBuilder,
    history: Any,
    run_path: Any,
    draft: dict[str, dict[str, Any]],
    *,
    tool: str,
    extra_problems: list[str] | None = None,
    call_thoughts: str = "",
    tx: Any = None,
) -> str:
    """Caller holds kg._lock. draft is a map keyed by node_id."""
    items = list(draft.values())
    extra = [str(item) for item in (extra_problems or []) if str(item).strip()]
    problems, written, original_edges = _try_apply(
        kg, items, call_thoughts=call_thoughts, extra_problems=extra
    )
    unique = _unique(problems)
    if unique:
        _save_store(run_path, {"draft": draft, "problems": unique})
        return _failure(unique, draft, kg)
    _save_store(run_path, {"draft": {}, "problems": []})
    _record_deferred(run_path, items)
    citations = _citations_from_written(written)
    if tx is not None:
        tx.citations = citations
    _record(history, written, tool)
    return _success(written, original_edges, kg)


def _record_deferred(run_path: Any, items: list[dict[str, Any]]) -> None:
    """An explicit ``deferred`` field on a node creates one open task (no scan of free text)."""
    if run_path is None:
        return
    from graph_building.tasks import add_task_row

    for item in items:
        text = str(item.get("deferred") or "").strip()
        if text:
            node = str(payload_node_id(item) or "")
            add_task_row(Path(run_path), f"{node}: {text}", "Deferred on propose_tree.")


def _try_apply(
    kg: GraphBuilder,
    items: list[dict[str, Any]],
    *,
    call_thoughts: str = "",
    extra_problems: list[str] | None = None,
) -> tuple[list[str], list[dict[str, Any]], set[tuple[str, str, str]]]:
    prepared, problems, hard = _prepare(kg, items, call_thoughts=call_thoughts)
    if extra_problems:
        problems = [str(item) for item in extra_problems if str(item).strip()] + problems
    original = kg.G
    original_edges = _edge_keys(original)
    from graph_building.run_state import unfrozen_copy

    kg.G = unfrozen_copy(original)
    written: list[dict[str, Any]] = []
    try:
        written = _apply(kg, prepared, problems, hard, items)
        if not problems:
            loop = find_dependency_cycle(kg.G)
            if loop:
                problems.append(loop)
        if problems:
            kg.G = original
            written = []
    except Exception:
        kg.G = original
        raise
    return problems, written, original_edges


def _evaluate(
    kg: GraphBuilder,
    items: list[dict[str, Any]],
) -> tuple[list[str], list[dict[str, Any]]]:
    original = kg.G
    problems, written, _edges = _try_apply(kg, items)
    kg.G = original
    return _unique(problems), written


def _success(
    written: list[dict[str, Any]],
    original_edges: set[tuple[str, str, str]],
    kg: GraphBuilder,
) -> str:
    added = sum(1 for item in written if item["action"] == "add")
    modified = sum(1 for item in written if item["action"] == "modify")
    edges = len(_edge_keys(kg.G) - original_edges)
    node_word = "node" if added == 1 else "nodes"
    edge_word = "edge" if edges == 1 else "edges"
    names = [item["node_name"] for item in written]
    committed = f"{len(names)} {'node' if len(names) == 1 else 'nodes'}"
    listed = ", ".join(names)
    lines = [
        f"Wrote {added} {node_word}, modified {modified}, {edges} {edge_word}.",
        f"Draft: committed {committed} ({listed})." if listed else "Draft: committed.",
    ]
    for item in written:
        suffix = " (modified)" if item["action"] == "modify" else ""
        lines.append(f"OK {item['node_name']}{suffix}")
    lines.extend(_formula_first_hint_lines(kg, written))
    lines.extend(overlap_lines_for_written(kg, written))
    return "\n".join(lines)


def _draft_overlap_items(draft: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for name, row in draft.items():
        payload = dict(row)
        payload.setdefault("node_id", name)
        items.append(
            {
                "node_name": name,
                "raw": payload,
                "incoming": payload.get("incoming") or [],
                "outgoing": payload.get("outgoing") or [],
            }
        )
    return items


def _formula_first_hint_lines(kg: GraphBuilder, items: list[dict[str, Any]]) -> list[str]:
    graph = kg.G
    lines: list[str] = []
    seen: set[str] = set()
    for item in items:
        raw = item.get("raw") if isinstance(item.get("raw"), dict) else item
        if str(raw.get("type") or "").strip() != "Qualifier":
            continue
        qualifier_id = str(item.get("node_name") or raw.get("node_id") or "").strip()
        if not qualifier_id:
            continue
        for row in formula_overlap(graph, item):
            hint = format_formula_first_hint(qualifier_id, row)
            if hint in seen:
                continue
            seen.add(hint)
            lines.append(hint)
    return lines


def _citations_from_written(written: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for item in written:
        decision = "created" if item["action"] == "add" else "merged_into"
        raw = item.get("raw") or {}
        for fid in raw.get("findings") or []:
            finding_id = str(fid or "").strip()
            if not finding_id or finding_id in seen:
                continue
            seen.add(finding_id)
            rows.append((finding_id, item["node_name"], decision))
    return rows


def load_draft(run_path: Any) -> dict[str, dict[str, Any]]:
    if run_path is None:
        return {}
    return {key: dict(value) for key, value in _load_store(run_path)["draft"].items()}


def draft_finding_ids(run_path: Any) -> set[str]:
    ids: set[str] = set()
    for item in load_draft(run_path).values():
        for fid in item.get("findings") or []:
            text = str(fid or "").strip()
            if text:
                ids.add(text)
    return ids


def node_in_draft(run_path: Any, name: str) -> bool:
    return str(name or "").strip() in load_draft(run_path)


def draft_only_message(run_path: Any, name: str, kg: Any = None) -> str | None:
    node = str(name or "").strip()
    if not node:
        return None
    graph = getattr(kg, "G", None)
    if graph is not None and graph.has_node(node):
        return None
    if node not in load_draft(run_path):
        return None
    return (
        f"Error: '{node}' is in the draft, not on the graph. "
        "Commit the draft with propose_tree, or put this change on the draft node "
        "(propose_tree with action modify)."
    )


def draft_status_line(run_path: Any, graph: Any = None) -> str:
    if run_path is None:
        return ""
    store = _load_store(run_path)
    return _status_text(store["draft"], store.get("problems") or [], graph)


def draft_payload(run_path: Any, graph: Any = None) -> dict[str, Any]:
    """In-process viewer-safe draft from RunState. The app uses draft_from_payload."""
    if run_path is None:
        return {"nodes": [], "problems": [], "status": ""}
    return draft_from_payload(_load_store(run_path), graph)


def draft_from_payload(payload: Any, graph: Any = None) -> dict[str, Any]:
    """Viewer-safe draft from a pending_tree payload. No quote text. No RunState."""
    store = _draft_store_from_payload(payload)
    draft = store["draft"]
    problems = list(store.get("problems") or [])
    live = getattr(graph, "G", graph)
    nodes: list[dict[str, Any]] = []
    for name, item in draft.items():
        on_graph = bool(live is not None and hasattr(live, "has_node") and live.has_node(name))
        findings = [
            str(fid).strip()
            for fid in (item.get("findings") or [])
            if str(fid or "").strip()
        ]
        nodes.append(
            {
                "node_id": name,
                "action": str(item.get("action") or ""),
                "type": str(item.get("type") or ""),
                "Name": str(item.get("Name") or ""),
                "on_graph": on_graph,
                "findings": findings,
            }
        )
    return {
        "nodes": nodes,
        "problems": problems,
        "status": _status_text(draft, problems, graph),
    }


def _status_text(
    draft: dict[str, Any],
    problems: list[str],
    graph: Any,
    *,
    written: list[dict[str, Any]] | None = None,
) -> str:
    if not draft:
        return ""
    live = getattr(graph, "G", graph)
    only = 0
    if live is not None and hasattr(live, "has_node"):
        only = sum(1 for name in draft if not live.has_node(name))
    count = len(draft)
    issue_count = len(problems)
    node_word = "node" if count == 1 else "nodes"
    problem_word = "problem" if issue_count == 1 else "problems"
    parts = [f"{count} {node_word}", f"{issue_count} {problem_word}"]
    if only:
        parts.append(f"{only} not on the graph")
    text = "Draft: " + ", ".join(parts) + "."
    if issue_count:
        return text
    hint_items = written if written is not None else _draft_overlap_items(draft)
    hints = _formula_first_hint_lines(graph, hint_items)
    hints.extend(overlap_lines_for_written(graph, hint_items))
    if hints:
        text = text + "\n" + "\n".join(hints)
    return text


def _items_with_thoughts(items: list[dict[str, Any]], call_thoughts: str) -> list[dict[str, Any]]:
    if not call_thoughts:
        return items
    out: list[dict[str, Any]] = []
    for item in items:
        row = dict(item)
        if not str(row.get("thoughts") or "").strip():
            row["thoughts"] = call_thoughts
        out.append(row)
    return out


def _unique(problems: list[str]) -> list[str]:
    unique: list[str] = []
    seen: set[str] = set()
    for line in problems:
        text = str(line or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        unique.append(text)
    return unique


def _values_equal(left: Any, right: Any) -> bool:
    return json.dumps(left, sort_keys=True, default=str) == json.dumps(right, sort_keys=True, default=str)


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return list(value)
    return [value]


def _combine_list(old: Any, new: Any) -> list[Any]:
    out: list[Any] = []
    seen: set[str] = set()
    for item in _as_list(old) + _as_list(new):
        key = json.dumps(item, sort_keys=True, default=str)
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def _merge_entry(
    current: dict[str, Any],
    patch: dict[str, Any],
    path: str,
    *,
    keep_action: bool,
    conflict_scalars: bool,
) -> tuple[dict[str, Any], list[str]]:
    merged = dict(current)
    problems: list[str] = []
    for key, value in patch.items():
        if key in _SKIP_MERGE:
            continue
        if key == "action" and keep_action:
            continue
        if key in _LIST_KEYS or (
            key == "quote" and (isinstance(value, list) or isinstance(merged.get(key), list))
        ):
            merged[key] = _combine_list(merged.get(key), value)
            continue
        if key not in merged or _field_missing(merged, key):
            merged[key] = value
            continue
        if _values_equal(merged[key], value):
            continue
        if not conflict_scalars:
            merged[key] = value
            continue
        problems.append(
            _mark(
                f"{path}.{key}",
                f"conflicts with the draft (draft has {merged[key]!r}, patch has {value!r}).",
            )
        )
    return merged, problems


def _collapse_call(items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    by_name: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    missing: list[dict[str, Any]] = []
    problems: list[str] = []
    for index, raw in enumerate(items):
        name = payload_node_id(raw)
        if not name:
            missing.append(dict(raw))
            continue
        if name not in by_name:
            by_name[name] = dict(raw)
            order.append(name)
            continue
        merged, merge_problems = _merge_entry(
            by_name[name],
            raw,
            f"nodes[{index}]",
            keep_action=False,
            conflict_scalars=True,
        )
        by_name[name] = merged
        problems.extend(merge_problems)
    return missing + [by_name[name] for name in order], problems


def _patch_action_error(
    kg: GraphBuilder,
    name: str,
    stated: str,
    *,
    on_graph: bool,
    in_draft: bool,
    extra: list[str],
) -> str:
    closest = _closest_text(kg.G, name, extra)
    if stated == "add" and in_draft:
        return f"'{name}' is already in the draft, use modify. Closest: {closest}."
    if stated == "add" and on_graph:
        kind = kg.G.nodes[name].get("type")
        return f"'{name}' is already on the graph ({kind}), use modify. Closest: {closest}."
    if stated == "modify" and not in_draft and not on_graph:
        return f"'{name}' is not on the graph or in the draft; use add. Closest: {closest}."
    if not stated:
        if in_draft:
            return f"is missing. '{name}' is already in the draft, use modify."
        if on_graph:
            return f"is missing. '{name}' is already on the graph, use modify."
        return f"is missing. '{name}' is not on the graph or in the draft; use add."
    return (
        f"{stated!r} is invalid; use add or modify. "
        "remove_from_draft drops a draft node; delete_node deletes a graph node."
    )


def _patch_draft(
    kg: GraphBuilder,
    draft: dict[str, dict[str, Any]],
    patches: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    out = {name: dict(item) for name, item in draft.items()}
    problems: list[str] = []
    for index, patch in enumerate(patches):
        path = f"nodes[{index}]"
        name = payload_node_id(patch)
        if not name:
            problems.append(_missing_node_id(patch, path))
            continue
        stated = str(patch.get("action") or "").strip().lower()
        on_graph = kg.G.has_node(name)
        in_draft = name in out
        if stated not in {"add", "modify"} or (
            stated == "add" and (in_draft or on_graph)
        ) or (stated == "modify" and not in_draft and not on_graph):
            problems.append(
                _mark(
                    f"{path}.action",
                    _patch_action_error(
                        kg,
                        name,
                        stated,
                        on_graph=on_graph,
                        in_draft=in_draft,
                        extra=list(out),
                    ),
                )
            )
            continue
        if stated == "add":
            out[name] = dict(patch)
            continue
        if in_draft:
            # A later propose_tree is a patch: scalars replace, lists still combine.
            merged, merge_problems = _merge_entry(
                out[name],
                patch,
                path,
                keep_action=True,
                conflict_scalars=False,
            )
            out[name] = merged
            problems.extend(merge_problems)
            continue
        out[name] = dict(patch)
    return out, problems


def _resolve_action(
    kg: GraphBuilder,
    name: str,
    raw: dict[str, Any],
    extra: list[str] | None = None,
) -> tuple[str | None, str | None]:
    stated = str(raw.get("action") or "").strip().lower()
    exists = kg.G.has_node(name)
    closest = _closest_text(kg.G, name, extra or [])
    if stated == "add":
        if exists:
            kind = kg.G.nodes[name].get("type")
            return None, (
                f"'{name}' is already on the graph ({kind}), use modify. Closest: {closest}."
            )
        return "add", None
    if stated == "modify":
        if not exists:
            return None, (
                f"'{name}' is not on the graph or in the draft; use add. Closest: {closest}."
            )
        return "modify", None
    if not stated:
        if exists:
            return None, f"is missing. '{name}' is already on the graph, use modify."
        return None, f"is missing. '{name}' is not on the graph or in the draft; use add."
    return None, f"{stated!r} is invalid; use add or modify."


def _missing_node_id(raw: dict[str, Any], path: str) -> str:
    lookalikes = ("node_name", "node", "node1", "node2", "target", "new_node_name")
    got = next((key for key in lookalikes if key in raw), None)
    if got:
        return _mark(f"{path}.node_id", f"has no 'node_id' (got {got!r})")
    return _mark(f"{path}.node_id", "is missing")


def _prepare(
    kg: GraphBuilder,
    items: list[dict[str, Any]],
    *,
    call_thoughts: str = "",
) -> tuple[list[dict[str, Any]], list[str], set[str]]:
    from graph_building.history_wrap import _prepare_citations, _require_thoughts

    problems: list[str] = []
    prepared: list[dict[str, Any]] = []
    hard: set[str] = set()
    seen: set[str] = set()
    shared_thoughts = str(call_thoughts or "").strip()
    extra = [payload_node_id(raw) for raw in items if payload_node_id(raw)]
    for index, raw in enumerate(items):
        path = f"nodes[{index}]"
        name = payload_node_id(raw)
        incoming, in_errors = _edge_end_list(raw.get("incoming"), "from", path=f"{path}.incoming")
        outgoing, out_errors = _edge_end_list(raw.get("outgoing"), "to", path=f"{path}.outgoing")
        remove_edges, remove_errors = _remove_list(raw.get("remove_edges"), path=f"{path}.remove_edges")
        problems.extend(in_errors)
        problems.extend(out_errors)
        problems.extend(remove_errors)
        if not name:
            problems.append(_missing_node_id(raw, path))
            continue
        action, action_error = _resolve_action(kg, name, raw, extra)
        if action_error:
            problems.append(_mark(f"{path}.action", action_error))
            hard.add(name)
        if action is None:
            action = "modify" if kg.G.has_node(name) else "add"
        if not NODE_NAME_RE.match(name):
            problems.append(
                _mark(
                    f"{path}.node_id",
                    f"{name!r} must be snake_case "
                    "(letters, digits, underscores; start with a letter).",
                )
            )
            continue
        if name in seen:
            problems.append(_mark(f"{path}.node_id", "named more than once in this draft."))
            continue
        seen.add(name)
        item_thoughts = str(raw.get("thoughts") or "").strip() or shared_thoughts
        thought_error = _require_thoughts(item_thoughts)
        if thought_error:
            problems.append(
                _mark(f"{path}.thoughts", "must be non-empty on the call or each node.")
            )
        raw_quote = raw.get("quote")
        if not isinstance(raw_quote, (dict, list, str)):
            raw_quote = {}
        has_new_cite = bool(raw.get("findings")) or bool(raw_quote)
        sources, quotes, cite_error = _prepare_citations(
            kg,
            raw_quote,
            raw.get("sources") if "sources" in raw else None,
            node=name,
            require_any=action == "add" or has_new_cite,
        )
        if cite_error and action == "modify" and not has_new_cite and kg.G.has_node(name):
            node_data = kg.G.nodes[name]
            sources = coerce_sources(node_data.get("sources"))
            quotes = node_data.get("quote") if kg.persist_quotes else []
            if not isinstance(quotes, list):
                quotes = [quotes] if quotes else []
            cite_error = None
        if cite_error:
            problems.append(_mark(f"{path}.findings", _plain(cite_error)))
        working = dict(raw)
        working["action"] = action
        if action == "add":
            field_problems = _add_fields(kg, working, name, path)
        else:
            if not str(working.get("type") or "").strip() and kg.G.has_node(name):
                working["type"] = str(kg.G.nodes[name].get("type") or "")
            field_problems = _modify_fields(kg, working, name, path)
        if field_problems:
            hard.add(name)
            problems.extend(field_problems)
        if item_thoughts:
            working["thoughts"] = item_thoughts
        prepared.append(
            {
                "raw": working,
                "action": action,
                "node_name": name,
                "path": path,
                "sources": sources,
                "quotes": quotes,
                "incoming": incoming or [],
                "outgoing": outgoing or [],
                "remove_edges": remove_edges or [],
            }
        )
    return prepared, problems, hard


def _field_missing(raw: dict[str, Any], key: str) -> bool:
    if key not in raw:
        return True
    value = raw.get(key)
    if value is None:
        return True
    return isinstance(value, str) and not value.strip()


def _ecg_datatype_problem(raw: dict[str, Any], path: str) -> str | None:
    if _field_missing(raw, "datatype"):
        return _mark(f"{path}.datatype", "is missing")
    value = str(raw.get("datatype") or "").strip()
    if value not in _ECG_TYPES:
        return _mark(f"{path}.datatype", f"{value!r} is invalid; use float, int, str or bool")
    return None


def _patient_kind(raw: dict[str, Any]) -> str:
    value = str(raw.get("datatype") or "").strip().lower()
    if value in {"float", "int"}:
        return "number"
    return value


def _patient_datatype_problem(kg: GraphBuilder, raw: dict[str, Any], path: str) -> str | None:
    if _field_missing(raw, "datatype"):
        return _mark(f"{path}.datatype", "is missing")
    value = _patient_kind(raw)
    if value not in kg.patient_datatypes:
        shown = str(raw.get("datatype") or "").strip()
        listed = patient_datatypes_phrase(kg.patient_datatypes)
        if shown.strip().lower() == "string" and "string" not in kg.patient_datatypes:
            return _mark(f"{path}.datatype", f"Patient nodes are {listed}.")
        return _mark(f"{path}.datatype", f"{shown!r} is invalid; use {listed}")
    return None


def _patient_allowed_values_problem(
    raw: dict[str, Any],
    path: str,
    *,
    adding: bool,
    existing: dict[str, Any] | None = None,
) -> str | None:
    kind = _patient_kind(raw) if not _field_missing(raw, "datatype") else ""
    if not kind and existing is not None:
        kind = str(existing.get("datatype") or "").strip().lower()
        if kind in {"float", "int"}:
            kind = "number"
    provided = ALLOWED_VALUES_ATTR in raw
    old_kind = str((existing or {}).get("datatype") or "").strip().lower()
    becoming_enum = kind == "enum" and (adding or old_kind != "enum")
    values, error = allowed_values_error(
        kind,
        raw.get(ALLOWED_VALUES_ATTR) if provided else None,
        required=kind == "enum" and (provided or becoming_enum),
        field=f"{path}.{ALLOWED_VALUES_ATTR}",
    )
    if error:
        return error
    if values is not None:
        raw[ALLOWED_VALUES_ATTR] = values
    return None


def _qualifier_field_problems(raw: dict[str, Any], path: str, *, adding: bool) -> list[str]:
    problems: list[str] = []
    if adding or "effect" in raw:
        effect, error = parse_effect(raw.get("effect"), field=f"{path}.effect")
        if error:
            problems.append(error)
        elif adding and effect is None:
            problems.append(field_error(f"{path}.effect", "is missing", ALLOWED_EFFECT_OBJECT))
    if adding or "condition" in raw or "activation" in raw:
        condition, error = parse_condition(raw.get("condition"), field=f"{path}.condition")
        if error:
            problems.append(error)
        elif condition is None:
            activation = str(raw.get("activation") or "").strip().lower()
            if adding and not activation:
                problems.append(field_error(f"{path}.condition", "is missing", ALLOWED_CONDITION))
            elif activation and activation not in QUALIFIER_ACTIVATIONS:
                problems.append(
                    field_error(
                        f"{path}.activation",
                        f"{activation!r} is invalid",
                        "always or triggered",
                    )
                )
    if "targets" in raw:
        _targets, error = parse_targets(raw.get("targets"), field=f"{path}.targets")
        if error:
            problems.append(error)
    return problems


def _add_fields(kg: GraphBuilder, raw: dict[str, Any], name: str, path: str) -> list[str]:
    problems: list[str] = []
    if kg.G.has_node(name):
        kind = kg.G.nodes[name].get("type")
        problems.append(
            _mark(
                f"{path}.action",
                f"already on the graph ({kind}). "
                f"Closest: {_closest_text(kg.G, name, [])}. Use action modify to edit it.",
            )
        )
    if _field_missing(raw, "type"):
        problems.append(_mark(f"{path}.type", "is missing"))
        return problems
    kind = str(raw.get("type") or "").strip()
    if kind not in {"ECG", "Patient", "Rule", "Diagnosis", "Qualifier"}:
        problems.append(
            _mark(
                f"{path}.type",
                f"{kind!r} is invalid; use ECG, Patient, Rule, Diagnosis, or Qualifier",
            )
        )
        return problems
    if not normalize_display_name(str(raw.get("Name") or "")):
        problems.append(_mark(f"{path}.Name", "is missing"))
    if kind == "ECG":
        datatype_error = _ecg_datatype_problem(raw, path)
        if datatype_error:
            problems.append(datatype_error)
        if not str(raw.get("formula") or "").strip():
            problems.append(_mark(f"{path}.formula", "is missing. A script is write_ecg_script."))
        if not str(raw.get("description") or "").strip():
            problems.append(_mark(f"{path}.description", "is missing"))
    elif kind == "Patient":
        datatype_error = _patient_datatype_problem(kg, raw, path)
        if datatype_error:
            problems.append(datatype_error)
        allowed_error = _patient_allowed_values_problem(raw, path, adding=True)
        if allowed_error:
            problems.append(allowed_error)
        if not str(raw.get("description") or "").strip():
            problems.append(_mark(f"{path}.description", "is missing"))
    elif kind == "Rule":
        if not str(raw.get("formula") or "").strip():
            problems.append(_mark(f"{path}.formula", "is missing"))
        if not str(raw.get("description") or "").strip():
            problems.append(_mark(f"{path}.description", "is missing"))
    elif kind == "Diagnosis":
        if not str(raw.get("description") or "").strip():
            problems.append(_mark(f"{path}.description", "is missing"))
    else:
        if not str(raw.get("text") or "").strip():
            problems.append(_mark(f"{path}.text", "is missing"))
        problems.extend(_qualifier_field_problems(raw, path, adding=True))
    return problems


def _modify_fields(kg: GraphBuilder, raw: dict[str, Any], name: str, path: str) -> list[str]:
    if not kg.G.has_node(name):
        return [
            _mark(
                f"{path}.node_id",
                f"is not on the graph. Closest: {_closest_text(kg.G, name, [])}.",
            )
        ]
    if kg.is_builtin_node(name):
        return [_mark(f"{path}.node_id", "is a builtin ECG feature. Do not modify it.")]
    kind = str(kg.G.nodes[name].get("type") or "")
    stated = str(raw.get("type") or "").strip()
    problems: list[str] = []
    if stated and stated != kind:
        problems.append(_mark(f"{path}.type", f"is {kind}, not {stated}."))
    if "formula" in raw and kind not in {"ECG", "Patient", "Rule"}:
        problems.append(_mark(f"{path}.formula", "is only valid on ECG, Patient, and Rule nodes."))
    if "formula" in raw and kind == "ECG" and str(kg.G.nodes[name].get("feature_script") or "").strip():
        problems.append(
            _mark(
                f"{path}.formula",
                "is an ECG script. Use write_ecg_script with action modify to change it.",
            )
        )
    if "text" in raw and kind != "Qualifier":
        problems.append(_mark(f"{path}.text", "is only valid on Qualifier nodes."))
    if "activation" in raw and kind != "Qualifier":
        problems.append(_mark(f"{path}.activation", "is only valid on Qualifier nodes."))
    if "effect" in raw and kind != "Qualifier":
        problems.append(_mark(f"{path}.effect", "is only valid on Qualifier nodes."))
    if "condition" in raw and kind != "Qualifier":
        problems.append(_mark(f"{path}.condition", "is only valid on Qualifier nodes."))
    if "targets" in raw and kind != "Qualifier":
        problems.append(_mark(f"{path}.targets", "is only valid on Qualifier nodes."))
    if "datatype" in raw and kind not in {"ECG", "Patient"}:
        problems.append(_mark(f"{path}.datatype", "is only valid on ECG and Patient nodes."))
    if "subject_key" in raw and kind != "Patient":
        problems.append(_mark(f"{path}.subject_key", "is only valid on Patient nodes."))
    if ALLOWED_VALUES_ATTR in raw and kind != "Patient":
        problems.append(_mark(f"{path}.{ALLOWED_VALUES_ATTR}", "is only valid on Patient nodes."))
    if kind == "ECG" and "datatype" in raw:
        datatype_error = _ecg_datatype_problem(raw, path)
        if datatype_error:
            problems.append(datatype_error)
    if kind == "Patient" and "datatype" in raw:
        datatype_error = _patient_datatype_problem(kg, raw, path)
        if datatype_error:
            problems.append(datatype_error)
    if kind == "Patient" and ("datatype" in raw or ALLOWED_VALUES_ATTR in raw):
        allowed_error = _patient_allowed_values_problem(
            raw, path, adding=False, existing=dict(kg.G.nodes[name])
        )
        if allowed_error:
            problems.append(allowed_error)
    if kind == "Qualifier":
        problems.extend(_qualifier_field_problems(raw, path, adding=False))
    if kind == "Qualifier" and "text" in raw and not str(raw.get("text") or "").strip():
        problems.append(_mark(f"{path}.text", "must be non-empty."))
    if "formula" in raw and kind in {"ECG", "Patient", "Rule"} and not str(raw.get("formula") or "").strip():
        problems.append(_mark(f"{path}.formula", "must be non-empty."))
    return problems


def _apply(
    kg: GraphBuilder,
    prepared: list[dict[str, Any]],
    problems: list[str],
    hard: set[str],
    items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Mutate kg.G, which the caller has replaced with a copy. Append problems."""
    usable = [item for item in prepared if item["node_name"] not in hard]
    staged_nodes = {
        payload_node_id(raw): {"error": payload_node_id(raw) in hard}
        for raw in items
        if payload_node_id(raw)
    }
    paths = {
        item["node_name"]: str(item.get("path") or item["node_name"])
        for item in prepared
    }
    for index, raw in enumerate(items):
        name = payload_node_id(raw)
        if name and name not in paths:
            paths[name] = f"nodes[{index}]"
    formula_set: set[str] = set()
    for item in usable:
        if item["action"] == "add":
            _apply_add(kg, item, problems)
        else:
            if _apply_modify(kg, item, problems):
                if "formula" in item["raw"]:
                    formula_set.add(item["node_name"])
    before_children = {
        name: _formula_children(kg.G, name)
        for name in list(kg.G.nodes)
        if name not in {item["node_name"] for item in usable if item["action"] == "add"}
    }
    # Snapshot children from the pre-edge state. Adds have no formula edges yet.
    # Modifies have not replaced formula edges yet. Take the snapshot now.
    original_children = dict(before_children)
    for item in usable:
        raw = item["raw"]
        if item["action"] == "add" and str(raw.get("formula") or "").strip():
            if _install_formula_edges(
                kg, item["node_name"], item["sources"], problems, staged_nodes, paths
            ):
                formula_set.add(item["node_name"])
        elif item["action"] == "modify" and "formula" in raw:
            if _install_formula_edges(
                kg, item["node_name"], item["sources"], problems, staged_nodes, paths
            ):
                formula_set.add(item["node_name"])
    names = [item["node_name"] for item in usable]
    for item in usable:
        _apply_edges(kg, item, names, problems, paths)
    for item in usable:
        _sync_qualifier_links(kg, item, names, problems, paths)
    _check_formula_children(kg, original_children, formula_set, problems, paths)
    _check_qualifiers(kg, usable, problems, paths)
    if problems:
        return []
    return usable


def _apply_add(kg: GraphBuilder, item: dict[str, Any], problems: list[str]) -> None:
    raw = item["raw"]
    name = item["node_name"]
    if kg.G.has_node(name):
        return
    identity = kg._identity_attrs(name, str(raw.get("Name") or ""), exclude={name})
    if isinstance(identity, str):
        problems.append(_mark(f"{item.get('path', name)}.Name", _plain(identity)))
        return
    kind = str(raw.get("type") or "").strip()
    payload: dict[str, Any] = {
        "type": kind,
        "description": str(raw.get("description") or "").strip(),
        **identity,
        **kg._cite_kwargs(item["sources"], item["quotes"]),
    }
    if kind == "ECG":
        payload["datatype"] = _ECG_TYPES[str(raw.get("datatype") or "").strip()]
        payload["formula"] = str(raw.get("formula") or "").strip()
        payload["lead_scope"] = "derived"
    elif kind == "Patient":
        datatype = _patient_kind(raw)
        payload["datatype"] = datatype
        if ALLOWED_VALUES_ATTR in raw and raw.get(ALLOWED_VALUES_ATTR) is not None:
            payload[ALLOWED_VALUES_ATTR] = list(raw[ALLOWED_VALUES_ATTR])
        formula = str(raw.get("formula") or "").strip()
        if formula:
            payload["formula"] = formula
        else:
            payload["subject_key"] = str(raw.get("subject_key") or name).strip() or name
    elif kind == "Rule":
        payload["formula"] = str(raw.get("formula") or "").strip()
    elif kind == "Qualifier":
        text = str(raw.get("text") or "").strip()
        payload["text"] = text
        payload["description"] = str(raw.get("description") or "").strip() or text
        effect, _effect_error = parse_effect(raw.get("effect"))
        condition, _condition_error = parse_condition(raw.get("condition"))
        targets, _targets_error = parse_targets(raw.get("targets"))
        if effect is not None:
            payload["effect"] = effect
        if condition is not None:
            payload["condition"] = condition
            payload["activation"] = infer_activation(condition)
        else:
            payload["activation"] = str(raw.get("activation") or "").strip().lower()
        if targets is not None:
            payload["targets"] = targets
    from graph_building.kb_checks import assign_inferred_branches, guard_inferred_branches

    branch_error = guard_inferred_branches(
        kg,
        name,
        str(payload.get("formula") or ""),
        raw,
    )
    if branch_error:
        problems.append(_mark(f"{item.get('path', name)}.inferred_branches", branch_error))
        return
    assign_inferred_branches(payload, raw)
    kg.G.add_node(name, **payload)


def _apply_modify(kg: GraphBuilder, item: dict[str, Any], problems: list[str]) -> bool:
    raw = item["raw"]
    name = item["node_name"]
    if not kg.G.has_node(name) or kg.is_builtin_node(name):
        return False
    node = kg.G.nodes[name]
    if "Name" in raw and str(raw.get("Name") or "").strip():
        identity = kg._identity_attrs(name, str(raw.get("Name") or ""), exclude={name}, required=True)
        if isinstance(identity, str):
            problems.append(_mark(f"{item.get('path', name)}.Name", _plain(identity)))
            return False
        node.update(identity)
    if "description" in raw and str(raw.get("description") or "").strip():
        node["description"] = str(raw.get("description") or "").strip()
    kind = str(node.get("type") or "")
    if kind == "Qualifier":
        if "text" in raw and str(raw.get("text") or "").strip():
            node["text"] = str(raw.get("text") or "").strip()
        if "effect" in raw:
            effect, _error = parse_effect(raw.get("effect"))
            if effect is not None:
                node["effect"] = effect
        if "condition" in raw:
            condition, _error = parse_condition(raw.get("condition"))
            if condition is not None:
                node["condition"] = condition
                node["activation"] = infer_activation(condition)
        elif "activation" in raw:
            node["activation"] = str(raw.get("activation") or "").strip().lower()
        if "targets" in raw:
            targets, _error = parse_targets(raw.get("targets"))
            if targets is not None:
                node["targets"] = targets
    if "datatype" in raw:
        if kind == "ECG":
            mapped = _ECG_TYPES.get(str(raw.get("datatype") or "").strip())
            if mapped is None:
                error = _ecg_datatype_problem(raw, str(item.get("path") or name))
                problems.append(error or _mark(f"{item.get('path', name)}.datatype", "is invalid"))
                return False
            node["datatype"] = mapped
        elif kind == "Patient":
            patient_kind = _patient_kind(raw)
            if patient_kind not in kg.patient_datatypes:
                error = _patient_datatype_problem(kg, raw, str(item.get("path") or name))
                problems.append(error or _mark(f"{item.get('path', name)}.datatype", "is invalid"))
                return False
            node["datatype"] = patient_kind
            if patient_kind != "enum":
                node.pop(ALLOWED_VALUES_ATTR, None)
    if kind == "Patient" and ALLOWED_VALUES_ATTR in raw and raw.get(ALLOWED_VALUES_ATTR) is not None:
        node[ALLOWED_VALUES_ATTR] = list(raw[ALLOWED_VALUES_ATTR])
    if kind == "Patient" and "subject_key" in raw and "formula" not in raw:
        key = str(raw.get("subject_key") or "").strip()
        if not key:
            problems.append(_mark(f"{item.get('path', name)}.subject_key", "must be non-empty."))
            return False
        node["subject_key"] = key
    if "formula" in raw and kind in {"ECG", "Patient", "Rule"}:
        new_formula = str(raw.get("formula") or "").strip()
        from graph_building.kb_checks import assign_inferred_branches, guard_inferred_branches

        branch_error = guard_inferred_branches(kg, name, new_formula, raw)
        if branch_error:
            problems.append(_mark(f"{item.get('path', name)}.inferred_branches", branch_error))
            return False
        node["formula"] = new_formula
        assign_inferred_branches(node, raw)
        if kind == "Patient":
            node.pop("subject_key", None)
    elif "inferred_branches" in raw:
        from graph_building.kb_checks import assign_inferred_branches, guard_inferred_branches

        formula = str(node.get("formula") or "")
        branch_error = guard_inferred_branches(kg, name, formula, raw)
        if branch_error:
            problems.append(_mark(f"{item.get('path', name)}.inferred_branches", branch_error))
            return False
        assign_inferred_branches(node, raw)
    node["sources"] = union_sources(coerce_sources(node.get("sources")), item["sources"])
    if kg.persist_quotes:
        node["quote"] = union_spans(spans_from(node.get("quote")), item["quotes"])
    else:
        node.pop("quote", None)
    return True


def _install_formula_edges(
    kg: GraphBuilder,
    name: str,
    sources: list[str],
    problems: list[str],
    staged_nodes: dict[str, Any],
    paths: dict[str, str],
) -> bool:
    if not kg.G.has_node(name):
        return False
    data = kg.G.nodes[name]
    kind = str(data.get("type") or "")
    formula = str(data.get("formula") or "").strip()
    if not formula or kind not in _FORMULA_REL:
        return False
    allowed = {
        "ECG": kg._ecg_formula_types(),
        "Patient": PATIENT_FORMULA_TYPES,
        "Rule": RULE_FORMULA_TYPES,
    }[kind]
    path = f"{paths.get(name, name)}.formula"
    try:
        kg._GraphBuilder__verify_formula(
            formula,
            allowed_types=allowed,
            staged_nodes=staged_nodes,
        )
    except ValueError as exc:
        problems.append(_mark(path, _plain(str(exc))))
        return False
    rel = _FORMULA_REL[kind]
    for pred in list(kg.G.predecessors(name)):
        edge = kg.G.get_edge_data(pred, name) or {}
        if edge.get("relationship") != rel:
            continue
        if str(kg.G.nodes[pred].get("type") or "") == "Qualifier":
            continue
        kg.G.remove_edge(pred, name)
    for var in formula_variable_names(formula):
        if var != name and kg.G.has_node(var):
            _write_edge(kg.G, var, name, rel, sources)
    return True


def _apply_edges(
    kg: GraphBuilder,
    item: dict[str, Any],
    payload_names: list[str],
    problems: list[str],
    paths: dict[str, str],
) -> None:
    name = item["node_name"]
    sources = item["sources"]
    path = paths.get(name, name)
    for edge in item["remove_edges"]:
        src = edge["from"]
        dst = edge["to"]
        rel = edge["relationship"]
        if kg.G.has_edge(src, dst):
            current = str((kg.G.get_edge_data(src, dst) or {}).get("relationship") or "")
            if current == rel:
                kg.G.remove_edge(src, dst)
            else:
                problems.append(
                    _mark(
                        f"{path}.remove_edges",
                        f"{src} -> {dst} has relationship {current!r}, not {rel!r}.",
                    )
                )
        else:
            problems.append(
                _mark(
                    f"{path}.remove_edges",
                    f"no {rel} edge {src} -> {dst}. "
                    f"Closest: {_closest_text(kg.G, src if not kg.G.has_node(src) else dst, payload_names)}.",
                )
            )
    for edge in item["incoming"]:
        _add_declared_edge(
            kg, edge["from"], name, edge["relationship"], sources, f"{path}.incoming", payload_names, problems,
        )
    for edge in item["outgoing"]:
        _add_declared_edge(
            kg, name, edge["to"], edge["relationship"], sources, f"{path}.outgoing", payload_names, problems,
        )


def _add_declared_edge(
    kg: GraphBuilder,
    src: str,
    dst: str,
    rel: str,
    sources: list[str],
    path: str,
    payload_names: list[str],
    problems: list[str],
) -> None:
    rel = str(rel or "").strip()
    missing = [end for end in (src, dst) if not kg.G.has_node(end)]
    if missing:
        target = missing[0]
        problems.append(
            _mark(path, f"no node {target!r}. Closest: {_closest_text(kg.G, target, payload_names)}.")
        )
        return
    if src == dst:
        problems.append(_mark(path, f"{src} -{rel}-> {dst} connects a node to itself."))
        return
    existing = kg.G.get_edge_data(src, dst)
    if existing and str(existing.get("relationship") or "") not in {"", rel}:
        problems.append(
            _mark(
                path,
                f"{src} -> {dst} already has relationship {existing.get('relationship')!r}; "
                f"this tree also sets {rel!r}.",
            )
        )
        return
    reason = _schema_reason(kg.G, src, dst, rel)
    if reason:
        problems.append(_mark(path, f"{src} -{rel}-> {dst} is not allowed. {reason}"))
        return
    if existing:
        return
    _write_edge(kg.G, src, dst, rel, sources)


def _check_formula_children(
    kg: GraphBuilder,
    original_children: dict[str, set[str]],
    formula_set: set[str],
    problems: list[str],
    paths: dict[str, str],
) -> None:
    for name in list(kg.G.nodes):
        data = kg.G.nodes[name]
        formula = str(data.get("formula") or "").strip()
        current = _formula_children(kg.G, name)
        previous = original_children.get(name, set())
        changed = name in formula_set or current != previous
        if not changed:
            continue
        path = f"{paths.get(name, name)}.formula"
        if not formula:
            if current:
                problems.append(
                    _mark(
                        path,
                        f"formula children are {_id_text(current)}, and this node has no formula.",
                    )
                )
            continue
        try:
            expected = {var for var in formula_variable_names(formula) if var != name}
        except ValueError as exc:
            problems.append(_mark(path, _plain(str(exc))))
            continue
        if current == expected:
            continue
        lost = sorted(previous - current)
        message = f"formula names {_id_text(expected)}; formula children are {_id_text(current)}."
        if lost:
            message += f" Disconnected {_id_text(lost)}."
        problems.append(_mark(path, message))


def _sync_qualifier_links(
    kg: GraphBuilder,
    item: dict[str, Any],
    payload_names: list[str],
    problems: list[str],
    paths: dict[str, str],
) -> None:
    name = item["node_name"]
    if not kg.G.has_node(name) or kg.G.nodes[name].get("type") != "Qualifier":
        return
    raw = item["raw"]
    sources = item["sources"]
    path = paths.get(name, name)
    declared_targets, _targets_error = parse_targets(raw.get("targets")) if "targets" in raw else (None, None)
    if declared_targets:
        for target in declared_targets:
            _add_declared_edge(
                kg, name, target, "qualifies", sources, f"{path}.targets", payload_names, problems,
            )
    hosts = qualifies_targets(kg.G, name)
    if hosts:
        kg.G.nodes[name]["targets"] = hosts
    condition, _condition_error = parse_condition(kg.G.nodes[name].get("condition"))
    if "condition" in raw:
        parsed_raw, _err = parse_condition(raw.get("condition"))
        if parsed_raw is not None:
            condition = parsed_raw
    if condition and condition.get("type") == "boolean":
        for src in condition.get("trigger") or []:
            _add_declared_edge(
                kg, src, name, "triggers", sources, f"{path}.condition.trigger", payload_names, problems,
            )
        from kb.qualifier_fields import trigger_sources

        condition = {**condition, "trigger": trigger_sources(kg.G, name)}
        kg.G.nodes[name]["condition"] = condition
        kg.G.nodes[name]["activation"] = infer_activation(condition)
    hydrate_qualifier(kg.G, name)


def _check_qualifiers(
    kg: GraphBuilder,
    usable: list[dict[str, Any]],
    problems: list[str],
    paths: dict[str, str],
) -> None:
    touched = {item["node_name"] for item in usable}
    for name in touched:
        if not kg.G.has_node(name):
            continue
        data = kg.G.nodes[name]
        if data.get("type") != "Qualifier":
            continue
        path = paths.get(name, name)
        hosts = qualifies_targets(kg.G, name)
        if not hosts:
            problems.append(_mark(f"{path}.targets", "a Qualifier needs a qualifies edge."))
        if qualifier_needs_trigger(kg.G, name, data):
            from kb.qualifier_fields import trigger_sources

            sources = [
                pred
                for pred in trigger_sources(kg.G, name)
                if qualifier_trigger_reason(kg.G, pred, name) is None
            ]
            if not sources:
                problems.append(
                    field_error(
                        f"{path}.condition.trigger",
                        "boolean condition has no trigger",
                        ALLOWED_TRIGGER_SOURCES,
                    )
                )


def _formula_children(graph: Any, name: str) -> set[str]:
    if not graph.has_node(name):
        return set()
    kind = str(graph.nodes[name].get("type") or "")
    rel = _FORMULA_REL.get(kind)
    if rel is None:
        return set()
    children: set[str] = set()
    for pred in graph.predecessors(name):
        edge = graph.get_edge_data(pred, name) or {}
        if edge.get("relationship") != rel:
            continue
        if str(graph.nodes[pred].get("type") or "") == "Qualifier":
            continue
        children.add(str(pred))
    return children


def _schema_reason(graph: Any, src: str, dst: str, rel: str) -> str | None:
    src_type = str(graph.nodes[src].get("type") or "")
    dst_type = str(graph.nodes[dst].get("type") or "")
    if rel == "derived_from":
        if src_type == dst_type and src_type in {"ECG", "Patient"}:
            return None
        return "ECG -derived_from-> ECG, or Patient -derived_from-> Patient."
    if rel == "results_in":
        if src_type == "Rule" and dst_type == "Diagnosis":
            return None
        return "Rule -results_in-> Diagnosis."
    if rel == "qualifies":
        if src_type == "Qualifier" and dst_type in QUALIFIER_LINK_TARGETS:
            return None
        return "Qualifier -qualifies-> ECG, Patient, Rule, Diagnosis, or Qualifier."
    if rel == "triggers":
        if dst_type == "Rule" and src_type in {"ECG", "Patient", "Rule", "Diagnosis"}:
            return None
        if dst_type == "Qualifier":
            reason = qualifier_trigger_reason(graph, src, dst)
            if reason:
                return _plain(reason)
            return None
        return (
            "ECG, Patient, Rule, or Diagnosis -triggers-> Rule. "
            "ECG, Patient, Rule, Diagnosis, or a text-condition Qualifier "
            "-triggers-> a Qualifier with a boolean condition."
        )
    if rel == "subtype_of":
        return subtype_of_reason(graph, src, dst)
    return f"relationship must be one of {_RELATIONSHIP_TEXT}, got {rel!r}."


def _write_edge(graph: Any, src: str, dst: str, rel: str, sources: list[str]) -> None:
    graph.add_edge(
        src,
        dst,
        relationship=rel,
        relation=rel,
        sources=coerce_sources(sources),
    )


def _missing_key_error(row: dict[str, Any], key: str, path: str) -> str:
    lookalikes = (f"{key}_node", "to_node", "from_node", "to", "from")
    got = next((candidate for candidate in lookalikes if candidate in row and candidate != key), None)
    if got is None:
        got = next((extra for extra in row if extra not in {key, "relationship"}), None)
    if got:
        return f"{path} has no '{key}' (got {got!r})"
    return f"{path} has no '{key}'"


def _relationship_error(rel: str, path: str) -> str | None:
    if rel in CANONICAL_RELATIONSHIPS:
        return None
    return f"{path}.relationship must be one of {_RELATIONSHIP_TEXT}, got {rel!r}."


def _edge_end_list(
    value: Any,
    end_key: str,
    *,
    path: str,
) -> tuple[list[dict[str, str]], list[str]]:
    if value is None:
        return [], []
    rows = value if isinstance(value, list) else [value]
    if not isinstance(value, (list, dict)):
        return [], [f"{path} pass a list of objects, or one object."]
    parsed: list[dict[str, str]] = []
    errors: list[str] = []
    for index, row in enumerate(rows):
        row_path = f"{path}[{index}]" if isinstance(value, list) else path
        if not isinstance(row, dict):
            errors.append(f"{row_path} must be an object.")
            continue
        end = str(row.get(end_key) or "").strip()
        rel = str(row.get("relationship") or "").strip()
        if not end:
            errors.append(_missing_key_error(row, end_key, row_path))
        if not rel:
            errors.append(_missing_key_error(row, "relationship", row_path))
        else:
            rel_error = _relationship_error(rel, row_path)
            if rel_error:
                errors.append(rel_error)
        if end and rel and rel in CANONICAL_RELATIONSHIPS:
            parsed.append({end_key: end, "relationship": rel})
    return parsed, errors


def _remove_list(
    value: Any,
    *,
    path: str,
) -> tuple[list[dict[str, str]], list[str]]:
    if value is None:
        return [], []
    rows = value if isinstance(value, list) else [value]
    if not isinstance(value, (list, dict)):
        return [], [f"{path} must be a list of objects, or one object."]
    parsed: list[dict[str, str]] = []
    errors: list[str] = []
    for index, row in enumerate(rows):
        row_path = f"{path}[{index}]" if isinstance(value, list) else path
        if not isinstance(row, dict):
            errors.append(f"{row_path} must be an object.")
            continue
        src = str(row.get("from") or "").strip()
        dst = str(row.get("to") or "").strip()
        rel = str(row.get("relationship") or "").strip()
        if not src:
            errors.append(_missing_key_error(row, "from", row_path))
        if not dst:
            errors.append(_missing_key_error(row, "to", row_path))
        if not rel:
            errors.append(_missing_key_error(row, "relationship", row_path))
        else:
            rel_error = _relationship_error(rel, row_path)
            if rel_error:
                errors.append(rel_error)
        if src and dst and rel and rel in CANONICAL_RELATIONSHIPS:
            parsed.append({"from": src, "to": dst, "relationship": rel})
    return parsed, errors


def _strip_dropped_ends(item: dict[str, Any], dropped: set[str]) -> None:
    if not dropped:
        return
    for key, end_key in (("incoming", "from"), ("outgoing", "to")):
        rows = item.get(key)
        if isinstance(rows, list):
            item[key] = [
                row
                for row in rows
                if isinstance(row, dict) and str(row.get(end_key) or "") not in dropped
            ]
    rows = item.get("remove_edges")
    if isinstance(rows, list):
        item["remove_edges"] = [
            row
            for row in rows
            if isinstance(row, dict)
            and str(row.get("from") or "") not in dropped
            and str(row.get("to") or "") not in dropped
        ]


def _walk(
    graph: Any,
    name: str,
    rel: str,
    depth: int,
    stack: list[str],
    lines: list[str],
) -> None:
    data = graph.nodes[name]
    kind = str(data.get("type") or "")
    display = normalize_display_name(str(data.get(DISPLAY_NAME_ATTR) or ""))
    extra = ""
    if str(data.get("formula") or "").strip():
        extra = f" formula: {data.get('formula')}"
    elif kind == "Qualifier":
        extra = f" activation: {data.get('activation')}"
        effect = data.get("effect") if isinstance(data.get("effect"), dict) else None
        if effect and effect.get("kind"):
            extra += f" effect: {effect.get('kind')}"
    prefix = f"{rel} " if rel else ""
    indent = "  " * depth
    title = f" {display}" if display else ""
    lines.append(f"{indent}{prefix}{name} [{kind}]{title}{extra}".rstrip())
    if name in stack:
        lines.append(f"{indent}  (cycle)")
        return
    stack.append(name)
    children = []
    for pred in graph.predecessors(name):
        edge = graph.get_edge_data(pred, name) or {}
        children.append((str(edge.get("relationship") or ""), str(pred)))
    for child_rel, pred in sorted(children):
        _walk(graph, pred, child_rel, depth + 1, stack, lines)
    stack.pop()


def _record(history: Any, written: list[dict[str, Any]], tool: str) -> None:
    if history is None:
        return
    for item in written:
        raw = item["raw"]
        history.append(
            op="created" if item["action"] == "add" else "edited",
            node=item["node_name"],
            thoughts=str(raw.get("thoughts") or "").strip(),
            quotes=item["quotes"],
            sources=item["sources"],
            tool=tool,
            details={
                "action": item["action"],
                "incoming": item["incoming"],
                "outgoing": item["outgoing"],
                "remove_edges": item["remove_edges"],
            },
        )


def _failure(
    problems: list[str],
    draft: dict[str, dict[str, Any]],
    kg: GraphBuilder,
) -> str:
    unique = _unique(problems)
    status = _status_text(draft, unique, kg).removeprefix("Draft: ").rstrip(".")
    lines = [f"Nothing written. Draft kept ({status})." if status else "Nothing written. Draft kept."]
    lines.extend(unique)
    labeled: list[str] = []
    for name in draft:
        tag = " (draft-only)" if not kg.G.has_node(name) else ""
        labeled.append(f"{name}{tag}")
    if labeled:
        lines.append("Draft nodes: " + ", ".join(labeled) + ".")
    lines.append(
        "Patch with propose_tree (action modify), view_draft, or remove_from_draft."
    )
    return "\n".join(lines)


def _plain(message: str) -> str:
    text = str(message or "").strip()
    for prefix in ("ArithmeticError:", "Error:"):
        if text.startswith(prefix):
            return text[len(prefix):].strip()
    return text


def _id_text(names: set[str] | list[str]) -> str:
    ordered = sorted(str(name) for name in names)
    if not ordered:
        return "(none)"
    return ", ".join(ordered)


def _closest_text(graph: Any, query: str, extra: list[str]) -> str:
    found = _closest(graph, query, extra, 3)
    return ", ".join(found) if found else "(none)"


def _closest(graph: Any, query: str, extra: list[str], k: int) -> list[str]:
    from graph_building.search import closest_match

    ids = [str(nid) for nid in dict.fromkeys([*graph.nodes, *extra])]
    scored: dict[str, float] = {}
    for match in closest_match(query, ids, top_k=k):
        nid = ids[match.index]
        scored[nid] = max(scored.get(nid, 0.0), match.score)
    display_to_id: dict[str, str] = {}
    for nid in ids:
        if graph.has_node(nid):
            display = normalize_display_name(str(graph.nodes[nid].get(DISPLAY_NAME_ATTR) or ""))
            if display:
                display_to_id[display] = str(nid)
    displays = list(display_to_id)
    for match in closest_match(query, displays, top_k=k):
        nid = display_to_id[displays[match.index]]
        scored[nid] = max(scored.get(nid, 0.0), match.score)
    ranked = sorted(scored, key=lambda nid: (-scored[nid], nid))
    return [nid for nid in ranked if nid != query][:k]


def _edge_keys(graph: Any) -> set[tuple[str, str, str]]:
    return {
        (str(src), str(dst), str((data or {}).get("relationship") or ""))
        for src, dst, data in graph.edges(data=True)
    }


def _pending_file(run_path: Any) -> Path:
    return Path(run_path) / PENDING_TREE_FILENAME


def _draft_store_from_payload(payload: Any) -> dict[str, Any]:
    """One draft map keyed by node_id. Older numbered trees are not converted."""
    store: dict[str, Any] = {"draft": {}, "problems": []}
    if not isinstance(payload, dict):
        return store
    if payload.get("schema_version") not in (None, _SCHEMA, PENDING_TREE_SCHEMA):
        return store
    if payload.get("schema_version") in (_SCHEMA, PENDING_TREE_SCHEMA):
        store["schema_version"] = int(payload.get("schema_version") or _SCHEMA)
    elif payload.get("draft") is not None:
        store["schema_version"] = _SCHEMA
    draft = payload.get("draft")
    if isinstance(draft, dict):
        loaded: dict[str, dict[str, Any]] = {}
        for key, item in draft.items():
            if isinstance(key, str) and isinstance(item, dict):
                loaded[key] = dict(item)
        store["draft"] = loaded
    problems = payload.get("problems")
    if isinstance(problems, list):
        store["problems"] = [str(item) for item in problems if str(item).strip()]
    return store


def _load_store(run_path: Any) -> dict[str, Any]:
    if run_path is None:
        return {"draft": {}, "problems": []}
    return _draft_store_from_payload(
        thaw(get_run_state(run_path).read().store(PENDING_TREE_STORE))
    )


def _save_store(run_path: Any, store: dict[str, Any]) -> None:
    if run_path is None:
        return
    draft = store.get("draft") or {}
    problems = [str(item) for item in (store.get("problems") or []) if str(item).strip()]
    payload = {
        "schema_version": _SCHEMA,
        "draft": draft,
        "problems": problems,
    }
    state = get_run_state(run_path)
    tx = state.active_tx()
    if tx is not None:
        tx.replace(PENDING_TREE_STORE, payload)
        return
    with state.write("pending_tree") as tx:
        tx.replace(PENDING_TREE_STORE, payload)
