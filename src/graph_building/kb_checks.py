"""V8 write-time checks, hints, flag ids, and the save gate.

Low and medium hygiene flags stay untracked. A flag is tracked when its
severity is high or its check is one of the V8 checks, including
``inference_review``. Hints never enter the gate.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import tokenize
from typing import Any, Mapping

from graph_building.formula_cutoffs import branch_matches_formula
from graph_building.kb_coverage_checks import (
    BRANCH_CHECK,
    CONDITION_CHECK,
    condition_without_tree_flags,
    exact_zero_equality_flags,
    quoted_branch_flags,
    reason_quotes_span,
    rule_target_generic_flags,
)
from graph_building.sources import coerce_sources

V8_CHECKS = (
    "formula_grouping",
    "signed_comparison_precondition",
    "number_provenance",
    "inferred_branch_stale",
    "quoted_branch_not_encoded",
    "condition_without_tree",
    "rule_target_generic",
    "exact_zero_equality",
)
TRACKED_CHECKS = V8_CHECKS + ("inference_review",)
AUDIT_STORE = "audit_flags"
DISMISS_OUTCOMES = frozenset({"false_flag", "overruled", "not_a_diagnosis"})

_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")
_TYPE_N = re.compile(r"\btype\s*\d+[a-z]?\b", re.IGNORECASE)
_WINDOW = re.compile(
    r"within\s+\d+\s+(?:hours?|minutes?|days?|weeks?)",
    re.IGNORECASE,
)
_WINDOW_STATED = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?)\s+(hours?|minutes?|days?|weeks?)",
    re.IGNORECASE,
)
_STALE_VIA_PROPOSE = (
    "inferred_branches is stale; use propose_tree modify with inferred_branches "
    "to set new branches"
)
_CLOSEST = re.compile(r"\s*The closest matches are:.*$", re.DOTALL)


def normalise_issue(issue: str) -> str:
    text = _CLOSEST.sub("", str(issue or ""))
    return re.sub(r"\s+", " ", text).strip()


def flag_id(check: str, item: str, issue: str) -> str:
    raw = f"{check}\0{item}\0{normalise_issue(issue)}"
    return "fl-" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]


def _strip_type_n(text: str) -> str:
    """Drop the numeral of a name like "type 2 MI" or "type 4a": it is a name, not a threshold."""
    return _TYPE_N.sub(" ", str(text or ""))


def text_numbers(text: str) -> list[str]:
    return _NUMBER.findall(_strip_type_n(text))


def formula_number_tokens(formula: str) -> list[str]:
    text = _strip_type_n(formula)
    if not text.strip():
        return []
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except tokenize.TokenError:
        return []
    found: list[str] = []
    for tok in tokens:
        if tok.type == tokenize.NUMBER:
            found.append(tok.string)
    return found


def provenance_formula_numbers(formula: str) -> list[str]:
    """Number literals of a formula that need a source.

    ``0`` in a formula over an ``ST_deviation`` feature is the isoelectric baseline of a signed
    deviation ("elevated", "depressed", "III > II"): it is not a threshold a quote must state.
    """
    numbers = formula_number_tokens(formula)
    if "ST_deviation" in str(formula or ""):
        numbers = [item for item in numbers if _as_float(item) != 0.0]
    return numbers


def _as_float(text: str) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def coerce_branches(value: Any) -> list[dict[str, str]]:
    raw = value
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return []
        raw = json.loads(stripped)
    if not isinstance(raw, list):
        return []
    rows: list[dict[str, str]] = []
    for item in raw:
        if isinstance(item, str):
            rows.append({"branch": item.strip(), "why": ""})
        elif isinstance(item, Mapping):
            rows.append(
                {
                    "branch": str(item.get("branch") or "").strip(),
                    "why": str(item.get("why") or "").strip(),
                }
            )
    return rows


def annotate_flags(rows: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    annotated: list[dict[str, Any]] = []
    for row in rows:
        item = str(row.get("item") or "")
        issue = str(row.get("issue") or "")
        check = str(row.get("check") or "").strip()
        if not check:
            check = "formula_grouping" if issue.startswith("formula_grouping") else "hygiene"
        payload = dict(row)
        payload["item"] = item
        payload["issue"] = issue
        payload["check"] = check
        payload["flag_id"] = str(row.get("flag_id") or "") or flag_id(check, item, issue)
        annotated.append(payload)
    return annotated


def is_tracked(row: Mapping[str, Any]) -> bool:
    check = str(row.get("check") or "")
    severity = str(row.get("severity") or "")
    if check in {"criteria_windows", "no_quote_spans"}:
        return False
    if severity == "hint":
        return False
    return severity == "high" or check in TRACKED_CHECKS


def _span_text(span: Mapping[str, Any]) -> str:
    return str(span.get("text") or span.get("quote") or "")


def _quote_spans(raw: Any) -> list[Mapping[str, Any]]:
    return [span for span in (raw or []) if isinstance(span, Mapping)]


def live_quote_spans(
    node_id: str,
    events: list[Mapping[str, Any]],
    entries: list[Mapping[str, Any]],
    sources: list[str],
) -> list[dict[str, Any]]:
    """Current spans for this node: the latest quote set after its last delete.

    A later quote-bearing node event replaces the set. An earlier quote, including
    one that was rewritten or superseded, no longer backs a number. Spans whose
    section is not a current source are dropped.
    """
    source_set = {str(item) for item in sources}
    last = -1
    event_ids: list[str] = []
    for index, event in enumerate(events):
        event_ids.append(str(event.get("event_id") or ""))
        if str(event.get("op") or "") == "deleted" and str(event.get("node") or "") == node_id:
            last = index
    live_ids = set(event_ids[last + 1 :])
    latest: list[Mapping[str, Any]] = []
    for event in events[last + 1 :]:
        if str(event.get("target") or "") != "node" or str(event.get("node") or "") != node_id:
            continue
        quotes = _quote_spans(event.get("quotes"))
        if quotes:
            latest = quotes
    if not latest:
        for entry in entries:
            if str(entry.get("node") or "") != node_id:
                continue
            ops = {str(op) for op in (entry.get("operations") or [])}
            if last >= 0 and not (ops & live_ids):
                continue
            quotes = _quote_spans(entry.get("quotes"))
            if quotes:
                latest = quotes
    spans: list[dict[str, Any]] = []
    for span in latest:
        if str(span.get("section_id") or "") in source_set:
            spans.append(dict(span))
    return spans


def _history(run_path: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from graph_building.node_history import NodeHistoryLog

    log = NodeHistoryLog(run_path)
    return list(log.events()), list(log.entries())


def number_provenance_flags(
    graph: Any,
    events: list[Mapping[str, Any]],
    entries: list[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    flags: list[dict[str, Any]] = []
    hints: list[dict[str, Any]] = []
    for name, data in graph.G.nodes(data=True):
        kind = str(data.get("type") or "")
        if kind not in {"ECG", "Patient", "Rule", "Diagnosis", "Qualifier"}:
            continue
        if hasattr(graph, "is_builtin_node") and graph.is_builtin_node(str(name)):
            continue
        sources = coerce_sources(data.get("sources"))
        spans = live_quote_spans(str(name), events, entries, sources)
        description = str(data.get("description") or "")
        formula = str(data.get("formula") or "")
        stated = _unique(text_numbers(description) + provenance_formula_numbers(formula))
        if not spans:
            if stated:
                hints.append(
                    {
                        "check": "no_quote_spans",
                        "item": str(name),
                        "issue": f"no quote spans {name}",
                        "severity": "hint",
                    }
                )
            continue
        span_numbers = set(text_numbers(" ".join(_span_text(span) for span in spans)))
        for number in stated:
            if number not in span_numbers:
                flags.append(
                    {
                        "item": str(name),
                        "issue": f"{number} {name}",
                        "severity": "high",
                        "check": "number_provenance",
                    }
                )
    return flags, hints


def _unit_stem(unit: str) -> str:
    word = str(unit or "").lower()
    for stem in ("hour", "minute", "day", "week"):
        if word.startswith(stem):
            return stem
    return word


def _stated_windows(text: str) -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for match in _WINDOW_STATED.finditer(str(text or "")):
        found.add((match.group(1), _unit_stem(match.group(2))))
    return found


def _parent_states_window(graph: Any, rule_id: str, number: str, unit: str) -> bool:
    """A parent of any type counts when its description or formula states the window."""
    try:
        parents = list(graph.G.predecessors(rule_id))
    except Exception:
        return False
    for parent in parents:
        data = graph.G.nodes[parent]
        blob = f"{data.get('description') or ''} {data.get('formula') or ''}"
        if (number, unit) in _stated_windows(blob):
            return True
    return False


def criteria_window_hints(
    graph: Any,
    events: list[Mapping[str, Any]],
    entries: list[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    hints: list[dict[str, Any]] = []
    for name, data in graph.G.nodes(data=True):
        if str(data.get("type") or "") != "Rule":
            continue
        sources = coerce_sources(data.get("sources"))
        spans = live_quote_spans(str(name), events, entries, sources)
        blob = " ".join(_span_text(span) for span in spans)
        blob = f"{blob} {data.get('Name') or ''} {data.get('description') or ''}"
        if not _WINDOW.search(blob):
            continue
        windows = _stated_windows(blob)
        if windows and all(
            _parent_states_window(graph, str(name), number, unit) for number, unit in windows
        ):
            continue
        hints.append(
            {
                "check": "criteria_windows",
                "item": str(name),
                "issue": f"time window {name}",
                "severity": "hint",
            }
        )
    return hints


def inferred_branch_flags(graph: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, data in graph.G.nodes(data=True):
        if str(data.get("type") or "") != "Rule":
            continue
        formula = str(data.get("formula") or "")
        for item in coerce_branches(data.get("inferred_branches")):
            branch = item["branch"]
            if branch and branch_matches_formula(formula, branch):
                continue
            rows.append(
                {
                    "item": str(name),
                    "issue": f"{branch} {name}",
                    "severity": "high",
                    "check": "inferred_branch_stale",
                }
            )
    return rows


def guard_inferred_branches(
    graph: Any,
    node_id: str,
    formula: str,
    raw: Mapping[str, Any],
) -> str | None:
    """Refuse a stale branch list unless this call sets ``inferred_branches``."""
    enabled = "inferred_branch_stale" in set(getattr(graph, "kb_checks", ()) or ())
    if "inferred_branches" in raw and not enabled:
        return "inferred_branches is not accepted by this builder"
    if not enabled:
        return None
    if "inferred_branches" in raw:
        try:
            proposed = coerce_branches(raw.get("inferred_branches"))
        except (TypeError, ValueError, json.JSONDecodeError):
            return "inferred_branches must be a list of {branch, why}"
        for item in proposed:
            if not item["branch"] or not branch_matches_formula(formula, item["branch"]):
                return f"inferred_branches: {item['branch'] or '(empty)'} is not in the formula"
            if not item["why"]:
                return "inferred_branches needs one line on why you inferred it"
        return None
    if not graph.G.has_node(node_id):
        return None
    current = coerce_branches(graph.G.nodes[node_id].get("inferred_branches"))
    stale = [
        item["branch"]
        for item in current
        if item["branch"] and not branch_matches_formula(formula, item["branch"])
    ]
    if stale:
        return "inferred_branches is stale; set inferred_branches on this call"
    return None


def assign_inferred_branches(node: dict[str, Any], raw: Mapping[str, Any]) -> None:
    if "inferred_branches" not in raw:
        return
    node["inferred_branches"] = coerce_branches(raw.get("inferred_branches"))


def _canonical(value: Any) -> Any:
    """JSON-ready form of a graph value. An unknown type raises, never a repr."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, (str, int)) or isinstance(key, bool):
                raise TypeError(f"cannot hash a mapping key of type {type(key).__name__}")
            out[str(key)] = _canonical(item)
        return out
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, (set, frozenset)):
        items = [_canonical(item) for item in value]
        return sorted(items, key=lambda item: json.dumps(item, sort_keys=True, ensure_ascii=False))
    if isinstance(value, type):
        return f"type:{value.__module__}.{value.__qualname__}"
    item_method = getattr(value, "item", None)
    if type(value).__module__ == "numpy" and callable(item_method):
        return _canonical(item_method())
    raise TypeError(f"cannot hash a value of type {type(value).__name__}")


def _canonical_json(value: Any) -> str:
    return json.dumps(_canonical(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def check_inputs_hash(
    graph: Any,
    run_path: Any,
    node_id: str,
    *,
    history: tuple[list[dict[str, Any]], list[dict[str, Any]]] | None = None,
) -> str:
    """SHA-256 of everything the checks read for one node.

    Parts: ``node`` (all attributes), ``edges`` (every incident edge with the
    other node's id and type), ``parents`` (every in-neighbour with all attributes),
    ``variables`` (the nodes the formula names, or None when one is missing),
    ``sources`` and ``spans`` (live quote spans from the node history).
    """
    G = graph.G
    data = G.nodes[node_id]
    edges: list[dict[str, Any]] = []
    for src, _dst, edata in G.in_edges(node_id, data=True):
        edges.append(
            {"direction": "in", "other": str(src), "other_type": G.nodes[src].get("type"), "attrs": dict(edata)}
        )
    for _src, dst, edata in G.out_edges(node_id, data=True):
        edges.append(
            {"direction": "out", "other": str(dst), "other_type": G.nodes[dst].get("type"), "attrs": dict(edata)}
        )
    edges.sort(key=_canonical_json)
    # Whole attribute dicts: criteria_windows reads description and formula, and the Qualifier
    # trigger check reads the source's activation and condition fields.
    parents = [{"id": str(parent), "attrs": dict(G.nodes[parent])} for parent in G.predecessors(node_id)]
    parents.sort(key=_canonical_json)
    # The formula checks look up every variable the formula names: its existence, type and enum values.
    try:
        names = list(graph._formula_variable_names(str(data.get("formula") or "")))
    except ValueError:
        names = ["<unparsable formula>"]
    variables = {
        name: (dict(G.nodes[name]) if G.has_node(name) else None) for name in sorted(set(names))
    }
    sources = coerce_sources(data.get("sources"))
    events, entries = history if history is not None else _history(run_path)
    payload = {
        "node": dict(data),
        "edges": edges,
        "parents": parents,
        "variables": variables,
        "sources": sources,
        "spans": live_quote_spans(str(node_id), events, entries, sources),
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def row_inputs_hash(graph: Any, run_path: Any, item: str, *, history: Any = None) -> str:
    """Hash for a flag's item, or "" when the item is not a node in the graph."""
    if not graph.G.has_node(item):
        return ""
    return check_inputs_hash(graph, run_path, item, history=history)


def dismissal_holds(
    graph: Any,
    run_path: Any,
    stored: Mapping[str, Any] | None,
    item: str,
    *,
    history: Any = None,
) -> bool:
    """True while a stored false_flag or overruled still matches what the check reads."""
    if not isinstance(stored, Mapping):
        return False
    if str(stored.get("outcome") or "").strip() not in DISMISS_OUTCOMES:
        return False
    recorded = str(stored.get("content_hash") or "")
    if not recorded:
        return False
    current = row_inputs_hash(graph, run_path, str(item or ""), history=history)
    return bool(current) and current == recorded


def split_dismissed(
    graph: Any, run_path: Any, rows: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(listed, dismissed) rows. A dismissed row carries its outcome and reason."""
    from graph_building.run_state import get_run_state

    state = get_run_state(run_path)
    stored = _store_rows(state) if AUDIT_STORE in state._store_specs else {}
    history = _history(run_path)
    listed: list[dict[str, Any]] = []
    dismissed: list[dict[str, Any]] = []
    for row in rows:
        record = stored.get(str(row.get("flag_id") or ""))
        if dismissal_holds(graph, run_path, record, str(row.get("item") or ""), history=history):
            shown = dict(row)
            shown["outcome"] = str(record.get("outcome") or "")
            shown["reason"] = str(record.get("reason") or "")
            dismissed.append(shown)
        else:
            listed.append(row)
    return listed, dismissed


def quote_texts_for(
    events: list[Mapping[str, Any]], entries: list[Mapping[str, Any]]
) -> Any:
    """``spans_for(node_id, sources)`` -> the live quote texts of one node."""

    def spans_for(node_id: str, sources: list[str]) -> list[str]:
        return [_span_text(span) for span in live_quote_spans(node_id, events, entries, sources)]

    return spans_for


def section_title_for(graph: Any) -> Any:
    def title_for(section_id: str) -> str:
        try:
            record = graph.section_record(section_id)
        except Exception:
            return ""
        return str(getattr(record, "section", "") or "")

    return title_for


def coverage_flags(
    graph: Any, events: list[Mapping[str, Any]], entries: list[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    spans_for = quote_texts_for(events, entries)
    return [
        *quoted_branch_flags(graph, spans_for),
        *condition_without_tree_flags(graph, spans_for, section_title_for(graph)),
        *rule_target_generic_flags(graph, section_title_for(graph)),
        *exact_zero_equality_flags(graph),
    ]


def collect_check_rows(graph: Any, run_path: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    events, entries = _history(run_path)
    rows = annotate_flags(list(graph.validate_graph()))
    flags, no_spans = number_provenance_flags(graph, events, entries)
    rows.extend(annotate_flags(flags))
    rows.extend(annotate_flags(inferred_branch_flags(graph)))
    rows.extend(annotate_flags(coverage_flags(graph, events, entries)))
    hints = annotate_flags(
        no_spans
        + criteria_window_hints(graph, events, entries)
    )
    return rows, hints


def _store_rows(state: Any) -> dict[str, Any]:
    from graph_building.run_state import thaw

    payload = thaw(state.stores.get(AUDIT_STORE) or {})
    rows = payload.get("rows")
    return dict(rows) if isinstance(rows, dict) else {}


def open_tracked_ids(graph: Any, run_path: Any) -> list[str]:
    from graph_building.run_state import get_run_state

    rows, _hints = collect_check_rows(graph, run_path)
    state = get_run_state(run_path)
    stored = _store_rows(state) if AUDIT_STORE in state._store_specs else {}
    history = _history(run_path)
    open_ids: list[str] = []
    seen: set[str] = set()
    for row in rows:
        if not is_tracked(row):
            continue
        fid = str(row.get("flag_id") or "")
        if not fid or fid in seen:
            continue
        record = stored.get(fid)
        if dismissal_holds(graph, run_path, record, str(row.get("item") or ""), history=history):
            continue
        outcome = str((record or {}).get("outcome") or "").strip()
        if not outcome or outcome in {"fixed", "rewritten"} or outcome in DISMISS_OUTCOMES:
            seen.add(fid)
            open_ids.append(fid)
    for fid, row in stored.items():
        if str((row or {}).get("check") or "") != "inference_review":
            continue
        outcome = str((row or {}).get("outcome") or "").strip()
        if outcome in DISMISS_OUTCOMES:
            if dismissal_holds(graph, run_path, row, str((row or {}).get("item") or ""), history=history):
                continue
        elif outcome:
            continue
        if fid not in seen:
            seen.add(str(fid))
            open_ids.append(str(fid))
    return open_ids


def open_by_check(graph: Any, run_path: Any) -> dict[str, int]:
    from graph_building.run_state import get_run_state

    wanted = set(open_tracked_ids(graph, run_path))
    counts: dict[str, int] = {}
    rows, _hints = collect_check_rows(graph, run_path)
    state = get_run_state(run_path)
    stored = _store_rows(state) if AUDIT_STORE in state._store_specs else {}
    known: dict[str, str] = {}
    for row in rows:
        known[str(row.get("flag_id") or "")] = str(row.get("check") or "")
    for fid, row in stored.items():
        known.setdefault(str(fid), str((row or {}).get("check") or ""))
    for fid in wanted:
        check = known.get(fid) or "hygiene"
        counts[check] = counts.get(check, 0) + 1
    return counts


_GROUPING_OUTCOMES = {"fixed", "rewritten"}
_REVIEW_OUTCOMES = {"fixed", "rewritten", "overruled", "false_flag"}
_ANY_OUTCOMES = {"fixed", "rewritten", "false_flag"}


def _allowed_outcomes(check: str) -> set[str]:
    if check in {"formula_grouping", "inferred_branch_stale"}:
        return set(_GROUPING_OUTCOMES)
    if check == "inference_review":
        return set(_REVIEW_OUTCOMES)
    if check == CONDITION_CHECK:
        return _ANY_OUTCOMES | {"not_a_diagnosis"}
    if check == BRANCH_CHECK:
        return _ANY_OUTCOMES | {"task_added"}
    return set(_ANY_OUTCOMES)


# Checks whose dismissal must quote the source: the reason repeats >= 20 characters of a cited quote.
_QUOTE_REASON_CHECKS = {BRANCH_CHECK: {"false_flag"}, CONDITION_CHECK: {"false_flag", "not_a_diagnosis"}}


def _quote_reason_error(
    graph: Any, check: str, outcome: str, item: str, reason: str, history: tuple[list[Any], list[Any]]
) -> str | None:
    if outcome not in _QUOTE_REASON_CHECKS.get(check, set()):
        return None
    sources = coerce_sources(graph.G.nodes[item].get("sources")) if graph.G.has_node(item) else []
    quotes = quote_texts_for(*history)(item, sources)
    if reason_quotes_span(reason, quotes):
        return None
    return (
        f"{outcome} for {check} needs a reason that quotes at least 20 characters "
        f"of a source quote cited by {item}"
    )


def _task_error(run_path: Any, item: str) -> str | None:
    from graph_building.run_state import TASKS_STORE, store_payload

    try:
        tasks = list((store_payload(run_path, TASKS_STORE) or {}).get("tasks") or [])
    except Exception:
        tasks = []
    for task in tasks:
        text = f"{task.get('title') or ''} {task.get('notes') or ''}"
        if str(task.get("status") or "open") in {"open", "in_progress"} and item in text:
            return None
    return f"task_added needs an open task whose title or notes name {item}; call add_task first"


def resolve_flags(graph: Any, run_path: Any, items: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Record outcomes in one transaction.

    ``fixed`` and ``rewritten`` are judged on the live graph at this call: a flag
    that still fires is refused. A stored outcome row carries ``content_hash``,
    the hash of what its check reads, so a later change reopens a dismissal.
    """
    from graph_building.run_state import get_run_state

    state = get_run_state(run_path)
    state.enable_store(AUDIT_STORE)
    current, _hints = collect_check_rows(graph, run_path)
    by_id = {str(row.get("flag_id") or ""): row for row in current}
    history = _history(run_path)
    results: list[dict[str, Any]] = []

    def _apply(payload: dict[str, Any]) -> dict[str, Any]:
        rows = payload.get("rows")
        if not isinstance(rows, dict):
            rows = {}
            payload["rows"] = rows
        for item in items:
            fid = str(item.get("flag_id") or "").strip()
            outcome = str(item.get("outcome") or "").strip()
            reason = str(item.get("reason") or "").strip()
            node_id = str(item.get("node_id") or item.get("item") or "").strip()
            issue = str(item.get("issue") or "").strip()
            if not fid and node_id and issue:
                check = "lead"
                fid = flag_id(check, node_id, issue)
                rows.setdefault(
                    fid,
                    {
                        "flag_id": fid,
                        "check": check,
                        "item": node_id,
                        "issue": issue,
                        "severity": "high",
                    },
                )
            row = rows.get(fid) or by_id.get(fid)
            if not isinstance(row, dict):
                if not reason:
                    results.append({"flag_id": fid, "ok": False, "error": "reason is empty"})
                    continue
                results.append({"flag_id": fid, "ok": False, "error": "unknown flag"})
                continue
            check = str(row.get("check") or "hygiene")
            if not reason:
                results.append({"flag_id": fid, "ok": False, "error": "reason is empty"})
                continue
            if outcome not in _allowed_outcomes(check):
                results.append(
                    {
                        "flag_id": fid,
                        "ok": False,
                        "error": f"{check} does not accept outcome {outcome}",
                    }
                )
                continue
            if outcome == "task_added":
                problem = _task_error(run_path, str(row.get("item") or ""))
                if problem:
                    results.append({"flag_id": fid, "ok": False, "error": problem})
                    continue
            problem = _quote_reason_error(graph, check, outcome, str(row.get("item") or ""), reason, history)
            if problem:
                results.append({"flag_id": fid, "ok": False, "error": problem})
                continue
            if outcome in {"fixed", "rewritten"} and fid in by_id:
                results.append(
                    {
                        "flag_id": fid,
                        "ok": False,
                        "error": f"{fid} still fires after {outcome}",
                    }
                )
                continue
            stored = dict(row)
            stored["outcome"] = outcome
            stored["reason"] = reason
            stored["content_hash"] = row_inputs_hash(
                graph, run_path, str(row.get("item") or ""), history=history
            )
            rows[fid] = stored
            results.append({"flag_id": fid, "ok": True, "outcome": outcome})
        return payload

    with state.write("resolve-flags") as tx:
        tx.mutate(AUDIT_STORE, _apply)
    return {"results": results, "open": open_tracked_ids(graph, run_path)}


def remember_listed_rows(graph: Any, run_path: Any) -> None:
    """Store each listed flag that is not already recorded, without an outcome.

    A flag that stops firing stays known, so ``fixed`` can close it.
    """
    from graph_building.run_state import get_run_state

    state = get_run_state(run_path)
    state.enable_store(AUDIT_STORE)
    current_rows, _hints = collect_check_rows(graph, run_path)

    def _remember(body: dict[str, Any]) -> dict[str, Any]:
        rows = body.get("rows")
        if not isinstance(rows, dict):
            rows = {}
            body["rows"] = rows
        for row in current_rows:
            fid = str(row.get("flag_id") or "")
            if fid and fid not in rows:
                rows[fid] = dict(row)
        return body

    with state.write("remember-flags") as tx:
        tx.mutate(AUDIT_STORE, _remember)


def open_tasks_note(run_path: Any) -> str:
    """Open tasks, listed after a save or validate. They never refuse a save."""
    from graph_building.tasks import open_task_lines

    lines = open_task_lines(run_path)
    if not lines:
        return ""
    return f"\nOpen tasks ({len(lines)}): " + "; ".join(lines)


def save_with_gate(graph: Any, run_path: Any, *, limit: int) -> str:
    """Refuse a save while tracked flags are open, at most ``limit`` times."""
    from graph_building.run_state import get_run_state
    from graph_building.tools import replace_run_graph

    state = get_run_state(run_path)
    state.enable_store(AUDIT_STORE)
    remember_listed_rows(graph, run_path)
    open_ids = open_tracked_ids(graph, run_path)
    from graph_building.run_state import thaw

    payload = thaw(state.stores.get(AUDIT_STORE) or {})
    refusals = int(payload.get("refusals") or 0)
    if open_ids and refusals < int(limit):

        def _bump(body: dict[str, Any]) -> dict[str, Any]:
            body["refusals"] = int(body.get("refusals") or 0) + 1
            return body

        with state.write("save-gate") as tx:
            tx.mutate(AUDIT_STORE, _bump)
        state.persist()
        listed = ", ".join(open_ids)
        return (
            f"Error: {len(open_ids)} open: {listed}. "
            "Record an outcome for each in one resolve_flags call, then save_graph. "
            f"After {limit} refusals, save proceeds and records the open flags."
        )
    status = "completed_with_open_flags" if open_ids else "complete"

    def _mark(body: dict[str, Any]) -> dict[str, Any]:
        body["status"] = status
        return body

    with state.write("save-gate-status") as tx:
        tx.mutate(AUDIT_STORE, _mark)
    path = replace_run_graph(graph, run_path)
    return f"Final graph saved to {path}{open_tasks_note(run_path)}"


def audit_status_payload(
    graph: Any,
    run_path: Any,
    *,
    terminal: str,
) -> dict[str, Any]:
    from graph_building.run_state import get_run_state, thaw

    state = get_run_state(run_path)
    state.enable_store(AUDIT_STORE)
    counts = open_by_check(graph, run_path)
    open_count = sum(counts.values())
    payload = thaw(state.stores.get(AUDIT_STORE) or {})
    if terminal == "stopped":
        status = "stopped"
    elif terminal == "failed":
        status = "failed"
    elif open_count > 0:
        status = "completed_with_open_flags"
    else:
        status = "complete"

    def _mark(body: dict[str, Any]) -> dict[str, Any]:
        body["status"] = status
        return body

    with state.write("audit-summary") as tx:
        tx.mutate(AUDIT_STORE, _mark)
    return {
        "status": status,
        "open_by_check": counts,
        "open_count": open_count,
        "refusals": int(payload.get("refusals") or 0),
    }


def reset_audit_gate(run_path: Any) -> None:
    """A fork starts the refusal counter again and keeps outcome rows."""
    from graph_building.run_state import get_run_state

    state = get_run_state(run_path)
    if AUDIT_STORE not in state._manifest_files and AUDIT_STORE not in state._store_specs:
        return
    state.enable_store(AUDIT_STORE)

    def _reset(body: dict[str, Any]) -> dict[str, Any]:
        body["refusals"] = 0
        body["status"] = ""
        return body

    with state.write("fork-audit-reset") as tx:
        tx.mutate(AUDIT_STORE, _reset)
    state.persist(label="fork-audit-reset")


def _unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered
