"""Pairwise repeatability metrics for two knowledge graphs from the same literature.

No single overall score. The returned dict is JSON-serializable for a notebook
or a later dashboard.
"""

from __future__ import annotations

import argparse
import ast
import json
import keyword
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable

import networkx as nx

from graph_building.evaluation import compute_graph_metrics
from graph_building.search import closest_match
from graph_building.graph_saving import load_graphml
from graph_building.GraphBuilder import FORMULA_BUILTINS
from kb.quote_spans import (
    coerce_stored_quotes,
    format_span_display,
)
from graph_building.sources import coerce_sources, is_builtin_source

# Two quote spans are the same passage when section_id matches and the
# half-open ranges [start, end) overlap. Touching at an endpoint does not count.
PASSAGE_RULE = (
    "Two spans are the same passage when section_id is the same and the "
    "half-open offsets [start, end) overlap. Ranges that only touch at an endpoint do not overlap."
)
_CMP_OPS: dict[type[ast.cmpop], str] = {
    ast.Gt: ">",
    ast.GtE: ">=",
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Eq: "==",
    ast.NotEq: "!=",
}
_FLIP_OPS = {">": "<", ">=": "<=", "<": ">", "<=": ">=", "==": "==", "!=": "!="}

# Caps for the text the earlier diagnosis matcher sees. The numeric name score is not a cutoff.
_MATCH_DESCRIPTION_CAP = 800
_MATCH_QUOTE_CAP = 400
_MATCH_QUOTE_LIMIT = 4
_MATCH_REASON_CAP = 500
_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")


def compare_repeatability(
    graph_a: nx.DiGraph | str | Path,
    graph_b: nx.DiGraph | str | Path,
    *,
    decisions: dict[str, Any] | None = None,
    legacy_decisions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare two graphs from the same literature.

    ``decisions`` is a saved matcher result. ``None`` leaves the greedy
    pre-pairs as candidates, which are not matched. A dict, including one
    with an empty pair list, means the matcher has run: only its pairs join
    the exact pairs as matched, and every other diagnosis is unmatched.
    """
    path_a, graph_a = _load(graph_a)
    path_b, graph_b = _load(graph_b)
    if decisions is not None and not isinstance(decisions, dict):
        decisions = None
    diagnoses = _compare_diagnoses(graph_a, graph_b, decisions)
    aligned = [(row["a"], row["b"]) for row in diagnoses["exact_matches"]] + [
        (row["a"], row["b"]) for row in diagnoses["llm_matches"]
    ]
    # Candidate boards are display-only until the matcher confirms them.
    rows = diagnoses["rows"]
    display_pairs = [
        (str(row["a"]), str(row["b"]))
        for row in rows
        if row.get("kind") == "candidate" and row.get("a") and row.get("b")
    ]
    leftover_a = [str(row["a"]) for row in rows if row.get("kind") == "only_a" and row.get("a")]
    leftover_b = [str(row["b"]) for row in rows if row.get("kind") == "only_b" and row.get("b")]
    rules = _compare_rules(
        graph_a,
        graph_b,
        aligned,
        unmatched_a=leftover_a,
        unmatched_b=leftover_b,
        display_pairs=display_pairs,
    )
    symptoms = _symptom_report(rules)
    qualifiers = _compare_qualifiers(
        graph_a,
        graph_b,
        aligned,
        rules["paired_rules"],
    )
    source_coverage = _source_coverage(graph_a, graph_b)
    report = {
        "graphs": [
            {"label": "a", "path": path_a, **compute_graph_metrics(graph_a)},
            {"label": "b", "path": path_b, **compute_graph_metrics(graph_b)},
        ],
        "summary": _summary(diagnoses, symptoms, rules, graph_a, graph_b),
        "source_coverage": source_coverage,
        "diagnoses": diagnoses,
        "rules": rules,
        "symptoms": symptoms,
        "qualifiers": qualifiers,
        "earlier_matcher": {
            "counted": False,
            "label": "earlier matcher",
            "decisions": None if legacy_decisions is None else dict(legacy_decisions),
        },
    }
    return report


def _load(value: nx.DiGraph | str | Path) -> tuple[str, nx.DiGraph]:
    if isinstance(value, nx.DiGraph):
        return "", value
    path = Path(value)
    graph = load_graphml(path)
    for _, data in graph.nodes(data=True):
        data["sources"] = coerce_sources(data.get("sources"))
    for _, _, data in graph.edges(data=True):
        data["sources"] = coerce_sources(data.get("sources"))
    try:
        shown = path.as_posix()
    except Exception:
        shown = str(path)
    return shown, graph


def _node_type(graph: nx.DiGraph, name: str) -> str:
    return str(graph.nodes[name].get("type") or "")


def _rel(data: dict[str, Any] | None) -> str:
    if not data:
        return ""
    return str(data.get("relationship") or data.get("relation") or "")


def _nodes_of(graph: nx.DiGraph, node_type: str) -> list[str]:
    return [name for name, data in graph.nodes(data=True) if data.get("type") == node_type]


def _normalize_name(name: str) -> str:
    text = str(name).lower().replace("_", " ").replace("-", " ")
    return " ".join(text.split())


def _label_key(graph: nx.DiGraph, node_id: str) -> str:
    if not node_id or not graph.has_node(node_id):
        return ""
    raw = str(graph.nodes[node_id].get("label") or node_id).strip()
    return _normalize_name(raw or node_id)


def _name_key(graph: nx.DiGraph, node_id: str) -> str:
    if not node_id or not graph.has_node(node_id):
        return ""
    return _normalize_name(str(graph.nodes[node_id].get("Name") or ""))


def _pair_exact_field(
    items_a: list[str],
    items_b: list[str],
    key_a: dict[str, str],
    key_b: dict[str, str],
    used_a: set[str],
    used_b: set[str],
) -> list[tuple[str, str]]:
    """Pair unused nodes whose field key is identical. Each node is used once."""
    buckets: dict[str, list[str]] = {}
    for item in items_b:
        if item in used_b:
            continue
        key = key_b.get(item) or ""
        if not key:
            continue
        buckets.setdefault(key, []).append(item)
    pairs: list[tuple[str, str]] = []
    for item in items_a:
        if item in used_a:
            continue
        key = key_a.get(item) or ""
        if not key:
            continue
        partner = next((other for other in buckets.get(key, []) if other not in used_b), None)
        if partner is None:
            continue
        used_a.add(item)
        used_b.add(partner)
        pairs.append((item, partner))
    return pairs


def _perfect_match_pairs(
    graph_a: nx.DiGraph,
    graph_b: nx.DiGraph,
    items_a: list[str],
    items_b: list[str],
) -> list[tuple[str, str]]:
    """1:1 pairs whose label matches, then 1:1 pairs whose Name matches."""
    used_a: set[str] = set()
    used_b: set[str] = set()
    label_a = {item: _label_key(graph_a, item) for item in items_a}
    label_b = {item: _label_key(graph_b, item) for item in items_b}
    name_a = {item: _name_key(graph_a, item) for item in items_a}
    name_b = {item: _name_key(graph_b, item) for item in items_b}
    pairs = _pair_exact_field(items_a, items_b, label_a, label_b, used_a, used_b)
    pairs.extend(_pair_exact_field(items_a, items_b, name_a, name_b, used_a, used_b))
    return pairs


def diagnosis_name_similarity(left: str, right: str) -> float:
    """Score two diagnosis names from 0 to 100.

    Exact matches after case, underscore, and hyphen normalization are 100.
    Other pairs use RapidFuzz WRatio at its default settings.
    """
    a = _normalize_name(left)
    b = _normalize_name(right)
    if not a or not b:
        return 0.0
    if a == b:
        return 100.0
    found = closest_match(a, [b], top_k=1)
    if not found:
        return 0.0
    return float(found[0].score)


def _round(value: float) -> float:
    return round(float(value), 4)


def _jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    a, b = set(left), set(right)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _greedy_match(
    items_a: list[Any],
    items_b: list[Any],
    score_fn: Callable[[Any, Any], float],
    threshold: float,
) -> tuple[list[tuple[Any, Any, float]], list[Any], list[Any]]:
    ranked: list[tuple[float, Any, Any]] = []
    for item_a in items_a:
        for item_b in items_b:
            ranked.append((float(score_fn(item_a, item_b)), item_a, item_b))
    ranked.sort(key=lambda row: row[0], reverse=True)
    used_a: set[Any] = set()
    used_b: set[Any] = set()
    matched: list[tuple[Any, Any, float]] = []
    for score, item_a, item_b in ranked:
        if score < threshold:
            continue
        if item_a in used_a or item_b in used_b:
            continue
        used_a.add(item_a)
        used_b.add(item_b)
        matched.append((item_a, item_b, score))
    leftover_a = [item for item in items_a if item not in used_a]
    leftover_b = [item for item in items_b if item not in used_b]
    return matched, leftover_a, leftover_b


def _name_score(left: str, right: str, norm_a: dict[str, str], norm_b: dict[str, str]) -> float:
    """WRatio of two diagnosis ids. No cutoff: a low score is still a pre-pair."""
    found = closest_match(norm_a.get(left) or "", [norm_b.get(right) or ""], top_k=1)
    if not found:
        return 0.0
    return float(found[0].score)


def _diagnosis_plan(
    graph_a: nx.DiGraph,
    graph_b: nx.DiGraph,
) -> dict[str, Any]:
    """Exact pairs, then a 1:1 greedy pre-pair of whoever is left. No threshold."""
    names_a = _nodes_of(graph_a, "Diagnosis")
    names_b = _nodes_of(graph_b, "Diagnosis")
    exact_pairs = _perfect_match_pairs(graph_a, graph_b, names_a, names_b)
    used_a = {left for left, _right in exact_pairs}
    used_b = {right for _left, right in exact_pairs}
    rest_a = [name for name in names_a if name not in used_a]
    rest_b = [name for name in names_b if name not in used_b]
    norm_a = {name: _normalize_name(name) for name in rest_a}
    norm_b = {name: _normalize_name(name) for name in rest_b}

    def score(left: str, right: str) -> float:
        return _name_score(left, right, norm_a, norm_b)

    matched, leftover_a, leftover_b = _greedy_match(rest_a, rest_b, score, 0)
    matched.sort(key=lambda item: (-item[2], _normalize_name(item[0]), _normalize_name(item[1])))
    return {
        "exact_pairs": exact_pairs,
        "rest_a": rest_a,
        "rest_b": rest_b,
        "norm_a": norm_a,
        "norm_b": norm_b,
        "candidates": matched,
        "leftover_a": leftover_a,
        "leftover_b": leftover_b,
    }


def _clip_text(value: Any, limit: int) -> str:
    return str(value or "").strip()[:limit]


def _diagnosis_detail(graph: nx.DiGraph, node_id: str) -> dict[str, Any]:
    """Id, display name, description, and cited quote text. No source titles."""
    data = graph.nodes[node_id] if node_id and graph.has_node(node_id) else {}
    quotes: list[str] = []
    for raw in coerce_stored_quotes(data.get("quote")):
        if not isinstance(raw, dict):
            continue
        text = str(raw.get("text") or "").strip()
        if not text:
            text = format_span_display(raw).strip().strip('"')
        text = _clip_text(text, _MATCH_QUOTE_CAP)
        if not text or text in quotes:
            continue
        quotes.append(text)
        if len(quotes) >= _MATCH_QUOTE_LIMIT:
            break
    return {
        "id": node_id,
        "name": _display_name(graph, node_id),
        "description": _clip_text(data.get("description") or data.get("text") or "", _MATCH_DESCRIPTION_CAP),
        "quotes": quotes,
    }


def diagnosis_match_packet(graph_a: nx.DiGraph, graph_b: nx.DiGraph) -> dict[str, Any]:
    """What the matcher reviews. Exact pairs are omitted from the open lists."""
    plan = _diagnosis_plan(graph_a, graph_b)
    candidates: list[dict[str, Any]] = []
    for left, right, value in plan["candidates"]:
        candidates.append(
            {
                "a": left,
                "b": right,
                "score": _round(value),
                "a_detail": _diagnosis_detail(graph_a, left),
                "b_detail": _diagnosis_detail(graph_b, right),
            }
        )
    leftover_a = [
        _diagnosis_detail(graph_a, name)
        for name in sorted(plan["leftover_a"], key=_normalize_name)
    ]
    leftover_b = [
        _diagnosis_detail(graph_b, name)
        for name in sorted(plan["leftover_b"], key=_normalize_name)
    ]
    return {
        "exact": [{"a": left, "b": right} for left, right in plan["exact_pairs"]],
        "candidates": candidates,
        "leftover_a": leftover_a,
        "leftover_b": leftover_b,
        "open_a": [row["a_detail"] for row in candidates] + leftover_a,
        "open_b": [row["b_detail"] for row in candidates] + leftover_b,
    }


def kb_matching_packet(graph_a: nx.DiGraph, graph_b: nx.DiGraph) -> dict[str, Any]:
    """Unclipped cards for kb_matching V1. Exact pairs stay out of the open lists."""
    base = diagnosis_match_packet(graph_a, graph_b)

    def rules_for(graph: nx.DiGraph, node_id: str) -> list[dict[str, Any]]:
        cards: list[dict[str, Any]] = []
        for rule in _rules_for_diagnosis(graph, node_id):
            data = graph.nodes[rule] if graph.has_node(rule) else {}
            cards.append(
                {
                    "id": rule,
                    "name": _display_name(graph, rule),
                    "formula": str(data.get("formula") or ""),
                    "text": str(data.get("text") or data.get("description") or ""),
                }
            )
        return cards

    def enrich(graph: nx.DiGraph, detail: dict[str, Any]) -> dict[str, Any]:
        node_id = str(detail.get("id") or "")
        data = graph.nodes[node_id] if node_id and graph.has_node(node_id) else {}
        return {
            "id": node_id,
            "name": str(data.get("Name") or data.get("name") or detail.get("name") or node_id),
            "description": str(data.get("description") or ""),
            "rules": rules_for(graph, node_id),
        }

    return {
        "exact": list(base.get("exact") or []),
        "open_a": [enrich(graph_a, row) for row in base.get("open_a") or [] if isinstance(row, dict)],
        "open_b": [enrich(graph_b, row) for row in base.get("open_b") or [] if isinstance(row, dict)],
    }


def _apply_match_decisions(
    rest_a: list[str],
    rest_b: list[str],
    decisions: dict[str, Any],
    score_fn: Callable[[str, str], float],
) -> tuple[list[tuple[str, str, float, str]], list[str], list[str]]:
    """Keep the model's one-to-one pairs. Anything it did not pair is unmatched."""
    pool_a = set(rest_a)
    pool_b = set(rest_b)
    used_a: set[str] = set()
    used_b: set[str] = set()
    confirmed: list[tuple[str, str, float, str]] = []
    for item in decisions.get("pairs") or []:
        if not isinstance(item, dict):
            continue
        left = str(item.get("a") or "").strip()
        right = str(item.get("b") or "").strip()
        if left not in pool_a or right not in pool_b:
            continue
        if left in used_a or right in used_b:
            continue
        used_a.add(left)
        used_b.add(right)
        reason = _clip_text(item.get("reason"), _MATCH_REASON_CAP)
        confirmed.append((left, right, float(score_fn(left, right)), reason))
    only_a = [name for name in rest_a if name not in used_a]
    only_b = [name for name in rest_b if name not in used_b]
    return confirmed, only_a, only_b


def _compare_diagnoses(
    graph_a: nx.DiGraph,
    graph_b: nx.DiGraph,
    decisions: dict[str, Any] | None,
) -> dict[str, Any]:
    plan = _diagnosis_plan(graph_a, graph_b)
    exact = [{"a": left, "b": right} for left, right in plan["exact_pairs"]]

    def score(left: str, right: str) -> float:
        return _name_score(left, right, plan["norm_a"], plan["norm_b"])

    if decisions is None:
        llm_pairs: list[tuple[str, str, float, str]] = []
        candidate_pairs = list(plan["candidates"])
        only_a = list(plan["leftover_a"])
        only_b = list(plan["leftover_b"])
    else:
        llm_pairs, only_a, only_b = _apply_match_decisions(
            plan["rest_a"], plan["rest_b"], decisions, score
        )
        candidate_pairs = []
    llm = [
        {"a": left, "b": right, "score": _round(value), "reason": reason}
        for left, right, value, reason in llm_pairs
    ]
    candidates = [
        {"a": left, "b": right, "score": _round(value)}
        for left, right, value in candidate_pairs
    ]

    def diagnosis_row(
        kind: str,
        left: str,
        right: str,
        row_score: float | None,
        reason: str = "",
    ) -> dict[str, Any]:
        return {
            "a": left,
            "b": right,
            "a_name": _stored_name(graph_a, left) if left else "",
            "b_name": _stored_name(graph_b, right) if right else "",
            "kind": kind,
            "score": row_score,
            "reason": reason,
        }

    rows: list[dict[str, Any]] = [
        diagnosis_row("exact", row["a"], row["b"], 100.0)
        for row in sorted(exact, key=lambda item: _normalize_name(item["a"]))
    ]
    rows.extend(
        diagnosis_row("llm", row["a"], row["b"], row["score"], str(row.get("reason") or ""))
        for row in llm
    )
    rows.extend(
        diagnosis_row("candidate", row["a"], row["b"], row["score"])
        for row in candidates
    )
    for name in sorted(only_a, key=_normalize_name):
        rows.append(diagnosis_row("only_a", name, "", None))
    for name in sorted(only_b, key=_normalize_name):
        rows.append(diagnosis_row("only_b", "", name, None))
    n_exact = len(exact)
    n_llm = len(llm)
    n_candidate = len(candidates)
    n_only_a = len(only_a)
    n_only_b = len(only_b)
    # A matched pair is one diagnosis in the union. A diagnosis that is not
    # matched counts on its own, so a proposed pair counts as two.
    n_union = n_exact + n_llm + (n_candidate * 2) + n_only_a + n_only_b
    matched = n_exact + n_llm
    unmatched = n_union - matched
    return {
        "exact_matches": exact,
        "llm_matches": llm,
        "candidate_matches": candidates,
        "only_a": sorted(only_a),
        "only_b": sorted(only_b),
        "rows": rows,
        "decisions_applied": decisions is not None,
        "counts": {
            "n_exact": n_exact,
            "n_llm": n_llm,
            "n_candidate": n_candidate,
            "n_only_a": n_only_a,
            "n_only_b": n_only_b,
            "n_union": n_union,
        },
        "fractions": {
            "exact": _round(n_exact / n_union) if n_union else 0.0,
            "llm": _round(n_llm / n_union) if n_union else 0.0,
            "unmatched": _round(unmatched / n_union) if n_union else 0.0,
        },
    }


def _rules_for_diagnosis(graph: nx.DiGraph, diagnosis: str) -> list[str]:
    rules: list[str] = []
    if not graph.has_node(diagnosis):
        return rules
    for pred in graph.predecessors(diagnosis):
        if _node_type(graph, pred) != "Rule":
            continue
        if _rel(graph.get_edge_data(pred, diagnosis)) == "results_in":
            rules.append(pred)
    return rules


def _triggering_symptoms(graph: nx.DiGraph, rule: str) -> list[str]:
    symptoms: list[str] = []
    if not graph.has_node(rule):
        return symptoms
    for pred in graph.predecessors(rule):
        if _node_type(graph, pred) not in {"ECG", "Patient", "Rule"}:
            continue
        if _rel(graph.get_edge_data(pred, rule)) == "triggers":
            symptoms.append(pred)
    return symptoms


def _is_builtin_symptom(graph: nx.DiGraph, name: str) -> bool:
    if not graph.has_node(name):
        return False
    data = graph.nodes[name]
    sources = coerce_sources(data.get("sources"))
    if any(is_builtin_source(item) for item in sources):
        return True
    return data.get("type") == "ECG" and not str(data.get("formula") or "").strip()


def _expand_symptom(graph: nx.DiGraph, name: str, seen: set[str] | None = None) -> str:
    if seen is None:
        seen = set()
    if name in seen or not graph.has_node(name):
        return name
    seen.add(name)
    formula = str(graph.nodes[name].get("formula") or "").strip()
    if not formula:
        return name
    idents = sorted(set(_IDENT_RE.findall(formula)), key=len, reverse=True)
    expanded = formula
    for ident in idents:
        if ident in FORMULA_BUILTINS or not graph.has_node(ident):
            continue
        if _node_type(graph, ident) != "ECG":
            continue
        if _is_builtin_symptom(graph, ident) and not str(graph.nodes[ident].get("formula") or "").strip():
            continue
        replacement = _expand_symptom(graph, ident, seen)
        if replacement != ident:
            expanded = re.sub(rf"\b{re.escape(ident)}\b", f"({replacement})", expanded)
    return expanded


def _rule_expression(graph: nx.DiGraph, rule: str) -> str:
    if not graph.has_node(rule):
        return ""
    formula = str(graph.nodes[rule].get("formula") or "").strip()
    if formula:
        return _expand_symptom(graph, rule)
    symptoms = _triggering_symptoms(graph, rule)
    if not symptoms:
        return ""
    parts = [_expand_symptom(graph, name) for name in symptoms]
    if len(parts) == 1:
        return parts[0]
    return " and ".join(f"({part})" for part in parts)


def _canon_ast(node: ast.AST) -> ast.AST:
    if isinstance(node, ast.Expression):
        return ast.Expression(body=_canon_ast(node.body))  # type: ignore[arg-type]
    if isinstance(node, ast.BinOp):
        left = _canon_ast(node.left)
        right = _canon_ast(node.right)
        if isinstance(node.op, (ast.Add, ast.Mult, ast.BitOr, ast.BitAnd)):
            if ast.dump(left) > ast.dump(right):
                left, right = right, left
        return ast.BinOp(left=left, op=node.op, right=right)  # type: ignore[arg-type]
    if isinstance(node, ast.BoolOp):
        values = [_canon_ast(value) for value in node.values]
        if isinstance(node.op, (ast.And, ast.Or)):
            values.sort(key=ast.dump)
        return ast.BoolOp(op=node.op, values=values)  # type: ignore[arg-type]
    if isinstance(node, ast.UnaryOp):
        return ast.UnaryOp(op=node.op, operand=_canon_ast(node.operand))  # type: ignore[arg-type]
    if isinstance(node, ast.Compare):
        return ast.Compare(
            left=_canon_ast(node.left),
            ops=list(node.ops),
            comparators=[_canon_ast(item) for item in node.comparators],
        )
    if isinstance(node, ast.Call):
        return ast.Call(
            func=_canon_ast(node.func),
            args=[_canon_ast(arg) for arg in node.args],
            keywords=node.keywords,
        )
    return node


def _parse_expr(expr: str) -> ast.AST | None:
    try:
        from symptom_detection.formula_engine import FormulaRejected, parse_formula

        tree = parse_formula(expr)
    except (SyntaxError, FormulaRejected):
        return None
    return _canon_ast(tree)


def _ast_names(node: ast.AST) -> list[str]:
    return [child.id for child in ast.walk(node) if isinstance(child, ast.Name)]


def _ast_op_count(node: ast.AST) -> int:
    count = 0
    for child in ast.walk(node):
        if isinstance(child, (ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.Call)):
            count += 1
    return count


def _ident_set(expr: str) -> set[str]:
    return {token for token in _IDENT_RE.findall(expr) if token not in FORMULA_BUILTINS}


def tree_similarity(expr_a: str, expr_b: str) -> tuple[float, bool, float]:
    """Return (tree_score, exact_ast, leaf_jaccard)."""
    left = (expr_a or "").strip()
    right = (expr_b or "").strip()
    if not left and not right:
        return 1.0, True, 1.0
    if not left or not right:
        return 0.0, False, 0.0
    tree_a = _parse_expr(left)
    tree_b = _parse_expr(right)
    leaves_a = set(_ast_names(tree_a)) if tree_a is not None else _ident_set(left)
    leaves_b = set(_ast_names(tree_b)) if tree_b is not None else _ident_set(right)
    leaf_jaccard = _jaccard(leaves_a, leaves_b)
    if tree_a is not None and tree_b is not None and ast.dump(tree_a) == ast.dump(tree_b):
        return 1.0, True, leaf_jaccard
    ops_a = _ast_op_count(tree_a) if tree_a is not None else 0
    ops_b = _ast_op_count(tree_b) if tree_b is not None else 0
    structure = min(ops_a, ops_b) / max(ops_a, ops_b) if max(ops_a, ops_b) else 1.0
    return _round(0.5 * leaf_jaccard * structure), False, leaf_jaccard


def _builtin_leaves(graph: nx.DiGraph, expr: str) -> list[str]:
    names = _ident_set(expr)
    return sorted(name for name in names if graph.has_node(name) and _is_builtin_symptom(graph, name))


def _display_name(graph: nx.DiGraph, name: str) -> str:
    if not name or not graph.has_node(name):
        return name
    shown = str(graph.nodes[name].get("Name") or "").strip()
    return shown or name


def _stored_name(graph: nx.DiGraph, name: str) -> str:
    if not name or not graph.has_node(name):
        return ""
    return str(graph.nodes[name].get("Name") or "").strip()


def _node_text(data: dict[str, Any]) -> str:
    text = str(data.get("text") or "").strip()
    if text:
        return text
    return str(data.get("description") or "").strip()


def _formula_child_ids(graph: nx.DiGraph, formula: str) -> list[str]:
    children: list[str] = []
    seen: set[str] = set()
    skipped = FORMULA_BUILTINS | set(keyword.kwlist) | {"True", "False", "None"}
    for token in _IDENT_RE.findall(formula or ""):
        if token in skipped or token in seen or not graph.has_node(token):
            continue
        seen.add(token)
        children.append(token)
    return children


def _node_card(graph: nx.DiGraph, name: str, seen: set[str]) -> dict[str, Any]:
    data = graph.nodes[name] if graph.has_node(name) else {}
    formula = str(data.get("formula") or "").strip()
    children: list[dict[str, Any]] = []
    if name not in seen:
        next_seen = set(seen)
        next_seen.add(name)
        for child in _formula_child_ids(graph, formula):
            children.append(_node_card(graph, child, next_seen))
        for qualifier in _qualifiers_qualifying(graph, name):
            if qualifier not in next_seen:
                children.append(_node_card(graph, qualifier, next_seen))
    return {
        "id": name,
        "name": _display_name(graph, name),
        "type": str(data.get("type") or ""),
        "formula": formula,
        "text": _node_text(data),
        "children": children,
    }


def _rule_card(graph: nx.DiGraph, rule: str) -> dict[str, Any]:
    return _node_card(graph, rule, set())


def _formula_identity(expr: str) -> tuple[str, str]:
    """Canonical AST, or the stripped text when the formula does not parse.

    ``a < b`` and ``b > a`` stay different: a comparison is not flipped.
    """
    text = (expr or "").strip()
    tree = _parse_expr(text)
    if tree is None:
        return ("text", text)
    return ("ast", ast.dump(tree))


def _exact_rule_pairs(
    rules_a: list[str],
    rules_b: list[str],
    expr_a: dict[str, str],
    expr_b: dict[str, str],
) -> list[tuple[str, str]]:
    """Pair rules with the same formula. Within a group, zip by sorted rule id."""
    groups_a: dict[tuple[str, str], list[str]] = {}
    groups_b: dict[tuple[str, str], list[str]] = {}
    for rule in rules_a:
        groups_a.setdefault(_formula_identity(expr_a[rule]), []).append(rule)
    for rule in rules_b:
        groups_b.setdefault(_formula_identity(expr_b[rule]), []).append(rule)
    pairs: list[tuple[str, str]] = []
    for key, lefts in groups_a.items():
        rights = groups_b.get(key) or []
        for left, right in zip(sorted(lefts), sorted(rights)):
            pairs.append((left, right))
    return pairs


def _pair_rules_for_diagnosis(
    graph_a: nx.DiGraph,
    graph_b: nx.DiGraph,
    diag_a: str,
    diag_b: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], list[str], int, int]:
    """Exact-formula rule pairs for one diagnosis pair. The rest stay open."""
    rules_a = _rules_for_diagnosis(graph_a, diag_a)
    rules_b = _rules_for_diagnosis(graph_b, diag_b)
    expr_a = {rule: _rule_expression(graph_a, rule) for rule in rules_a}
    expr_b = {rule: _rule_expression(graph_b, rule) for rule in rules_b}
    identity = _exact_rule_pairs(rules_a, rules_b, expr_a, expr_b)
    used_a = {left for left, _right in identity}
    used_b = {right for _left, right in identity}
    only_a = [rule for rule in rules_a if rule not in used_a]
    only_b = [rule for rule in rules_b if rule not in used_b]
    matched = [(left, right, 1.0) for left, right in identity]
    board_rows: list[dict[str, Any]] = []
    paired: list[dict[str, Any]] = []
    for rule_a, rule_b, _ in matched:
        tree, is_exact, leaf = tree_similarity(expr_a[rule_a], expr_b[rule_b])
        card_a = _rule_card(graph_a, rule_a)
        card_b = _rule_card(graph_b, rule_b)
        paired.append(
            {
                "rule_a": rule_a,
                "rule_b": rule_b,
                "diagnosis_a": diag_a,
                "diagnosis_b": diag_b,
                "tree_similarity": _round(tree),
                "exact_tree": is_exact,
                "leaf_jaccard": _round(leaf),
                "expression_a": expr_a[rule_a],
                "expression_b": expr_b[rule_b],
                "builtin_leaves_a": _builtin_leaves(graph_a, expr_a[rule_a]),
                "builtin_leaves_b": _builtin_leaves(graph_b, expr_b[rule_b]),
            }
        )
        board_rows.append(
            {
                "rule_a": card_a,
                "rule_b": card_b,
                "tree_similarity": _round(tree),
                "leaf_jaccard": _round(leaf),
                "differences": _marked_differences(
                    graph_a,
                    graph_b,
                    rule_a,
                    rule_b,
                    expr_a[rule_a],
                    expr_b[rule_b],
                    card_a,
                    card_b,
                ),
            }
        )
    for rule in only_a:
        card = _rule_card(graph_a, rule)
        board_rows.append(
            {
                "rule_a": card,
                "rule_b": None,
                "tree_similarity": None,
                "leaf_jaccard": None,
                "differences": _marked_differences(
                    graph_a, graph_b, rule, "", expr_a[rule], "", card, None
                ),
            }
        )
    for rule in only_b:
        card = _rule_card(graph_b, rule)
        board_rows.append(
            {
                "rule_a": None,
                "rule_b": card,
                "tree_similarity": None,
                "leaf_jaccard": None,
                "differences": _marked_differences(
                    graph_a, graph_b, "", rule, "", expr_b[rule], None, card
                ),
            }
        )
    return board_rows, paired, only_a, only_b, len(rules_a), len(rules_b)


def _compare_rules(
    graph_a: nx.DiGraph,
    graph_b: nx.DiGraph,
    aligned_diagnoses: list[tuple[str, str]],
    unmatched_a: list[str] | None = None,
    unmatched_b: list[str] | None = None,
    display_pairs: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    per_diagnosis: list[dict[str, Any]] = []
    paired_rules: list[dict[str, Any]] = []
    tree_values: list[float] = []
    leaf_values: list[float] = []
    exact_tree = 0
    unpaired = 0
    boards: list[dict[str, Any]] = []

    def board_for(diag_a: str, diag_b: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "diagnosis_a": diag_a,
            "diagnosis_b": diag_b,
            "diagnosis_a_name": _display_name(graph_a, diag_a) if diag_a else "",
            "diagnosis_b_name": _display_name(graph_b, diag_b) if diag_b else "",
            "rows": rows,
        }

    def record_pair(diag_a: str, diag_b: str, *, count: bool) -> None:
        nonlocal exact_tree, unpaired
        board_rows, paired, only_a, only_b, n_a, n_b = _pair_rules_for_diagnosis(
            graph_a, graph_b, diag_a, diag_b
        )
        if board_rows:
            boards.append(board_for(diag_a, diag_b, board_rows))
        if not count:
            return
        for item in paired:
            tree_values.append(item["tree_similarity"])
            leaf_values.append(item["leaf_jaccard"])
            if item["exact_tree"]:
                exact_tree += 1
        paired_rules.extend(paired)
        unpaired += len(only_a) + len(only_b)
        per_diagnosis.append(
            {
                "diagnosis_a": diag_a,
                "diagnosis_b": diag_b,
                "n_a": n_a,
                "n_b": n_b,
                "equal": n_a == n_b,
                "abs_diff": abs(n_a - n_b),
                "paired": [
                    {"rule_a": item["rule_a"], "rule_b": item["rule_b"]} for item in paired
                ],
                "only_a": only_a,
                "only_b": only_b,
                "differences": [
                    diff
                    for row in board_rows
                    for diff in (row.get("differences") or [])
                ],
            }
        )

    for diag_a, diag_b in aligned_diagnoses:
        record_pair(diag_a, diag_b, count=True)
    for diag_a, diag_b in display_pairs or []:
        record_pair(diag_a, diag_b, count=False)

    for name in unmatched_a or []:
        rules = _rules_for_diagnosis(graph_a, name)
        if not rules:
            continue
        boards.append(
            board_for(
                name,
                "",
                [
                    {"rule_a": _rule_card(graph_a, rule), "rule_b": None, "tree_similarity": None, "leaf_jaccard": None}
                    for rule in rules
                ],
            )
        )
    for name in unmatched_b or []:
        rules = _rules_for_diagnosis(graph_b, name)
        if not rules:
            continue
        boards.append(
            board_for(
                "",
                name,
                [
                    {"rule_a": None, "rule_b": _rule_card(graph_b, rule), "tree_similarity": None, "leaf_jaccard": None}
                    for rule in rules
                ],
            )
        )

    equal_count = sum(1 for row in per_diagnosis if row["equal"])
    unequal_count = len(per_diagnosis) - equal_count
    return {
        "per_diagnosis": per_diagnosis,
        "equal_count": equal_count,
        "unequal_count": unequal_count,
        "equal_count_fraction": _round(equal_count / len(per_diagnosis)) if per_diagnosis else 0.0,
        "count_diff_values": [row["n_a"] - row["n_b"] for row in per_diagnosis],
        "paired_rules": paired_rules,
        "boards": boards,
        "_tree_similarity_values": tree_values,
        "_leaf_jaccard_values": leaf_values,
        "_exact_tree_count": exact_tree,
        "_unpaired_rule_count": unpaired,
    }


def _symptom_report(rules: dict[str, Any]) -> dict[str, Any]:
    trees: list[float] = list(rules.pop("_tree_similarity_values"))
    leaves: list[float] = list(rules.pop("_leaf_jaccard_values"))
    exact_tree = int(rules.pop("_exact_tree_count"))
    unpaired = int(rules.pop("_unpaired_rule_count"))
    n_paired = len(trees)
    return {
        "tree_similarity_values": trees,
        "exact_tree_count": exact_tree,
        "exact_tree_fraction": _round(exact_tree / n_paired) if n_paired else 0.0,
        "unpaired_rule_count": unpaired,
        "leaf_jaccard_values": leaves,
    }


def _literature_sources(graph: nx.DiGraph, name: str) -> list[str]:
    sources = coerce_sources(graph.nodes[name].get("sources") if graph.has_node(name) else [])
    return [item for item in sources if not is_builtin_source(item)]


def _qualifiers_qualifying(graph: nx.DiGraph, host: str) -> list[str]:
    found: list[str] = []
    if not graph.has_node(host):
        return found
    for pred in graph.predecessors(host):
        if _node_type(graph, pred) != "Qualifier":
            continue
        if _rel(graph.get_edge_data(pred, host)) == "qualifies":
            found.append(pred)
    return found


def _qualifiers_triggered_by(graph: nx.DiGraph, source: str) -> list[str]:
    found: list[str] = []
    if not graph.has_node(source):
        return found
    for succ in graph.successors(source):
        if _node_type(graph, succ) != "Qualifier":
            continue
        if _rel(graph.get_edge_data(source, succ)) == "triggers":
            found.append(succ)
    return found


def _unique(seq: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in seq:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def _activation_counts(graph: nx.DiGraph) -> dict[str, int]:
    counts = {"always": 0, "triggered": 0, "text": 0, "other": 0}
    for name in _nodes_of(graph, "Qualifier"):
        activation = str(graph.nodes[name].get("activation") or "")
        if activation in counts:
            counts[activation] += 1
        else:
            counts["other"] += 1
    return counts


def _all_qualifier_sources(graph: nx.DiGraph) -> set[str]:
    cited: set[str] = set()
    for name in _nodes_of(graph, "Qualifier"):
        cited.update(_literature_sources(graph, name))
    return cited


def _compare_qualifiers(
    graph_a: nx.DiGraph,
    graph_b: nx.DiGraph,
    aligned_diagnoses: list[tuple[str, str]],
    paired_rules: list[dict[str, Any]],
) -> dict[str, Any]:
    host_pairs: list[tuple[str, str, str]] = []
    for diag_a, diag_b in aligned_diagnoses:
        host_pairs.append((diag_a, diag_b, "Diagnosis"))
    for row in paired_rules:
        host_pairs.append((row["rule_a"], row["rule_b"], "Rule"))
        leaves = set(row.get("builtin_leaves_a") or []) & set(row.get("builtin_leaves_b") or [])
        for leaf in sorted(leaves):
            host_pairs.append((leaf, leaf, "ECG"))

    seen_hosts: set[tuple[str, str]] = set()
    unique_hosts: list[tuple[str, str, str]] = []
    host_kind: dict[tuple[str, str], str] = {}
    for host_a, host_b, kind in host_pairs:
        key = (host_a, host_b)
        if key in seen_hosts:
            continue
        seen_hosts.add(key)
        host_kind[key] = kind
        unique_hosts.append((host_a, host_b, kind))

    per_host: list[dict[str, Any]] = []
    jaccards: list[float] = []
    unmatched_a: list[dict[str, Any]] = []
    unmatched_b: list[dict[str, Any]] = []
    identical = 0
    coverage = {"both": 0, "only_a": 0, "only_b": 0, "neither": 0}
    pending: list[tuple[str, str]] = [(host_a, host_b) for host_a, host_b, _ in unique_hosts]
    seen_pair: set[tuple[str, str]] = set()

    while pending:
        host_a, host_b = pending.pop(0)
        if (host_a, host_b) in seen_pair:
            continue
        seen_pair.add((host_a, host_b))
        qs_a = _unique(_qualifiers_qualifying(graph_a, host_a) + _qualifiers_triggered_by(graph_a, host_a))
        qs_b = _unique(_qualifiers_qualifying(graph_b, host_b) + _qualifiers_triggered_by(graph_b, host_b))
        src_a = {name: _literature_sources(graph_a, name) for name in qs_a}
        src_b = {name: _literature_sources(graph_b, name) for name in qs_b}

        def score(left: str, right: str) -> float:
            return _jaccard(src_a[left], src_b[right])

        uncited_a = [name for name in qs_a if not src_a[name]]
        uncited_b = [name for name in qs_b if not src_b[name]]
        cited_a = [name for name in qs_a if src_a[name]]
        cited_b = [name for name in qs_b if src_b[name]]
        # Overlap must be greater than 0. Uncited qualifiers are set aside.
        matched, only_a, only_b = _greedy_match(cited_a, cited_b, score, 1e-12)
        pair_jaccards = [_round(value) for _, _, value in matched]
        jaccards.extend(pair_jaccards)
        identical += sum(1 for value in pair_jaccards if value == 1.0)
        if qs_a and qs_b:
            coverage["both"] += 1
        elif qs_a:
            coverage["only_a"] += 1
        elif qs_b:
            coverage["only_b"] += 1
        else:
            coverage["neither"] += 1
        per_host.append(
            {
                "host_a": host_a,
                "host_b": host_b,
                "kind": host_kind.get((host_a, host_b), "Qualifier"),
                "n_a": len(qs_a),
                "n_b": len(qs_b),
                "paired": [
                    {
                        "qualifier_a": left,
                        "qualifier_b": right,
                        "jaccard": _round(value),
                        "sources_a": src_a[left],
                        "sources_b": src_b[right],
                    }
                    for left, right, value in matched
                ],
                "jaccards": pair_jaccards,
                "uncited_a": len(uncited_a),
                "uncited_b": len(uncited_b),
                "both_uncited": min(len(uncited_a), len(uncited_b)),
            }
        )
        for name in only_a:
            best = max((score(name, other) for other in cited_b), default=0.0)
            unmatched_a.append({
                "qualifier": name,
                "host": host_a,
                "sources": src_a[name],
                "best_overlap": _round(best),
            })
        for name in only_b:
            best = max((score(other, name) for other in cited_a), default=0.0)
            unmatched_b.append({
                "qualifier": name,
                "host": host_b,
                "sources": src_b[name],
                "best_overlap": _round(best),
            })
        for left, right, _ in matched:
            pending.append((left, right))

    cited_a = _all_qualifier_sources(graph_a)
    cited_b = _all_qualifier_sources(graph_b)
    mean_j = _round(statistics.fmean(jaccards)) if jaccards else 0.0
    median_j = _round(statistics.median(jaccards)) if jaccards else 0.0
    return {
        "source_jaccard_values": jaccards,
        "identical_source_set_count": identical,
        "identical_source_set_fraction": _round(identical / len(jaccards)) if jaccards else 0.0,
        "mean_jaccard": mean_j,
        "median_jaccard": median_j,
        "unmatched_a": unmatched_a,
        "unmatched_b": unmatched_b,
        "per_host": per_host,
        "host_coverage": coverage,
        "activation_counts": {
            "a": _activation_counts(graph_a),
            "b": _activation_counts(graph_b),
        },
        "cited_sources_only_a": sorted(cited_a - cited_b),
        "cited_sources_only_b": sorted(cited_b - cited_a),
    }


def _score_block(value: float | None, explanation: str, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"value": value, "explanation": explanation}
    payload.update(extra)
    return payload


def _summary(
    diagnoses: dict[str, Any],
    symptoms: dict[str, Any],
    rules: dict[str, Any],
    graph_a: nx.DiGraph,
    graph_b: nx.DiGraph,
) -> dict[str, Any]:
    counts = diagnoses["counts"]
    matched = int(counts["n_exact"]) + int(counts["n_llm"])
    union = int(counts["n_union"])
    if union:
        diagnosis_value: float | None = _round(matched / union)
        diagnosis_text = f"{matched} matched diagnoses out of {union} in the union."
    else:
        diagnosis_value = None
        diagnosis_text = "Neither knowledge base has a diagnosis."

    trees = [float(value) for value in symptoms.get("tree_similarity_values") or []]
    leaves = [float(value) for value in symptoms.get("leaf_jaccard_values") or []]
    pair_count = 0
    union_rules = 0
    for row in rules.get("per_diagnosis") or []:
        n_pairs = len(row.get("paired") or [])
        pair_count += n_pairs
        union_rules += int(row.get("n_a") or 0) + int(row.get("n_b") or 0) - n_pairs
    exact_pairs = int(symptoms.get("exact_tree_count") or 0)
    mean_tree = _round(statistics.fmean(trees)) if trees else None
    mean_leaf = _round(statistics.fmean(leaves)) if leaves else None
    exact_share = _round(exact_pairs / pair_count) if pair_count else None
    excluded = "Rules under one-sided diagnoses are excluded; they show in diagnosis overlap."
    if union_rules:
        rule_value: float | None = _round(pair_count / union_rules)
        rule_text = f"{pair_count} paired rules out of {union_rules} under matched diagnoses. {excluded}"
    else:
        rule_value = None
        rule_text = f"No rules under matched diagnoses. {excluded}"

    equal_cuts = 0
    shared_cuts = 0
    for row in rules.get("paired_rules") or []:
        _changed, _removed, _added, equal, shared = _cutoff_alignment(
            str(row.get("expression_a") or ""),
            str(row.get("expression_b") or ""),
        )
        equal_cuts += equal
        shared_cuts += shared
    if shared_cuts:
        threshold_value: float | None = _round(equal_cuts / shared_cuts)
        threshold_text = f"{equal_cuts} of {shared_cuts} shared numeric cut-offs have equal values."
    else:
        threshold_value = None
        threshold_text = "No shared numeric cut-offs on matched rules."

    citation_value, shared_passages, passages = _citation_overlap(graph_a, graph_b)
    if passages:
        citation_text = (
            f"{shared_passages} of {passages} cited passages are shared "
            "(same section, overlapping [start, end) offsets)."
        )
    else:
        citation_text = "Neither knowledge base cites a quote passage."

    return {
        "diagnosis_overlap": _score_block(
            diagnosis_value,
            diagnosis_text,
            matched=matched,
            union=union,
        ),
        "rule_agreement": _score_block(
            rule_value,
            rule_text,
            paired_rules=pair_count,
            union=union_rules,
            mean_tree_similarity=mean_tree,
            exact_share=exact_share,
            mean_leaf_jaccard=mean_leaf,
        ),
        "threshold_agreement": _score_block(
            threshold_value,
            threshold_text,
            equal=equal_cuts,
            shared=shared_cuts,
        ),
        "citation_overlap": _score_block(
            citation_value,
            citation_text,
            shared_passages=shared_passages,
            passages=passages,
        ),
        "patient_agreement": _score_block(
            None,
            "Patient agreement stays empty until an evaluation test set is chosen.",
        ),
    }


def _offset(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if text.lstrip("-").isdigit():
            return int(text)
    return None


def _normalize_span(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    section_id = str(raw.get("section_id") or "").strip()
    if not section_id:
        return None
    start = _offset(raw.get("start"))
    end = _offset(raw.get("end"))
    if start is None or end is None or end <= start:
        return None
    return {
        "section_id": section_id,
        "start": start,
        "end": end,
        "source_id": str(raw.get("source_id") or "").strip(),
        "section": str(raw.get("section") or "").strip(),
    }


def spans_same_passage(left: Any, right: Any) -> bool:
    """True when two quote spans cite the same passage.

    Same ``section_id`` and overlapping half-open ``[start, end)`` offsets.
    Endpoint contact is not an overlap.
    """
    a = _normalize_span(left)
    b = _normalize_span(right)
    if a is None or b is None or a["section_id"] != b["section_id"]:
        return False
    return a["start"] < b["end"] and b["start"] < a["end"]


def _graph_quotes(graph: nx.DiGraph) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for _name, data in graph.nodes(data=True):
        for raw in coerce_stored_quotes(data.get("quote")):
            span = _normalize_span(raw)
            if span is None:
                continue
            key = (span["section_id"], span["start"], span["end"])
            if key in seen:
                continue
            seen.add(key)
            spans.append(span)
    return spans


def _cluster_passages(
    tagged: list[tuple[str, dict[str, Any]]],
) -> list[list[tuple[str, dict[str, Any]]]]:
    """Group spans that share a section and overlap, including across knowledge bases."""
    parent = list(range(len(tagged)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    by_section: dict[str, list[int]] = {}
    for index, (_side, span) in enumerate(tagged):
        by_section.setdefault(span["section_id"], []).append(index)
    for indexes in by_section.values():
        for left_at in range(len(indexes)):
            for right_at in range(left_at + 1, len(indexes)):
                left = tagged[indexes[left_at]][1]
                right = tagged[indexes[right_at]][1]
                if left["start"] < right["end"] and right["start"] < left["end"]:
                    union(indexes[left_at], indexes[right_at])
    groups: dict[int, list[tuple[str, dict[str, Any]]]] = {}
    for index, item in enumerate(tagged):
        groups.setdefault(find(index), []).append(item)
    return list(groups.values())


def _citation_overlap(graph_a: nx.DiGraph, graph_b: nx.DiGraph) -> tuple[float | None, int, int]:
    tagged = [("a", span) for span in _graph_quotes(graph_a)] + [
        ("b", span) for span in _graph_quotes(graph_b)
    ]
    clusters = _cluster_passages(tagged)
    if not clusters:
        return None, 0, 0
    shared = 0
    for cluster in clusters:
        sides = {side for side, _span in cluster}
        if "a" in sides and "b" in sides:
            shared += 1
    return _round(shared / len(clusters)), shared, len(clusters)


def _source_key(span: dict[str, Any]) -> str:
    source = str(span.get("source_id") or "").strip()
    if source:
        return source
    section_id = str(span["section_id"])
    if "/" in section_id:
        return section_id.split("/")[0]
    return section_id


def _source_coverage(graph_a: nx.DiGraph, graph_b: nx.DiGraph) -> dict[str, Any]:
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for side, graph in (("a", graph_a), ("b", graph_b)):
        for span in _graph_quotes(graph):
            source = _source_key(span)
            key = (source, span["section_id"])
            row = rows.setdefault(
                key,
                {
                    "source_id": source,
                    "section_id": span["section_id"],
                    "section": span.get("section") or "",
                    "a": False,
                    "b": False,
                    "spans_a": 0,
                    "spans_b": 0,
                },
            )
            row[side] = True
            row[f"spans_{side}"] = int(row[f"spans_{side}"]) + 1
            if not row["section"] and span.get("section"):
                row["section"] = span["section"]
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows.values():
        grouped.setdefault(str(row["source_id"]), []).append(row)
    sources = []
    for source_id in sorted(grouped):
        sections = sorted(grouped[source_id], key=lambda item: str(item["section_id"]))
        sources.append({"source_id": source_id, "sections": sections})
    return {"passage_rule": PASSAGE_RULE, "sources": sources}


def _number(node: ast.AST) -> float | None:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _number(node.operand)
        if inner is None:
            return None
        return inner if isinstance(node.op, ast.UAdd) else -inner
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    return None


def _feature_text(node: ast.AST) -> str:
    return ast.unparse(_canon_ast(node))


def _fmt_num(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return str(value)


def _cutoffs_from_compare(node: ast.Compare) -> list[tuple[str, str, float]]:
    found: list[tuple[str, str, float]] = []
    left: ast.AST = node.left
    for op, right in zip(node.ops, node.comparators):
        op_name = _CMP_OPS.get(type(op))
        if op_name is None:
            left = right
            continue
        left_num = _number(left)
        right_num = _number(right)
        if right_num is not None and left_num is None:
            found.append((_feature_text(left), op_name, right_num))
        elif left_num is not None and right_num is None:
            found.append((_feature_text(right), _FLIP_OPS[op_name], left_num))
        left = right
    return found


def _expression_cutoffs(expr: str) -> list[tuple[str, str, float]]:
    from graph_building.formula_cutoffs import expression_cutoffs

    return expression_cutoffs(expr)


def _cutoff_alignment(
    expr_a: str,
    expr_b: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], int, int]:
    """Pair numeric cut-offs that share a feature and an operator.

    A number on the left is flipped (`1 <= ST` and `ST >= 1` are the same cut-off).
    Equal values pair first. Leftover shared pairs are changed thresholds.
    Extra occurrences are added or removed conditions.
    """
    grouped_a: dict[tuple[str, str], list[float]] = {}
    grouped_b: dict[tuple[str, str], list[float]] = {}
    for feature, op, value in _expression_cutoffs(expr_a):
        grouped_a.setdefault((feature, op), []).append(value)
    for feature, op, value in _expression_cutoffs(expr_b):
        grouped_b.setdefault((feature, op), []).append(value)
    changed: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    added: list[dict[str, Any]] = []
    equal = 0
    shared = 0
    for feature, op in sorted(set(grouped_a) | set(grouped_b)):
        values_a = grouped_a.get((feature, op), [])
        values_b = grouped_b.get((feature, op), [])
        count_a, count_b = Counter(values_a), Counter(values_b)
        share = min(len(values_a), len(values_b))
        paired_equal = sum(min(count_a[value], count_b[value]) for value in set(count_a) | set(count_b))
        paired_equal = min(paired_equal, share)
        equal += paired_equal
        shared += share
        remain_a = Counter(values_a)
        remain_b = Counter(values_b)
        for value in set(remain_a) & set(remain_b):
            take = min(remain_a[value], remain_b[value])
            remain_a[value] -= take
            remain_b[value] -= take
        left = sorted(value for value, count in remain_a.items() for _ in range(count))
        right = sorted(value for value, count in remain_b.items() for _ in range(count))
        unequal = share - paired_equal
        for index in range(unequal):
            changed.append(
                {
                    "kind": "changed_threshold",
                    "feature": feature,
                    "operator": op,
                    "value_a": left[index],
                    "value_b": right[index],
                }
            )
        for value in left[unequal:]:
            removed.append(
                {
                    "kind": "removed_condition",
                    "expression": f"{feature} {op} {_fmt_num(value)}",
                    "side": "a",
                }
            )
        for value in right[unequal:]:
            added.append(
                {
                    "kind": "added_condition",
                    "expression": f"{feature} {op} {_fmt_num(value)}",
                    "side": "b",
                }
            )
    return changed, removed, added, equal, shared


def _boolean_terms(expr: str) -> list[ast.AST] | None:
    try:
        from symptom_detection.formula_engine import FormulaRejected, parse_formula

        tree = parse_formula(expr or "")
    except (SyntaxError, FormulaRejected):
        return None
    terms: list[ast.AST] = []

    def walk(node: ast.AST) -> None:
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            for value in node.values:
                walk(value)
            return
        terms.append(node)

    walk(tree.body)
    return terms


def _is_numeric_compare(node: ast.AST) -> bool:
    return isinstance(node, ast.Compare) and bool(_cutoffs_from_compare(node))


def _condition_alignment(expr_a: str, expr_b: str) -> list[dict[str, Any]]:
    """Added and removed conditions that are not numeric cut-offs."""
    terms_a = _boolean_terms(expr_a)
    terms_b = _boolean_terms(expr_b)
    diffs: list[dict[str, Any]] = []
    if terms_a is None and (expr_a or "").strip():
        diffs.append({"kind": "removed_condition", "expression": expr_a.strip(), "side": "a"})
        terms_a = []
    if terms_b is None and (expr_b or "").strip():
        diffs.append({"kind": "added_condition", "expression": expr_b.strip(), "side": "b"})
        terms_b = []
    generic_a = [term for term in (terms_a or []) if not _is_numeric_compare(term)]
    generic_b = [term for term in (terms_b or []) if not _is_numeric_compare(term)]
    count_a: dict[str, list[ast.AST]] = {}
    count_b: dict[str, list[ast.AST]] = {}
    for term in generic_a:
        count_a.setdefault(ast.dump(_canon_ast(term)), []).append(term)
    for term in generic_b:
        count_b.setdefault(ast.dump(_canon_ast(term)), []).append(term)
    for key in sorted(set(count_a) | set(count_b)):
        left = count_a.get(key, [])
        right = count_b.get(key, [])
        share = min(len(left), len(right))
        for term in left[share:]:
            diffs.append({"kind": "removed_condition", "expression": ast.unparse(term), "side": "a"})
        for term in right[share:]:
            diffs.append({"kind": "added_condition", "expression": ast.unparse(term), "side": "b"})
    return diffs


def _card_ids(card: dict[str, Any] | None) -> list[str]:
    if not card:
        return []
    found = [str(card.get("id") or "")]
    for child in card.get("children") or []:
        if isinstance(child, dict):
            found.extend(_card_ids(child))
    return [item for item in found if item]


def _quotes_for_card(graph: nx.DiGraph, card: dict[str, Any] | None) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for name in _card_ids(card):
        if not graph.has_node(name):
            continue
        for raw in coerce_stored_quotes(graph.nodes[name].get("quote")):
            span = _normalize_span(raw)
            if span is None:
                continue
            key = (span["section_id"], span["start"], span["end"])
            if key in seen:
                continue
            seen.add(key)
            spans.append(span)
    return spans


def _quote_differences(
    graph_a: nx.DiGraph,
    graph_b: nx.DiGraph,
    card_a: dict[str, Any] | None,
    card_b: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    tagged = [("a", span) for span in _quotes_for_card(graph_a, card_a)] + [
        ("b", span) for span in _quotes_for_card(graph_b, card_b)
    ]
    diffs: list[dict[str, Any]] = []
    for cluster in _cluster_passages(tagged):
        sides = {side for side, _span in cluster}
        if "a" in sides and "b" in sides:
            continue
        side = "a" if "a" in sides else "b"
        span = sorted((item for item_side, item in cluster if item_side == side), key=lambda item: (item["start"], item["end"]))[0]
        diffs.append(
            {
                "kind": "different_quote",
                "side": side,
                "section_id": span["section_id"],
                "start": span["start"],
                "end": span["end"],
                "source_id": span.get("source_id") or "",
            }
        )
    diffs.sort(key=lambda item: (item["section_id"], item["start"], item["end"], item["side"]))
    return diffs


def _marked_differences(
    graph_a: nx.DiGraph,
    graph_b: nx.DiGraph,
    rule_a: str,
    rule_b: str,
    expr_a: str,
    expr_b: str,
    card_a: dict[str, Any] | None,
    card_b: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    diffs: list[dict[str, Any]] = []
    if rule_a and rule_b:
        changed, removed, added, _equal, _shared = _cutoff_alignment(expr_a, expr_b)
        diffs.extend(changed)
        diffs.extend(removed)
        diffs.extend(added)
        diffs.extend(_condition_alignment(expr_a, expr_b))
    elif rule_a:
        diffs.append(
            {
                "kind": "removed_condition",
                "expression": (expr_a or rule_a).strip(),
                "side": "a",
            }
        )
    elif rule_b:
        diffs.append(
            {
                "kind": "added_condition",
                "expression": (expr_b or rule_b).strip(),
                "side": "b",
            }
        )
    diffs.extend(_quote_differences(graph_a, graph_b, card_a, card_b))
    for item in diffs:
        item["rule_a"] = rule_a
        item["rule_b"] = rule_b
    return diffs


_MATCH_FAILED = object()


def _decisions_for_cli(path_a: str, path_b: str, *, match: bool) -> Any:
    """Saved decisions for this path pair, or a fresh matcher run."""
    import sys

    if match:
        from app.diagnosis_matcher import match_saved

        try:
            return match_saved(path_a, path_b)
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            return _MATCH_FAILED
    from app.diagnosis_match_cache import load_match_cache

    return load_match_cache(path_a, path_b)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare two knowledge-graph GraphML files.")
    parser.add_argument("graph_a")
    parser.add_argument("graph_b")
    parser.add_argument(
        "--match-diagnoses",
        action="store_true",
        help="Run the diagnosis matcher and replace the saved decisions for this pair.",
    )
    parser.add_argument("-o", "--output", default="", help="Write JSON to this path instead of stdout.")
    args = parser.parse_args(argv)
    decisions = _decisions_for_cli(args.graph_a, args.graph_b, match=bool(args.match_diagnoses))
    if decisions is _MATCH_FAILED:
        return 1
    report = compare_repeatability(
        args.graph_a,
        args.graph_b,
        decisions=decisions,
    )
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
