"""Static Qualifier counts for a knowledge graph. No LLM."""

from __future__ import annotations

from typing import Any

from graph_building.formula_overlap import formula_overlap
from kb.qualifier_fields import (
    EFFECT_KINDS,
    has_effect,
    is_text_condition,
    parse_effect,
    qualifies_targets,
    resolved_condition,
)


def audit_qualifiers(graph) -> dict[str, Any]:
    """Return counts for one NetworkX DiGraph."""
    counts: dict[str, Any] = {
        "qualifiers": 0,
        "repeats_rule_cutoff": 0,
        "no_effect": 0,
        "q_to_q_allowed": 0,
        "q_to_q_other": 0,
        "effect": {kind: 0 for kind in EFFECT_KINDS},
        "condition": {"boolean": 0, "text": 0, "missing": 0},
    }
    for name, data in graph.nodes(data=True):
        if data.get("type") != "Qualifier":
            continue
        qid = str(name)
        counts["qualifiers"] += 1
        item = {
            "raw": {
                "type": "Qualifier",
                "text": data.get("text") or "",
                "targets": list(data.get("targets") or qualifies_targets(graph, qid)),
                "condition": data.get("condition") or {},
            },
            "incoming": [
                {"from": pred, "relationship": "triggers"}
                for pred in graph.predecessors(qid)
                if (graph.get_edge_data(pred, qid) or {}).get("relationship") == "triggers"
            ],
            "outgoing": [
                {"to": succ, "relationship": "qualifies"}
                for succ in graph.successors(qid)
                if (graph.get_edge_data(qid, succ) or {}).get("relationship") == "qualifies"
            ],
            "node_name": qid,
        }
        if formula_overlap(graph, item):
            counts["repeats_rule_cutoff"] += 1
        hosts = qualifies_targets(graph, qid)
        if not has_effect(data) or not hosts:
            counts["no_effect"] += 1
        effect, _err = parse_effect(data.get("effect"))
        kind = str((effect or {}).get("kind") or "")
        if kind in counts["effect"]:
            counts["effect"][kind] += 1
        condition = resolved_condition(graph, qid, data)
        if condition and condition.get("type") in counts["condition"]:
            counts["condition"][str(condition["type"])] += 1
        else:
            counts["condition"]["missing"] += 1
        for pred in graph.predecessors(qid):
            if (graph.get_edge_data(pred, qid) or {}).get("relationship") != "triggers":
                continue
            if graph.nodes.get(pred, {}).get("type") != "Qualifier":
                continue
            if is_text_condition(graph, str(pred)):
                counts["q_to_q_allowed"] += 1
            else:
                counts["q_to_q_other"] += 1
    return counts


def format_table(counts: dict[str, Any]) -> str:
    rows = [
        ("qualifiers", counts["qualifiers"]),
        ("repeats_rule_cutoff", counts["repeats_rule_cutoff"]),
        ("no_effect", counts["no_effect"]),
        ("q_to_q_allowed", counts["q_to_q_allowed"]),
        ("q_to_q_other", counts["q_to_q_other"]),
    ]
    for kind in EFFECT_KINDS:
        rows.append((f"effect.{kind}", counts["effect"][kind]))
    for kind in ("boolean", "text", "missing"):
        rows.append((f"condition.{kind}", counts["condition"][kind]))
    width = max(len(name) for name, _value in rows)
    return "\n".join(f"{name:<{width}}  {value}" for name, value in rows)
