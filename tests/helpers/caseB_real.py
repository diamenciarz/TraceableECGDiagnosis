"""Real case B inputs for the item 9 tests (no synthetic rows).

Sources are the committed real files in ``tests/fixtures/caseB/real`` (see its
README): ``caseB_rules_stage.json`` (45 verbatim engine rows + 11 beats) and
``kb160701_Graph.graphml``.
"""

from __future__ import annotations

import copy
import json
import types
from pathlib import Path
from typing import Any

REAL = Path(__file__).resolve().parents[1] / "fixtures" / "caseB" / "real"
SIGNAL_ID = "dataset:demo/077c-t243"
SCORE_RULE = "large_st_deviation_score"


def load_stage() -> dict[str, Any]:
    return json.loads((REAL / "caseB_rules_stage.json").read_text(encoding="utf-8"))


def load_graph():
    import networkx as nx

    from symptom_detection.graph_loading import load_graphml

    return nx.DiGraph(load_graphml(REAL / "kb160701_Graph.graphml"))


def verbatim_rows() -> list[dict[str, Any]]:
    """The 45 engine rows exactly as the case B run stored them (pre engine fix)."""
    return copy.deepcopy(load_stage()["visualization"])


def engine_rows() -> list[dict[str, Any]]:
    """The 45 rules re-evaluated by the real engine on the real stored leaf metrics.

    Every metric/script leaf trace of the stored rows is seeded into the
    evaluation cache (as the run produced it); all formulas, rules and diagnoses
    are then evaluated by ``AnomalyDetector.evaluate_rules`` over the real KB.
    """
    import numpy as np

    from symptom_detection.AnomalyDetector import AnomalyDetector
    from symptom_detection.provenance import SymptomEvaluation

    stage = load_stage()
    detector = AnomalyDetector.from_graphml(REAL / "kb160701_Graph.graphml")
    leaves: dict[str, dict[str, Any]] = {}

    def walk(trace: dict[str, Any]) -> None:
        if trace.get("source") in ("metric", "script") and trace.get("node_name"):
            leaves[trace["node_name"]] = trace
        for child in trace.get("components") or []:
            walk(child)

    for rule in stage["visualization"]:
        for trace in rule["triggered_symptoms"]:
            walk(trace)
    cache = {}
    for name, trace in leaves.items():
        value = trace["value"]
        cache[name] = SymptomEvaluation(
            name,
            np.asarray(value, dtype=float) if isinstance(value, list) else value,
            np.asarray(trace["indexes"].get("points") or [], dtype=int),
            dict(trace),
            beat_ids=np.asarray(trace.get("beat_ids") or [], dtype=int),
        )
    ir = types.SimpleNamespace(beats=list(range(int(stage["heartbeat_count"]))))
    detector._resolve_ir = lambda *args, **kwargs: ir
    result = detector.evaluate_rules({}, 250, None, include_trace=True, _cache=cache)
    by_name = {row["rule_name"]: row for row in result["trace"]["rules"]}
    # Same order and row set as the stored visualization; only the engine's own row.
    return [copy.deepcopy(by_name[row["rule_name"]]) for row in stage["visualization"]]


def build_case(rows: list[dict[str, Any]], *, reads: bool = True) -> dict[str, Any]:
    from reasoning.case_builder import build_case_store
    from reasoning.case_reads import attach_case_reads

    stage = load_stage()
    graph = load_graph()
    kwargs = {"visualization": rows, "beats": stage["beats"]}
    case = build_case_store(
        graph,
        signal_id=SIGNAL_ID,
        delineation_status=stage["delineation_status"],
        **kwargs,
    )
    return attach_case_reads(case, graph, **kwargs) if reads else case


def status_snapshot(case: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        rule_id: {
            "status": meta["status"],
            "analysable_beats": meta["analysable_beats"],
            "evaluable_ordinals": meta["evaluable_ordinals"],
        }
        for rule_id, meta in sorted(case["evaluability"]["rules"].items())
    }
