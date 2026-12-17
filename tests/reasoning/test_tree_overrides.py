"""STA-156 / R2: tree-worker rule overrides, propagation, and stale-fact re-eval."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import networkx as nx
import numpy as np

from graph_building.graph_saving import save_graphml
from reasoning.harness import (
    STEMI_ID,
    beats_window_fixture,
    seed_zero_beat_run,
)
from reasoning.qualifier_eval import boolean_facts, load_facts, save_facts
from reasoning.run_overrides import KIND_RULE, load_overrides
from reasoning.run_state import CASE_STORE, ReasoningRunState, discard_reasoning_run_state
from reasoning.tool_catalog import lead_tool_names
from reasoning.preclose import STATUS_UNDETERMINED
from reasoning.tree_overrides import (
    CLEAN_TREE_REASONING,
    code_written_result,
    split_diagnoses_for_workers,
)
from reasoning.worker_log import load_worker_events
from reasoning.workers import (
    STATUS_FINISHED,
    make_worker_tools,
    open_diagnoses_for_workers,
    run_open_workers,
)
from symptom_detection.AnomalyDetector import AnomalyDetector
from symptom_detection.beat_ir import build_ir_from_heartbeat_records
from tests.reasoning.test_reasoning_workers import _returning_model, _tree_wid
from tests.reasoning.test_signal_check import (
    AMP_RULE,
    QRS_RULE,
    ST_RULE,
    WIDE_QRS_ID,
    _qrs_graph,
    _rerun_window,
    _rule_values,
    _seed_window_run,
    _tool,
)

OTHER_DX = "Other_Dx"
Q_ST = "q_st_from_qrs"
Q_AMP = "q_amp"


def _override_graph() -> nx.DiGraph:
    graph = _qrs_graph()
    graph.add_node(OTHER_DX, type="Diagnosis", Name="Other")
    graph.add_edge(AMP_RULE, OTHER_DX, relationship="results_in")
    graph.add_node(
        Q_ST,
        type="Qualifier",
        text="QRS rule colours the other tree.",
        targets=[OTHER_DX],
        effect={"kind": "interpret", "how": "read the other tree in light of QRS"},
        condition={"type": "boolean", "trigger": [QRS_RULE]},
    )
    graph.add_edge(QRS_RULE, Q_ST, relationship="triggers")
    graph.add_edge(Q_ST, OTHER_DX, relationship="qualifies")
    graph.add_node(
        Q_AMP,
        type="Qualifier",
        text="Amplitude rule is on.",
        targets=[OTHER_DX],
        effect={"kind": "interpret", "how": "amplitude holds"},
        condition={"type": "boolean", "trigger": [AMP_RULE]},
    )
    graph.add_edge(AMP_RULE, Q_AMP, relationship="triggers")
    graph.add_edge(Q_AMP, OTHER_DX, relationship="qualifies")
    return graph


def _seed_override_run(tmp_path: Path):
    window = _rerun_window(graph=_override_graph())
    state, viz = _seed_window_run(tmp_path, window)
    case = state.read().payload(CASE_STORE)
    facts = boolean_facts(case, window.graph, visualization=viz)
    save_facts(state, facts, case=state.read().payload(CASE_STORE))
    return state, window


def test_lead_does_not_mount_tree_override_tools():
    names = set(lead_tool_names("V8"))
    assert "override_rule" not in names
    assert "apply_qualifier" not in names


def test_override_inside_tree_is_stored_with_reason_and_by(tmp_path: Path):
    state, window = _seed_override_run(tmp_path / "store")
    try:
        tools = make_worker_tools(state, {}, diagnosis=WIDE_QRS_ID, graph=window.graph)
        raw = _tool(tools, "override_rule").invoke(
            {
                "rule": QRS_RULE,
                "beats": "recording",
                "value": False,
                "reason": "Paced beats; ST-T not readable.",
                "propagate": False,
            }
        )
        payload = json.loads(raw)
        assert payload["kind"] == KIND_RULE
        assert payload["rule"] == QRS_RULE
        assert payload["value"] is False
        assert payload["reason"] == "Paced beats; ST-T not readable."
        assert payload["by"] == WIDE_QRS_ID
        stored = load_overrides(state)
        assert stored["entries"]
        last = stored["entries"][-1]
        assert last["kind"] == KIND_RULE
        assert last["by"] == WIDE_QRS_ID
        assert last["reason"] == "Paced beats; ST-T not readable."
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_override_outside_tree_returns_error_shape(tmp_path: Path):
    state, window = _seed_override_run(tmp_path / "outside")
    try:
        tools = make_worker_tools(state, {}, diagnosis=WIDE_QRS_ID, graph=window.graph)
        raw = _tool(tools, "override_rule").invoke(
            {
                "rule": ST_RULE,
                "beats": "3-7",
                "value": False,
                "reason": "Paced beats; ST-T not readable.",
                "propagate": True,
            }
        )
        assert raw.startswith("Error: rule:")
        assert "is not in this tree" in raw
        assert "Allowed:" in raw
        assert QRS_RULE in raw
        assert load_overrides(state)["entries"] == []
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_propagate_changes_dependent_diagnosis_and_reports_before_after(tmp_path: Path):
    state, window = _seed_override_run(tmp_path / "propagate")
    try:
        before = _rule_values(state.read().payload(CASE_STORE), QRS_RULE)
        assert before
        assert not any(bool(item) for item in before)
        tools = make_worker_tools(state, {}, diagnosis=WIDE_QRS_ID, graph=window.graph)
        payload = json.loads(
            _tool(tools, "override_rule").invoke(
                {
                    "rule": QRS_RULE,
                    "beats": "all",
                    "value": True,
                    "reason": "The QRS criterion holds on this recording.",
                    "propagate": True,
                }
            )
        )
        assert payload["reran"] is True
        assert payload["changed"]
        nodes = {item["node"] for item in payload["changed"]}
        assert QRS_RULE in nodes
        assert WIDE_QRS_ID in nodes
        qrs_row = next(item for item in payload["changed"] if item["node"] == QRS_RULE)
        assert qrs_row["before"] != qrs_row["after"]
        dx_row = next(item for item in payload["changed"] if item["node"] == WIDE_QRS_ID)
        assert dx_row["after"]["math_status"] == "present"
        after = _rule_values(state.read().payload(CASE_STORE), QRS_RULE)
        assert after
        assert all(bool(item) for item in after)
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_only_facts_that_read_changed_node_rerun_and_other_tree_emits_qualifier_changed(
    tmp_path: Path,
):
    state, window = _seed_override_run(tmp_path / "stale")
    try:
        facts = load_facts(state)
        assert facts[Q_ST]["applies"] is False
        assert QRS_RULE in facts[Q_ST]["reads"]
        assert facts[Q_AMP]["applies"] is True
        assert AMP_RULE in facts[Q_AMP]["reads"]
        tools = make_worker_tools(state, {}, diagnosis=WIDE_QRS_ID, graph=window.graph)
        payload = json.loads(
            _tool(tools, "override_rule").invoke(
                {
                    "rule": QRS_RULE,
                    "beats": "all",
                    "value": True,
                    "reason": "The QRS criterion holds on this recording.",
                    "propagate": True,
                }
            )
        )
        assert Q_ST in payload["reevaluated"]
        assert Q_AMP not in payload["reevaluated"]
        after_facts = load_facts(state)
        assert after_facts[Q_ST]["applies"] is True
        assert after_facts[Q_AMP]["applies"] is True
        trees = {item["tree"] for item in payload["qualifier_changed"]}
        assert OTHER_DX in trees
        events = load_worker_events(state.run_dir, WIDE_QRS_ID)
        if not events:
            events = load_worker_events(state.run_dir, _tree_wid(WIDE_QRS_ID))
        kinds = [row["kind"] for row in events]
        assert "qualifier_changed" in kinds
        hit = next(row for row in events if row["kind"] == "qualifier_changed")
        assert hit["tree"] == OTHER_DX
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_clean_trees_get_code_written_result_and_no_model_call(tmp_path: Path):
    state, fixture = seed_zero_beat_run(tmp_path / "clean", fixture=beats_window_fixture())
    try:
        need, clean = split_diagnoses_for_workers(state, fixture.graph)
        assert STEMI_ID in clean
        assert STEMI_ID not in need
        assert STEMI_ID not in open_diagnoses_for_workers(state, fixture.graph)
        called: list[str] = []

        def factory(diagnosis: str):
            called.append(diagnosis)
            return _returning_model(diagnosis)

        results = run_open_workers(
            state,
            llm=factory,
            graph=fixture.graph,
            recording_id="uploaded:demo/clean",
            graph_label="graph",
            slot_range="all",
        )
        by_id = {item.diagnosis: item for item in results}
        assert STEMI_ID in by_id
        assert by_id[STEMI_ID].status == STATUS_FINISHED
        assert by_id[STEMI_ID].reasoning == CLEAN_TREE_REASONING
        assert STEMI_ID not in called
        events = load_worker_events(state.run_dir, _tree_wid(STEMI_ID))
        result_event = next(row for row in events if row["kind"] == "result")
        assert result_event["reasoning"] == CLEAN_TREE_REASONING
        assert result_event["concerns"] == []
        assert result_event["by"] == "code"
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_kb_file_unchanged_after_override_run(tmp_path: Path):
    graph_path = tmp_path / "kb" / "qrs.graphml"
    graph_path.parent.mkdir(parents=True)
    graph = _override_graph()
    save_graphml(graph, graph_path)
    before = hashlib.sha256(graph_path.read_bytes()).hexdigest()
    window = _rerun_window(graph=graph)
    window.graph_path = graph_path
    state, _viz = _seed_window_run(tmp_path / "kb_run", window)
    try:
        tools = make_worker_tools(state, {}, diagnosis=WIDE_QRS_ID, graph=window.graph)
        _tool(tools, "override_rule").invoke(
            {
                "rule": QRS_RULE,
                "beats": "all",
                "value": True,
                "reason": "The QRS criterion holds on this recording.",
                "propagate": True,
            }
        )
        after = hashlib.sha256(graph_path.read_bytes()).hexdigest()
        assert after == before
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_evaluate_rules_override_forces_downstream_diagnosis():
    graph = nx.DiGraph()
    graph.add_node("always", type="ECG", formula="1 > 0")
    graph.add_node("never", type="ECG", formula="1 < 0")
    graph.add_node("active_rule", type="Rule", formula="always")
    graph.add_node("inactive_rule", type="Rule", formula="never")
    graph.add_node("Dx", type="Diagnosis")
    graph.add_edge("always", "active_rule", relationship="triggers")
    graph.add_edge("never", "inactive_rule", relationship="triggers")
    graph.add_edge("active_rule", "Dx", relationship="results_in")
    graph.add_edge("inactive_rule", "Dx", relationship="results_in")
    detector = AnomalyDetector(graph)
    ir = build_ir_from_heartbeat_records([], fs=500, signal_length=10, lead_names=["II"])
    signals = {"II": np.zeros(10)}
    baseline = detector.evaluate_rules(signals, 500, ir, include_trace=True)
    assert "inactive_rule" not in baseline["satisfied_rules"]
    forced = detector.evaluate_rules(
        signals,
        500,
        ir,
        include_trace=True,
        overrides={"inactive_rule": {"value": True, "beat_ids": None}},
    )
    assert "inactive_rule" in forced["satisfied_rules"]
    by_name = {item["rule_name"]: item for item in forced["trace"]["rules"]}
    assert by_name["inactive_rule"]["satisfied"] is True
    assert by_name["inactive_rule"]["value"] is True


def test_apply_qualifier_updates_fact_with_reason_and_by(tmp_path: Path):
    state, window = _seed_override_run(tmp_path / "apply_q")
    try:
        tools = make_worker_tools(state, {}, diagnosis=OTHER_DX, graph=window.graph)
        payload = json.loads(
            _tool(tools, "apply_qualifier").invoke(
                {
                    "qualifier": Q_ST,
                    "applies": True,
                    "reason": "Pacing spikes precede each QRS on this window.",
                }
            )
        )
        assert payload["kind"] == "qualifier"
        assert payload["qualifier"] == Q_ST
        assert payload["applies"] is True
        assert payload["by"] == OTHER_DX
        facts = load_facts(state)
        assert facts[Q_ST]["applies"] is True
        assert facts[Q_ST]["reason"] == "Pacing spikes precede each QRS on this window."
        assert facts[Q_ST]["source"] == "judged"
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_reason_required_for_override_rule(tmp_path: Path):
    state, window = _seed_override_run(tmp_path / "reason")
    try:
        tools = make_worker_tools(state, {}, diagnosis=WIDE_QRS_ID, graph=window.graph)
        raw = _tool(tools, "override_rule").invoke(
            {
                "rule": QRS_RULE,
                "beats": "all",
                "value": False,
                "reason": "",
                "propagate": False,
            }
        )
        assert raw.startswith("Error: reason:")
        assert load_overrides(state)["entries"] == []
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_pending_math_is_code_written_undetermined(tmp_path: Path):
    from tests.reasoning.test_case_builder import pending_ami_case

    _graph, _visualization, case = pending_ami_case()
    state = ReasoningRunState.load(tmp_path / "pending-tree")
    try:
        with state.write("case") as tx:
            tx.replace(CASE_STORE, case)
        result = code_written_result(state, "acute_myocardial_infarction", graph=_graph)
        assert result["verdict"] == STATUS_UNDETERMINED
        assert result["report_snippet"] == ""
    finally:
        discard_reasoning_run_state(state.run_dir)
