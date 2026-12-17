"""STA-157 / R3: four-field worker return_result and lead view."""

from __future__ import annotations

import json
from pathlib import Path

from reasoning.harness import STEMI_ID, beats_window_fixture, seed_zero_beat_run
from reasoning.lead_tools import worker_status
from reasoning.run_state import discard_reasoning_run_state
from reasoning.tree_overrides import CLEAN_TREE_REASONING
from reasoning.worker_log import load_worker_events, load_worker_index
from tests.reasoning.test_reasoning_workers import _tree_wid
from reasoning.workers import STATUS_FINISHED, make_worker_tools, run_open_workers, run_worker
from tests.reasoning.test_lead_tools import _loads, _tools
from tests.reasoning.test_reasoning_workers import (
    CONDUCTION_ID,
    ISCHAEMIA_ID,
    RHYTHM_ID,
    _returning_model,
    _seed_linked,
)
from tests.reasoning.test_signal_check import (
    QRS_RULE,
    WIDE_QRS_ID,
    _seed_window_run,
    _tool,
)
from tests.reasoning.test_tree_overrides import _seed_override_run


CLEAN_EXAMPLE = {
    "verdict": "absent",
    "reasoning": "Math result stands; no active qualifiers.",
    "concerns": [],
    "report_snippet": "QRS duration is normal.",
}

CONTESTED_EXAMPLE = {
    "verdict": "present",
    "reasoning": (
        "ST rule fired on beats 3-9. Paced-rhythm qualifier does not apply: "
        "no pacing spikes and native P waves precede each QRS, so the ST result stands."
    ),
    "concerns": [{"node": "V2", "note": "V2 amplitude looks clipped on beats 1-2."}],
    "report_snippet": "ST elevation in V1-V3 on beats 3-9, consistent with anterior injury.",
}


def _return_tool(state, diagnosis: str = WIDE_QRS_ID, graph=None):
    tools = make_worker_tools(state, {}, diagnosis=diagnosis, graph=graph)
    return _tool(tools, "return_result")


def test_description_examples_parse_and_store(tmp_path: Path):
    state, window = _seed_override_run(tmp_path / "examples")
    try:
        for example in (CLEAN_EXAMPLE, CONTESTED_EXAMPLE):
            holder: dict = {}
            tools = make_worker_tools(
                state,
                holder,
                diagnosis=WIDE_QRS_ID,
                graph=window.graph,
            )
            raw = _tool(tools, "return_result").invoke(example)
            payload = json.loads(raw)
            assert payload["verdict"] == example["verdict"]
            assert payload["reasoning"] == example["reasoning"]
            assert payload["concerns"] == example["concerns"]
            assert payload["report_snippet"] == example["report_snippet"]
            assert payload.get("refs") is not None
            assert "beats" in payload
            holder.clear()
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_missing_reasoning_or_bad_verdict_error_shape(tmp_path: Path):
    state, window = _seed_override_run(tmp_path / "errors")
    try:
        tool = _return_tool(state, graph=window.graph)
        bad_verdict = tool.invoke({**CLEAN_EXAMPLE, "verdict": "maybe"})
        assert bad_verdict.startswith("Error: verdict:")
        assert "Allowed:" in bad_verdict
        missing_reasoning = tool.invoke({**CLEAN_EXAMPLE, "reasoning": ""})
        assert missing_reasoning.startswith("Error: reasoning:")
        missing_snippet = tool.invoke({**CLEAN_EXAMPLE, "report_snippet": ""})
        assert missing_snippet.startswith("Error: report_snippet:")
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_concern_on_unknown_node_or_lead_error_shape(tmp_path: Path):
    state, window = _seed_override_run(tmp_path / "concern")
    try:
        tool = _return_tool(state, graph=window.graph)
        raw = tool.invoke(
            {
                **CLEAN_EXAMPLE,
                "concerns": [{"node": "Not_A_Real_Node", "note": "Looks odd."}],
            }
        )
        assert raw.startswith("Error: concerns:")
        assert "Allowed:" in raw
        assert QRS_RULE in raw or WIDE_QRS_ID in raw
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_code_attaches_overrides_qualifiers_math_and_refs(tmp_path: Path):
    state, window = _seed_override_run(tmp_path / "attach")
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
        holder: dict = {}
        tools = make_worker_tools(state, holder, diagnosis=WIDE_QRS_ID, graph=window.graph)
        raw = _tool(tools, "return_result").invoke(CONTESTED_EXAMPLE)
        payload = json.loads(raw)
        assert payload["overrides"]
        assert payload["refs"]
        assert payload["beats"]
        assert "math_changed" in payload
        assert payload["overrides"][0]["rule"] == QRS_RULE
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_lead_view_orders_changed_trees_first(tmp_path: Path):
    state, graph = _seed_linked(tmp_path)
    try:
        run_worker(
            state,
            ISCHAEMIA_ID,
            llm=_returning_model(ISCHAEMIA_ID),
            graph=graph,
            wave=1,
            recording_id="uploaded:demo/workers",
            graph_label="graph",
            slot_range="all",
        )
        run_worker(
            state,
            CONDUCTION_ID,
            llm=_returning_model(CONDUCTION_ID),
            graph=graph,
            wave=0,
            recording_id="uploaded:demo/workers",
            graph_label="graph",
            slot_range="all",
        )
        run_open_workers(
            state,
            llm=_returning_model,
            graph=graph,
            recording_id="uploaded:demo/workers",
            graph_label="graph",
            slot_range="all",
        )
        payload = _loads(worker_status(state))
        diagnoses = [row["diagnosis"] for row in payload["workers"]]
        assert ISCHAEMIA_ID in diagnoses
        assert STEMI_ID in diagnoses
        assert diagnoses.index(ISCHAEMIA_ID) < diagnoses.index(STEMI_ID)
        stemi_row = next(row for row in payload["workers"] if row["diagnosis"] == STEMI_ID)
        assert stemi_row.get("line")
        isch_row = next(row for row in payload["workers"] if row["diagnosis"] == ISCHAEMIA_ID)
        assert isch_row.get("reasoning") or isch_row.get("refs")
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_code_written_clean_row_matches_four_field_shape(tmp_path: Path):
    state, fixture = seed_zero_beat_run(tmp_path / "clean", fixture=beats_window_fixture())
    try:
        results = run_open_workers(
            state,
            llm=_returning_model,
            graph=fixture.graph,
            recording_id="uploaded:demo/clean",
            graph_label="graph",
            slot_range="all",
        )
        by_id = {item.diagnosis: item for item in results}
        item = by_id[STEMI_ID]
        assert item.status == STATUS_FINISHED
        assert item.reasoning == CLEAN_TREE_REASONING
        assert item.concerns == []
        assert item.report_snippet
        events = load_worker_events(state.run_dir, _tree_wid(STEMI_ID))
        result_event = next(row for row in events if row["kind"] == "result")
        assert result_event["reasoning"] == CLEAN_TREE_REASONING
        assert result_event["concerns"] == []
        assert result_event["report_snippet"]
        assert result_event.get("refs") is not None
        assert result_event["by"] == "code"
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_worker_status_tool_starts_open_workers(tmp_path: Path):
    state, graph = _seed_linked(tmp_path)
    try:
        tools = _tools(state, llm=_returning_model("unused"), graph=graph)
        payload = _loads(tools["worker_status"].invoke({}))
        index = load_worker_index(state.run_dir)
        if not (payload.get("workers") or index.get("workers")):
            payload = _loads(tools["wait_for_workers"].invoke({}))
            index = load_worker_index(state.run_dir)
        assert payload.get("workers") or index.get("workers")
    finally:
        discard_reasoning_run_state(state.run_dir)
