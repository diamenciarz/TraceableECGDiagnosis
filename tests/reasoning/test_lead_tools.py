"""V5 parallel workers W2: lead tools, wait_for cycle check, reopen (STA-145)."""

from __future__ import annotations

import json
from pathlib import Path

from reasoning.harness import (
    STEMI_ID,
    ScriptedChatModel,
    ai_stop,
    ai_tool_call,
    seed_zero_beat_run,
)
from reasoning.lead_tools import make_worker_lead_tools
from reasoning.preclose import DECIDED_BY_CODE, STATUS_OPEN
from reasoning.run_state import LEDGER_STORE, discard_reasoning_run_state
from reasoning.tool_catalog import lead_tool_names
from reasoning.worker_log import load_worker_events, load_worker_index
from reasoning.workers import STATUS_FINISHED, STATUS_SUSPENDED, run_worker
from tests.reasoning.test_reasoning_workers import (
    CONDUCTION_ID,
    ISCHAEMIA_ID,
    RHYTHM_ID,
    _returning_model,
    _seed_linked,
    _tree_wid,
)


def _tools(state, *, llm=None, graph=None, **kwargs):
    return {
        item.name: item
        for item in make_worker_lead_tools(state, llm=llm, graph=graph, **kwargs)
    }


def _loads(text: str) -> dict:
    payload = json.loads(text)
    assert isinstance(payload, dict)
    return payload


def _ask_model(diagnosis: str, depends_on: str) -> ScriptedChatModel:
    return ScriptedChatModel(
        responses=[
            ai_tool_call(
                "ask_lead",
                {
                    "question": f"Is {depends_on} present on this window?",
                    "depends_on": depends_on,
                },
                call_id=f"ask-{diagnosis}",
            ),
            ai_stop("Waiting."),
        ]
    )


def test_worker_lead_tools_have_examples_and_are_mounted():
    names = lead_tool_names("V8")
    for name in (
        "worker_status",
        "ask_worker",
        "wait_for",
        "reopen",
        "accept_verdicts",
        "freeze_values",
        "decide",
    ):
        assert name in names


def test_worker_status_happy_path(tmp_path: Path):
    state, graph = _seed_linked(tmp_path)
    try:
        first = run_worker(
            state,
            ISCHAEMIA_ID,
            llm=_ask_model(ISCHAEMIA_ID, CONDUCTION_ID),
            graph=graph,
            wave=1,
            recording_id="uploaded:demo/workers",
            graph_label="graph",
            slot_range="all",
        )
        assert first.status == STATUS_SUSPENDED
        done = run_worker(
            state,
            CONDUCTION_ID,
            llm=_returning_model(CONDUCTION_ID),
            graph=graph,
            wave=0,
            recording_id="uploaded:demo/workers",
            graph_label="graph",
            slot_range="all",
        )
        assert done.status == STATUS_FINISHED

        tools = _tools(state, graph=graph)
        description = tools["worker_status"].description or ""
        assert "Example:" in description
        payload = _loads(tools["worker_status"].invoke({}))
        by_id = {row["diagnosis"]: row for row in payload["workers"]}
        assert by_id[ISCHAEMIA_ID]["state"] == "suspended"
        assert CONDUCTION_ID in (by_id[ISCHAEMIA_ID].get("question") or "")
        assert by_id[CONDUCTION_ID]["state"] == "done"
        assert by_id[CONDUCTION_ID]["verdict"] == "undetermined"
        assert "wait_edges" not in payload
        index = load_worker_index(state.run_dir)
        assert {"from": _tree_wid(ISCHAEMIA_ID), "on": CONDUCTION_ID} in index["wait_edges"]
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_ask_worker_happy_path(tmp_path: Path):
    state, graph = _seed_linked(tmp_path)
    try:
        first = run_worker(
            state,
            ISCHAEMIA_ID,
            llm=_ask_model(ISCHAEMIA_ID, CONDUCTION_ID),
            graph=graph,
            wave=1,
            recording_id="uploaded:demo/workers",
            graph_label="graph",
            slot_range="all",
        )
        assert first.status == STATUS_SUSPENDED
        tools = _tools(state, llm=_returning_model(ISCHAEMIA_ID), graph=graph)
        description = tools["ask_worker"].description or ""
        assert "Example:" in description
        assert "Anterior_Ischaemia" in description
        payload = _loads(
            tools["ask_worker"].invoke(
                {
                    "worker_id": _tree_wid(ISCHAEMIA_ID),
                    "question": "Is Conduction_Block present on this window?",
                }
            )
        )
        assert payload["diagnosis"] == ISCHAEMIA_ID
        assert payload["state"] == "done"
        assert payload["verdict"] == "undetermined"
        assert payload.get("argument")
        kinds = [row["kind"] for row in load_worker_events(state.run_dir, _tree_wid(ISCHAEMIA_ID))]
        assert "answer" in kinds
        assert "resumed" in kinds
        assert "result" in kinds
        index = load_worker_index(state.run_dir)
        by_id = {row["id"]: row for row in index["workers"]}
        assert by_id[_tree_wid(ISCHAEMIA_ID)]["state"] == "finished"
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_wait_for_resumes_a_after_b_completes(tmp_path: Path):
    state, graph = _seed_linked(tmp_path)
    try:
        first = run_worker(
            state,
            ISCHAEMIA_ID,
            llm=_ask_model(ISCHAEMIA_ID, CONDUCTION_ID),
            graph=graph,
            wave=1,
            recording_id="uploaded:demo/workers",
            graph_label="graph",
            slot_range="all",
        )
        assert first.status == STATUS_SUSPENDED
        done = run_worker(
            state,
            CONDUCTION_ID,
            llm=_returning_model(CONDUCTION_ID),
            graph=graph,
            wave=0,
            recording_id="uploaded:demo/workers",
            graph_label="graph",
            slot_range="all",
        )
        assert done.status == STATUS_FINISHED

        tools = _tools(state, llm=_returning_model(ISCHAEMIA_ID), graph=graph)
        description = tools["wait_for"].description or ""
        assert "Example:" in description
        assert "dx_a" in description
        payload = _loads(
            tools["wait_for"].invoke(
                {"dx_a": ISCHAEMIA_ID, "on": CONDUCTION_ID}
            )
        )
        assert payload["diagnosis"] == ISCHAEMIA_ID
        assert payload["state"] == "done"
        assert payload["verdict"] == "undetermined"
        events = load_worker_events(state.run_dir, _tree_wid(ISCHAEMIA_ID))
        kinds = [row["kind"] for row in events]
        assert "wait_edge" in kinds
        assert "resumed" in kinds
        assert "answer" in kinds
        assert "result" in kinds
        index = load_worker_index(state.run_dir)
        assert (
            {"from": ISCHAEMIA_ID, "on": CONDUCTION_ID} in index["wait_edges"]
            or {"from": _tree_wid(ISCHAEMIA_ID), "on": CONDUCTION_ID} in index["wait_edges"]
        )
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_wait_for_cycle_redirect_registers_no_edge(tmp_path: Path):
    state, graph = _seed_linked(tmp_path)
    try:
        run_worker(
            state,
            ISCHAEMIA_ID,
            llm=_ask_model(ISCHAEMIA_ID, CONDUCTION_ID),
            graph=graph,
            wave=1,
            recording_id="uploaded:demo/workers",
            graph_label="graph",
            slot_range="all",
        )
        tools = _tools(state, llm=_ask_model(CONDUCTION_ID, RHYTHM_ID), graph=graph)
        waiting = _loads(
            tools["wait_for"].invoke(
                {"dx_a": ISCHAEMIA_ID, "on": CONDUCTION_ID}
            )
        )
        assert waiting["status"] == "waiting"
        assert waiting["from"] == ISCHAEMIA_ID
        assert waiting["on"] == CONDUCTION_ID
        run_worker(
            state,
            CONDUCTION_ID,
            llm=_ask_model(CONDUCTION_ID, RHYTHM_ID),
            graph=graph,
            wave=0,
            recording_id="uploaded:demo/workers",
            graph_label="graph",
            slot_range="all",
        )
        edges_before = list(load_worker_index(state.run_dir)["wait_edges"])
        assert (
            {"from": ISCHAEMIA_ID, "on": CONDUCTION_ID} in edges_before
            or {"from": _tree_wid(ISCHAEMIA_ID), "on": CONDUCTION_ID} in edges_before
        )
        assert {"from": CONDUCTION_ID, "on": ISCHAEMIA_ID} not in edges_before
        assert {"from": _tree_wid(CONDUCTION_ID), "on": ISCHAEMIA_ID} not in edges_before

        redirected = tools["wait_for"].invoke(
            {"dx_a": CONDUCTION_ID, "on": ISCHAEMIA_ID}
        )
        assert isinstance(redirected, str)
        assert redirected.startswith(
            f"{ISCHAEMIA_ID} is waiting on {CONDUCTION_ID}; answer {CONDUCTION_ID} now from current findings:"
        )
        assert "Is Conduction_Block present" in redirected
        edges_after = list(load_worker_index(state.run_dir)["wait_edges"])
        assert {"from": CONDUCTION_ID, "on": ISCHAEMIA_ID} not in edges_after
        assert edges_after == edges_before
        by_id = {row["id"]: row for row in load_worker_index(state.run_dir)["workers"]}
        assert by_id[_tree_wid(ISCHAEMIA_ID)]["state"] == "suspended"
        assert by_id[_tree_wid(CONDUCTION_ID)]["state"] == "suspended"
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_reopen_code_closed_row(tmp_path: Path):
    state, fixture = seed_zero_beat_run(tmp_path / "reopen")
    try:
        ledger = state.read().payload(LEDGER_STORE)
        assert ledger["rows"][STEMI_ID]["status"] != STATUS_OPEN
        assert ledger["rows"][STEMI_ID]["decided_by"] == DECIDED_BY_CODE
        tools = _tools(
            state,
            llm=_returning_model(STEMI_ID),
            graph=fixture.graph,
            recording_id="uploaded:demo/zero_beat_039c",
            graph_label="graph",
            slot_range="all",
        )
        description = tools["reopen"].description or ""
        assert "Example:" in description
        assert "STEMI" in description
        payload = _loads(tools["reopen"].invoke({"dx": STEMI_ID}))
        assert payload["diagnosis"] == STEMI_ID
        assert payload["state"] == "done"
        assert payload["verdict"] == "undetermined"
        kinds = [row["kind"] for row in load_worker_events(state.run_dir, _tree_wid(STEMI_ID))]
        assert "started" in kinds
        assert "result" in kinds
        index = load_worker_index(state.run_dir)
        by_id = {row["id"]: row for row in index["workers"]}
        assert by_id[_tree_wid(STEMI_ID)]["diagnosis"] == STEMI_ID
        assert by_id[_tree_wid(STEMI_ID)]["state"] == "finished"
    finally:
        discard_reasoning_run_state(state.run_dir)
