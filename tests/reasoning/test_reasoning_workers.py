"""V5 parallel workers W1: waves, shared prefix, suspend/resume, errors (STA-143)."""

from __future__ import annotations

from pathlib import Path

import networkx as nx

from reasoning.harness import (
    LONG_QT_ID,
    RBBB_ID,
    STEMI_ID,
    ScriptedChatModel,
    ai_stop,
    ai_tool_call,
    beats_window_fixture,
    seed_zero_beat_run,
)
from reasoning.preclose import STATUS_OPEN
from reasoning.run_state import LEDGER_STORE, discard_reasoning_run_state
from reasoning.seed import seed_reasoning_run
from reasoning.turn_loop import load_package_config
from reasoning.worker_log import load_worker_events, load_worker_index
from reasoning.worker_spec import derived_worker_id
from reasoning.workers import (
    STATUS_ERROR,
    STATUS_FINISHED,
    STATUS_SUSPENDED,
    build_waves,
    diagnosis_dependencies,
    load_worker_thread,
    make_worker_tools,
    open_diagnoses_for_workers,
    resume_worker,
    run_open_workers,
    run_worker,
    worker_own_message,
    worker_prefix_messages,
    worker_start_messages,
)


CONDUCTION_ID = "Conduction_Block"
ISCHAEMIA_ID = "Anterior_Ischaemia"
RHYTHM_ID = "Sinus_Rhythm"
ALPHA_ID = "Alpha_Block"
BETA_ID = "Beta_Block"


def _tree_wid(diagnosis: str) -> str:
    return derived_worker_id("tree", diagnosis)


def _beats(n: int = 3, *, fs: int = 500) -> list[dict]:
    return [
        {
            "ordinal": index,
            "r_peak_sample": int(fs) * (index + 1),
            "time_s": float(index + 1),
            "slot_index": 0,
        }
        for index in range(n)
    ]


def _ecg_rule(
    rule_name: str,
    diagnosis: str,
    *,
    feature: str,
    formula: str,
    values: list[float],
    flags: list[bool],
) -> dict:
    n = len(values)
    return {
        "rule_name": rule_name,
        "satisfied": any(flags),
        "resulting_diagnoses": [diagnosis],
        "value": list(flags),
        "beat_ids": list(range(n)),
        "formula": formula,
        "triggered_symptoms": [
            {
                "node_name": feature,
                "value": list(values),
                "beat_ids": list(range(n)),
                "components": [],
            }
        ],
    }


def _linked_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node(CONDUCTION_ID, type="Diagnosis", Name="Conduction block")
    graph.add_node(ISCHAEMIA_ID, type="Diagnosis", Name="Anterior ischaemia")
    graph.add_node(RHYTHM_ID, type="Diagnosis", Name="Sinus rhythm")
    graph.add_node(STEMI_ID, type="Diagnosis", Name="Anterior ST elevation")
    graph.add_node(ALPHA_ID, type="Diagnosis", Name="Alpha")
    graph.add_node(BETA_ID, type="Diagnosis", Name="Beta")
    graph.add_node("qrs_duration", type="ECG", unit="ms")
    graph.add_node("st_elevation", type="ECG", unit="mm")
    graph.add_node("ST_deviation_J_point_lead_V3", type="ECG", unit="mm")
    graph.add_node("pr_interval", type="ECG", unit="ms")
    graph.add_node("age", type="Patient")
    graph.add_node("cond_rule", type="Rule", formula="qrs_duration >= 120 and age > 0")
    graph.add_node(
        "isch_rule",
        type="Rule",
        formula=f"{CONDUCTION_ID} and st_elevation >= 1 and age > 0",
    )
    graph.add_node("rhythm_rule", type="Rule", formula="pr_interval >= 120 and age > 0")
    graph.add_node("stemi_rule", type="Rule", formula="ST_deviation_J_point_lead_V3 >= 1")
    graph.add_node("alpha_rule", type="Rule", formula=f"{BETA_ID} and age > 0")
    graph.add_node("beta_rule", type="Rule", formula=f"{ALPHA_ID} and age > 0")
    graph.add_edge("qrs_duration", "cond_rule", relationship="triggers")
    graph.add_edge("age", "cond_rule", relationship="triggers")
    graph.add_edge("cond_rule", CONDUCTION_ID, relationship="results_in")
    graph.add_edge(CONDUCTION_ID, "isch_rule", relationship="triggers")
    graph.add_edge("st_elevation", "isch_rule", relationship="triggers")
    graph.add_edge("age", "isch_rule", relationship="triggers")
    graph.add_edge("isch_rule", ISCHAEMIA_ID, relationship="results_in")
    graph.add_edge("pr_interval", "rhythm_rule", relationship="triggers")
    graph.add_edge("age", "rhythm_rule", relationship="triggers")
    graph.add_edge("rhythm_rule", RHYTHM_ID, relationship="results_in")
    graph.add_edge("ST_deviation_J_point_lead_V3", "stemi_rule", relationship="triggers")
    graph.add_edge("stemi_rule", STEMI_ID, relationship="results_in")
    graph.add_edge(BETA_ID, "alpha_rule", relationship="triggers")
    graph.add_edge("age", "alpha_rule", relationship="triggers")
    graph.add_edge("alpha_rule", ALPHA_ID, relationship="results_in")
    graph.add_edge(ALPHA_ID, "beta_rule", relationship="triggers")
    graph.add_edge("age", "beta_rule", relationship="triggers")
    graph.add_edge("beta_rule", BETA_ID, relationship="results_in")
    return graph


def _linked_visualization(*, n: int = 3) -> list[dict]:
    return [
        _ecg_rule(
            "cond_rule",
            CONDUCTION_ID,
            feature="qrs_duration",
            formula="qrs_duration >= 120 and age > 0",
            values=[80.0] * n,
            flags=[False] * n,
        ),
        _ecg_rule(
            "isch_rule",
            ISCHAEMIA_ID,
            feature="st_elevation",
            formula=f"{CONDUCTION_ID} and st_elevation >= 1 and age > 0",
            values=[0.4] * n,
            flags=[False] * n,
        ),
        _ecg_rule(
            "rhythm_rule",
            RHYTHM_ID,
            feature="pr_interval",
            formula="pr_interval >= 120 and age > 0",
            values=[160.0] * n,
            flags=[True] * n,
        ),
        _ecg_rule(
            "stemi_rule",
            STEMI_ID,
            feature="ST_deviation_J_point_lead_V3",
            formula="ST_deviation_J_point_lead_V3 >= 1",
            values=[2.0] * n,
            flags=[True] * n,
        ),
        _ecg_rule(
            "alpha_rule",
            ALPHA_ID,
            feature="qrs_duration",
            formula=f"{BETA_ID} and age > 0",
            values=[80.0] * n,
            flags=[False] * n,
        ),
        _ecg_rule(
            "beta_rule",
            BETA_ID,
            feature="qrs_duration",
            formula=f"{ALPHA_ID} and age > 0",
            values=[80.0] * n,
            flags=[False] * n,
        ),
    ]


def _seed_linked(tmp_path: Path):
    run_dir = tmp_path / "workers_run"
    graph = _linked_graph()
    state = seed_reasoning_run(
        run_dir,
        graph=graph,
        visualization=_linked_visualization(),
        beats=_beats(),
        signal_id="uploaded:demo/workers",
        slot_range="all",
        config=load_package_config(),
        persist=True,
    )
    return state, graph


def _wave_index(waves: list[list[str]], diagnosis: str) -> int:
    for index, wave in enumerate(waves):
        if diagnosis in wave:
            return index
    raise AssertionError(f"{diagnosis} is not in any wave: {waves}")


def _content_bytes(message) -> bytes:
    return str(getattr(message, "content", "") or "").encode("utf-8")


def _returning_model(diagnosis: str) -> ScriptedChatModel:
    return ScriptedChatModel(
        responses=[
            ai_tool_call(
                "return_result",
                {
                    "verdict": "undetermined",
                    "reasoning": f"{diagnosis} stays open because age is missing.",
                    "concerns": [],
                    "report_snippet": f"{diagnosis} cannot be settled on this window.",
                },
                call_id=f"ret-{diagnosis}",
            ),
            ai_stop("Returned."),
        ]
    )


class _BoomModel(ScriptedChatModel):
    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise RuntimeError("worker boom")


def test_wave_order_follows_kb_links():
    graph = _linked_graph()
    open_ids = [CONDUCTION_ID, ISCHAEMIA_ID, RHYTHM_ID]
    assert CONDUCTION_ID in diagnosis_dependencies(graph, ISCHAEMIA_ID)
    waves = build_waves(graph, open_ids)
    assert _wave_index(waves, CONDUCTION_ID) < _wave_index(waves, ISCHAEMIA_ID)
    assert _wave_index(waves, RHYTHM_ID) == _wave_index(waves, CONDUCTION_ID)
    assert ISCHAEMIA_ID not in waves[0]


def test_mutually_linked_diagnoses_share_a_wave():
    graph = _linked_graph()
    waves = build_waves(graph, [ALPHA_ID, BETA_ID, RHYTHM_ID])
    assert _wave_index(waves, ALPHA_ID) == _wave_index(waves, BETA_ID)
    assert ALPHA_ID in waves[_wave_index(waves, ALPHA_ID)]
    assert BETA_ID in waves[_wave_index(waves, BETA_ID)]


def test_code_closed_rows_get_no_worker(tmp_path: Path):
    state, fixture = seed_zero_beat_run(tmp_path / "closed", fixture=beats_window_fixture())
    try:
        open_ids = open_diagnoses_for_workers(state)
        assert LONG_QT_ID in open_ids
        assert STEMI_ID not in open_ids
        assert RBBB_ID not in open_ids
        ledger = state.read().payload(LEDGER_STORE)
        assert ledger["rows"][STEMI_ID]["status"] != STATUS_OPEN
        assert ledger["rows"][RBBB_ID]["status"] != STATUS_OPEN
        waves = build_waves(fixture.graph, open_ids)
        assigned = {name for wave in waves for name in wave}
        assert STEMI_ID not in assigned
        assert RBBB_ID not in assigned
        assert LONG_QT_ID in assigned
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_worker_prefix_is_byte_identical_up_to_own_section(tmp_path: Path):
    state, graph = _seed_linked(tmp_path)
    try:
        open_ids = open_diagnoses_for_workers(state)
        assert CONDUCTION_ID in open_ids
        assert RHYTHM_ID in open_ids
        prefix_a = worker_prefix_messages(
            state,
            recording_id="uploaded:demo/workers",
            graph_label="graph",
            slot_range="all",
        )
        prefix_b = worker_prefix_messages(
            state,
            recording_id="uploaded:demo/workers",
            graph_label="graph",
            slot_range="all",
        )
        assert [_content_bytes(item) for item in prefix_a] == [
            _content_bytes(item) for item in prefix_b
        ]
        own_a = worker_own_message(state, CONDUCTION_ID, graph=graph)
        own_b = worker_own_message(state, RHYTHM_ID, graph=graph)
        assert _content_bytes(own_a) != _content_bytes(own_b)
        start_a = worker_start_messages(
            state,
            CONDUCTION_ID,
            graph=graph,
            recording_id="uploaded:demo/workers",
            graph_label="graph",
            slot_range="all",
        )
        start_b = worker_start_messages(
            state,
            RHYTHM_ID,
            graph=graph,
            recording_id="uploaded:demo/workers",
            graph_label="graph",
            slot_range="all",
        )
        assert _content_bytes(start_a[0]) == _content_bytes(start_b[0])
        assert _content_bytes(start_a[1]) == _content_bytes(start_b[1])
        assert _content_bytes(start_a[2]) != _content_bytes(start_b[2])
        names = {getattr(tool, "name", "") for tool in make_worker_tools(state, {})}
        assert "decide" not in names
        assert "return_result" in names
        assert "ask_lead" in names
        assert "override_rule" in names
        assert "apply_qualifier" in names
        assert "rule_timeline" in names
        assert "feature_series" in names
        assert "inspect_beat_signal" in names
        assert "move_fiducial" not in names
        assert "set_feature_value" not in names
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_worker_question_suspends_and_resume_continues(tmp_path: Path):
    state, graph = _seed_linked(tmp_path)
    try:
        fake = ScriptedChatModel(
            responses=[
                ai_tool_call(
                    "ask_lead",
                    {
                        "question": "Is Conduction_Block present on this window?",
                        "depends_on": CONDUCTION_ID,
                    },
                    call_id="ask-1",
                ),
                ai_stop("Waiting."),
            ]
        )
        first = run_worker(
            state,
            ISCHAEMIA_ID,
            llm=fake,
            graph=graph,
            wave=1,
            recording_id="uploaded:demo/workers",
            graph_label="graph",
            slot_range="all",
        )
        assert first.status == STATUS_SUSPENDED
        assert first.depends_on == CONDUCTION_ID
        assert "Conduction_Block" in (first.question or "")
        thread = load_worker_thread(state.run_dir, _tree_wid(ISCHAEMIA_ID))
        assert thread
        prefix = worker_prefix_messages(
            state,
            recording_id="uploaded:demo/workers",
            graph_label="graph",
            slot_range="all",
        )
        human = next(item for item in thread if getattr(item, "type", "") == "human")
        assert _content_bytes(prefix[1]) == _content_bytes(human)
        events = load_worker_events(state.run_dir, _tree_wid(ISCHAEMIA_ID))
        kinds = [row["kind"] for row in events]
        assert "started" in kinds
        assert "question" in kinds
        assert "wait_edge" in kinds
        index = load_worker_index(state.run_dir)
        assert {"from": _tree_wid(ISCHAEMIA_ID), "on": CONDUCTION_ID} in index["wait_edges"]

        resumed = resume_worker(
            state,
            ISCHAEMIA_ID,
            "Conduction_Block is present on this window.",
            llm=_returning_model(ISCHAEMIA_ID),
            graph=graph,
        )
        assert resumed.status == STATUS_FINISHED
        assert resumed.verdict == "undetermined"
        continued = load_worker_thread(state.run_dir, _tree_wid(ISCHAEMIA_ID))
        assert len(continued) > len(thread)
        assert [_content_bytes(item) for item in continued[: len(thread)]] == [
            _content_bytes(item) for item in thread
        ]
        kinds_after = [row["kind"] for row in load_worker_events(state.run_dir, _tree_wid(ISCHAEMIA_ID))]
        assert "resumed" in kinds_after
        assert "answer" in kinds_after
        assert "result" in kinds_after
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_worker_error_does_not_crash_the_run(tmp_path: Path):
    state, graph = _seed_linked(tmp_path)
    try:
        called: list[str] = []

        def factory(diagnosis: str):
            called.append(diagnosis)
            if diagnosis == RHYTHM_ID:
                return _BoomModel(responses=[])
            return _returning_model(diagnosis)

        results = run_open_workers(
            state,
            llm=factory,
            graph=graph,
            recording_id="uploaded:demo/workers",
            graph_label="graph",
            slot_range="all",
        )
        by_id = {item.diagnosis: item for item in results}
        assert RHYTHM_ID in by_id
        assert by_id[RHYTHM_ID].status == STATUS_ERROR
        assert by_id[RHYTHM_ID].error
        finished = [item for item in results if item.status == STATUS_FINISHED]
        assert finished
        assert STEMI_ID not in called
        if STEMI_ID in by_id:
            assert by_id[STEMI_ID].status == STATUS_FINISHED
            assert "Math result stands" in (by_id[STEMI_ID].argument or "")
        error_kinds = [row["kind"] for row in load_worker_events(state.run_dir, _tree_wid(RHYTHM_ID))]
        assert "error" in error_kinds
    finally:
        discard_reasoning_run_state(state.run_dir)
