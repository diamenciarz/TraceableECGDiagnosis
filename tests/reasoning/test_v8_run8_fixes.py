"""Run 8: V8 from the app, submit stop, evidence beats, feature_series, re-check."""

from __future__ import annotations

from pathlib import Path

import json

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agent_harness.prompt_cache import configure_prompt_cache, set_kb_cache_breakpoint
from ecgpipeline.llm_resilience import ResilientChatOpenAI
from reasoning.embed_grammar import EmbedToken
from reasoning.long_signal import _canonical_allowed_id, collect_feature_points
from reasoning.read_tools import missing_info
from reasoning.report_fallback import REPORT_SUBMITTED_KEY
from reasoning.report_measurements import extra_measurement_specs
from reasoning.report_tools import submit_report
from reasoning.report_widgets import fill_widget
from reasoning.run_state import REPORT_STORE, ReasoningRunState, discard_reasoning_run_state
from reasoning.worker_lifecycle import reclaim_finished_workers
from reasoning.worker_log import _save_index, load_worker_index, record_worker_event
from run_records.context import bound_agent


def test_submit_report_refuses_after_accepted_submit(tmp_path: Path) -> None:
    state = ReasoningRunState.load(tmp_path / "submit")
    try:
        with state.write("seed") as tx:
            tx.replace(REPORT_STORE, {REPORT_SUBMITTED_KEY: True, "sections": {}})
        assert submit_report(state, agent_name="V10") == "Report already submitted."
        assert submit_report(state, agent_name="V10") == "Report already submitted."
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_evidence_widget_carries_inspected_beats() -> None:
    token = EmbedToken(
        raw="{{evidence diagnosis=STEMI rule=stemi_rule beats=all}}",
        name="evidence",
        attrs={"diagnosis": "STEMI", "rule": "stemi_rule", "beats": "all"},
        start=0,
        end=1,
    )
    case = {"beat_index": {"ordinals": [1, 2, 3, 4, 5]}}
    evidence = {
        "items": {
            "e1": {
                "diagnosis": "STEMI",
                "beats": "2-3",
                "refs": ["ecg:ST_elevation?beats=2-3"],
            }
        }
    }
    filled = fill_widget(token, case, evidence)
    assert filled["block"]["beats"] == [2, 3]


def test_feature_series_canonical_id_matches_allowed_case_and_prefix() -> None:
    allowed = ["heart_rate", "QRS_duration_lead_V1", "ST_deviation_J_point_lead_V3"]
    assert _canonical_allowed_id("Heart_rate", allowed) == "heart_rate"
    assert _canonical_allowed_id("feature:heart_rate", allowed) == "heart_rate"
    assert _canonical_allowed_id("qrs_duration_lead_v1", allowed) == "QRS_duration_lead_V1"


def test_heart_rate_collects_without_a_lead() -> None:
    case = {
        "reads": {
            "features": {
                "heart_rate": {
                    "id": "heart_rate",
                    "stem": "heart_rate",
                    "values": {"0": 72.0, "1": 74.0},
                }
            }
        }
    }
    points = collect_feature_points(feature="heart_rate", lead=None, case=case, entries=[])
    assert [point.value for point in points] == [72.0, 74.0]


def test_reclaim_does_not_kill_start_owned_workers_after_fanout(tmp_path: Path) -> None:
    run_dir = tmp_path / "workers"
    run_dir.mkdir()
    state = type("S", (), {"run_dir": run_dir})()
    record_worker_event(
        run_dir,
        "qualifier_eval:recheck",
        "started",
        {"diagnosis": "recheck"},
    )
    reclaim_finished_workers(state, fanout_done=True)
    index = load_worker_index(run_dir)
    row = (index.get("workers") or [])[0]
    assert row["state"] == "running"
    assert "ended without a status" not in str(row)


def test_reclaim_marks_registered_never_started_workers_skipped(tmp_path: Path) -> None:
    run_dir = tmp_path / "ghost"
    run_dir.mkdir()
    state = type("S", (), {"run_dir": run_dir})()
    _save_index(
        run_dir,
        {
            "workers": [
                {"id": "Wide_QRS", "state": "running"},
            ]
        },
    )
    reclaim_finished_workers(state, fanout_done=True)
    index = load_worker_index(run_dir)
    row = (index.get("workers") or [])[0]
    assert row["state"] == "skipped"
    assert "never started" in str(row.get("error") or "")


def test_extra_measurement_specs_come_from_kb_rules_not_hardcoded_st() -> None:
    case = {
        "candidates": [{"id": "Acute_Ischemia", "status": "present", "rules": ["ischemia_rule"]}],
        "reads": {
            "diagnoses": {
                "Acute_Ischemia": {"status": "present", "rules": ["ischemia_rule"]},
            },
            "rules": {
                "ischemia_rule": {"formula": "st_deviation_j_point > 1"},
            },
        },
    }
    extras = extra_measurement_specs(case)
    assert [spec["metric"] for spec in extras] == ["st_deviation_j_point"]
    assert extras[0]["id"] == "st_deviation_j_point"


def test_missing_info_lists_only_decision_changing_inputs() -> None:
    case = {
        "candidates": [
            {
                "id": "Long_QT",
                "math_status": "pending",
                "missing_patient": ["age"],
                "rules": [],
            },
            {
                "id": "STEMI",
                "math_status": "present",
                "missing_patient": ["sex"],
                "rules": [],
            },
        ],
        "evaluability": {"patient_fields": {"missing": ["age", "sex", "weight"]}},
    }
    pending = json.loads(missing_info(case, "Long_QT"))
    assert [field["id"] for field in pending["sets"][0]["fields"]] == ["age"]
    present = json.loads(missing_info(case, "STEMI"))
    assert present["sets"] == []


def _cache_marked_prefix_bytes(payload: dict) -> bytes:
    chunks: list[str] = []
    for message in payload.get("messages") or []:
        content = message.get("content")
        if isinstance(content, str):
            continue
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and "prompt_cache_breakpoint" in block:
                chunks.append(str(block.get("text") or ""))
    return "\n".join(chunks).encode("utf-8")


def test_lead_cache_marked_prefix_bytes_stay_identical_across_turns(tmp_path: Path) -> None:
    llm = ResilientChatOpenAI(
        model="openai/gpt-test",
        api_key="test",
        extra_body={"cache_control": {"type": "ephemeral"}},
    )
    configure_prompt_cache(llm, "run_v8_prefix", isolate=True)
    prefix = [
        SystemMessage(content="Review one recording.", id="reasoning-system"),
        HumanMessage(content="Write the diagnostic ECG report.", id="reasoning-task"),
    ]
    later = [
        AIMessage(
            content="",
            id="ai-1",
            tool_calls=[{
                "name": "worker_status",
                "id": "c1",
                "args": {},
                "type": "tool_call",
            }],
        ),
        ToolMessage(content='{"workers":[]}', name="worker_status", tool_call_id="c1", id="tm-1"),
    ]
    with bound_agent(tmp_path, agent_id="V8", role="lead"):
        set_kb_cache_breakpoint(("reasoning-system", "reasoning-task"))
        first = llm._get_request_payload(prefix)
        second = llm._get_request_payload([*prefix, *later])
    assert _cache_marked_prefix_bytes(first) == _cache_marked_prefix_bytes(second)
    assert _cache_marked_prefix_bytes(first)
    assert first.get("prompt_cache_key") == second.get("prompt_cache_key")
