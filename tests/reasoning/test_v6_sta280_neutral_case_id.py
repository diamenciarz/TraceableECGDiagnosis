"""STA-280: V6 shows an opaque case id; V5 still prints the signal id."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pytest

from reasoning.pack import build_case_pack
from reasoning.case_id import (
    CASE_ID_FILENAME,
    assign_neutral_case_id,
    identity_tokens,
    load_case_id_map,
    opaque_case_id,
    redact_identity,
)
from reasoning.context_tabs import run_context_tabs_worker
from reasoning.harness import (
    LONG_QT_ID,
    ScriptedChatModel,
    ai_stop,
    ai_tool_call,
    idle_signal_check_script,
    run_dry_v5,
    seed_zero_beat_run,
    zero_beat_039c_fixture,
)
from reasoning.qualifier_eval import run_qualifier_eval_phase
from reasoning.read_tools import make_read_tools, read_document
from reasoning.run_state import CASE_STORE, discard_reasoning_run_state
from reasoning.signal_check import run_signal_check_phase
from reasoning.turn_loop import config_flag, load_package_config
from reasoning.workers import run_open_workers, worker_prefix_messages

SENTINEL = "SENTINEL"
DATASET_ID = "dataset:SENTINELDS/SENTINELREC"
UPLOADED_ID = "uploaded:SENTINELDS/SENTINELREC"
LEAKY_GRAPH = "kb/kind/SENTINELDS/SENTINELREC"
Q_TEXT = "q_habitus"


def _v6_config() -> dict:
    return load_package_config("V8")


def _leaky_documents() -> list[dict[str, str]]:
    return [
        {
            "name": "context",
            "link": "SENTINELDS/SENTINELREC/context.md",
            "text": "Referral for SENTINELREC. No pacemaker.",
        }
    ]


def _sentinel_fixture(signal_id: str):
    base = zero_beat_039c_fixture()
    graph = base.graph.copy()
    graph.add_node(
        Q_TEXT,
        type="Qualifier",
        text="Body habitus changes voltage.",
        targets=[LONG_QT_ID],
        effect={"kind": "interpret", "how": "treat low voltage as expected"},
        condition={"type": "text", "text": "Context names obesity."},
    )
    graph.add_edge(Q_TEXT, LONG_QT_ID, relationship="qualifies")
    return base.__class__(
        graph=graph,
        visualization=list(base.visualization),
        signal_id=signal_id,
        documents=_leaky_documents(),
        diagnosis_ids=base.diagnosis_ids,
        open_diagnosis=base.open_diagnosis,
        preclosed_diagnoses=base.preclosed_diagnoses,
        beats=base.beats,
        fs=base.fs,
        labels=base.labels,
        node_history=base.node_history,
    )


def _message_blob(message) -> str:
    chunks = [str(getattr(message, "content", "") or "")]
    for call in getattr(message, "tool_calls", None) or []:
        chunks.append(json.dumps(call, default=str))
    extra = getattr(message, "additional_kwargs", None) or {}
    if extra:
        chunks.append(json.dumps(extra, default=str))
    return "\n".join(chunks)


def _captured_blob(model: ScriptedChatModel) -> str:
    return "\n".join(_message_blob(message) for batch in model.captured_messages for message in batch)


def _lead_script() -> list:
    return [
        ai_tool_call("read_document", {"name": "context"}, call_id="lead-doc"),
        ai_tool_call("inspect_diagnosis", {"diagnoses": [LONG_QT_ID]}, call_id="lead-dx"),
        ai_stop("Done."),
    ]


def _worker_script() -> list:
    return [
        ai_tool_call("read_document", {"name": "context"}, call_id="w-doc"),
        ai_tool_call(
            "return_result",
            {
                "verdict": "undetermined",
                "reasoning": "Age is missing, so the row stays open.",
                "concerns": [],
                "report_snippet": "QT cannot be settled on this window.",
            },
            call_id="w-ret",
        ),
        ai_stop("Returned."),
    ]


def _qualifier_script() -> list:
    return [
        ai_tool_call("search_context", {"query": "Referral", "mode": "exact"}, call_id="q-search"),
        ai_tool_call("read_span", {"doc": "context", "span": "0-40"}, call_id="q-span"),
        ai_tool_call(
            "return_condition",
            {"applies": False, "reason": "The note does not describe obesity."},
            call_id="q-ret",
        ),
        ai_stop("Recorded."),
    ]


def _tabs_script() -> list:
    return [
        ai_tool_call("list_records", {"kind": "labs"}, call_id="t-labs"),
        ai_tool_call("finish_tabs", {}, call_id="t-fin"),
        ai_stop("done"),
    ]


def _tab_records() -> dict:
    return {
        "labs": [
            {
                "metric": "potassium",
                "value": 4.0,
                "unit": "mmol/L",
                "date": "2020-01-02",
                "quote": "k",
                "span": {"doc_id": "labs.txt", "start": 0, "end": 1},
            }
        ],
        "meds": [],
        "visits": [],
    }


def test_identity_tokens_cover_kind_group_and_name():
    tokens = identity_tokens(DATASET_ID)
    assert DATASET_ID in tokens
    assert "SENTINELDS/SENTINELREC" in tokens
    assert "SENTINELDS" in tokens
    assert "SENTINELREC" in tokens
    assert tokens == sorted(tokens, key=len, reverse=True)


def test_redact_does_not_replace_token_inside_a_longer_word():
    text = "demonstrate uploaded:demo/zero_beat_039c"
    out = redact_identity(text, "uploaded:demo/zero_beat_039c", "case-abc")
    assert "demonstrate" in out
    assert "uploaded:demo/zero_beat_039c" not in out
    assert out.count("case-abc") >= 1


def test_opaque_id_is_stable_within_a_run_and_differs_across_signals(tmp_path: Path):
    run_dir = tmp_path / "run-a"
    first = opaque_case_id(run_dir, DATASET_ID)
    second = opaque_case_id(run_dir, DATASET_ID)
    other = opaque_case_id(run_dir, UPLOADED_ID)
    assert first == second
    assert first.startswith("case-")
    assert first != other
    assigned = assign_neutral_case_id(run_dir, DATASET_ID)
    assert assigned == first
    mapping = load_case_id_map(run_dir)
    assert mapping == {"signal_id": DATASET_ID, "case_id": first}


def test_v8_case_pack_uses_neutral_id_and_keeps_real_document_rows():
    graph = nx.DiGraph()
    pack = build_case_pack(
        graph,
        visualization=[],
        signal_id=DATASET_ID,
        documents=_leaky_documents(),
        case_id="case-deadbeef",
    )
    assert "Recording: case-deadbeef" in pack["case_file"]
    assert SENTINEL not in pack["case_file"]
    assert pack["documents"][0]["link"] == "SENTINELDS/SENTINELREC/context.md"


def test_v8_seed_keeps_real_signal_for_ui_and_maps_the_opaque_id(tmp_path: Path):
    state, fixture = seed_zero_beat_run(
        tmp_path / "v6-seed",
        fixture=_sentinel_fixture(DATASET_ID),
        config=_v6_config(),
    )
    try:
        case = state.read().payload(CASE_STORE)
        recording = case["recording"]
        assert recording["signal_id"] == DATASET_ID
        case_id = recording["case_id"]
        assert case_id.startswith("case-")
        assert SENTINEL not in case_id
        mapping = load_case_id_map(state.run_dir)
        assert mapping == {"signal_id": DATASET_ID, "case_id": case_id}
        assert case.get("signal_id") == DATASET_ID
    finally:
        discard_reasoning_run_state(state.run_dir)


@pytest.mark.parametrize("signal_id", [DATASET_ID, UPLOADED_ID])
def test_v6_model_path_never_sees_sentinel_identity(tmp_path: Path, signal_id: str):
    cfg = _v6_config()
    assert config_flag(cfg, "neutral_case_id")
    fixture = _sentinel_fixture(signal_id)
    state, _fixture = seed_zero_beat_run(tmp_path / "sentinel", fixture=fixture, config=cfg)
    blobs: list[str] = []
    try:
        case = state.read().payload(CASE_STORE)
        case_id = case["recording"]["case_id"]
        assert case["recording"]["signal_id"] == signal_id

        lead = ScriptedChatModel(responses=_lead_script())
        signal_check = ScriptedChatModel(responses=idle_signal_check_script())
        qualifier = ScriptedChatModel(responses=_qualifier_script())
        run_dry_v5(
            state,
            lead,
            via="execute",
            agent_name="V8",
            config=cfg,
            recording_id=signal_id,
            graph_label=LEAKY_GRAPH,
            signal_check_llm=signal_check,
            qualifier_eval_llm=qualifier,
            graph=fixture.graph,
        )
        blobs.extend([_captured_blob(lead), _captured_blob(signal_check), _captured_blob(qualifier)])

        worker = ScriptedChatModel(responses=_worker_script())
        run_open_workers(
            state,
            llm=worker,
            graph=fixture.graph,
            recording_id=signal_id,
            graph_label=LEAKY_GRAPH,
            agent_name="V8",
            config=cfg,
        )
        blobs.append(_captured_blob(worker))
        blobs.append(
            worker_prefix_messages(
                state,
                recording_id=signal_id,
                graph_label=LEAKY_GRAPH,
                agent_name="V8",
            )[1].content
        )

        qe = ScriptedChatModel(responses=_qualifier_script())
        run_qualifier_eval_phase(
            state,
            llm=qe,
            graph=fixture.graph,
            visualization=fixture.visualization,
            recording_id=signal_id,
            graph_label=LEAKY_GRAPH,
            agent_name="V8",
            config=cfg,
        )
        blobs.append(_captured_blob(qe))

        sc = ScriptedChatModel(responses=idle_signal_check_script())
        run_signal_check_phase(
            state,
            llm=sc,
            agent_name="V8",
            graph=fixture.graph,
            config=cfg,
        )
        blobs.append(_captured_blob(sc))

        tabs = ScriptedChatModel(responses=_tabs_script())
        run_context_tabs_worker(
            state,
            llm=tabs,
            agent_name="V8",
            graph=fixture.graph,
            records=_tab_records(),
        )
        blobs.append(_captured_blob(tabs))

        tools = {item.name: item for item in make_read_tools(state)}
        blobs.append(tools["read_document"].invoke({"name": "context"}))
        blobs.append(read_document(state.read().payload(CASE_STORE), "context"))

        joined = "\n".join(blobs)
        assert case_id in joined
        assert SENTINEL not in joined
        assert signal_id not in joined
        assert "SENTINELDS" not in joined
        assert "SENTINELREC" not in joined
        assert load_case_id_map(state.run_dir)["signal_id"] == signal_id
    finally:
        discard_reasoning_run_state(state.run_dir)

