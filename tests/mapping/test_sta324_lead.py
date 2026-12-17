"""STA-324: mapping lead, fresh ask_worker follow-ups, budget ending, run records."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from agent_harness.errors import WorkerErrorPolicy
from agent_harness.tool_contracts import ToolContract
from app.evaluation_cost import job_budget
from ecgpipeline import step_records
from graph_building.control import raise_if_checkpoint_stop, raise_if_stopped
from graph_building.cost import RunCostCallback
from mapping.cache import MappingExtractionCache
from mapping.delete import delete_document_extractions, delete_patient_extractions
from mapping.followup import parse_worker_document_id, surrounding_text
from mapping.lead import (
    LeadSession,
    lead_tool_contract,
    make_lead_runner,
    make_lead_tools,
    run_mapping_lead,
)
from mapping.merge import (
    MergeResult,
    merge_worker_results,
    notes_offered_for_review,
)
from mapping.paths import load_package_config, package_dir
from mapping.pipeline import run_mapping
from mapping.resolution_cache import MappingResolutionCache
from mapping.spec import MAPPING_WORKER_SPEC
from mapping.types import DocumentResult, STATUS_READ
from mapping.worker import run_document_worker
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call
from run_records.log import read_run_log
from run_records.money import row_cost_usd
from run_records.names import MANIFEST_FILENAME, RUN_LOG_FILENAME

SRC = Path(__file__).resolve().parents[2] / "src"
QUOTE_TRUE = "Type 2 diabetes since 2014."
QUOTE_FALSE = "Patient denies diabetes."
QUOTE_HTN_TRUE = "Hypertension diagnosed in 2010."
QUOTE_HTN_FALSE = "Blood pressure normal, no hypertension."
NOTE_QUOTE = "Brother died suddenly at 34."
PATIENT_PHRASE = "UNIQUE_PATIENT_PHRASE_STA324"
FAR_TOKEN = "UNIQUE_FAR_PAGE_TOKEN_STA324"
CALL_USD = 0.80


def _bool_node(**overrides: Any) -> dict[str, Any]:
    row = {
        "node_name": "has_diabetes",
        "label": "Diabetes",
        "datatype": "bool",
        "subject_key": "has_diabetes",
        "description": "",
        "unit": "",
    }
    row.update(overrides)
    return row


def _htn_node(**overrides: Any) -> dict[str, Any]:
    return _bool_node(
        node_name="has_hypertension",
        label="Hypertension",
        subject_key="has_hypertension",
        **overrides,
    )


def _conflict_payload(node: str, *, chosen: Any = True) -> dict[str, Any]:
    quotes = (
        [QUOTE_TRUE, QUOTE_FALSE] if node == "has_diabetes" else [QUOTE_HTN_TRUE, QUOTE_HTN_FALSE]
    )
    true_quote, false_quote = quotes
    return {
        "node": node,
        "chosen": chosen,
        "candidates": [
            {"value": True, "quotes": [true_quote]},
            {"value": False, "quotes": [false_quote]},
        ],
        "reason": f"clinic states {node}",
    }


def _doc(name: str, text: str, link: str | None = None) -> dict[str, Any]:
    return {"name": name, "link": link or name, "text": text}


def _span(doc_id: str, start: int, end: int) -> dict[str, Any]:
    return {"doc_id": doc_id, "start": start, "end": end}


def _candidate(
    *,
    subject_key: str,
    node_name: str,
    value: Any,
    polarity: str,
    quotes: list[str],
    spans: list[dict[str, Any]],
    measured_date: str = "",
    unit: str = "",
) -> dict[str, Any]:
    row = {
        "subject_key": subject_key,
        "node_name": node_name,
        "label": node_name,
        "value": value,
        "polarity": polarity,
        "quotes": quotes,
        "spans": spans,
        "measured_date": measured_date,
        "unit": unit,
    }
    return row


def _result(
    document: dict[str, Any],
    *,
    candidates: list[dict[str, Any]] | None = None,
    notes: list[dict[str, Any]] | None = None,
) -> DocumentResult:
    return DocumentResult(
        document_id=document["link"],
        document_name=document["name"],
        status=STATUS_READ,
        candidates=list(candidates or []),
        notes=list(notes or []),
        patient_id="p1",
    )


def _conflict_docs() -> tuple[dict[str, Any], dict[str, Any]]:
    doc_a = _doc("clinic", f"{QUOTE_TRUE} {PATIENT_PHRASE}")
    doc_b = _doc("intake", QUOTE_FALSE)
    return doc_a, doc_b


def _conflict_merged(*, with_note: bool = False) -> tuple[MergeResult, list[dict[str, Any]]]:
    doc_a, doc_b = _conflict_docs()
    notes = []
    if with_note:
        doc_a = _doc("clinic", f"{QUOTE_TRUE} {NOTE_QUOTE} {PATIENT_PHRASE}")
        start = doc_a["text"].find(NOTE_QUOTE)
        notes = [
            {
                "text": "family history of sudden death",
                "quotes": [NOTE_QUOTE],
                "spans": [_span("clinic", start, start + len(NOTE_QUOTE))],
                "why_relevant": "could change the diagnosis",
            }
        ]
    merged = merge_worker_results(
        [
            _result(
                doc_a,
                candidates=[
                    _candidate(
                        subject_key="has_diabetes",
                        node_name="has_diabetes",
                        value=True,
                        polarity="asserted",
                        quotes=[QUOTE_TRUE],
                        spans=[
                            _span(
                                "clinic",
                                doc_a["text"].find(QUOTE_TRUE),
                                doc_a["text"].find(QUOTE_TRUE) + len(QUOTE_TRUE),
                            )
                        ],
                    )
                ],
                notes=notes,
            ),
            _result(
                doc_b,
                candidates=[
                    _candidate(
                        subject_key="has_diabetes",
                        node_name="has_diabetes",
                        value=False,
                        polarity="explicitly_negative",
                        quotes=[QUOTE_FALSE],
                        spans=[_span("intake", 0, len(QUOTE_FALSE))],
                    )
                ],
            ),
        ],
        [_bool_node()],
        documents=[doc_a, doc_b],
    )
    return merged, [doc_a, doc_b]


def _two_conflict_merged(*, with_note: bool = False) -> tuple[MergeResult, list[dict[str, Any]]]:
    if with_note:
        doc_a = _doc("clinic", f"{QUOTE_TRUE} {QUOTE_HTN_TRUE} {NOTE_QUOTE} {PATIENT_PHRASE}")
        start = doc_a["text"].find(NOTE_QUOTE)
        notes = [
            {
                "text": "family history of sudden death",
                "quotes": [NOTE_QUOTE],
                "spans": [_span("clinic", start, start + len(NOTE_QUOTE))],
                "why_relevant": "could change the diagnosis",
            }
        ]
    else:
        doc_a = _doc("clinic", f"{QUOTE_TRUE} {QUOTE_HTN_TRUE} {PATIENT_PHRASE}")
        notes = []
    doc_b = _doc("intake", f"{QUOTE_FALSE} {QUOTE_HTN_FALSE}")
    merged = merge_worker_results(
        [
            _result(
                doc_a,
                candidates=[
                    _candidate(
                        subject_key="has_diabetes",
                        node_name="has_diabetes",
                        value=True,
                        polarity="asserted",
                        quotes=[QUOTE_TRUE],
                        spans=[
                            _span(
                                "clinic",
                                doc_a["text"].find(QUOTE_TRUE),
                                doc_a["text"].find(QUOTE_TRUE) + len(QUOTE_TRUE),
                            )
                        ],
                    ),
                    _candidate(
                        subject_key="has_hypertension",
                        node_name="has_hypertension",
                        value=True,
                        polarity="asserted",
                        quotes=[QUOTE_HTN_TRUE],
                        spans=[
                            _span(
                                "clinic",
                                doc_a["text"].find(QUOTE_HTN_TRUE),
                                doc_a["text"].find(QUOTE_HTN_TRUE) + len(QUOTE_HTN_TRUE),
                            )
                        ],
                    ),
                ],
                notes=notes,
            ),
            _result(
                doc_b,
                candidates=[
                    _candidate(
                        subject_key="has_diabetes",
                        node_name="has_diabetes",
                        value=False,
                        polarity="explicitly_negative",
                        quotes=[QUOTE_FALSE],
                        spans=[_span("intake", 0, len(QUOTE_FALSE))],
                    ),
                    _candidate(
                        subject_key="has_hypertension",
                        node_name="has_hypertension",
                        value=False,
                        polarity="explicitly_negative",
                        quotes=[QUOTE_HTN_FALSE],
                        spans=[
                            _span(
                                "intake",
                                doc_b["text"].find(QUOTE_HTN_FALSE),
                                doc_b["text"].find(QUOTE_HTN_FALSE) + len(QUOTE_HTN_FALSE),
                            )
                        ],
                    ),
                ],
            ),
        ],
        [_bool_node(), _htn_node()],
        documents=[doc_a, doc_b],
    )
    return merged, [doc_a, doc_b]


def _resolutions_by_subject(result: Any) -> dict[str, dict[str, Any]]:
    return {str(row.get("subject_key") or ""): row for row in result.resolutions}


def _qa_questions(row: dict[str, Any]) -> list[str]:
    return [str(item.get("question") or "") for item in (row.get("qa") or [])]


def _with_cost(messages: list[AIMessage], usd: float) -> list[AIMessage]:
    out: list[AIMessage] = []
    for message in messages:
        meta = dict(getattr(message, "response_metadata", None) or {})
        usage = dict(meta.get("token_usage") or {})
        usage["prompt_tokens"] = int(usage.get("prompt_tokens") or 8)
        usage["completion_tokens"] = int(usage.get("completion_tokens") or 4)
        usage["cost"] = float(usd)
        out.append(message.model_copy(update={"response_metadata": {**meta, "token_usage": usage}}))
    return out


def _hooks(*, limit: float | None = None, context_length: int | None = 8_000) -> dict[str, Any]:
    def budget_factory(run_path: Path):
        if limit is None:
            from contextlib import nullcontext

            return nullcontext()
        return job_budget(float(limit), run_path=run_path)

    def cost_callback_factory(run_path: Path, model: str, logger: Any, ctx: int | None):
        width = ctx if ctx is not None else context_length
        return RunCostCallback(run_path, model, logger, context_length=width, step_ledger=True)

    return {
        "budget_factory": budget_factory,
        "cost_callback_factory": cost_callback_factory,
        "raise_if_stopped": raise_if_stopped,
        "raise_if_checkpoint_stop": raise_if_checkpoint_stop,
    }


def _session(tmp_path: Path, merged: MergeResult, documents: list[dict[str, Any]]) -> LeadSession:
    return LeadSession(
        merged=merged,
        documents=documents,
        nodes=[_bool_node()],
        prompt_version="V1",
        model="scripted",
        patient_id="p1",
        cache=MappingResolutionCache(tmp_path / "resolutions"),
        run_path=tmp_path / "lead",
    )


def _tools(session: LeadSession) -> dict[str, Any]:
    items = make_lead_tools(
        session,
        llm_factory=lambda _doc: ScriptedChatModel(responses=[ai_stop("x")]),
        page_chars=80,
        model="scripted",
        prompt_version="V1",
        pool=None,
        agent_path=package_dir("V1"),
        config={},
        error_policy=WorkerErrorPolicy(),
        context_length=8_000,
        cost_callback_factory=None,
    )
    ToolContract.apply(items, lead_tool_contract())
    return {item.name: item for item in items}


def test_resolve_conflict_rejects_one_value_and_unknown_chosen(tmp_path: Path) -> None:
    merged, documents = _conflict_merged()
    session = _session(tmp_path, merged, documents)
    tools = _tools(session)
    resolve = tools["resolve_conflict"]
    one = resolve.invoke(
        {
            "node": "has_diabetes",
            "chosen": True,
            "candidates": [{"value": True, "quotes": [QUOTE_TRUE]}],
            "reason": "only one",
        }
    )
    assert str(one).startswith("Error:")
    assert "2 distinct" in str(one)
    two_same = resolve.invoke(
        {
            "node": "has_diabetes",
            "chosen": True,
            "candidates": [
                {"value": True, "quotes": [QUOTE_TRUE]},
                {"value": True, "quotes": [QUOTE_TRUE]},
            ],
            "reason": "same twice",
        }
    )
    assert str(two_same).startswith("Error:")
    bad_chosen = resolve.invoke(
        {
            "node": "has_diabetes",
            "chosen": "maybe",
            "candidates": [
                {"value": True, "quotes": [QUOTE_TRUE]},
                {"value": False, "quotes": [QUOTE_FALSE]},
            ],
            "reason": "not among them",
        }
    )
    assert str(bad_chosen).startswith("Error:")
    assert "not one of the candidate values" in str(bad_chosen)
    assert session.resolutions == {}


def test_finish_refuses_until_conflict_and_note_are_done(tmp_path: Path) -> None:
    merged, documents = _conflict_merged(with_note=True)
    session = _session(tmp_path, merged, documents)
    tools = _tools(session)
    finish = tools["finish"]
    first = str(finish.invoke({}))
    assert first.startswith("Error:")
    assert "has_diabetes" in first
    note_id = merged.notes[0]["note_id"]
    assert note_id in first
    tools["resolve_conflict"].invoke(
        {
            "node": "has_diabetes",
            "chosen": True,
            "candidates": [
                {"value": True, "quotes": [QUOTE_TRUE]},
                {"value": False, "quotes": [QUOTE_FALSE]},
            ],
            "reason": "clinic note states the diagnosis",
        }
    )
    still = str(finish.invoke({}))
    assert still.startswith("Error:")
    assert note_id in still
    tools["review_note"].invoke(
        {"note_id": note_id, "verdict": "unsupported", "reason": "quotes do not support it"}
    )
    done = str(finish.invoke({}))
    assert done == "Finished."


def test_unsupported_note_stays_on_run_and_is_still_offered(tmp_path: Path) -> None:
    merged, documents = _conflict_merged(with_note=True)
    session = _session(tmp_path, merged, documents)
    tools = _tools(session)
    note_id = merged.notes[0]["note_id"]
    tools["escalate"].invoke(
        {
            "node": "has_diabetes",
            "candidates": [
                {"value": True, "quotes": [QUOTE_TRUE], "comment": "clinic"},
                {"value": False, "quotes": [QUOTE_FALSE], "comment": "intake"},
            ],
            "comment": "leave for clinician",
        }
    )
    tools["review_note"].invoke(
        {"note_id": note_id, "verdict": "unsupported", "reason": "quote is unrelated"}
    )
    tools["finish"].invoke({})
    result = session.to_result(stopped_reason="completed")
    merged.resolutions = result.resolutions
    merged.note_verdicts = result.note_verdicts
    assert any(row["note_id"] == note_id for row in merged.notes)
    assert any(row["verdict"] == "unsupported" for row in merged.note_verdicts)
    offered = notes_offered_for_review(merged)
    assert [row["note_id"] for row in offered] == [note_id]
    assert offered[0]["verdict"] == "unsupported"


def test_ask_worker_is_fresh_call_without_whole_document(tmp_path: Path) -> None:
    page_chars = 80
    prefix = f"{QUOTE_TRUE} {NOTE_QUOTE} "
    filler = "n" * (page_chars * 6)
    body = prefix + filler + FAR_TOKEN
    doc_a = _doc("clinic", body)
    doc_b = _doc("intake", QUOTE_FALSE)
    merged = merge_worker_results(
        [
            _result(
                doc_a,
                candidates=[
                    _candidate(
                        subject_key="has_diabetes",
                        node_name="has_diabetes",
                        value=True,
                        polarity="asserted",
                        quotes=[QUOTE_TRUE],
                        spans=[_span("clinic", 0, len(QUOTE_TRUE))],
                    )
                ],
                notes=[
                    {
                        "text": "family history",
                        "quotes": [NOTE_QUOTE],
                        "spans": [
                            _span(
                                "clinic",
                                doc_a["text"].find(NOTE_QUOTE),
                                doc_a["text"].find(NOTE_QUOTE) + len(NOTE_QUOTE),
                            )
                        ],
                        "why_relevant": "risk",
                    }
                ],
            ),
            _result(
                doc_b,
                candidates=[
                    _candidate(
                        subject_key="has_diabetes",
                        node_name="has_diabetes",
                        value=False,
                        polarity="explicitly_negative",
                        quotes=[QUOTE_FALSE],
                        spans=[_span("intake", 0, len(QUOTE_FALSE))],
                    )
                ],
            ),
        ],
        [_bool_node()],
        documents=[doc_a, doc_b],
    )
    extraction = MappingExtractionCache(tmp_path / "extract")
    follow_model = ScriptedChatModel(
        responses=[
            ai_tool_call("read_document", {"doc": "clinic", "page": 8}, call_id="page-8"),
            ai_stop("fasting glucose, same assay"),
        ]
    )
    lead_model = ScriptedChatModel(
        responses=[
            ai_tool_call(
                "ask_worker",
                {
                    "worker_id": MAPPING_WORKER_SPEC.worker_id("clinic"),
                    "about": "has_diabetes",
                    "question": "Was this fasting?",
                },
                call_id="ask-1",
            ),
            ai_tool_call(
                "ask_worker",
                {
                    "worker_id": MAPPING_WORKER_SPEC.worker_id("clinic"),
                    "about": merged.notes[0]["note_id"],
                    "question": "Second question about the note",
                },
                call_id="ask-2",
            ),
            ai_tool_call(
                "resolve_conflict",
                {
                    "node": "has_diabetes",
                    "chosen": True,
                    "candidates": [
                        {"value": True, "quotes": [QUOTE_TRUE]},
                        {"value": False, "quotes": [QUOTE_FALSE]},
                    ],
                    "reason": "clinic states the diagnosis",
                },
                call_id="res",
            ),
            ai_tool_call(
                "review_note",
                {
                    "note_id": merged.notes[0]["note_id"],
                    "verdict": "supported",
                    "reason": "family-history sentence matches",
                },
                call_id="note",
            ),
            ai_tool_call("finish", {}, call_id="fin"),
            ai_stop("done"),
        ]
    )
    before = list(extraction.root.glob("*.json")) if extraction.root.exists() else []

    def factory(doc: dict[str, Any]) -> Any:
        if doc.get("name") == "lead":
            return lead_model
        return follow_model

    result = run_mapping_lead(
        merged,
        documents=[doc_a, doc_b],
        nodes=[_bool_node()],
        llm_factory=factory,
        page_chars=page_chars,
        model="scripted",
        patient_id="p1",
        agent_path=package_dir("V1"),
        lead_run_root=tmp_path / "lead-runs",
        resolution_cache=MappingResolutionCache(tmp_path / "resolutions"),
        context_length=20_000,
        lead_llm=lead_model,
        **_hooks(),
    )
    after = list(extraction.root.glob("*.json")) if extraction.root.exists() else []
    assert after == before
    assert follow_model.captured_messages
    first_follow = "\n".join(
        str(getattr(message, "content", "")) for message in follow_model.captured_messages[0]
    )
    assert "Was this fasting?" in first_follow
    assert "Earlier extraction" in first_follow
    assert QUOTE_TRUE in first_follow
    assert FAR_TOKEN not in first_follow
    assert "read_document" in follow_model.captured_tool_names
    assert "submit_value" not in follow_model.captured_tool_names
    second_follow = "\n".join(
        str(getattr(message, "content", "")) for message in follow_model.captured_messages[-1]
    )
    assert "Second question about the note" in second_follow
    assert "Was this fasting?" not in second_follow
    assert result.stopped_reason == "completed"
    stored = result.resolutions[0]
    assert _qa_questions(stored) == ["Was this fasting?"]
    note_row = result.note_verdicts[0]
    assert _qa_questions(note_row) == ["Second question about the note"]


def test_followup_on_document_longer_than_window_completes(tmp_path: Path) -> None:
    page_chars = 80
    body = QUOTE_TRUE + ("x" * (page_chars * 5)) + FAR_TOKEN
    doc_a = _doc("clinic", body)
    doc_b = _doc("intake", QUOTE_FALSE)
    merged, _ = _conflict_merged()
    merged = merge_worker_results(
        [
            _result(
                doc_a,
                candidates=[
                    _candidate(
                        subject_key="has_diabetes",
                        node_name="has_diabetes",
                        value=True,
                        polarity="asserted",
                        quotes=[QUOTE_TRUE],
                        spans=[_span("clinic", 0, len(QUOTE_TRUE))],
                    )
                ],
            ),
            _result(
                doc_b,
                candidates=[
                    _candidate(
                        subject_key="has_diabetes",
                        node_name="has_diabetes",
                        value=False,
                        polarity="explicitly_negative",
                        quotes=[QUOTE_FALSE],
                        spans=[_span("intake", 0, len(QUOTE_FALSE))],
                    )
                ],
            ),
        ],
        [_bool_node()],
        documents=[doc_a, doc_b],
    )
    follow_model = ScriptedChatModel(
        responses=[
            ai_tool_call("read_document", {"doc": "clinic", "page": 6}, call_id="p6"),
            ai_stop("read the last page"),
        ]
    )
    lead_model = ScriptedChatModel(
        responses=[
            ai_tool_call(
                "ask_worker",
                {
                    "worker_id": "clinic",
                    "about": "has_diabetes",
                    "question": "What is on the last page?",
                },
                call_id="ask",
            ),
            ai_tool_call(
                "resolve_clear",
                {"node": "has_diabetes", "value": True, "quotes": [QUOTE_TRUE]},
                call_id="clear",
            ),
            ai_tool_call("finish", {}, call_id="fin"),
            ai_stop("done"),
        ]
    )
    result = run_mapping_lead(
        merged,
        documents=[doc_a, doc_b],
        nodes=[_bool_node()],
        llm_factory=lambda _doc: follow_model,
        page_chars=page_chars,
        model="scripted",
        patient_id="p1",
        agent_path=package_dir("V1"),
        lead_run_root=tmp_path / "lead-runs",
        resolution_cache=MappingResolutionCache(tmp_path / "resolutions"),
        lead_llm=lead_model,
        **_hooks(),
    )
    assert result.stopped_reason == "completed"
    assert any(FAR_TOKEN in str(getattr(message, "content", "")) for message in follow_model.captured_messages[-1])


def test_followup_does_not_change_extraction_cache(tmp_path: Path) -> None:
    doc = _doc("clinic", QUOTE_TRUE)
    cache = MappingExtractionCache(tmp_path / "extract")
    first = run_document_worker(
        doc,
        [_bool_node()],
        ScriptedChatModel(
            responses=[
                ai_tool_call("read_document", {"doc": "clinic", "page": 1}, call_id="rd"),
                ai_tool_call(
                    "submit_value",
                    {
                        "node": "has_diabetes",
                        "value": True,
                        "polarity": "asserted",
                        "quotes": [QUOTE_TRUE],
                    },
                    call_id="sub",
                ),
                ai_stop("done"),
            ]
        ),
        page_chars=80,
        model="scripted",
        patient_id="p1",
        cache=cache,
        run_root=tmp_path / "worker-runs",
    )
    path = cache.path_for(first.cache_key)
    before = path.read_bytes()
    mtime = path.stat().st_mtime_ns
    merged, documents = _conflict_merged()
    follow_model = ScriptedChatModel(responses=[ai_stop("no change")])
    lead_model = ScriptedChatModel(
        responses=[
            ai_tool_call(
                "ask_worker",
                {"worker_id": "clinic", "about": "has_diabetes", "question": "confirm"},
                call_id="ask",
            ),
            ai_tool_call(
                "escalate",
                {
                    "node": "has_diabetes",
                    "candidates": [
                        {"value": True, "quotes": [QUOTE_TRUE], "comment": "a"},
                        {"value": False, "quotes": [QUOTE_FALSE], "comment": "b"},
                    ],
                    "comment": "leave",
                },
                call_id="esc",
            ),
            ai_tool_call("finish", {}, call_id="fin"),
            ai_stop("done"),
        ]
    )
    run_mapping_lead(
        merged,
        documents=documents,
        nodes=[_bool_node()],
        llm_factory=lambda _doc: follow_model,
        page_chars=80,
        model="scripted",
        patient_id="p1",
        agent_path=package_dir("V1"),
        lead_run_root=tmp_path / "lead-runs",
        resolution_cache=MappingResolutionCache(tmp_path / "resolutions"),
        lead_llm=lead_model,
        **_hooks(),
    )
    assert path.read_bytes() == before
    assert path.stat().st_mtime_ns == mtime


def test_budget_end_escalates_open_conflicts_and_unverified_notes(tmp_path: Path) -> None:
    merged, documents = _conflict_merged(with_note=True)
    cache = MappingResolutionCache(tmp_path / "resolutions")
    lead_model = ScriptedChatModel(
        responses=_with_cost(
            [
                ai_tool_call(
                    "ask_worker",
                    {"worker_id": "clinic", "about": "has_diabetes", "question": "check"},
                    call_id="ask",
                ),
                ai_tool_call(
                    "resolve_conflict",
                    {
                        "node": "has_diabetes",
                        "chosen": True,
                        "candidates": [
                            {"value": True, "quotes": [QUOTE_TRUE]},
                            {"value": False, "quotes": [QUOTE_FALSE]},
                        ],
                        "reason": "should not run",
                    },
                    call_id="res",
                ),
                ai_stop("nope"),
            ],
            CALL_USD,
        )
    )
    follow_model = ScriptedChatModel(responses=_with_cost([ai_stop("answer")], CALL_USD))
    result = run_mapping_lead(
        merged,
        documents=documents,
        nodes=[_bool_node()],
        llm_factory=lambda _doc: follow_model,
        page_chars=80,
        model="scripted",
        patient_id="p1",
        agent_path=package_dir("V1"),
        lead_run_root=tmp_path / "lead-runs",
        resolution_cache=cache,
        lead_llm=lead_model,
        **_hooks(limit=1.0),
    )
    assert result.stopped_reason == "cost_limit"
    resolution = result.resolutions[0]
    assert resolution["status"] == "escalated"
    assert resolution["comment"] == "cost limit reached"
    assert len(resolution["candidates"]) >= 2
    verdict = result.note_verdicts[0]
    assert verdict["verdict"] == "unverified"
    assert verdict["offered_for_review"] is True
    merged.note_verdicts = result.note_verdicts
    assert notes_offered_for_review(merged)
    assert list(cache.root.glob("*.json")) == []
    run_dir = Path(result.run_dir)
    assert (run_dir / MANIFEST_FILENAME).is_file()
    manifest = json.loads((run_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert manifest["status"] == "cost_limit"
    assert manifest["metadata"]["stopped_reason"] == "cost_limit"


def test_run_records_and_app_path_cost(tmp_path: Path) -> None:
    merged, documents = _conflict_merged()
    lead_model = ScriptedChatModel(
        responses=_with_cost(
            [
                ai_tool_call(
                    "resolve_conflict",
                    {
                        "node": "has_diabetes",
                        "chosen": True,
                        "candidates": [
                            {"value": True, "quotes": [QUOTE_TRUE]},
                            {"value": False, "quotes": [QUOTE_FALSE]},
                        ],
                        "reason": "clinic note",
                    },
                    call_id="res",
                ),
                ai_tool_call("finish", {}, call_id="fin"),
                ai_stop("done"),
            ],
            0.05,
        )
    )
    result = run_mapping_lead(
        merged,
        documents=documents,
        nodes=[_bool_node()],
        llm_factory=lambda _doc: ScriptedChatModel(responses=[ai_stop("x")]),
        page_chars=80,
        model="scripted",
        patient_id="p1",
        agent_path=package_dir("V1"),
        lead_run_root=tmp_path / "lead-runs",
        resolution_cache=MappingResolutionCache(tmp_path / "resolutions"),
        lead_llm=lead_model,
        **_hooks(),
    )
    run_dir = Path(result.run_dir)
    assert (run_dir / MANIFEST_FILENAME).is_file()
    assert (run_dir / RUN_LOG_FILENAME).is_file()
    assert not (run_dir / "cost.jsonl").exists()
    rows = step_records.cost_rows(run_dir)
    assert rows
    assert any(row_cost_usd(row) is not None for row in rows)
    events = read_run_log(run_dir)
    blob = json.dumps(events)
    assert PATIENT_PHRASE not in blob
    assert QUOTE_TRUE not in blob
    assert QUOTE_FALSE not in blob
    assert "has_diabetes" in blob
    assert any(event.get("event") == "lead_tool" for event in events)


def test_replay_is_cache_hit_with_no_model_call(tmp_path: Path) -> None:
    merged, documents = _conflict_merged(with_note=True)
    cache = MappingResolutionCache(tmp_path / "resolutions")
    note_id = merged.notes[0]["note_id"]
    lead_model = ScriptedChatModel(
        responses=[
            ai_tool_call(
                "resolve_conflict",
                {
                    "node": "has_diabetes",
                    "chosen": True,
                    "candidates": [
                        {"value": True, "quotes": [QUOTE_TRUE]},
                        {"value": False, "quotes": [QUOTE_FALSE]},
                    ],
                    "reason": "clinic",
                },
                call_id="res",
            ),
            ai_tool_call(
                "review_note",
                {"note_id": note_id, "verdict": "supported", "reason": "quotes match"},
                call_id="note",
            ),
            ai_tool_call("finish", {}, call_id="fin"),
            ai_stop("done"),
        ]
    )
    first = run_mapping_lead(
        merged,
        documents=documents,
        nodes=[_bool_node()],
        llm_factory=lambda _doc: ScriptedChatModel(responses=[ai_stop("x")]),
        page_chars=80,
        model="scripted",
        patient_id="p1",
        agent_path=package_dir("V1"),
        lead_run_root=tmp_path / "lead-runs",
        resolution_cache=cache,
        lead_llm=lead_model,
        **_hooks(),
    )
    assert first.cache_hit is False

    class Boom(ScriptedChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise AssertionError("model should not be called on cache hit")

    replay_merged, _ = _conflict_merged(with_note=True)
    second = run_mapping_lead(
        replay_merged,
        documents=documents,
        nodes=[_bool_node()],
        llm_factory=lambda _doc: Boom(responses=[]),
        page_chars=80,
        model="scripted",
        patient_id="p1",
        agent_path=package_dir("V1"),
        lead_run_root=tmp_path / "lead-runs-2",
        resolution_cache=cache,
        lead_llm=Boom(responses=[]),
        **_hooks(),
    )
    assert second.cache_hit is True
    assert second.resolutions
    assert second.note_verdicts


def test_delete_patient_and_document_removes_resolutions_and_lead_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_root = tmp_path / "extract"
    res_root = tmp_path / "resolutions"
    run_root = tmp_path / "worker-runs"
    lead_root = tmp_path / "lead-runs"
    monkeypatch.setattr("mapping.paths.CACHE_DIR", cache_root)
    monkeypatch.setattr("mapping.paths.RESOLUTION_CACHE_DIR", res_root)
    monkeypatch.setattr("mapping.paths.RUNS_DIR", run_root)
    monkeypatch.setattr("mapping.paths.LEAD_RUNS_DIR", lead_root)
    merged, documents = _conflict_merged()
    lead_model = ScriptedChatModel(
        responses=[
            ai_tool_call(
                "escalate",
                {
                    "node": "has_diabetes",
                    "candidates": [
                        {"value": True, "quotes": [QUOTE_TRUE], "comment": "a"},
                        {"value": False, "quotes": [QUOTE_FALSE], "comment": "b"},
                    ],
                    "comment": "leave",
                },
                call_id="esc",
            ),
            ai_tool_call("finish", {}, call_id="fin"),
            ai_stop("done"),
        ]
    )
    result = run_mapping_lead(
        merged,
        documents=documents,
        nodes=[_bool_node()],
        llm_factory=lambda _doc: ScriptedChatModel(responses=[ai_stop("x")]),
        page_chars=80,
        model="scripted",
        patient_id="p1",
        agent_path=package_dir("V1"),
        lead_run_root=lead_root,
        resolution_cache=MappingResolutionCache(res_root),
        lead_llm=lead_model,
        **_hooks(),
    )
    assert Path(result.run_dir).exists()
    assert list(res_root.glob("*.json"))
    delete_document_extractions(
        "p1",
        documents[0],
        cache=MappingExtractionCache(cache_root),
        run_root=run_root,
        resolution_cache=MappingResolutionCache(res_root),
        lead_run_root=lead_root,
    )
    assert list(res_root.glob("*.json")) == []
    assert not (lead_root / "p1").exists()

    run_mapping_lead(
        merged,
        documents=documents,
        nodes=[_bool_node()],
        llm_factory=lambda _doc: ScriptedChatModel(responses=[ai_stop("x")]),
        page_chars=80,
        model="scripted",
        patient_id="p1",
        agent_path=package_dir("V1"),
        lead_run_root=lead_root,
        resolution_cache=MappingResolutionCache(res_root),
        lead_llm=ScriptedChatModel(
            responses=[
                ai_tool_call(
                    "escalate",
                    {
                        "node": "has_diabetes",
                        "candidates": [
                            {"value": True, "quotes": [QUOTE_TRUE], "comment": "a"},
                            {"value": False, "quotes": [QUOTE_FALSE], "comment": "b"},
                        ],
                        "comment": "leave",
                    },
                    call_id="esc2",
                ),
                ai_tool_call("finish", {}, call_id="fin2"),
                ai_stop("done"),
            ]
        ),
        **_hooks(),
    )
    delete_patient_extractions(
        "p1",
        cache=MappingExtractionCache(cache_root),
        run_root=run_root,
        resolution_cache=MappingResolutionCache(res_root),
        lead_run_root=lead_root,
    )
    assert list(res_root.glob("*.json")) == []
    assert not (lead_root / "p1").exists()


def test_pipeline_wires_lead_runner(tmp_path: Path) -> None:
    merged, documents = _conflict_merged()
    lead_model = ScriptedChatModel(
        responses=[
            ai_tool_call(
                "escalate",
                {
                    "node": "has_diabetes",
                    "candidates": [
                        {"value": True, "quotes": [QUOTE_TRUE], "comment": "a"},
                        {"value": False, "quotes": [QUOTE_FALSE], "comment": "b"},
                    ],
                    "comment": "leave",
                },
                call_id="esc",
            ),
            ai_tool_call("finish", {}, call_id="fin"),
            ai_stop("done"),
        ]
    )
    cache = MappingExtractionCache(tmp_path / "extract")
    for document, value, quote in (
        (documents[0], True, QUOTE_TRUE),
        (documents[1], False, QUOTE_FALSE),
    ):
        run_document_worker(
            document,
            [_bool_node()],
            ScriptedChatModel(
                responses=[
                    ai_tool_call(
                        "submit_value",
                        {
                            "node": "has_diabetes",
                            "value": value,
                            "polarity": "asserted" if value else "explicitly_negative",
                            "quotes": [quote],
                        },
                        call_id=f"sub-{document['name']}",
                    ),
                    ai_stop("done"),
                ]
            ),
            page_chars=80,
            model="scripted",
            patient_id="p1",
            cache=cache,
            run_root=tmp_path / "worker-runs",
        )

    def factory(doc: dict[str, Any]) -> Any:
        if doc.get("name") == "lead":
            return lead_model
        return ScriptedChatModel(responses=[ai_stop("cached")])

    out = run_mapping(
        documents,
        [_bool_node()],
        llm_factory=factory,
        page_chars=80,
        model="scripted",
        patient_id="p1",
        cache=cache,
        run_root=tmp_path / "worker-runs",
        lead_runner=make_lead_runner(
            documents=documents,
            nodes=[_bool_node()],
            llm_factory=factory,
            page_chars=80,
            model="scripted",
            patient_id="p1",
            agent_path=package_dir("V1"),
            lead_run_root=tmp_path / "lead-runs",
            resolution_cache=MappingResolutionCache(tmp_path / "resolutions"),
            lead_llm=lead_model,
            **_hooks(),
        ),
    )
    assert out.resolutions
    assert out.lead_stopped_reason == "completed"


def test_budget_default_comes_from_config() -> None:
    cfg = load_package_config("V1")
    assert cfg["cost_limit_usd"] == 2.0
    blob = "\n".join(path.read_text(encoding="utf-8") for path in (SRC / "mapping").rglob("*.py"))
    assert "REASONING_RUN_COST_LIMIT_USD" not in blob
    assert "cost_limit_usd = 2.0" not in blob
    assert "COST_LIMIT = 2" not in blob


def test_worker_id_parse_and_surrounding_window() -> None:
    assert parse_worker_document_id("document:clinic") == "clinic"
    assert parse_worker_document_id("clinic") == "clinic"
    document = _doc("clinic", QUOTE_TRUE + ("." * 400) + FAR_TOKEN)
    text = surrounding_text(
        [document],
        [_span("clinic", 0, len(QUOTE_TRUE))],
        window_chars=80,
    )
    assert QUOTE_TRUE in text
    assert FAR_TOKEN not in text


def test_tool_descriptions_carry_guidance() -> None:
    spec = lead_tool_contract()
    conflict = spec.tools["resolve_conflict"].description or ""
    assert "measured date" in conflict.lower()
    assert "denies" in conflict.lower()
    assert "same lab" in conflict.lower()
    assert "Example:" in conflict
    ask = spec.tools["ask_worker"].description or ""
    assert "fresh" in ask.lower() or "new call" in ask.lower()
    assert "whole document" in ask.lower()
    assert "about" in ask.lower()
    assert '"about": "has_diabetes"' in ask


def test_ask_worker_requires_open_about(tmp_path: Path) -> None:
    merged, documents = _conflict_merged(with_note=True)
    session = _session(tmp_path, merged, documents)
    tools = _tools(session)
    try:
        missing = str(tools["ask_worker"].invoke({"worker_id": "clinic", "question": "check"}))
    except Exception as exc:
        missing = f"Error: {exc}"
    assert missing.startswith("Error:")
    unknown = str(
        tools["ask_worker"].invoke(
            {"worker_id": "clinic", "question": "check", "about": "not_a_listed_item"}
        )
    )
    assert unknown.startswith("Error:")
    assert "unknown" in unknown.lower() or "open" in unknown.lower()


def test_qa_stays_on_the_item_it_was_asked_about(tmp_path: Path) -> None:
    merged, documents = _two_conflict_merged()
    follow_model = ScriptedChatModel(responses=[ai_stop("follow-up answer")])
    lead_model = ScriptedChatModel(
        responses=[
            ai_tool_call(
                "ask_worker",
                {
                    "worker_id": "clinic",
                    "about": "has_diabetes",
                    "question": "Q-A diabetes",
                },
                call_id="ask-a",
            ),
            ai_tool_call(
                "ask_worker",
                {
                    "worker_id": "clinic",
                    "about": "has_hypertension",
                    "question": "Q-B hypertension",
                },
                call_id="ask-b",
            ),
            ai_tool_call(
                "resolve_conflict",
                _conflict_payload("has_hypertension"),
                call_id="res-b",
            ),
            ai_tool_call(
                "resolve_conflict",
                _conflict_payload("has_diabetes"),
                call_id="res-a",
            ),
            ai_tool_call("finish", {}, call_id="fin"),
            ai_stop("done"),
        ]
    )
    result = run_mapping_lead(
        merged,
        documents=documents,
        nodes=[_bool_node(), _htn_node()],
        llm_factory=lambda _doc: follow_model,
        page_chars=80,
        model="scripted",
        patient_id="p1",
        agent_path=package_dir("V1"),
        lead_run_root=tmp_path / "lead-runs",
        resolution_cache=MappingResolutionCache(tmp_path / "resolutions"),
        lead_llm=lead_model,
        **_hooks(),
    )
    by_subject = _resolutions_by_subject(result)
    assert _qa_questions(by_subject["has_hypertension"]) == ["Q-B hypertension"]
    assert _qa_questions(by_subject["has_diabetes"]) == ["Q-A diabetes"]


def test_budget_ending_attaches_only_that_item_qa(tmp_path: Path) -> None:
    merged, documents = _two_conflict_merged(with_note=True)
    cache = MappingResolutionCache(tmp_path / "resolutions")
    cheap = 0.05
    note_id = merged.notes[0]["note_id"]
    lead_model = ScriptedChatModel(
        responses=_with_cost(
            [
                ai_tool_call(
                    "ask_worker",
                    {
                        "worker_id": "clinic",
                        "about": "has_diabetes",
                        "question": "Q-A diabetes",
                    },
                    call_id="ask-a",
                ),
                ai_tool_call(
                    "ask_worker",
                    {
                        "worker_id": "clinic",
                        "about": "has_hypertension",
                        "question": "Q-B hypertension",
                    },
                    call_id="ask-b",
                ),
                ai_tool_call(
                    "ask_worker",
                    {
                        "worker_id": "clinic",
                        "about": note_id,
                        "question": "Q-note family history",
                    },
                    call_id="ask-note",
                ),
                ai_stop("nope"),
            ],
            cheap,
        )
    )
    follow_calls = {"n": 0}

    def follow_factory(_doc: dict[str, Any]) -> Any:
        follow_calls["n"] += 1
        usd = CALL_USD if follow_calls["n"] >= 3 else cheap
        return ScriptedChatModel(responses=_with_cost([ai_stop("answer")], usd))

    result = run_mapping_lead(
        merged,
        documents=documents,
        nodes=[_bool_node(), _htn_node()],
        llm_factory=follow_factory,
        page_chars=80,
        model="scripted",
        patient_id="p1",
        agent_path=package_dir("V1"),
        lead_run_root=tmp_path / "lead-runs",
        resolution_cache=cache,
        lead_llm=lead_model,
        **_hooks(limit=0.30),
    )
    assert result.stopped_reason == "cost_limit"
    by_subject = _resolutions_by_subject(result)
    assert by_subject["has_diabetes"]["status"] == "escalated"
    assert by_subject["has_hypertension"]["status"] == "escalated"
    assert _qa_questions(by_subject["has_diabetes"]) == ["Q-A diabetes"]
    assert _qa_questions(by_subject["has_hypertension"]) == ["Q-B hypertension"]
    note_row = result.note_verdicts[0]
    assert note_row["verdict"] == "unverified"
    assert _qa_questions(note_row) == ["Q-note family history"]
    assert list(cache.root.glob("*.json")) == []


def test_forced_budget_ending_is_not_cached_on_rerun(tmp_path: Path) -> None:
    merged, documents = _conflict_merged(with_note=True)
    cache = MappingResolutionCache(tmp_path / "resolutions")
    first_model = ScriptedChatModel(
        responses=_with_cost(
            [
                ai_tool_call(
                    "ask_worker",
                    {"worker_id": "clinic", "about": "has_diabetes", "question": "check"},
                    call_id="ask",
                ),
                ai_tool_call(
                    "resolve_conflict",
                    _conflict_payload("has_diabetes"),
                    call_id="res",
                ),
                ai_stop("nope"),
            ],
            CALL_USD,
        )
    )
    follow_model = ScriptedChatModel(responses=_with_cost([ai_stop("answer")], CALL_USD))
    first = run_mapping_lead(
        merged,
        documents=documents,
        nodes=[_bool_node()],
        llm_factory=lambda _doc: follow_model,
        page_chars=80,
        model="scripted",
        patient_id="p1",
        agent_path=package_dir("V1"),
        lead_run_root=tmp_path / "lead-runs",
        resolution_cache=cache,
        lead_llm=first_model,
        **_hooks(limit=1.0),
    )
    assert first.stopped_reason == "cost_limit"
    assert first.cache_hit is False
    assert list(cache.root.glob("*.json")) == []

    note_id = merged.notes[0]["note_id"]
    second_model = ScriptedChatModel(
        responses=[
            ai_tool_call("resolve_conflict", _conflict_payload("has_diabetes"), call_id="res2"),
            ai_tool_call(
                "review_note",
                {"note_id": note_id, "verdict": "supported", "reason": "quotes match"},
                call_id="note",
            ),
            ai_tool_call("finish", {}, call_id="fin"),
            ai_stop("done"),
        ]
    )
    replay_merged, _ = _conflict_merged(with_note=True)
    second = run_mapping_lead(
        replay_merged,
        documents=documents,
        nodes=[_bool_node()],
        llm_factory=lambda _doc: ScriptedChatModel(responses=[ai_stop("x")]),
        page_chars=80,
        model="scripted",
        patient_id="p1",
        agent_path=package_dir("V1"),
        lead_run_root=tmp_path / "lead-runs-2",
        resolution_cache=cache,
        lead_llm=second_model,
        **_hooks(),
    )
    assert second.cache_hit is False
    assert second_model.captured_messages
    assert second.stopped_reason == "completed"
    by_subject = _resolutions_by_subject(second)
    assert by_subject["has_diabetes"]["status"] == "conflict"


def test_incomplete_ending_escalates_open_items_and_is_not_cached(tmp_path: Path) -> None:
    merged, documents = _conflict_merged(with_note=True)
    cache = MappingResolutionCache(tmp_path / "resolutions")
    first_model = ScriptedChatModel(responses=[ai_stop("stopped without finish")])
    first = run_mapping_lead(
        merged,
        documents=documents,
        nodes=[_bool_node()],
        llm_factory=lambda _doc: ScriptedChatModel(responses=[ai_stop("x")]),
        page_chars=80,
        model="scripted",
        patient_id="p1",
        agent_path=package_dir("V1"),
        lead_run_root=tmp_path / "lead-runs",
        resolution_cache=cache,
        lead_llm=first_model,
        **_hooks(),
    )
    assert first.stopped_reason == "incomplete"
    assert first.cache_hit is False
    resolution = first.resolutions[0]
    assert resolution["status"] == "escalated"
    assert resolution["comment"] == "incomplete"
    assert len(resolution["candidates"]) >= 2
    verdict = first.note_verdicts[0]
    assert verdict["verdict"] == "unverified"
    assert verdict["offered_for_review"] is True
    assert verdict["reason"] == "incomplete"
    assert list(cache.root.glob("*.json")) == []
    manifest = json.loads((Path(first.run_dir) / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert manifest["status"] == "incomplete"
    assert manifest["metadata"]["stopped_reason"] == "incomplete"

    note_id = merged.notes[0]["note_id"]
    second_model = ScriptedChatModel(
        responses=[
            ai_tool_call("resolve_conflict", _conflict_payload("has_diabetes"), call_id="res"),
            ai_tool_call(
                "review_note",
                {"note_id": note_id, "verdict": "supported", "reason": "quotes match"},
                call_id="note",
            ),
            ai_tool_call("finish", {}, call_id="fin"),
            ai_stop("done"),
        ]
    )
    replay_merged, _ = _conflict_merged(with_note=True)
    second = run_mapping_lead(
        replay_merged,
        documents=documents,
        nodes=[_bool_node()],
        llm_factory=lambda _doc: ScriptedChatModel(responses=[ai_stop("x")]),
        page_chars=80,
        model="scripted",
        patient_id="p1",
        agent_path=package_dir("V1"),
        lead_run_root=tmp_path / "lead-runs-2",
        resolution_cache=cache,
        lead_llm=second_model,
        **_hooks(),
    )
    assert second.cache_hit is False
    assert second_model.captured_messages
    assert second.stopped_reason == "completed"
