"""Case B item 1 (STA-447): a mapping worker must read its document, and silence is not "complete".

Real worker, store, cache, merge, projection and reasoning seed. The scripted
chat model is only the provider stand-in. Fixtures are under tests/fixtures/caseB.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx
import pytest

if not (Path(__file__).resolve().parents[1] / "fixtures" / "caseB").is_dir():
    pytest.skip("needs private KB run fixtures tests/fixtures/caseB (not in the public release)", allow_module_level=True)
from langchain_core.messages import HumanMessage

from app.patient_assignment import leaf_patient_nodes
from mapping.cache import MappingExtractionCache
from mapping.merge import merge_worker_results
from mapping.orchestrate import run_mapping_agent
from mapping.paths import load_package_config
from mapping.projection import build_mapping_artifact
from mapping.types import STATUS_FAILED, STATUS_READ
from mapping.worker import run_document_worker
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call
from reasoning.read_tools import make_read_tools
from reasoning.run_state import discard_reasoning_run_state
from reasoning.seed import seed_reasoning_run

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "caseB"
FULL = (FIXTURES / "context_077c-t243.txt").read_text(encoding="utf-8")
SIG = (FIXTURES / "context_077c-t243-sig.txt").read_text(encoding="utf-8")
LEAVES = json.loads((FIXTURES / "kb_patient_leaves.json").read_text(encoding="utf-8"))
DOC = "context.txt"
PAGE = 4000


def _leaves(*, with_sex: bool) -> list[dict[str, Any]]:
    """The real 160701 leaves (no ``sex`` node); ``with_sex`` adds the real build 1 ``sex`` enum leaf."""
    rows = [dict(row) for row in LEAVES]
    assert not any(row["node_name"] == "sex" for row in rows)  # the case B KB (160701) has no sex node
    if with_sex:
        rows += [row for row in leaf_patient_nodes(FIXTURES / "kb_item1_stemi_slice.graphml") if row["node_name"] == "sex"]
    return rows


def _doc(text: str, name: str = DOC) -> dict[str, Any]:
    return {"name": name, "link": name, "text": text}


def _read(page: int = 1, doc: str = DOC, call_id: str = "read") -> Any:
    return ai_tool_call("read_document", {"doc": doc, "page": page}, call_id=call_id)


def _submit(node: str, value: Any, quote: str, call_id: str) -> Any:
    return ai_tool_call(
        "submit_value",
        {"node": node, "value": value, "polarity": "asserted", "quotes": [quote]},
        call_id=call_id,
    )


def _run(model: Any, text: str, tmp_path: Path, *, nodes: list[dict[str, Any]] | None = None, page: int = PAGE):
    return run_document_worker(
        _doc(text),
        nodes if nodes is not None else _leaves(with_sex=False),
        model,
        page_chars=page,
        model="scripted",
        patient_id="p1",
        cache=MappingExtractionCache(tmp_path / "cache"),
        run_root=tmp_path / "runs",
    )


def _artifact(results: list[Any], text: str, nodes: list[dict[str, Any]]) -> dict[str, Any]:
    merged = merge_worker_results(results, nodes, documents=[_doc(text)])
    return build_mapping_artifact(
        merged,
        documents=[_doc(text)],
        nodes=nodes,
        version="V2",
        model="scripted",
        config_digest="cfg",
        node_projection_digest="nodes",
        context_fingerprint="fp",
        workers_complete=all(item.status == STATUS_READ for item in results),
        lead_invoked=False,
    )


def _nudges(model: ScriptedChatModel) -> int:
    seen = {
        str(message.content)
        for call in model.captured_messages
        for message in call
        if isinstance(message, HumanMessage) and "was not read" in str(message.content)
    }
    return len(seen)


def test_no_tool_turn_is_nudged_then_reads(tmp_path: Path) -> None:
    model = ScriptedChatModel(
        responses=[
            ai_stop("done"),
            _read(),
            _submit("age", 61, "age: 61", "sub-age"),
            ai_stop("ok"),
        ]
    )
    result = _run(model, FULL, tmp_path)
    assert result.status == STATUS_READ
    assert _nudges(model) == 1
    assert [row["subject_key"] for row in result.candidates] == ["age"]
    assert result.candidates[0]["value"] == 61
    assert result.candidates[0]["quotes"] == ["age: 61"]
    transcript = next((tmp_path / "runs").rglob("steps/mapping%3A*")) / "messages.jsonl"
    assert transcript.read_text(encoding="utf-8").strip()


def test_never_reads_fails_loud_and_is_not_cached(tmp_path: Path) -> None:
    model = ScriptedChatModel(responses=[ai_stop("done")])
    nodes = _leaves(with_sex=False)
    first = _run(model, FULL, tmp_path, nodes=nodes)
    assert first.status == STATUS_FAILED
    assert str(first.error).startswith("document_not_read")
    assert DOC in str(first.error)
    second = _run(model, FULL, tmp_path, nodes=nodes)
    assert second.status == STATUS_FAILED and not second.cache_hit
    assert len(model.captured_messages) == 6
    assert not list((tmp_path / "cache").glob("*.json"))
    artifact = _artifact([first], FULL, nodes)
    assert artifact["status"] == "incomplete"
    assert any(DOC in reason for reason in artifact["incomplete_reasons"])
    assert artifact["rules_projection"]["values"] == {}


def test_every_page_must_be_read(tmp_path: Path) -> None:
    text = "age: 61\n" + "x" * 50
    model = ScriptedChatModel(responses=[_read(1), ai_stop("done")])
    result = _run(model, text, tmp_path, page=30)
    assert result.status == STATUS_FAILED
    assert "pages [2]" in str(result.error)


def _guard_negatives(tmp_path: Path) -> None:
    nodes = _leaves(with_sex=False) + [
        {
            "node_name": "blood_pressure",
            "label": "Blood pressure",
            "datatype": "number",
            "subject_key": "blood_pressure",
            "description": "",
            "unit": "",
        },
        {
            "node_name": "note",
            "label": "note",
            "datatype": "bool",
            "subject_key": "note",
            "description": "",
            "unit": "",
        },
    ]
    # body line "Blood pressure: 138/82" and a leading non-patient key "note: x"
    for text in (
        "age: 61\n\nAdmission note\nBlood pressure: 138/82 mmHg\n",
        "note: seen today\nage: 61\n",
    ):
        model = ScriptedChatModel(
            responses=[_read(), _submit("age", 61, "age: 61", "s1"), ai_stop("ok")]
        )
        result = _run(model, text, tmp_path / str(abs(hash(text))), nodes=nodes)
        assert result.status == STATUS_READ
        assert _artifact([result], text, nodes)["status"] == "complete"
    # the body line alone (no leading patient key) never raises the guard
    body_only = "Admission note\nBlood pressure: 138/82 mmHg\n"
    model = ScriptedChatModel(responses=[_read(), ai_stop("none")])
    result = _run(model, body_only, tmp_path / "body", nodes=nodes)
    assert _artifact([result], body_only, nodes)["status"] == "complete"


def test_stated_value_not_extracted_marks_incomplete(tmp_path: Path) -> None:
    nodes = _leaves(with_sex=False)
    # reads page 1, stops without submitting the stated age
    model = ScriptedChatModel(responses=[_read(), ai_stop("nothing found")])
    result = _run(model, FULL, tmp_path, nodes=nodes)
    assert result.status == STATUS_READ and not result.candidates
    artifact = _artifact([result], FULL, nodes)
    assert artifact["status"] == "incomplete"
    assert artifact["incomplete_reasons"] == [f"unextracted_stated_value: age in {DOC}"]

    # sex is stated but is not a node of this KB: no guard for it, age extracted -> complete
    model = ScriptedChatModel(
        responses=[_read(), _submit("age", 61, "age: 61", "s1"), ai_stop("ok")]
    )
    done = _run(model, FULL, tmp_path / "ok", nodes=nodes)
    assert _artifact([done], FULL, nodes)["status"] == "complete"
    _guard_negatives(tmp_path / "negatives")


def test_leading_block_stops_at_the_first_non_key_line(tmp_path: Path) -> None:
    """A patient key after a non-key line is body text: unextracted, it keeps the artifact complete.

    Guards the ``break`` in ``unextracted_stated_values`` (src/mapping/projection.py): ``continue`` would keep scanning past the
    leading block and flag ``weight`` below.
    """
    weight = {
        "node_name": "weight",
        "label": "Weight",
        "datatype": "number",
        "subject_key": "weight",
        "description": "",
        "unit": "kg",
    }
    nodes = _leaves(with_sex=False) + [weight]
    script = lambda: ScriptedChatModel(  # noqa: E731
        responses=[_read(), _submit("age", 61, "age: 61", "s1"), ai_stop("ok")]
    )
    # control: weight inside the leading block and not extracted is a stated value that was missed
    leading = "age: 61\nweight: 80\nAdmission note\n"
    result = _run(script(), leading, tmp_path / "leading", nodes=nodes)
    assert _artifact([result], leading, nodes)["incomplete_reasons"] == [
        f"unextracted_stated_value: weight in {DOC}"
    ]
    # the same key after a non-key line is outside the block: not extracted, still complete
    after = "age: 61\nAdmission note\nweight: 80\n"
    result = _run(script(), after, tmp_path / "after", nodes=nodes)
    assert result.status == STATUS_READ
    artifact = _artifact([result], after, nodes)
    assert artifact["status"] == "complete"
    assert artifact["incomplete_reasons"] == []


def _slice_graph() -> nx.DiGraph:
    return nx.read_graphml(str(FIXTURES / "kb_item1_stemi_slice.graphml"))


def _patient_fields(tmp_path: Path, text: str, script: list[Any], name: str) -> dict[str, Any]:
    nodes = _leaves(with_sex=True)
    model = ScriptedChatModel(responses=script)
    artifact = run_mapping_agent(
        [_doc(text)],
        nodes,
        llm_factory=lambda _doc: model,
        page_chars=PAGE,
        model="scripted",
        prompt_version="V2",
        config=load_package_config("V2"),
        cache=MappingExtractionCache(tmp_path / name / "cache"),
        run_root=tmp_path / name / "runs",
        lead_run_root=tmp_path / name / "lead",
    )
    assert artifact["status"] == "complete", artifact.get("incomplete_reasons")
    state = seed_reasoning_run(
        tmp_path / name / "reasoning",
        graph=_slice_graph(),
        beats=[],
        signal_id="demo:077c-t243",
        graph_path="caseB/slice.graphml",
        agent_name="V10",
        labels={"patient_values": dict(artifact["rules_projection"]["values"])},
        patient_values=dict(artifact["rules_projection"]["values"]),
        patient_values_mode="exact",
        persist=False,
    )
    try:
        tools = {tool.name: tool for tool in make_read_tools(state)}
        payload = json.loads(tools["read_patient"].invoke({}))
    finally:
        discard_reasoning_run_state(state.run_dir)
    return {str(row.get("field") or row.get("id") or row.get("name")): row for row in payload["available"]}


def test_front_matter_value_reaches_read_patient_sig_and_full(tmp_path: Path) -> None:
    sig = _patient_fields(
        tmp_path,
        SIG,
        [
            ai_stop("done"),
            _read(),
            _submit("age", 61, "age: 61", "a"),
            _submit("sex", "M", "sex: M", "b"),
            ai_stop("ok"),
        ],
        "sig",
    )
    full = _patient_fields(
        tmp_path,
        FULL,
        [
            ai_stop("done"),
            _read(),
            _submit("age", 61, "age: 61", "a"),
            _submit("sex", "M", "sex: M", "b"),
            _submit(
                "chest_pain",
                True,
                "a dull ache across the chest",
                "c",
            ),
            ai_stop("ok"),
        ],
        "full",
    )
    assert set(sig) >= {"age", "sex"}, sig
    assert set(full) >= {"age", "sex", "chest_pain"}, full
    assert len(full) > len(sig)


def test_evaluation_job_names_the_unread_document(tmp_path: Path) -> None:
    from app.evaluation_job import _mapping_failure_reason

    nodes = _leaves(with_sex=False)
    failed = _run(ScriptedChatModel(responses=[ai_stop("done")]), FULL, tmp_path, nodes=nodes)
    artifact = _artifact([failed], FULL, nodes)
    assert _mapping_failure_reason(artifact) == f"mapping failed: document not read ({DOC})"
