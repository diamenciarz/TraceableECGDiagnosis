"""V7 section-worker golden, captured from the real ``_run_worker`` before extraction.

The fixture is the pre-extraction run: ``workers.jsonl`` rows, ``workers/<id>/thread.json``,
and the returned ``WorkerResult``. Clock fields (``at``, ``started_at``, ``ended_at``)
and message ids are the only values normalised. Re-run with ``STA381_RECORD=1`` only
when regenerating that pre-extraction fixture.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

from graph_building.GraphBuilder import GraphBuilder
from graph_building.lead_worker import _run_worker
from graph_building.run_state import discard_run_state, get_run_state

FIXTURE = Path(__file__).parent / "fixtures" / "sta381_v7_worker_golden.json"
SID = "book/v9/1"
BODY = "AAAAQUOTEBODYTOKENBBBB"
QUOTE = "QUOTEBODYTOKEN"
NODE = "zedq_node"
WORKER_ID = "worker-001"
QUESTION = "What criterion does this section state?"
CLAIM = "The section states a criterion that conflicts with the stored node."
_CLOCK_KEYS = frozenset({"at", "started_at", "ended_at"})
_MESSAGE_ID = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)


def _lookup():
    def lookup(section_id: str):
        if str(section_id) == SID:
            return {
                "text": BODY,
                "source_version": "v9",
                "source_id": "book",
                "section": "Short heading",
            }
        return None

    lookup.section_ids = [SID]
    return lookup


def _attached_graph(run_path: Path) -> GraphBuilder:
    """The run's builder is attached to its RunState; a worker snapshot reads the committed graph there."""
    graph = _graph()
    get_run_state(run_path).attach_graph(graph)
    return graph


def _graph() -> GraphBuilder:
    graph = GraphBuilder()
    graph.G.add_node(
        NODE,
        Name="Zedqnode Pattern",
        type="ECG",
        formula="zedq_feature > 1",
        description="A shared criterion for this pattern.",
        value="zedq-value",
    )
    return graph


def _accepting_judge(_claim: str, _quotes: list[str]) -> dict:
    return {"supported": True, "reason": "quotes support the claim"}


_CONTRACT: dict[str, Any] = {}


def _tool_contract(item) -> dict[str, Any]:
    from agent_harness.tool_contracts import tool_json_schema

    return {
        "name": item.name,
        "description": str(item.description or ""),
        "schema": tool_json_schema(item),
    }


def _remember_contract(kwargs: dict[str, Any]) -> None:
    global _CONTRACT
    _CONTRACT = {
        "system_prompt": str(kwargs.get("system_prompt") or ""),
        "tools": [_tool_contract(item) for item in kwargs.get("tools") or []],
    }


def _runner(**kwargs):
    _remember_contract(kwargs)
    tools = {item.name: item for item in kwargs["tools"]}
    accepted = tools["submit_finding"].invoke(
        {
            "claim": CLAIM,
            "quotes": [QUOTE],
            "relation": "conflicts_with",
            "node_id": NODE,
        }
    )
    finding_id = str(accepted).split()[-1].rstrip(".")
    tools["finalize"].invoke(
        {
            "digest": "One conflicting criterion.",
            "answers": {kwargs["questions"][0]: [finding_id]},
            "pointers": ["A nearby section was not opened."],
        }
    )
    return "finalized"


def _stop_runner(**kwargs):
    from graph_building.control import RunStopped

    _remember_contract(kwargs)
    raise RunStopped("operator")


def _crash_runner(**kwargs):
    _remember_contract(kwargs)
    raise RuntimeError("boom")


def _normalise(value: Any, ids: dict[str, str]) -> Any:
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if key in _CLOCK_KEYS and isinstance(item, str) and item:
                out[key] = "<clock>"
            elif key in {"id", "tool_call_id"} and isinstance(item, str) and _MESSAGE_ID.match(item):
                out[key] = ids.setdefault(item, f"msg-{len(ids) + 1}")
            else:
                out[key] = _normalise(item, ids)
        return out
    if isinstance(value, list):
        return [_normalise(item, ids) for item in value]
    if isinstance(value, tuple):
        return [_normalise(item, ids) for item in value]
    return value


def _dumps(value: Any) -> str:
    """Same settings as the workers.jsonl writer, key order preserved."""
    return json.dumps(value, ensure_ascii=False, default=str)


def _capture(run_path: Path, runner) -> dict[str, str]:
    """Run the real section worker once and return the normalised golden pieces."""
    run_path.mkdir(parents=True, exist_ok=True)
    try:
        rows = [{"question": QUESTION, "node_ids": [NODE]}]
        result = _run_worker(
            run_path=run_path,
            section_id=SID,
            questions=[QUESTION],
            worker_id=WORKER_ID,
            lead_id="lead",
            lookup=_lookup(),
            graph=_attached_graph(run_path),
            worker_runner=runner,
            model=None,
            system_prompt="Read the section and submit findings.",
            checkpoint_index=2,
            turn=3,
            question_rows=rows,
            finding_judge=_accepting_judge,
            parent_call_id="call-lead-1",
            inputs={"visit_kind": "first_visit", "section_id": SID, "questions": rows},
        )
        workers_path = run_path / "workers.jsonl"
        logged = [
            json.loads(line)
            for line in workers_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        thread_path = run_path / "workers" / WORKER_ID / "thread.json"
        thread = json.loads(thread_path.read_text(encoding="utf-8")) if thread_path.is_file() else None
        ids: dict[str, str] = {}
        worker_lines = [_dumps(_normalise(row, ids)) for row in logged]
        return {
            "workers_jsonl": "\n".join(worker_lines) + "\n",
            "thread": _dumps(_normalise(thread, ids)) + "\n",
            "result": _dumps(_normalise(asdict(result), ids)) + "\n",
        }
    finally:
        discard_run_state(run_path)


def capture_v7_worker(run_path: Path) -> dict[str, Any]:
    """Happy path plus one stop and one crash, recorded from the pre-extraction worker."""
    global _CONTRACT
    _CONTRACT = {}
    happy = _capture(run_path / "happy", _runner)
    happy["model_contract"] = _dumps(dict(_CONTRACT)) + "\n"
    happy["stop"] = _capture(run_path / "stop", _stop_runner)
    happy["crash"] = _capture(run_path / "crash", _crash_runner)
    return happy


def test_v7_section_worker_matches_pre_extraction_golden(tmp_path: Path) -> None:
    captured = capture_v7_worker(tmp_path)
    if os.environ.get("STA381_RECORD") == "1":
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(json.dumps(captured, ensure_ascii=False) + "\n", encoding="utf-8")
    assert FIXTURE.is_file(), "pre-extraction golden is missing"
    expected = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for key in ("workers_jsonl", "thread", "result", "model_contract"):
        assert captured[key].encode("utf-8") == expected[key].encode("utf-8")
    for key in ("stop", "crash"):
        for part in ("workers_jsonl", "thread", "result"):
            assert captured[key][part].encode("utf-8") == expected[key][part].encode("utf-8")


def test_live_section_tool_start_uses_the_worker_role(tmp_path: Path, monkeypatch) -> None:
    """The live section worker's activity logger tags tool-start rows with kind.role (worker)."""
    from graph_building import lead_worker
    from graph_building.workers import load_worker_events

    def fake_default_runner(**kwargs):
        kwargs["progress_logger"].on_tool_start(
            "get_sections", {"section_id": SID}, call_id="c-live-section"
        )
        tools = {item.name: item for item in kwargs["tools"]}
        accepted = tools["submit_finding"].invoke(
            {
                "claim": CLAIM,
                "quotes": [QUOTE],
                "relation": "conflicts_with",
                "node_id": NODE,
            }
        )
        finding_id = str(accepted).split()[-1].rstrip(".")
        tools["finalize"].invoke(
            {
                "digest": "One conflicting criterion.",
                "answers": {kwargs["questions"][0]: [finding_id]},
                "pointers": ["A nearby section was not opened."],
            }
        )
        return "finalized"

    monkeypatch.setattr(lead_worker, "_default_runner", fake_default_runner)
    try:
        _run_worker(
            run_path=tmp_path,
            section_id=SID,
            questions=[QUESTION],
            worker_id=WORKER_ID,
            lead_id="lead",
            lookup=_lookup(),
            graph=_attached_graph(tmp_path),
            worker_runner=None,
            model=object(),
            system_prompt="Read the section and submit findings.",
            question_rows=[{"question": QUESTION, "node_ids": [NODE]}],
            finding_judge=_accepting_judge,
        )
        live = [row for row in load_worker_events(tmp_path) if row.get("call_id") == "c-live-section"]
        assert live and all(row.get("role") == "worker" for row in live), live
    finally:
        discard_run_state(tmp_path)


def test_live_audit_tool_start_uses_the_audit_worker_role(tmp_path: Path, monkeypatch) -> None:
    """The live runner's activity logger tags tool-start rows with the worker role."""
    from graph_building import lead_worker
    from graph_building.audit_worker import review_inferences
    from graph_building.paths import BUILTIN_SOURCE_ID
    from graph_building.run_state import AUDIT_FLAGS_STORE, RunState
    from graph_building.workers import load_worker_events

    graph = GraphBuilder()
    graph.set_persist_quotes(False)
    graph.set_formula_policy("v11")
    graph.set_patient_datatypes(("bool", "number", "enum"))
    graph.set_kb_checks(["formula_grouping"])
    for name in ("a", "b"):
        graph.define_patient_node(name, "bool", name.upper(), [BUILTIN_SOURCE_ID], Name=name.upper())
    graph.define_rule_node("rule_live", "a or b", "Live", [BUILTIN_SOURCE_ID], Name="Live Rule")
    graph.G.nodes["rule_live"]["sources"] = [SID]
    graph.G.nodes["rule_live"]["inferred_branches"] = [{"branch": "b", "why": "quoted"}]
    state = RunState.for_run(tmp_path)
    state.enable_store(AUDIT_FLAGS_STORE)
    state.attach_graph(graph)

    def fake_default_runner(**kwargs):
        kwargs["progress_logger"].on_tool_start(
            "find_sections", {"query": "x", "match": "term"}, call_id="c-live"
        )
        tools = {item.name: item for item in kwargs["tools"]}
        tools["submit_verdict"].invoke({"branch_index": 0, "verdict": "keep", "reason": "stated"})
        tools["finalize"].invoke({})
        return "Finalized.", []

    monkeypatch.setattr(lead_worker, "_default_runner", fake_default_runner)

    def lookup(section_id: str):
        if section_id == SID:
            return {"text": BODY, "section_id": section_id}
        return None

    try:
        review_inferences(
            graph,
            tmp_path,
            lookup=lookup,
            documents=[],
            worker_runner=None,
            model=object(),
        )
        live = [row for row in load_worker_events(tmp_path) if row.get("call_id") == "c-live"]
        assert live and all(row.get("role") == "audit_worker" for row in live), live
    finally:
        discard_run_state(tmp_path)
