"""Issue 3: worker snapshots, apply path, and crash/resume acceptance.

Fake runners only. No LLM calls and no source-document text.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, messages_to_dict
from langgraph.types import Command

from graph_building.GraphBuilder import GraphBuilder
from graph_building.checkpointing import CheckpointManager
from graph_building.context_editing import ContextEditingMiddleware
from graph_building.control import request_stop
from graph_building.history_wrap import get_history_graph_tools
from graph_building.lead_worker import (
    ask_sections,
    wrap_graph_writes,
)
from graph_building.node_history import NodeHistoryLog
from kb.quote_spans import SectionRecord
from graph_building.run_state import (
    FINDINGS_STORE,
    GRAPH_STORE,
    LEDGER_STORE,
    MEMORY_STORE,
    NODE_HISTORY_STORE,
    STORES,
    RunState,
    discard_run_state,
    finding_content_key,
    persist_run,
    store_payload,
    thaw,
)
from graph_building.thread_state import load_messages, save_messages
from graph_building.tool_schema import apply_v5_tool_contracts
from tests.graph_building.test_context_editing import _apply, _call
from tests.graph_building.test_lead_worker import (
    BODY,
    CLAIM,
    NODE,
    QUOTE,
    SID,
    VERSION,
    _accepting_judge,
    _accepted_id,
    _conflict_runner,
    _lookup,
    _not_found_runner,
    _question_request,
    _record,
    _tools,
    _zedq_graph,
)

SECTIONS = [f"book/v9/{index}" for index in range(1, 7)]
OVERLAP = SECTIONS[0]


def _section_lookup():
    records = {
        sid: SectionRecord(
            section_id=sid,
            text=BODY,
            source_id="book",
            source_version=VERSION,
            section="Short heading",
        )
        for sid in SECTIONS
    }
    records[SID] = SectionRecord(
        section_id=SID,
        text=BODY,
        source_id="book",
        source_version=VERSION,
        section="Short heading",
    )

    def lookup(section_id: str):
        return records.get(str(section_id))

    return lookup


def _finding_runner(statement: str | None = None):
    def runner(**kwargs):
        tools = _tools(kwargs["tools"])
        section_id = str(kwargs["section_id"])
        claim = statement or f"The section {section_id} states a diagnostic criterion."
        finding_id = _accepted_id(
            tools["submit_finding"].invoke({"claim": claim, "quotes": [QUOTE]})
        )
        tools["finalize"].invoke(
            {
                "digest": "One criterion.",
                "answers": {kwargs["questions"][0]: [finding_id]},
            }
        )

    return runner


def _same_finding_runner():
    return _finding_runner("The section states a shared diagnostic criterion.")


def _bound_graph(run: Path) -> tuple[GraphBuilder, NodeHistoryLog, dict]:
    graph = GraphBuilder()
    graph.set_persist_quotes(True)
    graph.set_section_record_lookup(_section_lookup())
    history = NodeHistoryLog(run, agent_name="V5")
    tools = wrap_graph_writes(
        get_history_graph_tools(graph, history, run, include_typed_writes=False),
        run,
        graph=graph,
        history=history,
    )
    apply_v5_tool_contracts(tools)
    return graph, history, {item.name: item for item in tools}


_SECTION_IN_FLIGHT = RunState.section_in_flight


def _race_overlap(monkeypatch, section_id: str, n: int = 2) -> None:
    barrier = threading.Barrier(n)

    def delayed(self, wanted: str):
        holder = _SECTION_IN_FLIGHT(self, wanted)
        if str(wanted) == section_id:
            barrier.wait(timeout=5)
        return holder

    monkeypatch.setattr(RunState, "section_in_flight", delayed)


def _finding_rows(state: RunState) -> dict[str, dict]:
    payload = thaw(state.stores[FINDINGS_STORE])
    rows = payload.get("findings") if isinstance(payload, dict) else {}
    return {str(fid): dict(row) for fid, row in (rows or {}).items() if isinstance(row, dict)}


def _ledger_payload(state: RunState) -> dict:
    return thaw(state.stores[LEDGER_STORE])


def _graph_obj(state: RunState):
    stored = state.stores.get(GRAPH_STORE)
    live = state._graph_value()
    return live if live is not None else stored


def _cited_finding_ids(graph, history_payload: dict, known: set[str]) -> set[str]:
    found: set[str] = set()

    def walk(value) -> None:
        if isinstance(value, str) and value in known:
            found.add(value)
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                walk(item)

    nodes = getattr(graph, "G", graph)
    if nodes is not None and hasattr(nodes, "nodes"):
        try:
            for _node, data in nodes.nodes(data=True):
                walk(data)
        except TypeError:
            pass
    walk(history_payload)
    return found


def _assert_consistent(state: RunState, expected: dict[str, dict] | None = None) -> None:
    findings = _finding_rows(state)
    ids = list(findings)
    assert len(ids) == len(set(ids))
    keys = [finding_content_key(row) for row in findings.values()]
    assert len(keys) == len(set(keys))
    if expected is not None:
        for fid, row in expected.items():
            assert fid in findings, fid
            assert finding_content_key(findings[fid]) == finding_content_key(row)
    ledger = _ledger_payload(state)
    stored_ids = set(findings)
    for entry in (ledger.get("sections") or {}).values():
        if not isinstance(entry, dict):
            continue
        for question in entry.get("questions") or []:
            if not isinstance(question, dict):
                continue
            for fid in question.get("finding_ids") or []:
                assert str(fid) in stored_ids
    graph = _graph_obj(state)
    graph_ids = set()
    if graph is not None and hasattr(graph, "nodes"):
        graph_ids = {str(node) for node in graph.nodes}
    history = thaw(state.stores[NODE_HISTORY_STORE])
    cited = _cited_finding_ids(graph, history, stored_ids)
    assert cited <= stored_ids
    for row in findings.values():
        decision = str(row.get("decision") or "")
        target = str(row.get("decision_target") or row.get("target") or "")
        if decision and target and decision != "rejected":
            assert target in graph_ids or not graph_ids or decision in {"rejected"}


def _adds_to_runner():
    def runner(**kwargs):
        tools = _tools(kwargs["tools"])
        finding_id = _accepted_id(
            tools["submit_finding"].invoke(
                {
                    "claim": CLAIM,
                    "quotes": [QUOTE],
                    "relation": "adds_to",
                    "node_id": NODE,
                }
            )
        )
        tools["finalize"].invoke(
            {
                "digest": "One related criterion.",
                "answers": {kwargs["questions"][0]: [finding_id]},
            }
        )

    return runner


def _propose_from_finding(run: Path, graph: GraphBuilder, finding_id: str, node_id: str) -> str:
    history = NodeHistoryLog(run, agent_name="V5")
    tools = wrap_graph_writes(
        get_history_graph_tools(graph, history, run, include_typed_writes=False),
        run,
        graph=graph,
        history=history,
    )
    apply_v5_tool_contracts(tools)
    by_name = {item.name: item for item in tools}
    return by_name["propose_tree"].invoke(
        {
            "nodes": {
                "action": "add",
                "type": "Diagnosis",
                "node_id": node_id,
                "Name": node_id.replace("_", " ").title(),
                "description": "A criterion from the section.",
                "thoughts": "The worker finding states this criterion.",
                "findings": [finding_id],
            }
        }
    )


def test_conflict_through_real_threads_merges_and_drops(tmp_path: Path, monkeypatch):
    run = tmp_path / "race"
    run.mkdir()
    graph = _zedq_graph()
    state = RunState.load(run)
    state.attach_graph(graph)
    _race_overlap(monkeypatch, SID)
    lookup = _lookup({SID: _record(SID)})
    same: list[dict] = []
    different: list[dict] = []

    def call_same() -> None:
        same.append(
            json.loads(
                ask_sections(
                    run,
                    [_question_request(SID, "What criterion does this section state?", [NODE])],
                    lookup=lookup,
                    worker_runner=_same_finding_runner(),
                    graph=graph,
                    finding_judge=_accepting_judge,
                )
            )
        )

    threads = [threading.Thread(target=call_same) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()
    assert len(same) == 2
    assert all(row["results"][0]["ok"] is True for row in same)
    findings = _finding_rows(state)
    keys = [finding_content_key(row) for row in findings.values()]
    assert len(keys) == len(set(keys))
    assert len(findings) == 1

    discard_run_state(run)
    run_b = tmp_path / "race-diff"
    run_b.mkdir()
    graph_b = _zedq_graph()
    state_b = RunState.load(run_b)
    state_b.attach_graph(graph_b)
    _race_overlap(monkeypatch, SID)
    lock = threading.Lock()
    index = {"n": 0}

    def mixed_runner(**kwargs):
        with lock:
            which = index["n"] % 2
            index["n"] += 1
        if which == 0:
            return _conflict_runner()(**kwargs)
        return _adds_to_runner()(**kwargs)

    def call_diff() -> None:
        different.append(
            json.loads(
                ask_sections(
                    run_b,
                    [_question_request(SID, "What criterion does this section state?", [NODE])],
                    lookup=lookup,
                    worker_runner=mixed_runner,
                    graph=graph_b,
                    finding_judge=_accepting_judge,
                )
            )
        )

    threads = [threading.Thread(target=call_diff) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()
    assert len(different) == 2
    assert all(isinstance(row.get("results"), list) for row in different)
    dropped = [
        item
        for row in different
        for item in (row["results"][0].get("dropped") or [])
    ]
    assert dropped
    assert any(str(item.get("kind") or "") == "duplicate_finding" for item in dropped)
    keys_b = [finding_content_key(row) for row in _finding_rows(state_b).values()]
    assert len(keys_b) == len(set(keys_b))


def test_briefing_error_is_ok_false_and_ask_sections_returns(tmp_path: Path, monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("briefing failed")

    monkeypatch.setattr("graph_building.lead_worker.build_briefing", boom)
    raw = ask_sections(
        tmp_path,
        [_question_request(SID, "What criterion does this section state?")],
        lookup=_lookup({SID: _record(SID)}),
        worker_runner=_not_found_runner(),
        graph=None,
        finding_judge=_accepting_judge,
    )
    payload = json.loads(raw)
    assert payload["results"][0]["ok"] is False
    assert "briefing failed" in payload["results"][0]["error"]


def test_ask_sections_parallel_with_propose_tree_100_iterations(tmp_path: Path):
    run = tmp_path / "parallel"
    run.mkdir()
    graph, _history, tools = _bound_graph(run)
    state = RunState.load(run)
    state.attach_graph(graph)
    lookup = _section_lookup()
    first = json.loads(
        ask_sections(
            run,
            [_question_request(SECTIONS[0], "What criterion does this section state?")],
            lookup=lookup,
            worker_runner=_finding_runner(),
            graph=graph,
            finding_judge=_accepting_judge,
        )
    )
    assert first["results"][0]["ok"] is True
    finding_id = first["results"][0]["findings"][0]["id"]
    errors: list[BaseException] = []

    def ask_one(index: int) -> None:
        try:
            sid = SECTIONS[index % len(SECTIONS)]
            ask_sections(
                run,
                [_question_request(sid, "What criterion does this section state?")],
                lookup=lookup,
                worker_runner=_finding_runner(),
                graph=graph,
                finding_judge=_accepting_judge,
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def propose_one(index: int) -> None:
        try:
            message = tools["propose_tree"].invoke(
                {
                    "nodes": {
                        "action": "add",
                        "type": "Diagnosis",
                        "node_id": f"dx_iter_{index}",
                        "Name": f"Dx Iter {index}",
                        "description": "A criterion from the section.",
                        "thoughts": "The worker finding states this criterion.",
                        "findings": [finding_id],
                    }
                }
            )
            assert isinstance(message, str)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    for index in range(100):
        ask_thread = threading.Thread(target=ask_one, args=(index,))
        tree_thread = threading.Thread(target=propose_one, args=(index,))
        ask_thread.start()
        tree_thread.start()
        ask_thread.join(timeout=10)
        tree_thread.join(timeout=10)
        assert not ask_thread.is_alive()
        assert not tree_thread.is_alive()
    assert errors == []


def test_messages_json_after_stop_during_ask_sections_is_lead_thread(tmp_path: Path):
    run = tmp_path
    save_messages(run, [HumanMessage(content="lead-thread", id="lead-task")])
    started = threading.Event()
    released = threading.Event()

    def runner(**kwargs):
        started.set()
        if not released.wait(timeout=5):
            raise AssertionError("worker was not released")
        return _not_found_runner()(**kwargs)

    def dispatch() -> None:
        ask_sections(
            run,
            [_question_request(SID, "What criterion does this section state?")],
            lookup=_lookup({SID: _record(SID)}),
            worker_runner=runner,
            graph=None,
            finding_judge=_accepting_judge,
        )

    worker = threading.Thread(target=dispatch)
    worker.start()
    assert started.wait(timeout=5)
    request_stop(run, mode="immediate")
    released.set()
    worker.join(timeout=5)
    assert not worker.is_alive()
    loaded = load_messages(run)
    texts = [str(getattr(item, "content", "") or "") for item in loaded]
    assert any("lead-thread" in text for text in texts)
    assert all("worker" not in text.casefold() or "lead-thread" in text for text in texts)


def test_two_tree_writes_in_one_batch_keep_both_tool_messages(tmp_path: Path):
    middleware = ContextEditingMiddleware(tmp_path)
    tree_args = {"nodes": [{"node_id": "alpha"}, {"node_id": "beta"}]}
    messages = [
        HumanMessage(content="TASK", id="task"),
        AIMessage(
            content="write",
            id="ai-trees",
            tool_calls=[
                _call("t1", "propose_tree", tree_args),
                _call("t2", "propose_tree", {"nodes": [{"node_id": "gamma"}]}),
            ],
        ),
    ]

    class Req:
        def __init__(self, call_id: str, args: dict):
            self.tool_call = {
                "name": "propose_tree",
                "id": call_id,
                "type": "tool_call",
                "args": args,
            }
            self.state = {"messages": messages}

    first = middleware.wrap_tool_call(
        Req("t1", tree_args),
        lambda _req: ToolMessage(
            content="Wrote 2 nodes, modified 0, 4 edges.",
            tool_call_id="t1",
            name="propose_tree",
            id="tm-t1",
        ),
    )
    second = middleware.wrap_tool_call(
        Req("t2", {"nodes": [{"node_id": "gamma"}]}),
        lambda _req: ToolMessage(
            content="Wrote 1 node, modified 0, 1 edge.",
            tool_call_id="t2",
            name="propose_tree",
            id="tm-t2",
        ),
    )
    assert isinstance(first, ToolMessage)
    assert isinstance(second, ToolMessage)
    assert not isinstance(first, Command)
    assert not isinstance(second, Command)
    transcript = [*messages, first, second]
    update = middleware.before_model({"messages": transcript})
    placed = transcript if update is None else _apply(update, transcript)
    tool_ids = {
        str(getattr(item, "tool_call_id", "") or "")
        for item in placed
        if isinstance(item, ToolMessage)
    }
    assert "t1" in tool_ids
    assert "t2" in tool_ids


def test_end_to_end_crash_and_resume_sweeps_every_replace(tmp_path: Path, monkeypatch):
    n_positions = sum(1 for spec in STORES.values() if not spec.opt_in) + 1
    lookup = _section_lookup()

    for k in range(n_positions + 1):
        run = tmp_path / f"k{k:02d}"
        run.mkdir()
        graph = GraphBuilder()
        graph.set_persist_quotes(True)
        graph.set_section_record_lookup(lookup)
        state = RunState.load(run)
        state.attach_graph(graph)
        _race_overlap(monkeypatch, OVERLAP)

        results: list[dict] = []
        errors: list[BaseException] = []

        def six_sections() -> None:
            try:
                results.append(
                    json.loads(
                        ask_sections(
                            run,
                            [
                                _question_request(sid, "What criterion does this section state?")
                                for sid in SECTIONS
                            ],
                            lookup=lookup,
                            worker_runner=_finding_runner(),
                            graph=graph,
                            finding_judge=_accepting_judge,
                            max_parallel_workers=4,
                        )
                    )
                )
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        def overlap_section() -> None:
            try:
                results.append(
                    json.loads(
                        ask_sections(
                            run,
                            [_question_request(OVERLAP, "What criterion does this section state?")],
                            lookup=lookup,
                            worker_runner=_finding_runner(),
                            graph=graph,
                            finding_judge=_accepting_judge,
                        )
                    )
                )
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        first = threading.Thread(target=six_sections)
        second = threading.Thread(target=overlap_section)
        first.start()
        second.start()
        first.join(timeout=15)
        second.join(timeout=15)
        assert not first.is_alive()
        assert not second.is_alive()
        assert errors == []
        assert results
        finding_id = None
        for payload in results:
            for row in payload.get("results") or []:
                if row.get("ok") and row.get("findings"):
                    finding_id = row["findings"][0]["id"]
                    break
            if finding_id:
                break
        assert finding_id
        written = _propose_from_finding(run, graph, finding_id, f"dx_k{k}")
        assert str(written).startswith("Wrote"), written
        persist_run(run)
        expected_findings = _finding_rows(state)
        expected_version = state.version
        ckpt = CheckpointManager(run, graph, run / "memory.json", agent_name="V5")

        real_replace = os.replace
        calls = {"n": 0}

        def flaky(src, dst):
            dest = Path(dst)
            if dest.parent.name == "state":
                calls["n"] += 1
                if calls["n"] > k:
                    raise SystemExit(f"simulated crash after {k} replaces")
            return real_replace(src, dst)

        monkeypatch.setattr(os, "replace", flaky)
        crashed = False
        try:
            ckpt.create_checkpoint("gate")
        except SystemExit:
            crashed = True
        finally:
            monkeypatch.setattr(os, "replace", real_replace)

        if k >= n_positions:
            assert crashed is False
        else:
            assert crashed is True

        discard_run_state(run)
        loaded = RunState.load(run)
        complete = loaded.persister.load_latest()
        assert complete is not None
        loaded_version, _stores, manifest = complete
        assert loaded.version == loaded_version
        files = manifest.get("files") if isinstance(manifest.get("files"), dict) else {}
        for name, meta in files.items():
            path = loaded.persister.state_dir / str(meta["path"])
            assert path.is_file(), name
            data = path.read_bytes()
            assert len(data) == int(meta["bytes"])
        _assert_consistent(loaded, expected_findings)
        assert loaded.version >= expected_version or loaded.version == expected_version
        before = loaded.version
        with loaded.write("resume") as tx:
            payload = dict(thaw(tx.current(MEMORY_STORE)))
            notes = list(payload.get("memory") or [])
            notes.append({"note": "resumed after simulated crash", "id": f"m{k}"})
            payload["memory"] = notes
            tx.replace(MEMORY_STORE, payload)
        outcome = persist_run(run)
        assert outcome.ok is True
        assert loaded.version > before
        discard_run_state(run)
