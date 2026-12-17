"""STA-478: transaction ownership, draft isolation, tool-level abort, end-of-build audit.

Real wiring: the V5 write tools through ``wrap_graph_writes``, ``RunState``, the real runner
finalize. Only the findings text is made up.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from ecgpipeline.step_records import EXECUTION_STEP_ID, append_record_row, load_records, standalone_work_dir
from graph_building import runner
from graph_building.GraphBuilder import GraphBuilder
from graph_building.lead_worker import _snapshot_for_worker
from graph_building.node_history import NodeHistoryLog
from graph_building.run_state import (
    FINDINGS_STORE,
    NODE_HISTORY_STORE,
    RunState,
    get_run_state,
    replace_store,
    run_transaction,
    store_payload,
)
from graph_building.tools import _store_review_notes
from tests.graph_building.test_builder_commit_race import NODE, _seed, _tools


def _node_with_sources(tmp_path: Path, extra: int = 2):
    ids = _seed(tmp_path, 1 + extra)
    graph, tools = _tools(tmp_path)
    made = tools["propose_tree"].invoke(
        {
            "nodes": {
                "action": "add",
                "type": "Diagnosis",
                "node_id": NODE,
                "Name": "Zedq Pattern",
                "description": "A criterion from the section.",
                "thoughts": "The worker finding states this criterion.",
                "findings": [ids[0]],
            }
        }
    )
    assert made.startswith("Wrote 1 node"), made
    return ids, graph, tools


def _committed_state(tmp_path: Path) -> dict:
    state = get_run_state(tmp_path)
    graph = state.read().graph.G
    return {
        "sources": list(graph.nodes[NODE]["sources"]),
        "nodes": sorted(graph.nodes),
        "history": store_payload(tmp_path, NODE_HISTORY_STORE),
        "findings": store_payload(tmp_path, FINDINGS_STORE),
    }


def test_the_state_has_no_shared_transaction_attribute_and_no_citation_mailbox(tmp_path: Path):
    import graph_building.run_state as run_state_module
    import graph_building.tree_write as tree_write_module

    state = RunState.for_run(tmp_path)
    leftovers = [name for name in dir(state) if "active_tx" in name.lstrip("_") and name != "active_tx"]
    leftovers += [name for name in dir(state) if "committed_citations" in name or name == "take_citations"]
    assert leftovers == []  # no shared transaction attribute, no citation mailbox
    assert state.active_tx() is None
    for module in (run_state_module, tree_write_module):
        assert not hasattr(module, "take_committed_citations")
    with state.write("a") as tx:
        assert state.active_tx() is tx
        seen: dict[str, object] = {}
        thread = threading.Thread(target=lambda: seen.setdefault("other", state.active_tx()))
        thread.start()
        thread.join(5)
        assert seen["other"] is None  # no other thread can see it
    assert state.active_tx() is None


def test_a_nested_write_on_the_owner_thread_joins_and_does_not_commit_early(tmp_path: Path):
    state = RunState.for_run(tmp_path)
    before = state.version
    with state.write("outer") as outer:
        with state.write("inner") as inner:
            assert inner is outer
            inner.replace(FINDINGS_STORE, {"schema_version": 1, "next_worker": 7, "findings": {}, "sections": {}})
        assert state.version == before  # the inner exit did not commit
        with run_transaction(tmp_path, "again") as again:
            assert again is outer
    assert state.version == before + 1
    assert store_payload(tmp_path, FINDINGS_STORE)["next_worker"] == 7


def test_a_thread_started_inside_a_write_cannot_join_it(tmp_path: Path):
    """Contract 6: nothing may be started and awaited inside ``state.write``."""
    state = RunState.for_run(tmp_path)
    entered = threading.Event()

    def child() -> None:
        with run_transaction(tmp_path, "child"):
            entered.set()

    thread = threading.Thread(target=child, daemon=True)
    with state.write("parent"):
        thread.start()
        thread.join(2)
        assert thread.is_alive()  # it waits for the lock its parent holds
        assert not entered.is_set()
    thread.join(5)
    assert entered.is_set()


def test_a_wrapped_call_that_raises_after_touching_everything_changes_nothing(tmp_path: Path):
    ids, graph, tools = _node_with_sources(tmp_path)
    before = _committed_state(tmp_path)
    real_record = NodeHistoryLog.record_entry

    def record_then_raise(self, *args, **kwargs):
        real_record(self, *args, **kwargs)  # the history store is touched in the transaction
        raise RuntimeError("boom after touching the draft, the graph and the history")

    NodeHistoryLog.record_entry = record_then_raise
    try:
        with pytest.raises(RuntimeError, match="boom"):
            tools["add_citation"].invoke({"node_id": NODE, "findings": [ids[1]]})
    finally:
        NodeHistoryLog.record_entry = real_record
    assert _committed_state(tmp_path) == before
    assert get_run_state(tmp_path).active_tx() is None
    assert list(graph.G.nodes[NODE]["sources"]) == before["sources"]  # builder.G is the committed graph again
    # and the next call commits normally
    assert "modified" in tools["add_citation"].invoke({"node_id": NODE, "findings": [ids[1]]})
    assert len(_committed_state(tmp_path)["sources"]) == 2


def test_the_owner_reads_its_own_draft_and_nobody_else_does(tmp_path: Path):
    graph = GraphBuilder()
    graph.G.add_node("known_node", Name="Known", type="Diagnosis", description="Committed.")
    state = RunState.for_run(tmp_path)
    state.attach_graph(graph)
    inside = threading.Event()
    done = threading.Event()
    seen: dict[str, bool] = {}

    def reader() -> None:
        assert inside.wait(5)
        seen["other_sees_draft"] = graph.G.has_node("draft_node")
        done.set()

    thread = threading.Thread(target=reader)
    thread.start()
    with pytest.raises(RuntimeError, match="abort"):
        with state.write("draft") as tx:
            tx.touch_graph().add_node("draft_node", Name="Draft", type="Diagnosis", description="x")
            assert graph.G.has_node("draft_node")  # read-your-writes through builder.G
            assert not state.read().graph.G.has_node("draft_node")  # read() is committed only
            inside.set()
            assert done.wait(5)
            raise RuntimeError("abort")
    thread.join(5)
    assert seen == {"other_sees_draft": False}
    assert not graph.G.has_node("draft_node") and graph.G.has_node("known_node")
    assert not state.read().graph.G.has_node("draft_node")


def test_builder_g_cannot_be_assigned_outside_a_transaction(tmp_path: Path):
    graph = GraphBuilder()
    state = RunState.for_run(tmp_path)
    state.attach_graph(graph)
    with pytest.raises(RuntimeError):
        graph.G = GraphBuilder().G


def test_a_commit_publishes_the_transactions_draft(tmp_path: Path):
    graph = GraphBuilder()
    state = RunState.for_run(tmp_path)
    state.attach_graph(graph)
    with state.write("add") as tx:
        tx.touch_graph().add_node("fresh_node", Name="Fresh", type="Diagnosis", description="x")
    assert state.read().graph.G.has_node("fresh_node")
    assert graph.G.has_node("fresh_node")
    assert getattr(graph.G, "frozen", False)  # the committed graph is frozen


def test_review_notes_go_through_a_transaction_and_abort_with_it(tmp_path: Path):
    graph = GraphBuilder()
    state = RunState.for_run(tmp_path)
    state.attach_graph(graph)
    with pytest.raises(RuntimeError, match="abort"):
        with state.write("review") as tx:
            _store_review_notes(graph, "a note that must not stay")
            assert graph.G.graph["review_notes"] == "a note that must not stay"
            raise RuntimeError("abort")
    assert "review_notes" not in state.read().graph.G.graph
    _store_review_notes(graph, "kept")
    assert state.read().graph.G.graph["review_notes"] == "kept"
    assert graph.G.graph["review_notes"] == "kept"


def test_snapshot_for_worker_never_carries_a_draft_node(tmp_path: Path):
    graph = GraphBuilder()
    graph.G.add_node("known_node", Name="Known", type="Diagnosis", description="Committed.")
    state = RunState.for_run(tmp_path)
    state.attach_graph(graph)
    with state.write("draft") as tx:
        tx.touch_graph().add_node("draft_node", Name="Draft", type="Diagnosis", description="x")
        snapshot = _snapshot_for_worker(tmp_path, graph)
        assert snapshot.graph.G.has_node("known_node")
        assert not snapshot.graph.G.has_node("draft_node")
        assert getattr(snapshot.graph.G, "frozen", False)


# --- AC13: the end-of-build citation audit ------------------------------------------------


def _log_call(tmp_path: Path, call_id: str, node: str, findings: list[str], result: str) -> None:
    work = standalone_work_dir(tmp_path)
    base = {"checkpoint_index": 0, "turn": 1, "name": "add_citation", "call_id": call_id}
    append_record_row(work, EXECUTION_STEP_ID, {**base, "kind": "tool_call", "body": {"node_id": node, "findings": findings}})
    append_record_row(work, EXECUTION_STEP_ID, {**base, "kind": "tool_result", "body": result})


def _cite(tmp_path: Path, tools: dict, finding: str, call_id: str) -> str:
    result = str(tools["add_citation"].invoke({"node_id": NODE, "findings": [finding]}))
    _log_call(tmp_path, call_id, NODE, [finding], result)
    return result


def test_audit_with_no_loss_matches_and_counts_only_real_commits(tmp_path: Path):
    from graph_building import citation_audit

    ids, _graph, tools = _node_with_sources(tmp_path, extra=2)
    assert "modified" in _cite(tmp_path, tools, ids[1], "call_a")
    assert "modified" in _cite(tmp_path, tools, ids[2], "call_b")
    again = _cite(tmp_path, tools, ids[2], "call_c")  # already cited: a no-op
    assert again.startswith("No change"), again
    _log_call(tmp_path, "call_d", NODE, [ids[1]], "Error: an error result")
    audit = citation_audit.audit_add_citation_commits(tmp_path)
    assert audit == {"add_citation_ok": 2, "citation_added": 2, "sources_ok": 2, "ok": True, "missing": []}
    rows = [row for row in load_records(standalone_work_dir(tmp_path), EXECUTION_STEP_ID) if row.get("kind") == "citation_audit"]
    assert len(rows) == 1 and rows[0]["ok"] is True and rows[0]["add_citation_ok"] == 2


def test_audit_names_the_call_whose_history_entry_was_dropped(tmp_path: Path):
    from graph_building import citation_audit

    ids, _graph, tools = _node_with_sources(tmp_path, extra=2)
    _cite(tmp_path, tools, ids[1], "call_a")
    _cite(tmp_path, tools, ids[2], "call_b")
    payload = store_payload(tmp_path, NODE_HISTORY_STORE)
    payload["entries"] = [
        entry
        for entry in payload["entries"]
        if not (entry.get("type") == "citation_added" and entry["quotes"][0]["section_id"] == "book/v9/2")
    ]
    replace_store(tmp_path, NODE_HISTORY_STORE, payload)
    audit = citation_audit.audit_add_citation_commits(tmp_path)
    assert audit["ok"] is False and audit["missing"] == ["call_a"]
    assert audit["add_citation_ok"] == 2 and audit["citation_added"] == 1 and audit["sources_ok"] == 2


def test_audit_names_the_call_whose_section_is_missing_from_committed_sources(tmp_path: Path):
    from graph_building import citation_audit

    ids, _graph, tools = _node_with_sources(tmp_path, extra=2)
    _cite(tmp_path, tools, ids[1], "call_a")
    _cite(tmp_path, tools, ids[2], "call_b")
    state = get_run_state(tmp_path)
    with state.write("inject loss") as tx:
        draft = tx.touch_graph()
        draft.nodes[NODE]["sources"] = [item for item in draft.nodes[NODE]["sources"] if item != "book/v9/3"]
    audit = citation_audit.audit_add_citation_commits(tmp_path)
    assert audit["ok"] is False and audit["missing"] == ["call_b"]
    assert audit["add_citation_ok"] == 2 and audit["citation_added"] == 2 and audit["sources_ok"] == 1


def test_finalize_writes_the_audit_and_still_finalizes_when_the_audit_raises(tmp_path: Path, monkeypatch):
    from graph_building import citation_audit

    ids, _graph, tools = _node_with_sources(tmp_path, extra=1)
    _cite(tmp_path, tools, ids[1], "call_a")
    finalized: list[str] = []
    monkeypatch.setattr(runner, "finalize_manifest", lambda run, **kw: finalized.append(kw["status"]))
    monkeypatch.setattr(runner, "_cost_totals", lambda run: ({"prompt": 0, "completion": 0, "total": 0}, None))
    runner._finalize_run_record(tmp_path, "completed")
    rows = [r for r in load_records(standalone_work_dir(tmp_path), EXECUTION_STEP_ID) if r.get("kind") == "citation_audit"]
    assert finalized == ["completed"] and len(rows) == 1 and rows[0]["ok"] is True

    def explode(_run):
        raise RuntimeError("audit broke")

    monkeypatch.setattr(citation_audit, "audit_add_citation_commits", explode)
    runner._finalize_run_record(tmp_path, "stopped")
    assert finalized == ["completed", "stopped"]


def test_the_audit_never_raises_and_says_so(tmp_path: Path, monkeypatch):
    from graph_building import citation_audit

    monkeypatch.setattr(citation_audit, "compute_citation_audit", lambda run: (_ for _ in ()).throw(ValueError("bad store")))
    audit = citation_audit.audit_add_citation_commits(tmp_path)
    assert audit["ok"] is False and "bad store" in audit["error"]


# --- STA-483: a later propose_tree write must not drop add_citation sources ---------------


def _modify(tools: dict, finding: str) -> str:
    return str(
        tools["propose_tree"].invoke(
            {
                "nodes": {
                    "action": "modify",
                    "node_id": NODE,
                    "thoughts": "The worker finding refines the criterion.",
                    "description": "A refined criterion from the section.",
                    "findings": [finding],
                }
            }
        )
    )


def test_sta483_propose_tree_modify_keeps_add_citation_sources(tmp_path: Path):
    from graph_building import citation_audit

    ids, _graph, tools = _node_with_sources(tmp_path, extra=3)
    assert "modified" in _cite(tmp_path, tools, ids[1], "call_a")
    assert "modified" in _cite(tmp_path, tools, ids[2], "call_b")
    assert "(modified)" in _modify(tools, ids[3])
    sources = set(_committed_state(tmp_path)["sources"])
    assert {"book/v9/1", "book/v9/2", "book/v9/3", "book/v9/4"} <= sources
    audit = citation_audit.audit_add_citation_commits(tmp_path)
    assert audit["ok"] is True and audit["sources_ok"] == 2
