"""Builder bug: parallel tool calls must never share a RunState transaction.

Real wiring: the V5 graph-write tools wrapped by ``wrap_graph_writes`` (the same wrapper the
V8 lead gets), called from a thread pool the way langgraph's ToolNode calls them. Only the
findings are made up.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from graph_building.GraphBuilder import GraphBuilder
from graph_building.global_rules import get_global_rule_tools
from graph_building.history_wrap import get_history_graph_tools
from graph_building.lead_worker import wrap_graph_writes
from graph_building.node_history import NodeHistoryLog
from graph_building.run_state import FINDINGS_STORE, NODE_HISTORY_STORE, replace_store, store_payload
from graph_building.tool_schema import apply_v5_tool_contracts
from kb.quote_spans import SectionRecord

BODY = "AAAAQUOTEBODYTOKENBBBB"
QUOTE = "QUOTEBODYTOKEN"
CALLS = 5
ROUNDS = 40
NODE = "zedq_pattern"


def _sid(n: int) -> str:
    return f"book/v9/{n}"


def _span(n: int) -> dict:
    start = BODY.find(QUOTE)
    return {
        "section_id": _sid(n),
        "source_id": "book",
        "source_version": "v9",
        "section": "Short heading",
        "start": start,
        "end": start + len(QUOTE),
        "span_kind": "verbatim",
        "text": QUOTE,
    }


def _lookup(sid: str):
    if not str(sid).startswith("book/v9/"):
        return None
    return SectionRecord(
        section_id=sid, text=BODY, source_id="book", source_version="v9", section="Short heading"
    )


def _seed(tmp_path: Path, count: int) -> list[str]:
    ids = [f"worker-001/f{n}" for n in range(1, count + 1)]
    findings = {
        fid: {
            "id": fid,
            "section_id": _sid(n),
            "statement": "A criterion is stated.",
            "spans": [_span(n)],
            "relation": "",
            "target": "",
            "worker_id": "worker-001",
            "decision": "",
            "decision_target": "",
        }
        for n, fid in enumerate(ids, start=1)
    }
    replace_store(
        tmp_path,
        FINDINGS_STORE,
        {"schema_version": 1, "next_worker": 3, "findings": findings, "sections": {}},
    )
    return ids


def _tools(tmp_path: Path):
    graph = GraphBuilder()
    graph.set_persist_quotes(True)
    graph.set_section_record_lookup(_lookup)
    history = NodeHistoryLog(tmp_path, agent_name="V5")
    tools = wrap_graph_writes(
        get_history_graph_tools(graph, history, tmp_path, include_typed_writes=False)
        + get_global_rule_tools(tmp_path, _lookup),
        tmp_path,
        graph=graph,
        history=history,
    )
    apply_v5_tool_contracts(tools)
    return graph, {item.name: item for item in tools}


def test_five_parallel_add_citation_calls_all_commit(tmp_path: Path):
    ids = _seed(tmp_path, 1 + CALLS * ROUNDS)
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
    errors: list[BaseException] = []
    results: dict[str, str] = {}

    def cite(finding_id: str, start: threading.Barrier) -> None:
        start.wait()
        try:
            results[finding_id] = str(
                tools["add_citation"].invoke({"node_id": NODE, "findings": [finding_id]})
            )
        except BaseException as exc:  # noqa: BLE001 - the pin wants the crash itself
            errors.append(exc)

    for round_no in range(ROUNDS):
        batch = ids[1 + round_no * CALLS : 1 + (round_no + 1) * CALLS]
        start = threading.Barrier(len(batch))
        with ThreadPoolExecutor(max_workers=len(batch)) as pool:
            list(pool.map(lambda fid: cite(fid, start), batch))
    assert not errors, repr(errors[0])
    decisions = store_payload(tmp_path, FINDINGS_STORE)["findings"]
    undecided = [fid for fid in ids if decisions[fid]["decision_target"] != NODE]
    assert not undecided, (undecided[:3], [results.get(fid) for fid in undecided[:3]])
    assert len(graph.G.nodes[NODE]["sources"]) == len(ids)
    payload = store_payload(tmp_path, NODE_HISTORY_STORE)
    added = [
        entry
        for entry in (payload.get("entries") or [])
        if isinstance(entry, dict) and entry.get("type") == "citation_added"
    ]
    assert len(added) == CALLS * ROUNDS
    entry_ids = [str(entry.get("entry_id") or "") for entry in added]
    assert all(entry_ids) and len(set(entry_ids)) == len(entry_ids)


def test_a_second_thread_never_joins_an_open_transaction(tmp_path: Path):
    """Contract 1: a transaction belongs to the thread that opened it.

    ``run_transaction`` is what every graph, history and pending-tree write calls first.
    Called from another thread while a write is open, it must wait for the lock and open its
    own transaction, never hand back the other thread's.
    """
    from graph_building.run_state import RunState, run_transaction

    state = RunState.for_run(tmp_path)
    opened, release, entered = threading.Event(), threading.Event(), threading.Event()
    seen: dict[str, object] = {}

    def owner() -> None:
        with state.write("owner") as tx:
            seen["owner_tx"] = tx
            opened.set()
            seen["joined_while_open"] = entered.wait(0.5)
            release.set()

    def other() -> None:
        opened.wait(5)
        with run_transaction(tmp_path, "other") as tx:
            seen["other_tx"] = tx
            entered.set()

    threads = [threading.Thread(target=owner), threading.Thread(target=other)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert not any(thread.is_alive() for thread in threads)
    assert seen["joined_while_open"] is False
    assert seen["other_tx"] is not seen["owner_tx"]

def test_a_transaction_used_from_another_thread_is_refused(tmp_path: Path):
    """Contract 4: the draft and the touched set refuse every thread but the owner."""
    from graph_building.run_state import RunState

    state = RunState.for_run(tmp_path)
    errors: list[BaseException] = []
    with state.write("owner") as tx:

        def intruder() -> None:
            try:
                tx.replace(FINDINGS_STORE, {"findings": {}})
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        thread = threading.Thread(target=intruder)
        thread.start()
        thread.join(5)
    assert len(errors) == 1 and isinstance(errors[0], RuntimeError)



def test_a_briefing_does_not_see_another_thread_draft(tmp_path: Path):
    """Lock-free readers see only committed graph state (Grok Bot, STA-478).

    Thread A adds a node inside an open transaction and then rolls it back.
    Thread B, during the open transaction, takes a snapshot, reads ``builder.G``,
    and runs the real ``build_briefing``. None of those may see the draft node,
    and after the rollback the node must be absent from the committed graph.
    """
    from graph_building.GraphBuilder import GraphBuilder
    from graph_building.lead_worker import build_briefing
    from graph_building.run_state import RunState
    from kb.quote_spans import SectionRecord

    section = "book/v9/1"
    graph = GraphBuilder()
    graph.set_persist_quotes(False)
    graph.G.add_node("known_node", Name="Known", type="Diagnosis", description="Committed.")
    state = RunState.for_run(tmp_path)
    state.attach_graph(graph)

    def lookup(sid: str):
        if str(sid) != section:
            return None
        return SectionRecord(
            section_id=section,
            text=BODY,
            source_id="book",
            source_version="v9",
            section="Secret",
        )

    opened, release = threading.Event(), threading.Event()
    seen: dict[str, bool] = {}

    def writer() -> None:
        try:
            with state.write("draft") as tx:
                draft = tx.touch_graph()
                draft.add_node(
                    "secret_node", Name="Secret", type="Diagnosis", description="Uncommitted."
                )
                opened.set()
                if not release.wait(5):
                    raise RuntimeError("reader did not finish")
                raise RuntimeError("rollback")
        except RuntimeError as exc:
            if str(exc) not in {"rollback", "reader did not finish"}:
                raise

    def reader() -> None:
        assert opened.wait(5)
        # Do not call state.read() here: it takes state.lock, which the writer holds.
        # The leak is the lock-free builders: graph.G and build_briefing(..., graph=).
        live_g = graph.G
        briefing_live = build_briefing(section, lookup=lookup, graph=graph)
        seen["builder_G"] = bool(live_g is not None and live_g.has_node("secret_node"))
        seen["briefing_live"] = "secret_node" in briefing_live
        seen["known"] = bool(live_g is not None and live_g.has_node("known_node"))
        release.set()

    threads = [threading.Thread(target=writer), threading.Thread(target=reader)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert not any(thread.is_alive() for thread in threads)
    assert seen.get("known") is True
    leaked = {key: value for key, value in seen.items() if key != "known" and value}
    assert not leaked, leaked
    committed = state.read().graph.G
    assert not committed.has_node("secret_node")
    assert not graph.G.has_node("secret_node")
    assert committed.has_node("known_node")
