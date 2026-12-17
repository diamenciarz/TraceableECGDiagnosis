"""KB builder: stop re-sending stale context. Every test drives the real V8 lead loop.

The transport is scripted (no model is called): it returns the tool calls the script
names, reports the usage the script names, and records every outgoing request.
"""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path
from typing import Any

from graph_building.kb_checks import flag_id
from graph_building.paths import BUILTIN_SOURCE_ID, TOOL_ARGS_FILENAME
from graph_building.quote_spans import lookup_from_documents
from tests.graph_building.kb_lead_harness import (
    Lead,
    Turn,
    assistant_calls,
    builder,
    call_id,
    patients,
    tool_results,
)

HIGH = 230_000
SECTION = "book/v9/1"
SECTION_TEXT = "The window is 48 hours and the quote body is QUOTEBODYTOKEN."


def _args_json(args: Any) -> str:
    return json.dumps(args, ensure_ascii=False)


def _rule_graph():
    graph = builder()
    patients(graph)
    created = graph.define_rule_node("rule_x", "a or b", "A rule.", [BUILTIN_SOURCE_ID], Name="Rule X")
    assert "defined successfully" in str(created), created
    graph.G.nodes["rule_x"]["sources"] = [SECTION]
    return graph


def _long_modify(tag: str) -> dict[str, Any]:
    return {
        "thoughts": f"Rewrite the rule text {tag}, with an accent: é.",
        "nodes": {
            "node_id": "rule_x",
            "action": "modify",
            "description": ("Long working text for the rule, kept as one sentence. " * 8) + tag,
        },
    }


def _long_details() -> dict[str, Any]:
    return {"node_ids": [f"node_that_does_not_exist_{n:02d}" for n in range(12)]}


def _without_tail(body: dict[str, Any]) -> list[str]:
    """Serialised messages without the dynamic state panel and without cache markers."""
    messages = body["messages"]
    assert messages[-1]["role"] == "user" and messages[-1]["content"].startswith("Context")

    def clean(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items() if k not in {"cache_control", "prompt_cache_breakpoint"}}
        if isinstance(value, list):
            return [clean(v) for v in value]
        return value

    def flat(message: dict[str, Any]) -> dict[str, Any]:
        message = clean(message)
        content = message.get("content")
        if isinstance(content, list) and all(isinstance(b, dict) and set(b) <= {"type", "text"} for b in content):
            message["content"] = "".join(b.get("text", "") for b in content)
        return message

    return [json.dumps(flat(m), ensure_ascii=False) for m in messages[:-1]]


def _cut_chars(arguments: str) -> int:
    match = re.search(r"cut from (\d+) characters", arguments)
    assert match, arguments
    return int(match.group(1))


# --- Fix 1: shortened arguments, append-only between clears ----------------------------


def test_lead_turn_sequence_shortens_args_and_reads_them_back_identical(tmp_path: Path):
    graph = _rule_graph()
    sent: dict[str, dict[str, Any]] = {}

    def script(i: int, bodies: list[dict[str, Any]]) -> Turn:
        if i == 0:
            sent[call_id(0)] = _long_details()
            return Turn([("get_node_details", sent[call_id(0)])])
        if i == 1:
            sent[call_id(1)] = _long_modify("one")
            return Turn([("propose_tree", sent[call_id(1)])])
        if i == 2:
            sent[call_id(2)] = {"note": "Remember the é, a \u2028 b \u2029 c \u0085 d and the long note. " * 10, "category": "general"}
            return Turn([("write_memory", sent[call_id(2)])])
        if i == 3:
            return Turn([("get_graph_summary", {})])
        if i == 4:
            return Turn([("get_graph_summary", {})], prompt_tokens=HIGH)
        if i == 5:
            return Turn([("read_tool_args", {"call_id": cid}) for cid in sent])
        return Turn([])

    lead = Lead(tmp_path, graph, script, keep_pairs=2)
    lead.run()
    assert len(lead.bodies) == 7
    assert tool_results(lead.bodies[2])[call_id(1)].startswith("Wrote"), tool_results(lead.bodies[2])
    before = assistant_calls(lead.bodies[4])
    after = assistant_calls(lead.bodies[5])
    for cid, args in sent.items():
        assert json.loads(before[cid]["arguments"]) == args
        stub = json.loads(after[cid]["arguments"])
        assert list(stub) == ["args_cut"], stub
        assert cid in stub["args_cut"]
        assert _cut_chars(after[cid]["arguments"]) == len(_args_json(args))
    # The recent pairs are untouched.
    assert after[call_id(3)]["arguments"] == before[call_id(3)]["arguments"]
    assert json.loads(after[call_id(4)]["arguments"]) == {}
    # read_tool_args returns each original byte for byte.
    results = tool_results(lead.bodies[6])
    for position, cid in enumerate(sent):
        assert results[call_id(5, position)] == _args_json(sent[cid])
    stored = (tmp_path / TOOL_ARGS_FILENAME).read_text(encoding="utf-8").split("\n")
    assert [json.loads(line)["call_id"] for line in stored if line] == list(sent)


def test_archive_keeps_unicode_line_separators_inside_one_row(tmp_path: Path):
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    from graph_building.tool_args import ToolArgsArchive, shorten_old_call_args

    archive = ToolArgsArchive(tmp_path)
    text = "line \u2028 para \u2029 next \u0085 end, long enough to be cut " * 4

    def turn(i: int, body: str) -> list:
        call = {"id": f"c{i}", "name": "get_node_details", "args": {"node_ids": [body] * 5}}
        return [AIMessage(content="", tool_calls=[call]), ToolMessage(content="ok", tool_call_id=f"c{i}", name="get_node_details")]

    messages = [HumanMessage(content="go")] + turn(1, text) + turn(2, "plain" * 20) + turn(3, "plain" * 20)
    shorten_old_call_args(messages, keep_pairs=1, archive=archive)
    assert archive.read("c1") == json.dumps({"node_ids": [text] * 5}, ensure_ascii=False)
    assert archive.read("c2") is not None
    # A later clear still works after such a row is stored.
    more = messages + turn(4, "plain" * 20) + turn(5, "plain" * 20)
    _out, cut = shorten_old_call_args(more, keep_pairs=1, archive=archive)
    assert "c3" in cut
    assert archive.read("c3") is not None


def test_lead_non_clear_turns_send_a_byte_identical_prefix(tmp_path: Path):
    graph = _rule_graph()

    def script(i: int, bodies: list[dict[str, Any]]) -> Turn:
        if i == 0:
            return Turn([("propose_tree", _long_modify("first"))])
        if i == 1:
            return Turn([("get_node_details", _long_details())])
        if i == 2:
            return Turn([("get_graph_summary", {})])
        if i == 3:
            return Turn([("get_graph_summary", {})], prompt_tokens=HIGH)
        if i == 4:
            return Turn([("get_graph_summary", {})])
        return Turn([])

    lead = Lead(tmp_path, graph, script, keep_pairs=2)
    lead.run()
    assert len(lead.bodies) == 6
    assert tool_results(lead.bodies[1])[call_id(0)].startswith("Wrote")
    heads = [_without_tail(body) for body in lead.bodies]
    # Requests 1, 2, 3 are non-clear turns, including the turn after the committed propose_tree.
    for k in (0, 1, 2):
        assert heads[k + 1][: len(heads[k])] == heads[k], f"request {k + 1} rewrote history"
    # The clear turn is allowed to differ: the stubs appear in it.
    assert any("args_cut" in c["arguments"] for c in assistant_calls(lead.bodies[4]).values())
    assert heads[4][: len(heads[3])] != heads[3]
    assert all("args_cut" not in c["arguments"] for c in assistant_calls(lead.bodies[3]).values())


# --- Fix 2: paged, ordered audit hints -------------------------------------------------


def _quote(text: str) -> dict[str, Any]:
    start = SECTION_TEXT.index(text)
    return {
        "text": text,
        "source_id": "book",
        "source_version": "v9",
        "section_id": SECTION,
        "section": "Window",
        "start": start,
        "end": start + len(text),
        "span_kind": "verbatim",
    }


def _lookup(section_id: str):
    if section_id == SECTION:
        return {"text": SECTION_TEXT, "section_id": section_id, "source_id": "book", "source_version": "v9"}
    return None


def _record_quote(history, node: str, text: str) -> None:
    quote = _quote(text)
    history.record_entry(
        {
            "type": "citation_added",
            "tool": "add_citation",
            "node": node,
            "quotes": [quote],
            "source_versions": [{"source_id": "book", "version": "v9"}],
        },
        [
            {
                "op": "edited",
                "target": "node",
                "node": node,
                "tool": "add_citation",
                "thoughts": "Cite the window.",
                "quotes": [quote],
                "sources": [SECTION],
            }
        ],
    )


def _hint_graph(tmp_path: Path, quoted: int):
    from graph_building.node_history import NodeHistoryLog

    graph = builder()
    patients(graph)
    for name in ("window_rule_a", "window_rule_b"):
        created = graph.define_rule_node(name, "a or b", "within 48 hours", [BUILTIN_SOURCE_ID], Name=name)
        assert "defined successfully" in str(created), created
    for name in ("unquoted_a", "unquoted_b"):
        graph.G.add_node(
            name, type="Patient", datatype="number", description="stated 7 days", formula="",
            sources=[SECTION], Name=name,
        )
    history = NodeHistoryLog(tmp_path, agent_name="V8")
    history.bind_sections(_lookup)
    for n in range(quoted):
        # a number in the description and no quote: one no_quote_spans hint each
        name = f"unquoted_{n:03d}"
        graph.G.add_node(
            name, type="Patient", datatype="number", description="stated 48 hours", formula="",
            sources=[SECTION], Name=name,
        )
    return graph, history


def _expected_hints(graph, tmp_path: Path) -> list[dict[str, Any]]:
    from graph_building.kb_checks import collect_check_rows

    return collect_check_rows(graph, tmp_path)[1]


def _walk_script(pages: list[dict[str, Any]], first_offsets: list[int] | None = None):
    """Page through audit_hints by following next_offset; ``first_offsets`` are asked first."""
    asked: list[int] = list(first_offsets or [])

    def script(i: int, bodies: list[dict[str, Any]]) -> Turn:
        if i > 0:
            pages.append(json.loads(tool_results(bodies[-1])[call_id(i - 1)]))
        if asked:
            return Turn([("audit_hints", {"offset": asked.pop(0)})])
        if i == 0:
            return Turn([("audit_hints", {})])
        if pages[-1]["next_offset"] is not None:
            return Turn([("audit_hints", {"offset": pages[-1]["next_offset"]})])
        return Turn([])

    return script


def test_lead_pages_audit_hints_and_reaches_every_hint_exactly_once(tmp_path: Path):
    graph, history = _hint_graph(tmp_path, quoted=270)
    expected = _expected_hints(graph, tmp_path)
    assert len(expected) > 250
    pages: list[dict[str, Any]] = []
    Lead(tmp_path, graph, _walk_script(pages), use_history=history).run()
    assert len(pages) >= 3
    assert pages[0]["offset"] == 0
    seen: list[dict[str, Any]] = []
    for page in pages:
        assert page["total"] == len(expected)
        assert page["count"] == len(page["hints"])
        assert sum(page["by_check"].values()) == len(expected)
        if page["next_offset"] is not None:
            assert page["next_offset"] == page["offset"] + page["count"]
            assert page["next"] == f"Call audit_hints with offset={page['next_offset']} for the next page."
            assert sum(page["remaining_by_check"].values()) == len(expected) - page["next_offset"]
        else:
            assert page["remaining_by_check"] == {}
            assert "next" not in page
        seen.extend(page["hints"])
    key = lambda row: json.dumps(row, sort_keys=True)  # noqa: E731
    assert sorted(map(key, seen)) == sorted(map(key, expected))
    assert len({key(row) for row in seen}) == len(seen)
    # Asking for a later page first returns the same pages: paging is a pure function of the offset.
    again: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as other:
        graph2, history2 = _hint_graph(Path(other), quoted=270)
        Lead(Path(other), graph2, _walk_script(again, first_offsets=[200, 100]), use_history=history2).run()
    by_offset = {page["offset"]: page for page in pages}
    for page in again[:2]:
        assert page == by_offset[page["offset"]]


def test_lead_audit_hints_are_ordered_and_quoted_number_omitted_is_gone(tmp_path: Path):
    from graph_building.tool_descriptions import AUDIT_HINTS

    graph, history = _hint_graph(tmp_path, quoted=130)
    expected = _expected_hints(graph, tmp_path)
    assert {r["check"] for r in expected} == {"no_quote_spans", "criteria_windows"}
    no_spans = sum(1 for r in expected if r["check"] == "no_quote_spans")
    assert no_spans == 132 and sum(1 for r in expected if r["check"] == "criteria_windows") == 2
    pages: list[dict[str, Any]] = []
    lead = Lead(tmp_path, graph, _walk_script(pages), use_history=history)
    lead.run()
    first = pages[0]
    checks = [r["check"] for r in first["hints"]]
    assert checks == sorted(checks, key=["no_quote_spans", "criteria_windows"].index)
    assert first["by_check"] == {"no_quote_spans": no_spans, "criteria_windows": 2}
    assert first["remaining_by_check"] == {"no_quote_spans": no_spans - 100, "criteria_windows": 2}
    description = next(t for t in lead.bodies[0]["tools"] if t["function"]["name"] == "audit_hints")["function"][
        "description"
    ]
    assert "quoted_number_omitted" not in description
    assert AUDIT_HINTS in description


# --- Fix 3: read_ledger at the clear ---------------------------------------------------

LEDGER_IDS = ["book/v9/1", "book/v9/2", "book/v9/3"]


def _ledger_documents() -> list[dict[str, Any]]:
    return [
        {
            "source_id": sid,
            "text": f"Section {sid} states the window is 48 hours.",
            "file_name": "book",
            "version": "v9",
            "source_version": "v9",
        }
        for sid in LEDGER_IDS
    ]


def test_lead_read_ledger_after_clear_equals_load_ledger(tmp_path: Path):
    from agent_harness.context_clear import DYNAMIC_TAIL_IDS
    from graph_building.section_ledger import load_ledger, read_entry, render_ledger_view, start_section

    graph = builder()
    s1, s2, _s3 = LEDGER_IDS
    q = "What window does it state?"
    holder: dict[str, Any] = {}

    def script(i: int, bodies: list[dict[str, Any]]) -> Turn:
        lookup = holder["lookup"]
        # ask_sections starts sections in a real run; the scripted world starts them, and the
        # lead changes the ledger with fail_sections.
        if i == 0:
            return Turn([("read_ledger", {})])
        if i == 1:
            assert not start_section(tmp_path, s1, [q], lookup).startswith("Error")
            return Turn([("read_ledger", {"section_id": s1})])
        if i == 2:
            assert not start_section(tmp_path, s2, [q], lookup).startswith("Error")
            return Turn([("read_ledger", {"section_id": s2})])
        if i == 3:
            return Turn([("fail_sections", {"items": [{"section_id": s1, "reason": "A caption only."}]})])
        if i == 4:
            return Turn([("read_ledger", {})])
        if i == 5:
            return Turn([("get_graph_summary", {})], prompt_tokens=HIGH)
        if i == 6:
            return Turn([("read_ledger", {})] + [("read_ledger", {"section_id": sid}) for sid in LEDGER_IDS])
        return Turn([])

    lead = Lead(tmp_path, graph, script, documents=_ledger_documents(), keep_pairs=1)
    holder["lookup"] = lookup_from_documents(lead.documents)
    lead.run()
    assert len(lead.bodies) == 8
    pre, clear, post = lead.bodies[5], lead.bodies[6], lead.bodies[7]
    newest = call_id(4)
    for cid in (call_id(0), call_id(1), call_id(2)):
        assert not tool_results(pre)[cid].startswith("Cleared")
        assert tool_results(clear)[cid].startswith("Cleared read_ledger"), tool_results(clear)[cid]
    assert tool_results(clear)[call_id(1)].endswith(f"{s1}.")
    assert "failed" in tool_results(pre)[newest]
    # The newest read is byte-identical to what it was before the clear.
    assert tool_results(pre)[newest] == tool_results(clear)[newest]
    # Nothing was injected: the clear turn holds the same message ids plus the dynamic tail only.
    incoming, outgoing = lead.edits[6]
    assert [m for m in outgoing if m not in DYNAMIC_TAIL_IDS] == [m for m in incoming if m not in DYNAMIC_TAIL_IDS]
    # After the clear, every read equals the live ledger, which moved on since the old reads.
    assert load_ledger(tmp_path)["sections"][s1]["status"] == "failed"
    results = tool_results(post)
    assert results[call_id(6, 0)] == render_ledger_view(tmp_path)
    for position, sid in enumerate(LEDGER_IDS, start=1):
        assert results[call_id(6, position)] == read_entry(tmp_path, sid, holder["lookup"])
    assert results[call_id(6, 1)] != tool_results(clear)[call_id(1)]


# --- Fix 4: dismissed flags ------------------------------------------------------------


def _seed_finding(run_path: Path) -> str:
    """One stored finding whose quote is "48 hours" in the section, as ask_sections would keep it."""
    from graph_building.run_state import FINDINGS_STORE, replace_store

    fid = "worker-001/f1"
    row = {
        "id": fid,
        "section_id": SECTION,
        "statement": "The window is 48 hours.",
        "spans": [_quote("48 hours")],
        "relation": "",
        "target": "",
        "worker_id": "worker-001",
        "decision": "",
        "decision_target": "",
    }
    replace_store(
        run_path, FINDINGS_STORE, {"schema_version": 1, "next_worker": 2, "findings": {fid: row}, "sections": {}}
    )
    return fid


def _section_lookup_for_graph(graph) -> None:
    graph.set_section_record_lookup(
        lambda sid: {"text": SECTION_TEXT, "source_id": "book", "source_version": "v9", "section": "Window"}
        if sid == SECTION
        else None
    )


def _number_graph(tmp_path: Path):
    from graph_building.node_history import NodeHistoryLog

    graph = builder()
    patients(graph)
    _section_lookup_for_graph(graph)
    graph.G.add_node(
        "hours_48", type="Patient", datatype="number", description="within 99 hours", formula="",
        sources=[SECTION], Name="Hours",
    )
    graph.G.add_edge("a", "hours_48", relationship="derived_from")
    history = NodeHistoryLog(tmp_path, agent_name="V8")
    history.bind_sections(_lookup)
    _record_quote(history, "hours_48", "48 hours")
    return graph, history


def _flags(result: str) -> dict[str, Any]:
    return json.loads(result)


def test_lead_editing_a_node_reopens_a_dismissed_flag(tmp_path: Path):
    graph, history = _number_graph(tmp_path)
    fid = flag_id("number_provenance", "hours_48", "99 hours_48")
    dismiss = {"items": [{"flag_id": fid, "outcome": "false_flag", "reason": "99 is the cut-off."}]}

    def script(i: int, bodies: list[dict[str, Any]]) -> Turn:
        plan = [
            ("validate_graph", {}),
            ("resolve_flags", dismiss),
            ("validate_graph", {}),
            ("validate_graph", {"show_dismissed": True}),
            ("save_graph", {}),
            (
                "propose_tree",
                {
                    "thoughts": "Reword the description. The number stays.",
                    "nodes": {
                        "node_id": "hours_48",
                        "action": "modify",
                        "description": "within 99 hours of onset",
                        "findings": ["worker-001/f1"],
                    },
                },
            ),
            ("validate_graph", {}),
            ("save_graph", {}),
            ("resolve_flags", dismiss),
            ("validate_graph", {}),
        ]
        return Turn([plan[i]]) if i < len(plan) else Turn([])

    lead = Lead(tmp_path, graph, script, use_history=history, documents=[])
    _seed_finding(tmp_path)
    lead.run()
    results = tool_results(lead.bodies[-1])
    first = _flags(results[call_id(0)])
    assert [row["flag_id"] for row in first["flags"]] == [fid]
    assert first["hidden_dismissed"] == 0
    assert _flags(results[call_id(1)])["results"][0]["ok"] is True
    hidden = _flags(results[call_id(2)])
    assert hidden["flags"] == [] and hidden["hidden_dismissed"] == 1
    shown = _flags(results[call_id(3)])
    assert [row["flag_id"] for row in shown["flags"]] == [fid]
    assert shown["flags"][0]["outcome"] == "false_flag" and shown["flags"][0]["reason"] == "99 is the cut-off."
    assert results[call_id(4)].startswith("Final graph saved"), results[call_id(4)]
    assert results[call_id(5)].startswith("Wrote"), results[call_id(5)]
    assert graph.G.nodes["hours_48"]["description"] == "within 99 hours of onset"
    reopened = _flags(results[call_id(6)])
    assert [row["flag_id"] for row in reopened["flags"]] == [fid]
    assert reopened["hidden_dismissed"] == 0
    assert results[call_id(7)].startswith("Error:") and fid in results[call_id(7)]
    assert _flags(results[call_id(8)])["results"][0]["ok"] is True
    assert _flags(results[call_id(9)])["hidden_dismissed"] == 1


def test_lead_quote_change_reopens_a_dismissed_number_provenance_flag(tmp_path: Path):
    from graph_building.kb_checks import _history, check_inputs_hash, live_quote_spans
    from graph_building.sources import coerce_sources

    graph, history = _number_graph(tmp_path)
    fid = flag_id("number_provenance", "hours_48", "99 hours_48")
    dismiss = {"items": [{"flag_id": fid, "outcome": "false_flag", "reason": "99 is the cut-off."}]}
    seen: dict[str, Any] = {}

    def snapshot() -> tuple[str, list[dict[str, Any]], str]:
        events, entries = _history(tmp_path)
        node = json.dumps(dict(graph.G.nodes["hours_48"]), sort_keys=True, default=str)
        sources = coerce_sources(graph.G.nodes["hours_48"]["sources"])
        return node, live_quote_spans("hours_48", events, entries, sources), check_inputs_hash(graph, tmp_path, "hours_48")

    def script(i: int, bodies: list[dict[str, Any]]) -> Turn:
        if i == 0:
            return Turn([("validate_graph", {})])
        if i == 1:
            return Turn([("resolve_flags", dismiss)])
        if i == 2:
            seen["before"] = snapshot()
            return Turn([("validate_graph", {})])
        if i == 3:
            # A new quote is recorded through the history path; the node itself is untouched.
            _record_quote(history, "hours_48", "window is 48 hours")
            seen["after"] = snapshot()
            return Turn([("validate_graph", {})])
        return Turn([])

    lead = Lead(tmp_path, graph, script, use_history=history)
    lead.run()
    assert seen["before"][0] == seen["after"][0]  # node attributes byte-identical
    assert seen["before"][1] != seen["after"][1]  # live spans changed
    assert seen["before"][2] != seen["after"][2]
    results = tool_results(lead.bodies[-1])
    assert _flags(results[call_id(2)])["hidden_dismissed"] == 1
    reopened = _flags(results[call_id(3)])
    assert [row["flag_id"] for row in reopened["flags"]] == [fid]
    assert reopened["hidden_dismissed"] == 0


def test_lead_run_20261201_160701_fl_c93d072f87_closes_after_rule_prior_or_silent_mi(tmp_path: Path):
    graph = builder()
    patients(graph)
    _section_lookup_for_graph(graph)
    graph.G.add_node(
        "prior_or_silent_mi", type="Diagnosis", description="Prior or silent MI", formula="",
        sources=[SECTION], Name="Prior Or Silent MI",
    )
    fid = "fl-c93d072f87"
    assert fid == flag_id(
        "hygiene",
        "prior_or_silent_mi",
        "No Rule results_in this Diagnosis. Attach a Rule when the cited sections support one. "
        "Leaving it without a Rule is allowed.",
    )

    def item(outcome: str) -> dict[str, Any]:
        return {"items": [{"flag_id": fid, "outcome": outcome, "reason": "Rule added."}]}

    rule = {
        "thoughts": "The section states a rule for prior or silent MI.",
        "nodes": {
            "action": "add",
            "type": "Rule",
            "node_id": "rule_prior_or_silent_mi",
            "Name": "Rule Prior Or Silent MI",
            "formula": "a or b",
            "description": "Rule for prior or silent MI",
            "findings": ["worker-001/f1"],
            "outgoing": [{"to": "prior_or_silent_mi", "relationship": "results_in"}],
        },
    }
    plan = [
        ("validate_graph", {}),
        ("resolve_flags", item("fixed")),
        ("resolve_flags", item("overruled")),
        ("propose_tree", rule),
        ("resolve_flags", item("fixed")),
        ("validate_graph", {}),
    ]

    def script(i: int, bodies: list[dict[str, Any]]) -> Turn:
        return Turn([plan[i]]) if i < len(plan) else Turn([])

    lead = Lead(tmp_path, graph, script)
    _seed_finding(tmp_path)
    lead.run()
    results = tool_results(lead.bodies[-1])
    assert fid in [row["flag_id"] for row in _flags(results[call_id(0)])["flags"]]
    refused = _flags(results[call_id(1)])["results"][0]
    assert refused["ok"] is False and refused["error"] == f"{fid} still fires after fixed"
    overruled = _flags(results[call_id(2)])["results"][0]
    assert overruled["error"] == "hygiene does not accept outcome overruled"
    assert results[call_id(3)].startswith("Wrote"), results[call_id(3)]
    assert graph.G.has_edge("rule_prior_or_silent_mi", "prior_or_silent_mi")
    assert _flags(results[call_id(4)])["results"][0] == {"flag_id": fid, "ok": True, "outcome": "fixed"}
    assert fid not in results[call_id(5)]
