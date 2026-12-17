"""Case B / B4: read_findings points at findings that are still in the live conversation.

Real V8 lead loop (real tools, real context middleware, real findings store); only the HTTP
transport is scripted. Findings text is made-up; no source text is read.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from graph_building.finding_pointers import findings_in_context, point_in_context_findings
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from tests.graph_building.kb_lead_harness import Lead, Turn, builder, call_id, tool_results
from tests.graph_building.test_lead_worker import SID, _seed_findings, _span

IDS = ["worker-001/f1", "worker-001/f2", "worker-001/f3"]


def _seed(tmp_path: Path) -> None:
    _seed_findings(
        tmp_path,
        [
            {"id": fid, "section_id": SID, "statement": f"Finding {n} states a criterion.", "spans": [_span()]}
            for n, fid in enumerate(IDS, start=1)
        ],
    )


def _rows(results: dict[str, str], turn: int) -> list[dict[str, Any]]:
    return json.loads(results[call_id(turn)])["findings"]


def test_second_read_findings_returns_pointers_for_ids_already_in_context(tmp_path: Path):
    _seed(tmp_path)
    plan = [
        ("read_findings", {"ids": IDS[:2]}),
        ("read_findings", {"ids": IDS}),
        ("read_findings", {"ids": IDS[:1]}),
    ]
    lead = Lead(tmp_path, builder(), lambda i, bodies: Turn([plan[i]]) if i < len(plan) else Turn([]))
    lead.run()
    results = tool_results(lead.bodies[-1])
    first, second, third = _rows(results, 0), _rows(results, 1), _rows(results, 2)
    assert [row["id"] for row in first] == IDS[:2]
    assert all("statement" in row for row in first)  # the first delivery is the full text
    assert [row["id"] for row in second] == IDS
    assert second[0] == {"id": IDS[0], "pointer": f"already in context at turn 1 (call {call_id(0)})"}
    assert second[1] == {"id": IDS[1], "pointer": f"already in context at turn 1 (call {call_id(0)})"}
    assert "statement" in second[2] and "pointer" not in second[2]  # f3 was never delivered
    assert third == [{"id": IDS[0], "pointer": f"already in context at turn 1 (call {call_id(0)})"}]


def test_a_finding_that_changed_since_is_sent_in_full(tmp_path: Path):
    _seed(tmp_path)
    plan = [
        ("read_findings", {"ids": IDS[:1]}),
        ("decide_finding", {"finding_id": IDS[0], "decision": "rejected", "reason": "A label list, not a criterion."}),
        ("read_findings", {"ids": IDS[:1]}),
    ]
    lead = Lead(tmp_path, builder(), lambda i, bodies: Turn([plan[i]]) if i < len(plan) else Turn([]))
    lead.run()
    results = tool_results(lead.bodies[-1])
    again = _rows(results, 2)
    # The statement is unchanged and still live: a pointer plus only what changed since.
    assert again == [
        {
            "id": IDS[0],
            "pointer": f"already in context at turn 1 (call {call_id(0)})",
            "decision": "rejected",
            "decision_reason": "A label list, not a criterion.",
        }
    ]


def test_a_cleared_result_is_not_a_pointer_target():
    full = json.dumps({"findings": [{"id": "w/f1", "statement": "S", "relation": "", "target": ""}]})
    stub = "Cleared read_findings result: " + full[:20]
    live = [
        HumanMessage(content="go"),
        AIMessage(content="", tool_calls=[{"name": "read_findings", "args": {}, "id": "c1"}]),
        ToolMessage(content=stub, name="read_findings", tool_call_id="c1"),
        AIMessage(content="", tool_calls=[{"name": "read_findings", "args": {}, "id": "c2"}]),
    ]
    assert findings_in_context(live) == {}
    kept = list(live)
    kept[2] = ToolMessage(content=full, name="read_findings", tool_call_id="c1")
    held = findings_in_context(kept)
    assert list(held) == ["w/f1"] and held["w/f1"][:2] == ("c1", 1)

    class Request:
        tool_call = {"name": "read_findings", "id": "c2"}
        state = {"messages": kept}

    second = json.dumps(
        {
            "findings": [
                {"id": "w/f1", "statement": "S", "relation": "", "target": ""},
                {"id": "w/f2", "statement": "T", "relation": "", "target": ""},
            ]
        }
    )
    again = ToolMessage(content=second, name="read_findings", tool_call_id="c2")
    pointed = point_in_context_findings(Request(), again)
    assert json.loads(pointed.content)["findings"] == [
        {"id": "w/f1", "pointer": "already in context at turn 1 (call c1)"},
        {"id": "w/f2", "statement": "T", "relation": "", "target": ""},
    ]
    # a byte-identical repeat is left to the harness's whole-result pointer
    same = ToolMessage(content=full, name="read_findings", tool_call_id="c2")
    assert point_in_context_findings(Request(), same) is same
    Request.state = {"messages": live}
    assert point_in_context_findings(Request(), again).content == second  # after a clear: full text
