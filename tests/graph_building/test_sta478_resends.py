"""STA-478 section 2: read_findings no longer resends overlap lists or unchanged rows.

* AC8: unit cases on ``finding_pointers`` (the baseline is the full row overlaid with live deltas).
* D1: overlap fields only on undecided rows, through the real ``read_findings``.
* AC7: replay of build 1 (run_20261202_195023) through the real ``read_findings`` and the real
  ``point_in_context_findings`` hook. The fixture is verbatim run output and has no findings store
  and no graph, so the store is seeded with the decision fields the run recorded and the
  overlap lists are fed from the recording through the same ``_finding_view`` code path.
* AC9: the real V5, V7 and V8 ``main_agent.txt`` first-turn wording.
"""

from __future__ import annotations

import ast
import gzip
import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent_harness.duplicate_results import POINTER_PREFIX, is_pointer, point_duplicate, pointer_target
from graph_building import lead_worker
from graph_building.finding_pointers import finding_rows_in, findings_in_context, point_in_context_findings
from graph_building.lead_worker import decide_findings, read_findings
from graph_building.run_state import FINDINGS_STORE, get_run_state, replace_store
from tests.graph_building.test_sta207_content_overlap import UD_QUOTE, UD_SID, _threshold_graph, _ud_lookup

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "build1_resend" / "replay.json.gz"
AGENTS = ROOT / "data" / "graph_building" / "agents"
RECORDED_READ_FINDINGS_CHARS = 202_813
NODES_A = [{"node_id": "node_a", "type": "Rule", "reason": "same cut-off"}]
NODES_AB = NODES_A + [{"node_id": "node_b", "type": "Diagnosis", "reason": "same title"}]


def _row(fid: str = "w/f1", statement: str = "S", **extra: Any) -> dict[str, Any]:
    row = {"id": fid, "statement": statement, "relation": "", "target": "", "decision": "undecided", "decision_target": ""}
    row.update(extra)
    return row


class _Request:
    tool_call = {"name": "read_findings", "id": "now"}

    def __init__(self, messages: list):
        self.state = {"messages": messages}


def _conversation(*steps: tuple[str, Any]) -> list:
    """steps: (call id, rows | raw text | None for a filler turn). One assistant turn each."""
    messages: list = [HumanMessage(content="go")]
    for call_id, body in steps:
        messages.append(
            AIMessage(content="", tool_calls=[{"name": "read_findings", "args": {}, "id": call_id}] if body is not None else [])
        )
        if body is None:
            continue
        text = body if isinstance(body, str) else json.dumps({"findings": body})
        messages.append(ToolMessage(content=text, name="read_findings", tool_call_id=call_id))
    messages.append(AIMessage(content="", tool_calls=[{"name": "read_findings", "args": {}, "id": "now"}]))
    return messages


def _hook(messages: list, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # A filler row keeps the body from being a byte-identical repeat (the harness answers those).
    body = json.dumps({"findings": [*rows, _row("w/zz", "filler")]})
    result = ToolMessage(content=body, name="read_findings", tool_call_id="now")
    return json.loads(point_in_context_findings(_Request(messages), result).content)["findings"][: len(rows)]


def _pointer(fid: str = "w/f1", call: str = "c1", turn: int = 1, **delta: Any) -> dict[str, Any]:
    return {"id": fid, "pointer": f"already in context at turn {turn} (call {call})", **delta}


def test_unchanged_row_is_a_bare_pointer():
    live = _conversation(("c1", [_row()]))
    assert _hook(live, [_row()]) == [_pointer()]


def test_a_changed_decision_is_a_pointer_with_the_decision_fields_only():
    live = _conversation(("c1", [_row()]))
    now = _row(decision="rejected", decision_reason="A label list.")
    assert _hook(live, [now]) == [_pointer(decision="rejected", decision_reason="A label list.")]


def test_undecided_with_other_covering_nodes_carries_the_new_overlap_list():
    live = _conversation(("c1", [_row(existing_nodes=NODES_A, merge_first="add these sources to node node_a")]))
    now = _row(existing_nodes=NODES_AB, merge_first="add these sources to node node_a")
    assert _hook(live, [now]) == [
        _pointer(existing_nodes=NODES_AB, merge_first="add these sources to node node_a")
    ]
    same_ids = _row(existing_nodes=[{**NODES_A[0], "reason": "reworded"}], merge_first="add these sources to node node_a")
    assert _hook(live, [same_ids]) == [_pointer()]  # same node ids: nothing the model needs again


def test_a_changed_statement_is_the_full_row():
    live = _conversation(("c1", [_row()]))
    assert _hook(live, [_row(statement="T")]) == [_row(statement="T")]


def test_a_cleared_copy_is_the_full_row():
    live = _conversation(("c1", "Cleared read_findings result: " + json.dumps({"findings": [_row()]})[:30]))
    assert _hook(live, [_row()]) == [_row()]


def test_overlap_change_alone_on_a_decided_row_is_a_bare_pointer():
    first = _row(decision="rejected", decision_reason="no", existing_nodes=NODES_A)
    live = _conversation(("c1", [first]))
    now = _row(decision="rejected", decision_reason="no", existing_nodes=NODES_AB)
    assert _hook(live, [now]) == [_pointer()]


def test_full_row_at_turn_1_delta_at_turn_5_unchanged_at_turn_9_is_a_bare_pointer():
    live = _conversation(
        ("c1", [_row()]),  # turn 1: the full row
        ("f2", None),
        ("f3", None),
        ("f4", None),
        ("c5", _hook_body_for_turn_5()),  # turn 5: a pointer + decision delta
        ("f6", None),
        ("f7", None),
        ("f8", None),
    )
    held = findings_in_context(live)
    assert held["w/f1"][:2] == ("c1", 1)
    assert held["w/f1"][2]["decision"] == "rejected"  # the baseline is the overlaid row
    # turn 9: the same rejection again. Against the first full row alone this would be a delta.
    assert _hook(live, [_row(decision="rejected", decision_reason="A label list.")]) == [_pointer()]
    # and a real change after the delta is a delta against the overlaid baseline
    assert _hook(live, [_row(decision="merged_into", decision_target="n")]) == [
        _pointer(decision="merged_into", decision_target="n", decision_reason="")
    ]


def _hook_body_for_turn_5() -> list[dict[str, Any]]:
    return [_pointer(call="c1", turn=1, decision="rejected", decision_reason="A label list.")]


def test_a_cleared_delta_row_drops_its_overlay():
    live = _conversation(
        ("c1", [_row()]),
        ("c2", "Cleared read_findings result: " + json.dumps({"findings": _hook_body_for_turn_5()})[:30]),
    )
    held = findings_in_context(live)
    assert held["w/f1"][2]["decision"] == "undecided"  # the stubbed delta no longer overlays
    assert _hook(live, [_row()]) == [_pointer()]
    assert _hook(live, [_row(decision="rejected", decision_reason="A label list.")]) == [
        _pointer(decision="rejected", decision_reason="A label list.")
    ]


def test_a_delta_whose_full_copy_was_cleared_is_not_in_context():
    live = _conversation(
        ("c1", "Cleared read_findings result: " + json.dumps({"findings": [_row()]})[:30]),
        ("c2", _hook_body_for_turn_5()),
    )
    assert findings_in_context(live) == {}
    assert _hook(live, [_row()]) == [_row()]


# --- D1 through the real read_findings -----------------------------------------------------


def _seed_overlapping(tmp_path: Path) -> str:
    fid = "worker-001/f1"
    replace_store(
        tmp_path,
        FINDINGS_STORE,
        {
            "schema_version": 1,
            "next_worker": 2,
            "findings": {
                fid: {
                    "id": fid,
                    "section_id": UD_SID,
                    "statement": UD_QUOTE,
                    "spans": [],
                    "relation": "",
                    "target": "",
                    "worker_id": "worker-001",
                    "decision": "",
                    "decision_target": "",
                    "overlap_flag": True,
                }
            },
            "sections": {},
        },
    )
    return fid


def test_overlap_fields_are_on_undecided_rows_only(tmp_path: Path):
    fid = _seed_overlapping(tmp_path)
    graph = _threshold_graph()
    get_run_state(tmp_path).attach_graph(graph)
    undecided = json.loads(read_findings(tmp_path, ids=[fid], graph=graph, lookup=_ud_lookup()))["findings"][0]
    assert undecided["existing_nodes"] and undecided["overlap_flag"] is True
    for decision, target, reason in (
        ("rejected", "", "Already covered."),
        ("merged_into", "v2_v3_elevation_threshold", ""),
    ):
        decide_findings(tmp_path, [(fid, decision, target, reason)])
        row = json.loads(read_findings(tmp_path, ids=[fid], graph=graph, lookup=_ud_lookup()))["findings"][0]
        assert row["decision"] == decision
        assert not {"existing_nodes", "merge_first", "overlap_flag"} & set(row), row


def test_the_read_findings_description_names_query_node_names_for_decided_findings():
    from graph_building.tool_descriptions import V5_COMPACT_DESCRIPTIONS
    from graph_building.tool_schema import TOOL_SPECS

    texts = [
        V5_COMPACT_DESCRIPTIONS["read_findings"],
        TOOL_SPECS["read_findings"]["description"],
        lead_worker.read_findings.__doc__,
    ]
    for text in texts:
        assert "query_node_names" in text and "undecided" in text


# --- AC7: replay of build 1 ----------------------------------------------------------------


def _load_replay() -> dict[str, Any]:
    with gzip.open(FIXTURE, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _text(row: dict[str, Any]) -> str:
    return str(row.get("text") or "")


def test_replay_of_build_1_stays_under_40_percent_with_no_resent_overlap_or_live_row(tmp_path: Path, monkeypatch):
    data = _load_replay()
    messages = data["messages"]
    live_by_turn = {int(item["turn"]): item["live"] for item in data["live_by_turn"]}
    calls = {row["id"]: row for row in messages if row["kind"] == "call"}
    results = [row for row in messages if row["kind"] == "result"]
    by_id = {row["id"]: row for row in results}
    recorded_total = sum(len(_text(row)) for row in results if row["name"] == "read_findings")
    assert recorded_total == RECORDED_READ_FINDINGS_CHARS

    state = get_run_state(tmp_path)
    known: dict[str, dict[str, Any]] = {}  # finding id -> the latest full row the run delivered
    delivered: dict[str, str] = {}  # call id -> the body the replay delivers (what stays in context)
    replay_total = 0
    decided_with_overlap: list[str] = []
    full_rows_resent_live: list[str] = []
    replayed = 0
    for index, result in enumerate(results):
        call = calls[result["id"]]
        text = _text(result)
        if result["name"] != "read_findings":
            delivered[result["id"]] = text  # ask_sections and the rest: first deliveries, full text
            for fid, row in finding_rows_in(text).items():
                known[fid] = row
            continue
        source = text
        while source.startswith(POINTER_PREFIX):  # the run's own whole-result pointer: same rows as its target
            source = _text(by_id[pointer_target(source)])
        recorded_rows = json.loads(source)["findings"]
        for row in recorded_rows:
            if "statement" in row:
                known[str(row["id"])] = finding_rows_in(json.dumps(row))[str(row["id"])]
        ids = [str(row["id"]) for row in recorded_rows]
        # (a) the store holds the decision fields as recorded at this call
        findings = {}
        for fid in ids:
            base = known[fid]
            findings[fid] = {
                "id": fid,
                "section_id": UD_SID,
                "statement": base["statement"],
                "spans": [],
                "relation": base["relation"],
                "target": base["target"],
                "worker_id": "worker-001",
                "decision": "" if base["decision"] == "undecided" else base["decision"],
                "decision_target": base["decision_target"],
                "decision_reason": base["decision_reason"],
                **({"overlap_flag": True} if base.get("overlap_flag") else {}),
            }
        replace_store(
            tmp_path,
            FINDINGS_STORE,
            {"schema_version": 1, "next_worker": 2, "findings": findings, "sections": {}},
        )
        # (b) the overlap lists come from the recording, through the real _finding_view path
        by_statement = {known[fid]["statement"]: known[fid] for fid in ids}

        def recorded_overlap(_graph, statement, **_kw):
            base = by_statement.get(statement) or {}
            out: dict[str, Any] = {}
            if base.get("existing_nodes"):
                out["existing_nodes"] = base["existing_nodes"]
            if base.get("merge_first"):
                out["merge_first"] = base["merge_first"]
            return out

        monkeypatch.setattr(lead_worker, "overlap_payload", recorded_overlap)
        body = read_findings(tmp_path, ids=ids)
        for row in json.loads(body)["findings"]:  # the tool result itself, before any hook
            if ("existing_nodes" in row or "merge_first" in row) and row["decision"] != "undecided":
                decided_with_overlap.append(f"{result['id']}:{row['id']}")
        # (c) the real hook, with only the copies the run still held live at this turn
        live = live_by_turn[int(call["turn"])]
        conversation: list = [HumanMessage(content="go")]
        for earlier in results[:index]:
            shown = live.get(earlier["id"])
            if shown is None or shown < 0.9 * len(_text(earlier)):
                continue  # cleared or trimmed in the run: not live
            conversation.append(
                AIMessage(content="", tool_calls=[{"name": earlier["name"], "args": {}, "id": earlier["id"]}])
            )
            conversation.append(
                ToolMessage(
                    content=delivered.get(earlier["id"], _text(earlier)),
                    name=earlier["name"],
                    tool_call_id=earlier["id"],
                )
            )
        conversation.append(AIMessage(content="", tool_calls=[{"name": "read_findings", "args": {}, "id": result["id"]}]))
        held = findings_in_context(conversation)
        request = _Request(conversation)
        request.tool_call = {"name": "read_findings", "id": result["id"]}
        out = point_in_context_findings(
            request, ToolMessage(content=body, name="read_findings", tool_call_id=result["id"])
        )
        # the harness's own hook runs next: a byte-identical repeat becomes a one-line pointer
        out = point_duplicate(request, out, tools={"read_findings"}, run_path=tmp_path)
        final = out.content
        delivered[result["id"]] = final
        replay_total += len(final)
        replayed += 1
        if is_pointer(final):
            continue
        for row in json.loads(final)["findings"]:
            fid = str(row["id"])
            decision = str(row.get("decision") or (known[fid]["decision"] if "pointer" in row else "undecided"))
            if ("existing_nodes" in row or "merge_first" in row) and decision != "undecided":
                decided_with_overlap.append(f"{result['id']}:{fid}")
            if "statement" in row and fid in held and held[fid][2]["statement"] == row["statement"]:
                full_rows_resent_live.append(f"{result['id']}:{fid}")
    assert replayed == 49
    assert replay_total <= 0.4 * RECORDED_READ_FINDINGS_CHARS, (replay_total, RECORDED_READ_FINDINGS_CHARS)
    assert not decided_with_overlap, decided_with_overlap
    assert not full_rows_resent_live, full_rows_resent_live


# --- AC9: the first-turn wording in the real prompts ---------------------------------------

OLD = 'On this turn, unless operator instructions replaced this default, read_skill("default_build")'
FIRST = 'On your first turn, unless operator instructions replaced this default, read_skill("default_build")'
POINTER_SENTENCE = (
    'A reply that starts "Unchanged: identical to the result of call" means it is still above in this '
    "conversation; read it again only after a context clear removed it."
)


@pytest.mark.parametrize("version", ["V5", "V7", "V8"])
def test_main_agent_prompt_has_first_turn_wording_only(version: str):
    text = (AGENTS / version / "prompts" / "main_agent.txt").read_text(encoding="utf-8")
    assert OLD not in text
    assert FIRST in text and "Read it once." in text
    assert (POINTER_SENTENCE in text) is (version == "V8")  # only V8 has the pointer hook


def test_the_v8_builder_prompt_is_the_builder_package_not_the_reasoning_agent():
    assert (AGENTS / "V8" / "run.py").is_file()
    assert "pointer_tools" in (AGENTS / "V8" / "run.py").read_text(encoding="utf-8")
