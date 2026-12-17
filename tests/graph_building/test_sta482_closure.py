"""STA-482: heading-only sections cannot block closure; context clear does not re-fire every turn."""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.messages import AIMessage, RemoveMessage, ToolMessage

from graph_building.context_editing import STATE_MESSAGE_ID, ContextEditingMiddleware
from graph_building.run_state import LEDGER_STORE, replace_store
from graph_building.section_ledger import (
    load_ledger,
    open_section_ids,
    ready_to_finish_section_ids_from,
    render_open_work_from,
    revisit_section,
    seed_ledger,
)
from tests.helpers.step_fixtures import write_builder_cost_rows

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "sta482_closure"
P = "ECG_Emergency_Decision_Making/V1/"
V10, V11, V12, V82 = P + "10", P + "11", P + "12", P + "82"
FOLDS = [
    {"section_id": V11, "title": "RV Involvement", "into": V12},
    {"section_id": V82, "title": "Heading", "into": P + "83"},
]


def _fixture() -> dict:
    return json.loads((FIXTURES / "section_ledger.json").read_text())


def test_seed_ledger_repairs_stuck_heading_only_section(tmp_path: Path):
    replace_store(tmp_path, LEDGER_STORE, _fixture())
    assert open_section_ids(tmp_path, [V10, V11, V12, V82]) == [V11]
    seed_ledger(tmp_path, [V10, V11, V12, V82], folds=FOLDS)
    entry = load_ledger(tmp_path)["sections"][V11]
    assert entry["status"] == "done"
    assert entry["digest"].startswith("Heading only")
    assert open_section_ids(tmp_path, [V10, V11, V12, V82]) == []


def test_revisit_refuses_heading_only_section(tmp_path: Path):
    ledger = _fixture()
    ledger["sections"][V11]["status"] = "done"
    replace_store(tmp_path, LEDGER_STORE, ledger)
    message = revisit_section(tmp_path, V11, "look again for content", ["What is here?"])
    assert message.startswith("Error:")
    assert V12 in message
    assert load_ledger(tmp_path)["sections"][V11]["status"] == "done"


def test_ask_sections_revisit_of_heading_only_section_is_refused(tmp_path: Path):
    from graph_building.lead_worker import ask_sections

    ledger = _fixture()
    ledger["sections"][V11]["status"] = "done"
    replace_store(tmp_path, LEDGER_STORE, ledger)

    def runner(**_kwargs):
        raise AssertionError("no worker for a heading-only section")

    result = json.loads(
        ask_sections(
            tmp_path,
            [{"section_id": V11, "reason": "look again", "questions": ["What is here?"]}],
            lookup=lambda sid: {"text": "x"},
            worker_runner=runner,
            graph=None,
        )
    )
    assert result["results"][0]["ok"] is False
    assert V12 in result["results"][0]["error"]
    assert load_ledger(tmp_path)["sections"][V11]["status"] == "done"


def test_open_work_lists_answered_section_as_blocking_and_ready():
    ledger = _fixture()
    text = render_open_work_from(ledger, {"findings": {}})
    assert "Blocking closure:" in text
    assert f"{V11} in_progress: answered, call finish_sections" in text
    assert f"Ready to finish: {V11}" in text
    assert ready_to_finish_section_ids_from(ledger, {"findings": {}}) == [V11]
    ledger["sections"][V11]["status"] = "done"
    assert "Blocking closure: none." in render_open_work_from(ledger, {"findings": {}})


def _pair(index: int) -> list:
    call = {"name": "search", "args": {}, "id": f"c{index}", "type": "tool_call"}
    return [
        AIMessage(content="", id=f"ai-{index}", tool_calls=[call]),
        ToolMessage(content="x" * 4000, id=f"tm-{index}", tool_call_id=f"c{index}", name="search"),
    ]


def _run(middleware, messages: list) -> list:
    update = middleware.before_model({"messages": messages})
    if not update:
        return list(messages)
    out = list(update["messages"])
    out = out[1:] if out and isinstance(out[0], RemoveMessage) else out
    return [m for m in out if getattr(m, "id", None) != STATE_MESSAGE_ID]


def test_stalled_clear_does_not_refire_next_turn(tmp_path: Path):
    def cost(tokens: int) -> None:
        write_builder_cost_rows(tmp_path, [{"prompt_tokens": tokens, "context_length": 1_000_000}])

    middleware = ContextEditingMiddleware(
        tmp_path, clear_high_tokens=220_000, clear_low_tokens=120_000, keep_pairs=3, stub_cleared=True
    )
    original = [m for i in range(6) for m in _pair(i)]
    cost(230_000)
    first = _run(middleware, original)
    assert first != original  # first clear stubs older pairs; kept pairs hold it above the low mark
    second_input = [*first, *_pair(6)]
    cost(232_000)
    second = _run(middleware, second_input)
    assert [m.content for m in second] == [m.content for m in second_input]
    cost(260_000)  # grew past the refire step: clears again
    third = _run(middleware, [*second, *_pair(7)])
    assert [m.content for m in third[: len(second)]] != [m.content for m in second]


def test_blocking_closure_list_is_capped():
    from graph_building.section_ledger import BLOCKING_CLOSURE_LINES, _blank_entry

    ids = [f"Src/V1/{n}" for n in range(BLOCKING_CLOSURE_LINES + 7)]
    ledger = {"schema_version": 1, "sections": {sid: _blank_entry(sid) for sid in ids}, "handoffs": []}
    text = render_open_work_from(ledger, {"findings": {}})
    assert text.count("not started") == BLOCKING_CLOSURE_LINES
    assert "and 7 more" in text
