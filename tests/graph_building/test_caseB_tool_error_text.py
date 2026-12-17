"""Case B / B6: one shared validation-error helper; the message names the failing field and carries
`Error:` and `Allowed:` exactly once, also through the wrapping layers.

Real worker tools (submit_finding, finalize) driven through the real ask_sections dispatch, and the
real global-rule tools. No model.
"""

from __future__ import annotations

import json
from pathlib import Path

from graph_building import global_rules, lead_worker, section_ledger
from graph_building.tool_errors import tool_error
from tests.graph_building.test_global_rules import SID as RULE_SID
from tests.graph_building.test_global_rules import TEXT as RULE_TEXT
from tests.graph_building.test_global_rules import _args, _tools as _rule_tools
from tests.graph_building.test_lead_worker import (
    CLAIM,
    NODE,
    QUOTE,
    SID,
    _lookup,
    _question_request,
    _record,
    _tools,
    _zedq_graph,
)


def assert_one_error(message: str, field: str) -> None:
    assert message.startswith("Error: "), message
    assert message.count("Error:") == 1, message
    assert message.count("Allowed:") == 1, message
    assert f'field "{field}' in message, message


def test_the_three_private_copies_are_gone():
    for module in (lead_worker, section_ledger, global_rules):
        assert module._error is tool_error


def test_helper_folds_a_wrapped_error_instead_of_stacking_it():
    inner = tool_error("relation", "'x' is not a relation", "adds_to, conflicts_with")
    assert inner == 'Error: field "relation": \'x\' is not a relation. Allowed: adds_to, conflicts_with.'
    outer = tool_error("submit_finding", inner, "a valid finding")
    assert_one_error(outer, "submit_finding")
    assert outer.endswith("Allowed: adds_to, conflicts_with.")  # the inner values win
    assert tool_error("a", "Error: Error: b", "c") == 'Error: field "a": b. Allowed: c.'


def test_worker_tool_errors_name_the_field_once(tmp_path: Path):
    seen: dict[str, str] = {}

    def runner(**kwargs):
        tools = _tools(kwargs["tools"])
        seen["bad_kind"] = tools["submit_finding"].invoke(
            {"claim": CLAIM, "quotes": [QUOTE], "relation": "bogus_kind", "node_id": NODE}
        )
        seen["no_node"] = tools["submit_finding"].invoke(
            {"claim": CLAIM, "quotes": [QUOTE], "relation": "adds_to", "node_id": ""}
        )
        seen["answers"] = tools["finalize"].invoke({"digest": "d", "answers": "not json"})

    raw = lead_worker.ask_sections(
        tmp_path,
        [_question_request(SID, "What does the section state?", [NODE])],
        lookup=_lookup({SID: _record(SID)}),
        worker_runner=runner,
        graph=_zedq_graph(),
    )
    assert_one_error(seen["bad_kind"], "relation")
    assert "bogus_kind" in seen["bad_kind"]
    assert_one_error(seen["no_node"], "node_id")
    assert_one_error(seen["answers"], "answers")
    # the lead-level result carries the worker error in `error` and `note`: still one of each
    row = json.loads(raw)["results"][0]
    assert_one_error(row["error"], "finalize")
    assert_one_error(row["note"], "finalize")


def test_global_rule_quote_error_is_not_wrapped_twice(tmp_path: Path):
    tools = _rule_tools(tmp_path)
    for quote, field in (
        ({"section_id": RULE_SID, "start": 0, "end": len(RULE_TEXT) + 5}, "quote"),
        ({"section_id": "missing/V1/1", "start": 0, "end": 1}, "quote"),
        ({"section_id": RULE_SID, "start": 0, "end": len(RULE_TEXT), "text": "not the section text"}, "quote"),
    ):
        assert_one_error(tools["record_global_rule"].invoke(_args(quote=quote)), field)
    assert_one_error(tools["record_global_rule"].invoke(_args(scope="")), "scope")
