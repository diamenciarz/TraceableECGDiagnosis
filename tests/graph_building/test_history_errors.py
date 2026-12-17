"""H3: a history schema error names the path and the fix, and a cited finding is recorded.

Real wiring: the real ``add_citation`` tool object from ``get_history_graph_tools``
(wrapped the way the lead wraps it), findings stored the way ``ask_sections`` stores
them, and the real ``NodeHistoryLog``. No model is called. Quote text is made up.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from graph_building.history_schema import HistorySchemaError, validate_entry
from graph_building.lead_worker import format_worker_id, namespaced_finding_id
from tests.graph_building.test_lead_worker import (
    SID,
    SID_B,
    _bound_graph,
    _seed_findings,
    _span,
)

FIGURES = [{"label": "window", "value": "48 hours"}, {"label": "level", "value": "high"}]


def _graph_with_two_findings(tmp_path: Path, second_span: dict[str, Any]):
    first = namespaced_finding_id(format_worker_id(1), "f1")
    second = namespaced_finding_id(format_worker_id(2), "f1")
    _seed_findings(
        tmp_path,
        [
            {"id": first, "section_id": SID, "spans": [_span()]},
            {"id": second, "section_id": SID_B, "spans": [second_span]},
        ],
    )
    graph, history, tools = _bound_graph(tmp_path)
    created = tools["propose_tree"].invoke(
        {
            "nodes": {
                "action": "add",
                "type": "Diagnosis",
                "node_id": "zedq_pattern",
                "Name": "Zedq Pattern",
                "description": "A criterion from the section.",
                "thoughts": "The first finding states this criterion.",
                "findings": [first],
            }
        }
    )
    assert created.startswith("Wrote 1 node"), created
    return graph, history, tools, second


@pytest.mark.parametrize(
    "extra",
    [
        {"states_certainty": True, "stated_figures": FIGURES},
        {"states_certainty": True},
        {"stated_figures": FIGURES},
    ],
    ids=["both-keys", "states_certainty-only", "stated_figures-only"],
)
def test_add_citation_records_a_finding_with_both_quote_keys(tmp_path: Path, extra: dict[str, Any]) -> None:
    span = {**_span(section_id=SID_B), **extra}
    graph, history, tools, finding = _graph_with_two_findings(tmp_path, span)
    result = tools["add_citation"].invoke({"node_id": "zedq_pattern", "findings": [finding]})
    assert not str(result).startswith("Error"), result
    cited = [
        entry
        for entry in history.entries_for_node("zedq_pattern")
        if entry.get("type") == "citation_added"
    ]
    assert len(cited) == 1
    entry_quote = cited[0]["quotes"][0]
    stored = [quote for quote in graph.G.nodes["zedq_pattern"]["quote"] if quote["section_id"] == SID_B]
    assert len(stored) == 1
    for key, value in extra.items():
        assert entry_quote[key] == value
        assert stored[0][key] == value


def _entry(quote_patch: dict[str, Any] | None = None, drop: str = "", **top: Any) -> dict[str, Any]:
    quote = {
        "text": "Made up quote text that must never be echoed.",
        "source_id": "src",
        "source_version": "v1",
        "section_id": "src/v1/1",
        "section": "Heading",
        "start": 0,
        "end": 10,
        "span_kind": "verbatim",
    }
    quote.update(quote_patch or {})
    if drop:
        quote.pop(drop)
    entry = {
        "entry_id": "h1",
        "type": "citation_added",
        "at": "2000-01-01T00:00:00+00:00",
        "run_id": "run",
        "builder_version": {"commit": None, "dirty": None},
        "source_versions": [{"source_id": "src", "version": "v1"}],
        "operations": ["e1"],
        "tool": "add_citation",
        "node": "secret_node_name",
        "quotes": [quote],
    }
    entry.update(top)
    return entry


@pytest.mark.parametrize(
    ("entry", "must_name"),
    [
        (_entry({"foo": 1}), ("quotes/0", "foo")),
        (_entry(drop="end"), ("quotes/0", "end")),
    ],
    ids=["unknown-key", "missing-end"],
)
def test_schema_error_names_the_path_and_never_echoes_the_entry(
    entry: dict[str, Any], must_name: tuple[str, str]
) -> None:
    with pytest.raises(HistorySchemaError) as raised:
        validate_entry(entry)
    message = str(raised.value)
    for needle in must_name:
        assert needle in message
    for echoed in ("Made up quote text", "secret_node_name", "{'type'", "{'text'"):
        assert echoed not in message
    assert len(message) < 300


def test_schema_error_through_the_real_tool_handler_is_short_and_names_the_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The failure that was returned 23 times, with a quote key the schema does not list.

    Normalization only writes keys the schema knows now, so a handler cannot reach a schema
    error by itself. Taking ``states_certainty`` out of the quote schema reproduces the old
    trigger and shows the text a model gets for it.
    """
    from graph_building import history_schema

    span = {**_span(section_id=SID_B), "states_certainty": True}
    graph, history, tools, finding = _graph_with_two_findings(tmp_path, span)
    monkeypatch.delitem(history_schema._QUOTE["properties"], "states_certainty")
    result = str(tools["add_citation"].invoke({"node_id": "zedq_pattern", "findings": [finding]}))
    assert result.startswith("Error"), result
    assert "quotes/0" in result and "states_certainty" in result
    assert "QUOTEBODYTOKEN" not in result and "zedq_pattern" not in result and "{'type'" not in result
    assert len(result) < 300


def test_schema_error_messages_carry_only_keywords_and_allowed_values() -> None:
    cases = {
        "span_kind": (_entry({"span_kind": "paraphrase"}), "quotes/0/span_kind: must be one of: verbatim"),
        "type": (_entry({"start": "zero"}), "quotes/0/start: must be integer, got str"),
        "minimum": (_entry({"start": -1}), "quotes/0/start: needs at least 0"),
        "required": (_entry(drop="text"), "quotes/0: missing required key: text"),
        "top-level extra key": (_entry(unexpected=1), "unexpected key(s): unexpected"),
        "stated_figures shape": (
            _entry({"stated_figures": [{"label": "x"}]}),
            "quotes/0/stated_figures/0: missing required key: value",
        ),
    }
    for name, (entry, expected) in cases.items():
        with pytest.raises(HistorySchemaError) as raised:
            validate_entry(copy.deepcopy(entry))
        assert expected in str(raised.value), (name, str(raised.value))
        assert "Made up quote text" not in str(raised.value), name


def test_unknown_type_lists_the_types() -> None:
    with pytest.raises(HistorySchemaError) as raised:
        validate_entry(_entry(type="zzz_unknown"))
    message = str(raised.value)
    assert message.startswith("type: zzz_unknown is not one of ")
    for name in ("citation_added", "source_conflict_resolved", "inference_reviewed"):
        assert name in message
    with pytest.raises(HistorySchemaError) as missing:
        validate_entry({k: v for k, v in _entry().items() if k != "type"})
    assert missing.value.args[0].startswith("type: None is not one of ")


def test_a_valid_entry_with_both_quote_keys_validates() -> None:
    entry = _entry({"states_certainty": True, "stated_figures": FIGURES})
    assert validate_entry(entry) is entry
