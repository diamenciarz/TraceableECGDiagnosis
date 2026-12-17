"""Span quotes are the only quote shape a write accepts."""

from kb.quote_spans import (
    LEGACY_MAP_ERROR,
    is_span_payload,
)
from graph_building.quote_spans import prepare_write_quotes


def test_excerpt_maps_are_rejected():
    assert is_span_payload({"Book/V1/1": "synthetic excerpt"}) is False
    _combined, spans, err = prepare_write_quotes(
        lambda _section_id: None,
        {"Book/V1/1": "synthetic excerpt"},
        ["Book/V1/1"],
        require_any=False,
    )
    assert spans == []
    assert err == LEGACY_MAP_ERROR


def test_a_bare_string_is_rejected():
    _combined, spans, err = prepare_write_quotes(
        lambda _section_id: "synthetic section",
        "synthetic excerpt",
        ["Book/V1/1"],
        require_any=False,
    )
    assert spans == []
    assert err == LEGACY_MAP_ERROR
