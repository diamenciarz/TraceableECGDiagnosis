"""Evidence-ref grammar (STA-192).

Canonical form is defined in ``reasoning.refs``: empty ordinals compact to
``all``; ``all`` expands to the whole window; a beat outside the window is
the first offending ordinal.
"""

from __future__ import annotations

from reasoning.refs import (
    BEATS_ALL,
    SCHEME_DOC,
    SCHEME_FEATURE,
    SCHEME_PATIENT,
    SCHEME_QUOTE,
    SCHEME_RULE,
    compact_ordinals,
    expand_beat_spec,
    format_ref,
    is_well_formed_ref,
    parse_beat_spec,
    parse_ref,
)


def test_compact_ordinals_empty_is_all_and_runs_use_hyphens():
    assert compact_ordinals([]) == BEATS_ALL
    assert compact_ordinals(()) == BEATS_ALL
    assert compact_ordinals([3, 1, 2, 1, 9]) == "1-3,9"
    assert compact_ordinals([0]) == "0"


def test_parse_beat_spec_none_blank_and_all_are_all():
    assert parse_beat_spec(None) == (BEATS_ALL, None)
    assert parse_beat_spec("") == (BEATS_ALL, None)
    assert parse_beat_spec("ALL") == (BEATS_ALL, None)
    canonical, err = parse_beat_spec("2-4,0")
    assert err is None
    assert canonical == "0,2-4"
    bad, bad_err = parse_beat_spec("2-")
    assert bad is None
    assert bad_err is not None


def test_expand_beat_spec_all_is_the_window_and_rejects_outside():
    window = [2, 3, 4, 5]
    assert expand_beat_spec("all", window) == (window, None)
    assert expand_beat_spec(None, window) == (window, None)
    assert expand_beat_spec("3-4", window) == ([3, 4], None)
    missing, err = expand_beat_spec("1,9", window)
    assert missing is None
    assert err == "beat 1 is outside the window"
    empty, empty_err = expand_beat_spec("0", [])
    assert empty is None
    assert empty_err == "beat 0 is outside the window"


def test_format_ref_omits_beats_for_quote_patient_doc_and_keeps_them_for_rules():
    assert format_ref(SCHEME_QUOTE, "q1", beats="2-4") == "quote:q1"
    assert format_ref(SCHEME_PATIENT, "age") == "patient:age"
    assert format_ref(SCHEME_DOC, "note.txt") == "doc:note.txt"
    assert format_ref(SCHEME_RULE, "wide_qrs", beats=[2, 3, 4]) == "rule:wide_qrs@2-4"
    assert format_ref(SCHEME_FEATURE, "qrs_duration", beats="all", leads=["v1", "V2"]) == (
        "feature:qrs_duration@all:V1,V2"
    )
    parsed = parse_ref("rule:wide_qrs@2-4")
    assert parsed is not None
    assert parsed.scheme == SCHEME_RULE
    assert parsed.id == "wide_qrs"
    assert parsed.beats == "2-4"
    assert is_well_formed_ref("feature:qrs@all:V1") is True
    assert is_well_formed_ref("node:STEMI") is True
    parsed_node = parse_ref("node:STEMI")
    assert parsed_node is not None
    assert parsed_node.scheme == "node"
    assert parsed_node.id == "STEMI"
    assert format_ref("node", "STEMI") == "node:STEMI"
    assert parse_ref("rule:") is None
    assert parse_ref("not-a-ref") is None
    quote = parse_ref("quote:q1@ignored")
    assert quote is not None
    assert quote.id == "q1@ignored"
    assert quote.beats is None
    assert str(parsed) == "rule:wide_qrs@2-4"
    feature = parse_ref("feature:qrs@all:V1")
    assert feature is not None
    assert str(feature) == "feature:qrs@all:V1"
