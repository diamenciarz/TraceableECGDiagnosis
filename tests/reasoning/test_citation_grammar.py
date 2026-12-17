"""Shared citation grammar fixture (STA-211).

Expected values come from the grammar table in fixtures/citation_grammar.json,
not from dumping current parser output.
"""

from __future__ import annotations

from reasoning.citation_grammar import (
    ALLOWED_SCHEMES,
    EMPTY_BEATS,
    IDENTITY_REF_SCHEMES,
    SCHEME_TO_WIKI_TYPE,
    SIGNAL_SCHEMES,
    WIKI_TYPE_TO_SCHEME,
    compact_ordinals,
    format_href,
    parse_beats_spec,
    parse_citation,
    parse_href,
    scheme_for_wiki_type,
    wiki_target_from_href,
    wiki_target_from_ref,
    wiki_type_for_scheme,
)
from reasoning.refs import SCHEME_NODE, format_ref, is_well_formed_ref, parse_ref
from reasoning.shared_fixtures import load_shared_fixture

_FIXTURE = load_shared_fixture("citation_grammar.json")


def test_grammar_tables_match_shared_fixture():
    assert set(ALLOWED_SCHEMES) == set(_FIXTURE["allowed_schemes"])
    assert EMPTY_BEATS == _FIXTURE["empty_beats"] == "all"
    assert set(SIGNAL_SCHEMES) == set(_FIXTURE["signal_schemes"])
    assert set(IDENTITY_REF_SCHEMES) == set(_FIXTURE["identity_ref_schemes"])
    assert SCHEME_TO_WIKI_TYPE == _FIXTURE["scheme_to_wiki_type"]
    assert WIKI_TYPE_TO_SCHEME == _FIXTURE["wiki_type_to_scheme"]


def test_shared_href_cases_parse_format_and_wiki():
    for row in _FIXTURE["cases"]:
        href = row["href"]
        expected = row["parsed"]
        parsed = parse_citation(href)
        assert parsed["scheme"] == expected["scheme"], row["name"]
        assert parsed["id"] == expected["id"], row["name"]
        assert parsed["beats"] == expected["beats"], row["name"]
        assert parsed["leads"] == expected["leads"], row["name"]
        assert format_href(href) == row["formatted"], row["name"]
        assert wiki_target_from_href(href) == row["wiki"], row["name"]


def test_empty_ordinals_compact_to_all_not_blank():
    assert compact_ordinals([]) == EMPTY_BEATS
    assert compact_ordinals(()) == EMPTY_BEATS
    assert compact_ordinals([8, 2, 3, 4, 5, 6, 7, 2]) == "2-8"
    assert compact_ordinals([0, 2]) == "0,2"


def test_explicit_ordinal_list_rejects_empty_and_non_integers():
    ordinals, err = parse_beats_spec("")
    assert ordinals is None
    assert err == "Empty beats specification"
    bad, bad_err = parse_beats_spec("2.0")
    assert bad is None
    assert bad_err is not None
    swapped, swap_err = parse_beats_spec("8-2")
    assert swap_err is None
    assert swapped == {2, 3, 4, 5, 6, 7, 8}


def test_wiki_map_is_scheme_to_page_type():
    assert wiki_type_for_scheme("node") == "diagnosis"
    assert wiki_type_for_scheme("quote") == "document"
    assert wiki_type_for_scheme("ecg") is None
    assert wiki_type_for_scheme("beat") is None
    assert scheme_for_wiki_type("diagnosis") == "node"
    assert scheme_for_wiki_type("document") == "quote"
    assert scheme_for_wiki_type("source") == "source"


def test_parse_ref_accepts_node_as_identity_scheme():
    parsed = parse_ref("node:STEMI")
    assert parsed is not None
    assert parsed.scheme == SCHEME_NODE
    assert parsed.id == "STEMI"
    assert parsed.beats is None
    assert format_ref(SCHEME_NODE, "STEMI") == "node:STEMI"
    assert is_well_formed_ref("node:STEMI") is True


def test_wiki_target_from_ref_maps_report_schemes():
    assert wiki_target_from_ref({"type": "node", "id": "STEMI"}) == {
        "type": "diagnosis",
        "id": "STEMI",
    }
    assert wiki_target_from_ref({"type": "quote", "id": "note"}) == {
        "type": "document",
        "id": "note",
    }
    assert wiki_target_from_ref({"type": "diagnosis", "id": "STEMI"}) == {
        "type": "diagnosis",
        "id": "STEMI",
    }


def test_parse_href_still_splits_query_and_ecg_empty_id():
    feature = parse_href("feature:ST_deviation_J_point_lead_V3?beats=2-8")
    assert feature["scheme"] == "feature"
    assert feature["id"] == "ST_deviation_J_point_lead_V3"
    assert feature["query"] == {"beats": "2-8"}
    ecg = parse_href("ecg:lead=V3&beats=2-8")
    assert ecg["scheme"] == "ecg"
    assert ecg["id"] == ""
    assert ecg["query"]["lead"] == "V3"
    bare = parse_href("STEMI")
    assert bare == {"scheme": "", "id": "STEMI", "href": "STEMI", "query": {}}
    flagged = parse_href("node:STEMI?block")
    assert flagged["query"] == {"block": ""}


def test_wiki_target_from_ref_keeps_an_optional_label():
    assert wiki_target_from_ref({"type": "node", "id": "STEMI", "label": "anterior STEMI"}) == {
        "type": "diagnosis",
        "id": "STEMI",
        "label": "anterior STEMI",
    }
