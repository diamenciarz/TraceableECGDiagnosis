import json

from reasoning.report_model import parse_href, parse_report_blocks, validate_report


ALLOWED = [
    {"scheme": "node", "id": "STEMI", "label": "anterior STEMI", "href": "node:STEMI"},
    {
        "scheme": "feature",
        "id": "ST_deviation_J_point_lead_V3",
        "label": "STE J-point V3",
        "href": "feature:ST_deviation_J_point_lead_V3",
    },
    {"scheme": "patient", "id": "age", "label": "age", "href": "patient:age"},
]


def _text(markdown: str) -> dict:
    return {"type": "text", "markdown": markdown}


GOOD_IMPRESSION = [
    _text(
        "# Impression\n\n"
        "Likely benign early repol., not [anterior STEMI](node:STEMI).\n"
        "[V3 J-point](feature:ST_deviation_J_point_lead_V3?beats=2-8) is 1.8–2.2 mm.\n\n"
        "{age} is in the pack."
    ),
    {
        "type": "fold",
        "title": "Why anterior STEMI is off",
        "id": "dx:STEMI",
        "blocks": [
            {"type": "figure", "lead": "V3", "beats": [2, 3, 4, 5, 6, 7, 8], "overlays": "ST_deviation_J_point"},
            {
                "type": "table",
                "features": ["ST_deviation_J_point_lead_V2", "ST_deviation_J_point_lead_V3"],
                "beats": list(range(9)),
            },
        ],
    },
]


def test_parse_href_feature_query_and_ecg_empty_id():
    feature = parse_href("feature:ST_deviation_J_point_lead_V3?beats=2-8")
    assert feature["scheme"] == "feature"
    assert feature["id"] == "ST_deviation_J_point_lead_V3"
    assert feature["query"] == {"beats": "2-8"}
    ecg = parse_href("ecg:lead=V3&beats=2-8")
    assert ecg["scheme"] == "ecg"
    assert ecg["id"] == ""
    assert ecg["query"]["lead"] == "V3"
    assert ecg["query"]["beats"] == "2-8"


def test_good_impression_with_node_and_feature_links():
    parsed, errors = parse_report_blocks(GOOD_IMPRESSION)
    assert errors == []
    assert parsed[0]["type"] == "text"
    assert "node:STEMI" in parsed[0]["markdown"]
    checked = validate_report(
        GOOD_IMPRESSION,
        ALLOWED,
        window_ordinals=range(9),
        leads=["V3"],
        window_start_s=0.0,
        window_end_s=10.0,
    )
    assert checked == []


def test_report_may_start_with_any_block_type():
    blocks = [
        {"type": "figure", "lead": "V3", "beats": [2, 3]},
        _text("The figure comes first. [anterior STEMI](node:STEMI) follows."),
    ]
    errors = validate_report(
        blocks,
        ALLOWED,
        window_ordinals=range(9),
        leads=["V3"],
    )
    assert errors == []
    parsed, parse_errors = parse_report_blocks(blocks)
    assert parse_errors == []
    assert parsed[0]["type"] == "figure"


def test_extra_fields_are_rejected():
    errors = validate_report(
        [{"type": "text", "markdown": "Plain.", "note": "nope"}],
        ALLOWED,
        window_ordinals=range(9),
        leads=["V3"],
    )
    assert any("blocks[0].note" in item and "extra" in item.lower() for item in errors)


def test_nested_error_names_its_json_path():
    blocks = [
        _text("Intro."),
        {"type": "figure", "lead": "V3", "beats": [1]},
        {"type": "quote", "source": "Book/V2/8"},
        {
            "type": "fold",
            "id": "outer",
            "title": "Outer",
            "blocks": [
                _text("nested intro"),
                {"type": "strip", "lead": "ZZ", "beats": [1]},
            ],
        },
    ]
    allowed = ALLOWED + [
        {"scheme": "quote", "id": "Book/V2/8", "label": "excerpt", "href": "quote:Book/V2/8"},
    ]
    errors = validate_report(blocks, allowed, window_ordinals=range(9), leads=["V3"])
    assert any(item.startswith("blocks[3].blocks[1].lead") and "Unknown lead ZZ" in item for item in errors)


def test_reject_unknown_scheme():
    errors = validate_report(
        [_text("[x](book:foo)")],
        ALLOWED,
        window_ordinals=range(9),
        leads=["V3"],
    )
    assert any("scheme" in item.lower() for item in errors)


def test_reject_unknown_id():
    errors = validate_report(
        [_text("[x](node:not_a_diagnosis)")],
        ALLOWED,
        window_ordinals=range(9),
        leads=["V3"],
    )
    assert any("not_a_diagnosis" in item for item in errors)


def test_reject_unknown_brace_token():
    errors = validate_report(
        [_text("See {not_a_token}.")],
        ALLOWED,
        window_ordinals=range(9),
        leads=["V3"],
    )
    assert any("not_a_token" in item for item in errors)


def test_reject_out_of_window_beats():
    link_errors = validate_report(
        [_text("[V3](feature:ST_deviation_J_point_lead_V3?beats=20-21)")],
        ALLOWED,
        window_ordinals=range(9),
        leads=["V3"],
    )
    assert any("window" in item.lower() or "20" in item for item in link_errors)
    widget_errors = validate_report(
        [{"type": "figure", "lead": "V3", "beats": [20]}],
        ALLOWED,
        window_ordinals=range(9),
        leads=["V3"],
    )
    assert any("blocks[0].beats" in item and "20" in item for item in widget_errors)


def test_parse_nested_fold():
    blocks = [
        {
            "type": "fold",
            "title": "outer",
            "id": "dx:STEMI",
            "blocks": [
                _text("intro"),
                {
                    "type": "fold",
                    "title": "inner",
                    "id": "dx:inner",
                    "blocks": [_text("inner body")],
                },
                _text("outer tail"),
            ],
        }
    ]
    parsed, errors = parse_report_blocks(blocks)
    assert errors == []
    assert len(parsed) == 1
    outer = parsed[0]
    assert outer["title"] == "outer"
    assert outer["id"] == "dx:STEMI"
    inner = outer["blocks"][1]
    assert inner["type"] == "fold"
    assert inner["title"] == "inner"
    assert inner["id"] == "dx:inner"


def test_figure_beats_list_and_quote_block():
    blocks = [
        {"type": "figure", "lead": "II", "beats": [2, 4, 5]},
        {"type": "quote", "source": "Book/V2/8"},
    ]
    parsed, errors = parse_report_blocks(blocks)
    assert errors == []
    assert parsed[0]["beats"] == [2, 4, 5]
    assert parsed[1]["type"] == "quote"
    allowed = ALLOWED + [
        {"scheme": "quote", "id": "Book/V2/8", "label": "excerpt", "href": "quote:Book/V2/8"},
    ]
    checked = validate_report(blocks, allowed, window_ordinals=range(9), leads=["II"])
    assert checked == []


def test_reject_unknown_quote_source():
    errors = validate_report(
        [{"type": "quote", "source": "missing/book/1"}],
        ALLOWED,
        window_ordinals=range(9),
        leads=["II"],
    )
    assert any("missing/book/1" in item for item in errors)


def test_quote_requires_source():
    errors = validate_report(
        [{"type": "quote"}],
        ALLOWED,
        window_ordinals=range(9),
        leads=["II"],
    )
    assert any("quote requires source" in item for item in errors)


def test_text_block_markdown_is_preserved():
    markdown = "ST_deviation_J_point_lead_V3 and _not_italic_ stay roman. **bold** is fine."
    parsed, errors = parse_report_blocks([_text(markdown)])
    assert errors == []
    assert parsed[0]["markdown"] == markdown


WIDGET_LINKS = ALLOWED + [
    {"scheme": "rule", "id": "stemi_rule", "label": "STEMI rule", "href": "rule:stemi_rule"},
    {"scheme": "node", "id": "stemi_rule", "label": "STEMI rule", "href": "node:stemi_rule"},
    {"scheme": "source", "id": "Synthetic/V1/1", "label": "Synthetic/V1/1", "href": "source:Synthetic/V1/1"},
    {"scheme": "quote", "id": "Synthetic/V1/1", "label": "probable", "href": "quote:Synthetic/V1/1"},
]

CERTAIN_QUOTES = {
    "STEMI": [{"source_id": "Synthetic/V1/1", "sentence": "This pattern is highly probable."}],
}

WIDGETS = [
    {
        "type": "evidence",
        "diagnosis": "STEMI",
        "rule": "stemi_rule",
        "beats": [2, 3, 4],
        "features": ["ST_deviation_J_point_lead_V3"],
        "patient": ["age"],
    },
    {
        "type": "trend",
        "feature": "ST_deviation_J_point_lead_V3",
        "range": "0-8",
        "events": [{"at": "1", "label": "prior-run"}],
    },
    {"type": "impression", "diagnosis": "STEMI", "text": "Anterior injury pattern."},
    {"type": "strip", "lead": "V3", "beats": [2, 3, 4], "markers": ["j"]},
    {
        "type": "leads",
        "groups": [
            {"name": "anterior", "leads": ["V1", "V2", "V3", "V4"]},
            {"name": "inferior", "leads": ["II", "III", "aVF"]},
        ],
        "met": ["anterior"],
    },
    {
        "type": "gauge",
        "feature": "ST_deviation_J_point_lead_V3",
        "patient": ["age"],
        "rule": "stemi_rule",
    },
    {
        "type": "changed",
        "items": [
            {"scheme": "node", "id": "STEMI", "change": "enabled"},
            {"scheme": "patient", "id": "age", "change": "43->44"},
        ],
    },
    {"type": "confidence", "node": "STEMI", "source": None, "value": "Class IIa"},
]


def test_new_widgets_parse_as_blocks_and_validate():
    parsed, errors = parse_report_blocks(WIDGETS)
    assert errors == []
    assert [item["type"] for item in parsed] == [
        "evidence",
        "trend",
        "impression",
        "strip",
        "leads",
        "gauge",
        "changed",
        "confidence",
    ]
    assert parsed[1]["events"][0]["label"] == "prior-run"
    assert parsed[6]["items"][0]["change"] == "enabled"
    agent = []
    for block in WIDGETS:
        item = dict(block)
        if item.get("type") == "trend":
            item.pop("events", None)
            item["comment"] = "watch ST"
        if item.get("type") == "changed":
            item.pop("items", None)
        agent.append(item)
    checked = validate_report(
        agent,
        WIDGET_LINKS,
        window_ordinals=range(9),
        leads=["V1", "V2", "V3", "V4", "II", "III", "aVF"],
        node_quotes=CERTAIN_QUOTES,
    )
    assert checked == []
    rejected = validate_report(
        WIDGETS,
        WIDGET_LINKS,
        window_ordinals=range(9),
        leads=["V1", "V2", "V3", "V4", "II", "III", "aVF"],
        node_quotes=CERTAIN_QUOTES,
    )
    assert any("Leave events empty" in item for item in rejected)
    assert any("Leave items empty" in item for item in rejected)


def test_widget_ids_must_resolve_and_confidence_must_be_stored_on_the_node():
    unknown = validate_report(
        [{
            "type": "evidence",
            "diagnosis": "not_a_node",
            "rule": "missing_rule",
            "features": ["missing_feature"],
            "patient": ["missing_field"],
        }],
        WIDGET_LINKS,
        window_ordinals=range(9),
        leads=["V3"],
    )
    assert any("not_a_node" in item for item in unknown)
    assert any("missing_rule" in item for item in unknown)
    assert any("missing_feature" in item for item in unknown)
    assert any("missing_field" in item for item in unknown)

    invented = validate_report(
        [{"type": "confidence", "node": "STEMI", "source": "Synthetic/V1/1", "level": "high"}],
        WIDGET_LINKS,
        window_ordinals=range(9),
        leads=["V3"],
        node_quotes=CERTAIN_QUOTES,
    )
    assert any("cannot state a confidence" in item for item in invented)

    other_node = validate_report(
        [{"type": "confidence", "node": "STEMI", "source": "Synthetic/V1/1"}],
        WIDGET_LINKS,
        window_ordinals=range(9),
        leads=["V3"],
        node_quotes={
            "STEMI": [
                {
                    "source_id": "Synthetic/V1/1",
                    "sentence": "Synthetic certainty line.",
                    "states_certainty": False,
                }
            ]
        },
    )
    assert any("not marked states_certainty" in item for item in other_node)

    stored_quote = validate_report(
        [{"type": "confidence", "node": "STEMI", "source": "Synthetic/V1/1"}],
        WIDGET_LINKS,
        window_ordinals=range(9),
        leads=["V3"],
        node_quotes={
            "STEMI": [
                {
                    "source_id": "Synthetic/V1/1",
                    "sentence": "Synthetic certainty line.",
                    "states_certainty": True,
                }
            ]
        },
    )
    assert stored_quote == []

    null_source = validate_report(
        [{"type": "confidence", "node": "STEMI", "source": None, "value": "Class IIa"}],
        WIDGET_LINKS,
        window_ordinals=range(9),
        leads=["V3"],
        node_quotes=CERTAIN_QUOTES,
    )
    assert null_source == []

    written_quote = validate_report(
        [{"type": "evidence", "diagnosis": "STEMI", "quote": "made up sentence"}],
        WIDGET_LINKS,
        window_ordinals=range(9),
        leads=["V3"],
        node_quotes=CERTAIN_QUOTES,
    )
    assert any("stored on the KB node" in item for item in written_quote)


def test_evidence_quote_must_be_stored_on_the_quote_node():
    missing = validate_report(
        [{"type": "evidence", "diagnosis": "STEMI"}],
        WIDGET_LINKS,
        window_ordinals=range(9),
        leads=["V3"],
        node_quotes={},
    )
    assert missing == ["blocks[0]: Evidence node STEMI has no stored quote"]

    other_links = WIDGET_LINKS + [
        {"scheme": "node", "id": "other", "label": "other", "href": "node:other"},
    ]
    looked_up_on_node = validate_report(
        [{"type": "evidence", "diagnosis": "STEMI", "node": "other"}],
        other_links,
        window_ordinals=range(9),
        leads=["V3"],
        node_quotes=CERTAIN_QUOTES,
    )
    assert looked_up_on_node == ["blocks[0]: Evidence node other has no stored quote"]

    stored_on_node = validate_report(
        [{"type": "evidence", "diagnosis": "STEMI", "node": "other"}],
        other_links,
        window_ordinals=range(9),
        leads=["V3"],
        node_quotes={"other": [{"source_id": "Synthetic/V1/1", "sentence": "Stored on the quote node."}]},
    )
    assert stored_on_node == []

    stored_on_diagnosis = validate_report(
        [{"type": "evidence", "diagnosis": "STEMI"}],
        WIDGET_LINKS,
        window_ordinals=range(9),
        leads=["V3"],
        node_quotes=CERTAIN_QUOTES,
    )
    assert stored_on_diagnosis == []

    unknown = validate_report(
        [{"type": "evidence", "diagnosis": "not_a_node"}],
        WIDGET_LINKS,
        window_ordinals=range(9),
        leads=["V3"],
        node_quotes={},
    )
    assert len(unknown) == 1
    assert unknown[0].startswith("blocks[0].diagnosis: Unknown diagnosis not_a_node")
    assert "Valid diagnoses:" in unknown[0]
    assert "STEMI" in unknown[0]


def test_unknown_block_type_is_rejected():
    errors = validate_report(
        [{"type": "wouldchange", "inputs": ["patient:age"]}],
        WIDGET_LINKS,
        window_ordinals=range(9),
    )
    assert any("wouldchange" in item and "unknown" in item for item in errors)


def test_link_time_outside_the_window_is_rejected():
    errors = validate_report(
        [_text("[trace](ecg:?lead=V3&t=20-21)")],
        ALLOWED,
        window_ordinals=range(9),
        leads=["V3"],
        window_start_s=0.0,
        window_end_s=10.0,
    )
    assert any("outside the analysis window" in item for item in errors)


def test_trend_sample_range_and_out_of_window_range():
    sample = validate_report(
        [{"type": "trend", "feature": "ST_deviation_J_point_lead_V3", "range": "samples:1000-1600"}],
        WIDGET_LINKS,
        window_ordinals=range(9),
        leads=["V3"],
        n_windows=2,
    )
    assert any("Unknown range form" in item and "samples:1000-1600" in item for item in sample)
    assert any("2-8" in item and "windows:0-1" in item and "all" in item for item in sample)
    assert any("beats 0-8" in item and "windows 0-1" in item for item in sample)
    beats = validate_report(
        [{"type": "trend", "feature": "ST_deviation_J_point_lead_V3", "range": "20-21"}],
        WIDGET_LINKS,
        window_ordinals=range(9),
        leads=["V3"],
    )
    assert any("Out-of-window beats 20" in item and "beats 0-8" in item for item in beats)
    accepted = validate_report(
        [
            {"type": "trend", "feature": "ST_deviation_J_point_lead_V3", "range": "2-8"},
            {"type": "trend", "feature": "ST_deviation_J_point_lead_V3", "range": "windows:0-1"},
            {"type": "trend", "feature": "ST_deviation_J_point_lead_V3", "range": "all"},
        ],
        WIDGET_LINKS,
        window_ordinals=range(9),
        leads=["V3"],
        n_windows=2,
    )
    assert accepted == []


def _missing_probe():
    import networkx as nx
    import numpy as np

    from symptom_detection.AnomalyDetector import AnomalyDetector

    graph = nx.DiGraph()
    graph.add_node("always", type="ECG", formula="1 > 0")
    graph.add_node(
        "age", type="Patient", datatype="number", subject_key="age",
        Name="Age", description="Age in years", unit="years",
    )
    graph.add_node(
        "chest_pain", type="Patient", datatype="bool", subject_key="chest_pain",
        Name="Chest pain", description="",
    )
    graph.add_node(
        "troponin", type="Patient", datatype="number", subject_key="troponin",
        Name="Troponin", description="",
    )
    graph.add_node("Older", type="Diagnosis")
    graph.add_node("Injury", type="Diagnosis")
    graph.add_node(
        "notes", type="Patient", datatype="bool", subject_key="notes",
        Name="Notes", description="Used only in a rule that is already false",
    )
    graph.add_node("Inert", type="Diagnosis")
    graph.add_node("age_rule", type="Rule", formula="always and age > 65")
    graph.add_node("pair_rule", type="Rule", formula="chest_pain and troponin > 0.04")
    graph.add_node("inert_rule", type="Rule", formula="false and notes")
    graph.add_edge("age_rule", "Older", relationship="results_in")
    graph.add_edge("pair_rule", "Injury", relationship="results_in")
    graph.add_edge("inert_rule", "Inert", relationship="results_in")
    detector = AnomalyDetector(graph)
    ir = type("IR", (), {"beats": [object(), object()]})()
    state: dict = {}

    def probe(fields: list[str]) -> dict:
        return detector.probe_missing_patient_fields(
            {"II": np.zeros(8)},
            500,
            ir,
            {},
            fields=fields,
            _state=state,
        )

    return probe


def test_missing_block_rejects_an_entry_that_changes_nothing():
    probe = _missing_probe()
    # ``notes`` feeds ``false and notes``; Kleene keeps that rule false for every candidate.
    errors = validate_report(
        [{"type": "missing", "entries": [{"fields": [{"id": "notes"}]}]}],
        [],
        window_ordinals=[0, 1],
        missing_probe=probe,
    )
    assert any("would not change" in item for item in errors)
    assert any("inspect_missing" in item for item in errors)
    kept = validate_report(
        [{"type": "missing", "entries": [{"fields": [{"id": "age"}]}]}],
        [],
        window_ordinals=[0, 1],
        missing_probe=probe,
    )
    assert kept == []


def test_missing_block_rejects_a_fourth_block():
    block = {"type": "missing", "entries": [{"fields": [{"id": "age"}]}]}
    errors = validate_report([block, block, block, block], [], window_ordinals=[0])
    assert any("At most 3 missing blocks" in item for item in errors)
    allowed = validate_report([block, block, block], [], window_ordinals=[0])
    assert allowed == []


def test_code_computes_trend_events_and_changed_items():
    from reasoning.report_model import apply_computed_history

    previous = {
        "finished_at": "2026-10-22T00:00:00+00:00",
        "slot_indexes": [0],
        "diagnoses": [{"name": "STEMI", "active": False, "active_r_peaks": []}],
        "features": {"ST": {"100": 0.1}},
    }
    current = {
        "finished_at": "",
        "slot_indexes": [0],
        "diagnoses": [{"name": "STEMI", "active": True, "active_r_peaks": [100]}],
        "features": {"ST": {"100": 0.4}},
    }
    blocks = [
        {"type": "trend", "feature": "ST", "range": "all", "comment": "rose"},
        {"type": "changed", "comment": "new"},
    ]
    filled = apply_computed_history(blocks, [previous], current, peak_ordinals={100: 0})
    assert filled[0]["events"] == [{"at": "this run", "label": "0.1 → 0.4"}]
    assert filled[0]["comment"] == "rose"
    assert filled[1]["items"] == [
        {"scheme": "node", "id": "STEMI", "change": "enabled"},
        {"scheme": "feature", "id": "ST", "change": "value changed"},
    ]
    assert filled[1]["comment"] == "new"
    empty = apply_computed_history(blocks, [], current, peak_ordinals={100: 0})
    assert empty[0]["events"] == []
    assert empty[1]["items"] == []
    assert empty[0]["comment"] == "rose"
