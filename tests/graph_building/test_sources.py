from graph_building.sources import (
    coerce_sources,
    parse_source_id,
    union_sources,
)


def test_named_citation():
    assert coerce_sources("ECG_Emergency_Decision_Making/V1/12") == [
        "ECG_Emergency_Decision_Making/V1/12"
    ]
    assert parse_source_id("ECG_Emergency_Decision_Making/V1/12") == (
        "ECG_Emergency_Decision_Making",
        "V1",
        12,
    )
    assert parse_source_id("ECG_Emergency_Decision_Making/V2_draft/8") == (
        "ECG_Emergency_Decision_Making",
        "V2_draft",
        8,
    )


def test_builtin_and_list():
    assert coerce_sources(-1) == ["-1"]
    assert coerce_sources(["ECG_Emergency_Decision_Making/V1/1", -1]) == [
        "ECG_Emergency_Decision_Making/V1/1",
        "-1",
    ]


def test_union_sources():
    assert union_sources(
        ["ECG_Emergency_Decision_Making/V1/1"],
        "['ECG_Emergency_Decision_Making/V1/1', 'ECG_Emergency_Decision_Making/V1/2']",
    ) == [
        "ECG_Emergency_Decision_Making/V1/1",
        "ECG_Emergency_Decision_Making/V1/2",
    ]
