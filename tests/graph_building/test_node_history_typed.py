"""Typed node-history entries are written only by graph tools, and only on a real change."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx

from reasoning.pack import build_case_pack
from graph_building.GraphBuilder import GraphBuilder
from graph_building.history_schema import (
    HistorySchemaError,
    preview_entry,
    provenance_deltas,
    validate_entry,
)
from graph_building.history_wrap import get_history_graph_tools
from kb.quote_spans import SectionRecord
from graph_building.node_history import NodeHistoryLog, viewer_history_events
from kb.node_history import reasoning_history_events
from run_records.context import bound_agent
from run_records.gitinfo import git_snapshot
from run_records.log import read_run_log
from run_records.manifest import load_manifest, start_manifest
from run_records.provenance import load_provenance

S1 = "Pkg/V1/1"
S2 = "Pkg/V1/2"
S3 = "Pkg/V2/1"
S4 = "Pkg/V2/2"
TEXT_A = "alpha threshold is 1 mm in this section."
TEXT_B = "beta threshold is 2 mm in the other section."
TEXT_C = "alpha threshold is 1 mm in this revised section."
REASON = "because the second section states the later threshold"
ACTOR_KEYS = {"agent", "agent_name", "agent_id", "role", "subagent", "actor"}


def _quote(text, section_id, source_id="Guideline", source_version="2018", section="Thresholds"):
    return {
        "text": text,
        "source_id": source_id,
        "source_version": source_version,
        "section_id": section_id,
        "section": section,
        "start": 0,
        "end": len(text),
        "span_kind": "verbatim",
    }


def _env(tmp_path: Path, monkeypatch=None):
    if monkeypatch is not None:
        monkeypatch.setattr(
            "graph_building.node_history.git_snapshot",
            lambda: {"commit": "abc123", "dirty": False},
        )
    kg = GraphBuilder()
    kg.set_persist_quotes(False)
    texts = _SectionTexts()

    def lookup(section_id: str):
        body = texts.get(section_id)
        if body is None:
            return None
        return SectionRecord(
            section_id=section_id,
            text=body,
            source_version=texts.versions.get(section_id, "2018"),
        )

    kg.set_section_record_lookup(lookup)
    history = NodeHistoryLog(tmp_path, agent_name="ShouldNotAppear")
    tools = {tool.name: tool for tool in get_history_graph_tools(kg, history, tmp_path)}
    return kg, history, tools, texts


class _SectionTexts(dict):
    def __init__(self):
        super().__init__()
        self.versions: dict[str, str] = {}


def _remember(texts, section_id, text, source_version="2018"):
    texts[section_id] = text
    versions = getattr(texts, "versions", None)
    if isinstance(versions, dict):
        versions[section_id] = source_version


def _diagnosis(kg, texts, name, description, section_id, text, *, display):
    _remember(texts, section_id, text)
    message = kg.define_diagnosis_node(
        name,
        description,
        [section_id],
        quote=_quote(text, section_id),
        Name=display,
    )
    assert message.startswith("Diagnosis"), message
    return message


def _skipped(tmp_path: Path, reason: str | None = None) -> list[dict]:
    rows = [row for row in read_run_log(tmp_path) if row.get("event") == "history_skipped"]
    if reason is None:
        return rows
    return [row for row in rows if row.get("reason") == reason]


def _counter(tmp_path: Path, source_id: str, name: str) -> int:
    row = (load_provenance(tmp_path).get("sources") or {}).get(source_id) or {}
    return int(row.get(name) or 0)


def _seed_rules(tmp_path: Path, *ids: str) -> None:
    rules = []
    for rule_id in ids:
        rules.append(
            {
                "id": rule_id,
                "statement": "Keep one shared criterion.",
                "scope": "corpus",
                "applies_to": ["diagnosis"],
                "source_ids": ["Guideline"],
                "quote": _quote(TEXT_A, S1),
                "status": "proposed",
            }
        )
    from graph_building.run_state import RULES_STORE, replace_store

    replace_store(tmp_path, RULES_STORE, {"schema_version": 1, "rules": rules})


def _rule_status(tmp_path: Path, rule_id: str) -> str:
    from graph_building.run_state import RULES_STORE, store_payload

    payload = store_payload(tmp_path, RULES_STORE)
    for rule in payload["rules"]:
        if rule["id"] == rule_id:
            return str(rule["status"])
    raise AssertionError(rule_id)


def _without_new_source(tmp_path: Path) -> int:
    path = tmp_path / "run_manifest.json"
    if not path.is_file():
        return 0
    return load_manifest(tmp_path)["conflicts_resolved_without_new_source"]


def _walk_keys(value, found: set[str]) -> None:
    if isinstance(value, dict):
        found.update(str(key) for key in value)
        for item in value.values():
            _walk_keys(item, found)
    elif isinstance(value, list):
        for item in value:
            _walk_keys(item, found)


def _assert_no_actor(history) -> None:
    payload = history._payload()
    text = json.dumps(payload)
    assert "ShouldNotAppear" not in text
    assert "worker-1" not in text
    assert "role-should-not-appear" not in text
    found: set[str] = set()
    _walk_keys(payload, found)
    assert found.isdisjoint(ACTOR_KEYS)


def _base_entry() -> dict:
    return {
        "entry_id": "h1",
        "type": "citation_added",
        "at": "2026-10-19T00:00:00+00:00",
        "run_id": "run",
        "builder_version": {"commit": "abc123", "dirty": False},
        "source_versions": [{"source_id": "Guideline", "version": "2018"}],
        "operations": ["e1"],
        "tool": "add_citation",
        "node": "dx_alpha",
        "quotes": [_quote(TEXT_A, S1)],
    }


def test_schema_accepts_each_type_and_rejects_bad_entries():
    validate_entry(_base_entry())
    preview_entry(
        {
            "type": "citation_added",
            "tool": "add_citation",
            "node": "dx_alpha",
            "quotes": [_quote(TEXT_A, S1)],
            "source_versions": [{"source_id": "Guideline", "version": "2018"}],
        }
    )
    conflict = _base_entry()
    conflict.update(
        {
            "type": "source_conflict_resolved",
            "tool": "resolve_conflict",
            "quotes": [
                _quote(TEXT_A, S1),
                _quote(TEXT_B, S2, source_id="Companion", source_version="2019"),
            ],
            "source_versions": [
                {"source_id": "Guideline", "version": "2018"},
                {"source_id": "Companion", "version": "2019"},
            ],
            "outcome": {"kind": "one_kept", "criterion": "keep alpha", "quote_index": 0},
            "reason": REASON,
        }
    )
    validate_entry(conflict)
    conflict["outcome"] = {
        "kind": "several_kept",
        "kept": [
            {"criterion": "shared formula", "conditions": "group a", "quote_index": 0},
            {"criterion": "shared formula", "conditions": "group b", "quote_index": 1},
        ],
    }
    validate_entry(conflict)
    conflict["outcome"]["kept"][1]["criterion"] = "other formula"
    try:
        validate_entry(conflict)
    except HistorySchemaError as exc:
        assert "one shared formula" in str(exc)
    else:
        raise AssertionError("different formulas were accepted")
    conflict["outcome"]["kept"][1]["criterion"] = "shared formula"
    for kind, extra in (
        ("criterion_refined", {"field": "description", "old": "one", "new": "two"}),
        ("global_rule_applied", {"rule_id": "thresholds", "field": "description", "old": "one", "new": "two"}),
        ("split", {"new_nodes": ["dx_alpha_a", "dx_alpha_b"]}),
        ("merged", {"removed_nodes": ["dx_beta"]}),
        (
            "edition_superseded",
            {
                "wording": "unchanged",
                "quotes": [_quote(TEXT_A, S1), _quote(TEXT_A, S3, source_version="2019")],
                "source_versions": [
                    {"source_id": "Guideline", "version": "2018"},
                    {"source_id": "Guideline", "version": "2019"},
                ],
            },
        ),
        (
            "edge_from_cross_reference",
            {
                "edge": {"from": "dx_alpha", "to": "dx_beta", "relationship": "results_in"},
                "quotes": [_quote(TEXT_A, S1), _quote(TEXT_B, S2)],
                "source_versions": [{"source_id": "Guideline", "version": "2018"}],
            },
        ),
    ):
        entry = _base_entry()
        entry["type"] = kind
        entry.update(extra)
        validate_entry(entry)

    broken = _base_entry()
    broken["agent"] = "V8"
    try:
        validate_entry(broken)
    except HistorySchemaError as exc:
        assert "agent" in str(exc)
    else:
        raise AssertionError("agent field was accepted")

    refined = _base_entry()
    refined.update({"type": "criterion_refined", "field": "description", "old": "same", "new": "same"})
    try:
        validate_entry(refined)
    except HistorySchemaError:
        pass
    else:
        raise AssertionError("old == new was accepted")

    conflict["outcome"] = {"kind": "one_kept", "criterion": "keep alpha", "quote_index": 9}
    try:
        validate_entry(conflict)
    except HistorySchemaError:
        pass
    else:
        raise AssertionError("quote_index out of range was accepted")

    moved = _base_entry()
    moved.update(
        {
            "type": "edition_superseded",
            "wording": "unchanged",
            "quotes": [_quote(TEXT_A, S1), _quote(TEXT_C, S3)],
            "source_versions": [{"source_id": "Guideline", "version": "2018"}],
        }
    )
    try:
        validate_entry(moved)
    except HistorySchemaError:
        pass
    else:
        raise AssertionError("wording mismatch was accepted")

    kept = _base_entry()
    kept["type"] = "source_conflict_resolved"
    kept["outcome"] = {"kind": "one_kept", "criterion": "keep alpha", "quote_index": 0}
    kept["reason"] = REASON
    kept["quotes"] = [
        _quote(TEXT_A, S1),
        _quote(TEXT_B, S2, source_id="Companion", source_version="2019"),
    ]
    kept["source_versions"] = [
        {"source_id": "Guideline", "version": "2018"},
        {"source_id": "Companion", "version": "2019"},
    ]
    assert provenance_deltas(kept) == []
    assert provenance_deltas(kept, credit_sources=[]) == []
    credited = provenance_deltas(kept, credit_sources=["Companion"])
    assert credited == [("Companion", "2019", "conflicts_resolved")]
    both = provenance_deltas(kept, credit_sources=["Guideline", "Companion"])
    assert [item[0] for item in both] == ["Guideline", "Companion"]
    cited = _base_entry()
    assert provenance_deltas(cited)[0][2] == "nodes_recited"
    same = _base_entry()
    same["type"] = "edition_superseded"
    same["wording"] = "unchanged"
    same["quotes"] = [_quote(TEXT_A, S1), _quote(TEXT_A, S3)]
    assert provenance_deltas(same) == []
    reworded = _base_entry()
    reworded["type"] = "edition_superseded"
    reworded["wording"] = "reworded"
    reworded["quotes"] = [_quote(TEXT_A, S3, source_version="2019"), _quote(TEXT_C, S4, source_version="2020")]
    reworded["source_versions"] = [
        {"source_id": "Guideline", "version": "2019"},
        {"source_id": "Guideline", "version": "2020"},
    ]
    assert provenance_deltas(reworded) == [("Guideline", "2020", "nodes_content_changed")]


def test_define_still_writes_a_low_level_operation_and_a_failed_define_writes_nothing(tmp_path, monkeypatch):
    _kg, history, tools, texts = _env(tmp_path, monkeypatch)
    _remember(texts, S1, TEXT_A)
    failed = tools["define_diagnosis_node"].invoke(
        {
            "nodes": {
                "node_name": "dx_alpha",
                "Name": "Alpha",
                "description": "old criterion",
                "thoughts": "",
                "quote": _quote(TEXT_A, S1),
                "sources": [S1],
            }
        }
    )
    assert "thoughts" in failed.lower()
    assert history.events() == []
    assert history.entries() == []
    ok = tools["define_diagnosis_node"].invoke(
        {
            "nodes": {
                "node_name": "dx_alpha",
                "Name": "Alpha",
                "description": "old criterion",
                "thoughts": "Named the criterion from this section.",
                "quote": _quote(TEXT_A, S1),
                "sources": [S1],
            }
        }
    )
    assert "OK dx_alpha" in ok
    event = history.events()[0]
    assert event["op"] == "created"
    assert event["target"] == "node"
    assert event["tool"] == "define_diagnosis_node"
    assert history.entries() == []
    assert _counter(tmp_path, "Guideline", "nodes_created") == 1
    _assert_no_actor(history)


def test_resolve_conflict_one_kept_several_kept_rejected_and_noop(tmp_path, monkeypatch):
    kg, history, tools, texts = _env(tmp_path, monkeypatch)
    _remember(texts, S2, TEXT_B)
    _diagnosis(kg, texts, "dx_alpha", "old criterion", S1, TEXT_A, display="Alpha")
    quotes = [
        _quote(TEXT_A, S1),
        _quote(TEXT_B, S2, source_id="Companion"),
    ]
    rejected = tools["resolve_conflict"].invoke(
        {
            "node_id": "dx_alpha",
            "quotes": quotes,
            "outcome": {"kind": "rejected"},
            "reason": REASON,
        }
    )
    assert rejected.startswith("No change")
    assert history.entries() == []
    assert _skipped(tmp_path, "rejected")
    assert kg.G.nodes["dx_alpha"]["description"] == "old criterion"

    mismatch = tools["resolve_conflict"].invoke(
        {
            "node_id": "dx_alpha",
            "quotes": [_quote("not in the section", S1), _quote(TEXT_B, S2, source_id="Companion")],
            "outcome": {"kind": "one_kept", "criterion": "keep alpha", "quote_index": 0},
            "reason": REASON,
        }
    )
    assert mismatch.startswith("Error")
    assert history.entries() == []
    assert _skipped(tmp_path, "failed")

    missing = tools["resolve_conflict"].invoke(
        {
            "node_id": "missing_node",
            "quotes": quotes,
            "outcome": {"kind": "one_kept", "criterion": "keep alpha", "quote_index": 0},
            "reason": REASON,
        }
    )
    assert missing.startswith("Error")

    kept = tools["resolve_conflict"].invoke(
        {
            "node_id": "dx_alpha",
            "quotes": quotes,
            "outcome": {"kind": "one_kept", "criterion": "keep the alpha threshold", "quote_index": 0},
            "reason": REASON,
        }
    )
    assert not kept.startswith("Error")
    entry = history.entries()[0]
    assert entry["entry_id"] == "h1"
    assert entry["type"] == "source_conflict_resolved"
    assert entry["operations"] == ["e1"]
    assert entry["run_id"] == tmp_path.name
    assert entry["builder_version"] == {"commit": "abc123", "dirty": False}
    assert entry["reason"] == REASON
    assert kg.G.nodes["dx_alpha"]["description"] == "keep the alpha threshold"
    assert kg.G.nodes["dx_alpha"]["sources"] == [S1]
    operation = history.events()[0]
    assert operation["op"] == "edited"
    assert operation["thoughts"] == "Updated the criterion."
    assert TEXT_B not in json.dumps(operation)
    assert REASON not in json.dumps(operation)
    assert {row["source_id"] for row in entry["source_versions"]} == {"Guideline", "Companion"}
    assert _counter(tmp_path, "Guideline", "conflicts_resolved") == 0
    assert _counter(tmp_path, "Companion", "conflicts_resolved") == 1
    assert _counter(tmp_path, "Guideline", "nodes_content_changed") == 0
    assert _without_new_source(tmp_path) == 0

    again = tools["resolve_conflict"].invoke(
        {
            "node_id": "dx_alpha",
            "quotes": quotes,
            "outcome": {"kind": "one_kept", "criterion": "keep the alpha threshold", "quote_index": 0},
            "reason": REASON,
        }
    )
    assert again.startswith("No change")
    assert len(history.entries()) == 1
    assert _skipped(tmp_path, "noop")

    kg.G.nodes["dx_alpha"]["sources"] = [S1]
    different = tools["resolve_conflict"].invoke(
        {
            "node_id": "dx_alpha",
            "quotes": quotes,
            "outcome": {
                "kind": "several_kept",
                "kept": [
                    {"criterion": "alpha criterion", "conditions": "group a", "quote_index": 0},
                    {"criterion": "beta criterion", "conditions": "group b", "quote_index": 1},
                ],
            },
            "reason": REASON,
        }
    )
    assert different.startswith("Error"), different
    assert "split_node" in different
    assert "same formula" in different
    assert len(history.entries()) == 1
    several = tools["resolve_conflict"].invoke(
        {
            "node_id": "dx_alpha",
            "quotes": quotes,
            "field": "description",
            "outcome": {
                "kind": "several_kept",
                "kept": [
                    {"criterion": "shared formula", "conditions": "group a", "quote_index": 0},
                    {"criterion": "shared formula", "conditions": "group b", "quote_index": 1},
                ],
            },
            "reason": REASON,
        }
    )
    assert not several.startswith("Error"), several
    assert kg.G.nodes["dx_alpha"]["description"] == (
        "shared formula when group a; shared formula when group b"
    )
    assert set(kg.G.nodes["dx_alpha"]["sources"]) == {S1, S2}
    assert history.entries()[1]["entry_id"] == "h2"
    assert history.entries()[1]["outcome"]["kind"] == "several_kept"
    _assert_no_actor(history)

    graph = nx.DiGraph()
    graph.add_node("dx_alpha", type="Diagnosis", description="keep the alpha threshold")
    # The pack reads the file from the one-kept moment only if we rebuild it.
    # Use the live file: both kept quotes of the second entry are medical text,
    # and the reason must still stay out of the case file.
    history.snapshot_to(tmp_path / "history_snapshot.json")
    pack = build_case_pack(graph, visualization=[], node_history=tmp_path / "history_snapshot.json")
    case_file = pack["case_file"]
    assert "source_conflict_resolved" not in case_file
    assert REASON not in case_file
    assert TEXT_A in case_file
    blob = json.dumps(pack["excerpts"])
    assert REASON not in blob
    assert "source_conflict_resolved" not in blob


def test_conflict_without_a_new_section_counts_on_the_run_manifest(tmp_path, monkeypatch):
    kg, _history, tools, texts = _env(tmp_path, monkeypatch)
    _remember(texts, S2, TEXT_B, source_version="2019")
    _diagnosis(kg, texts, "dx_alpha", "keep the alpha threshold", S1, TEXT_A, display="Alpha")
    quotes = [
        _quote(TEXT_A, S1),
        _quote(TEXT_B, S2, source_id="Companion", source_version="2019"),
    ]
    start_manifest(tmp_path, git={"commit": "abc123", "dirty": False})
    assert load_manifest(tmp_path)["conflicts_resolved_without_new_source"] == 0
    noop = tools["resolve_conflict"].invoke(
        {
            "node_id": "dx_alpha",
            "quotes": quotes,
            "outcome": {"kind": "one_kept", "criterion": "keep the alpha threshold", "quote_index": 0},
            "reason": REASON,
        }
    )
    assert noop.startswith("No change")
    assert _without_new_source(tmp_path) == 0
    assert load_provenance(tmp_path)["sources"] == {}

    kg.G.nodes["dx_alpha"]["sources"] = [S1, S2]
    resolved = tools["resolve_conflict"].invoke(
        {
            "node_id": "dx_alpha",
            "quotes": quotes,
            "outcome": {"kind": "one_kept", "criterion": "keep the later wording", "quote_index": 0},
            "reason": REASON,
        }
    )
    assert not resolved.startswith("Error"), resolved
    assert not resolved.startswith("No change")
    assert _counter(tmp_path, "Guideline", "conflicts_resolved") == 0
    assert _counter(tmp_path, "Companion", "conflicts_resolved") == 0
    assert load_provenance(tmp_path)["sources"] == {}
    assert load_manifest(tmp_path)["conflicts_resolved_without_new_source"] == 1

    _remember(texts, S4, TEXT_C, source_version="2020")
    credited = tools["resolve_conflict"].invoke(
        {
            "node_id": "dx_alpha",
            "quotes": [
                _quote(TEXT_A, S1),
                _quote(TEXT_C, S4, source_version="2020"),
            ],
            "outcome": {"kind": "one_kept", "criterion": "keep the revised wording", "quote_index": 1},
            "reason": REASON,
        }
    )
    assert not credited.startswith("Error"), credited
    assert _counter(tmp_path, "Guideline", "conflicts_resolved") == 1
    assert _counter(tmp_path, "Companion", "conflicts_resolved") == 0
    assert load_manifest(tmp_path)["conflicts_resolved_without_new_source"] == 1


def test_reasoning_pack_hides_a_rejected_conflict_quote(tmp_path, monkeypatch):
    kg, history, tools, texts = _env(tmp_path, monkeypatch)
    _remember(texts, S2, TEXT_B)
    _diagnosis(kg, texts, "dx_alpha", "old criterion", S1, TEXT_A, display="Alpha")
    tools["resolve_conflict"].invoke(
        {
            "node_id": "dx_alpha",
            "quotes": [
                _quote(TEXT_A, S1),
                _quote(TEXT_B, S2, source_id="Companion"),
            ],
            "outcome": {"kind": "one_kept", "criterion": "keep the alpha threshold", "quote_index": 0},
            "reason": REASON,
        }
    )
    graph = nx.DiGraph()
    graph.add_node("dx_alpha", type="Diagnosis", description="keep the alpha threshold")
    history.snapshot_to(tmp_path / "history_snapshot.json")
    pack = build_case_pack(graph, visualization=[], node_history=tmp_path / "history_snapshot.json")
    blob = json.dumps(pack)
    assert TEXT_A in blob
    assert TEXT_B not in blob
    assert REASON not in blob
    assert "source_conflict_resolved" not in blob
    events = reasoning_history_events(history.to_payload())
    assert events
    assert all(event.get("type") not in {"source_conflict_resolved"} for event in events)
    assert all("outcome" not in event and "reason" not in event for event in events)


def test_read_history_defaults_to_entries_and_operations_are_opt_in(tmp_path, monkeypatch):
    kg, history, tools, texts = _env(tmp_path, monkeypatch)
    _remember(texts, S2, TEXT_B)
    _diagnosis(kg, texts, "dx_alpha", "old criterion", S1, TEXT_A, display="Alpha")
    tools["resolve_conflict"].invoke(
        {
            "node_id": "dx_alpha",
            "quotes": [
                _quote(TEXT_A, S1),
                _quote(TEXT_B, S2, source_id="Companion"),
            ],
            "outcome": {"kind": "one_kept", "criterion": "keep the alpha threshold", "quote_index": 0},
            "reason": REASON,
        }
    )
    default = json.loads(tools["read_history"].invoke({"node_id": "dx_alpha"}))
    assert "entries" in default
    assert "operations" not in default
    assert default["entries"][0]["entry_id"] == "h1"
    assert REASON in json.dumps(default)
    assert TEXT_B in json.dumps(default)
    assert "Updated the criterion." not in json.dumps(default)

    low = json.loads(
        tools["read_history"].invoke({"node_id": "dx_alpha", "include_operations": "operations"})
    )
    assert "operations" in low
    assert "entries" not in low
    assert low["operations"][0]["op"] == "edited"
    assert "Updated the criterion." in json.dumps(low)
    assert REASON not in json.dumps(low)
    assert TEXT_B not in json.dumps(low)

    views = viewer_history_events(history.to_payload())
    assert [row["op"] for row in views] == ["source_conflict_resolved"]
    assert views[0]["event_id"] == "h1"
    assert views[0]["thoughts"] == REASON
    assert views[0]["details"]["entry_id"] == "h1"
    assert views[0]["details"]["outcome"] == {
        "kind": "one_kept",
        "criterion": "keep the alpha threshold",
        "quote_index": 0,
    }
    assert [quote["text"] for quote in views[0]["quotes"]] == [TEXT_A, TEXT_B]


def test_citation_refine_rule_edition_and_cross_reference(tmp_path, monkeypatch):
    kg, history, tools, texts = _env(tmp_path, monkeypatch)
    _diagnosis(kg, texts, "dx_alpha", "old criterion", S1, TEXT_A, display="Alpha")
    _remember(texts, S2, TEXT_B)
    _remember(texts, S3, TEXT_A, source_version="2019")
    _remember(texts, S4, TEXT_C, source_version="2020")
    cited = tools["add_citation"].invoke({"node_id": "dx_alpha", "quote": _quote(TEXT_B, S2)})
    assert not cited.startswith("Error"), cited
    assert S2 in kg.G.nodes["dx_alpha"]["sources"]
    assert kg.G.nodes["dx_alpha"]["description"] == "old criterion"
    assert history.entries()[-1]["type"] == "citation_added"
    assert _counter(tmp_path, "Guideline", "nodes_recited") == 1
    again = tools["add_citation"].invoke({"node_id": "dx_alpha", "quote": _quote(TEXT_B, S2)})
    assert again.startswith("No change")
    assert _counter(tmp_path, "Guideline", "nodes_recited") == 1
    assert len([entry for entry in history.entries() if entry["type"] == "citation_added"]) == 1

    refined = tools["refine_criterion"].invoke(
        {
            "node_id": "dx_alpha",
            "field": "description",
            "old": "old criterion",
            "new": "narrower criterion",
            "quote": _quote(TEXT_A, S1),
        }
    )
    assert not refined.startswith("Error"), refined
    assert kg.G.nodes["dx_alpha"]["description"] == "narrower criterion"
    assert history.entries()[-1]["type"] == "criterion_refined"
    assert history.entries()[-1]["old"] == "old criterion"
    assert history.entries()[-1]["new"] == "narrower criterion"
    assert _counter(tmp_path, "Guideline", "nodes_content_changed") == 1
    stale = tools["refine_criterion"].invoke(
        {
            "node_id": "dx_alpha",
            "field": "description",
            "old": "old criterion",
            "new": "something else",
            "quote": _quote(TEXT_A, S1),
        }
    )
    assert stale.startswith("Error")
    assert len([entry for entry in history.entries() if entry["type"] == "criterion_refined"]) == 1

    _seed_rules(tmp_path, "thresholds", "other_rule")
    ruled = tools["apply_global_rule"].invoke(
        {
            "node_id": "dx_alpha",
            "rule_id": "thresholds",
            "field": "description",
            "old": "narrower criterion",
            "new": "rule criterion",
            "quote": _quote(TEXT_A, S1),
        }
    )
    assert not ruled.startswith("Error"), ruled
    assert history.entries()[-1]["type"] == "global_rule_applied"
    assert history.entries()[-1]["rule_id"] == "thresholds"
    same_value = tools["apply_global_rule"].invoke(
        {
            "node_id": "dx_alpha",
            "rule_id": "other_rule",
            "field": "description",
            "old": "rule criterion",
            "new": "rule criterion",
            "quote": _quote(TEXT_A, S1),
        }
    )
    assert same_value.startswith("No change")
    assert len([entry for entry in history.entries() if entry["type"] == "global_rule_applied"]) == 1
    assert _rule_status(tmp_path, "thresholds") == "applied"
    assert _rule_status(tmp_path, "other_rule") == "proposed"

    combined = TEXT_A + "\n" + TEXT_C
    _remember(texts, S1, combined)
    kg._section_text_cache.clear()
    entries_before = len(history.entries())
    same_section = tools["supersede_edition"].invoke(
        {
            "node_id": "dx_alpha",
            "old_quote": _quote(TEXT_A, S1),
            "new_quote": {
                "text": TEXT_C,
                "source_id": "Guideline",
                "source_version": "2018",
                "section_id": S1,
                "section": "Thresholds",
                "start": len(TEXT_A) + 1,
                "end": len(TEXT_A) + 1 + len(TEXT_C),
                "span_kind": "verbatim",
            },
            "wording": "reworded",
        }
    )
    assert same_section.startswith("No change"), same_section
    assert len(history.entries()) == entries_before
    _remember(texts, S1, TEXT_A)
    kg._section_text_cache.clear()

    moved = tools["supersede_edition"].invoke(
        {
            "node_id": "dx_alpha",
            "old_quote": _quote(TEXT_A, S1),
            "new_quote": _quote(TEXT_A, S3, source_version="2019"),
            "wording": "unchanged",
        }
    )
    assert not moved.startswith("Error"), moved
    assert S1 not in kg.G.nodes["dx_alpha"]["sources"]
    assert S3 in kg.G.nodes["dx_alpha"]["sources"]
    assert history.entries()[-1]["wording"] == "unchanged"
    content_before = _counter(tmp_path, "Guideline", "nodes_content_changed")
    reworded = tools["supersede_edition"].invoke(
        {
            "node_id": "dx_alpha",
            "old_quote": _quote(TEXT_A, S3, source_version="2019"),
            "new_quote": _quote(TEXT_C, S4, source_version="2020"),
            "wording": "reworded",
        }
    )
    assert not reworded.startswith("Error"), reworded
    assert S4 in kg.G.nodes["dx_alpha"]["sources"]
    assert history.entries()[-1]["wording"] == "reworded"
    assert _counter(tmp_path, "Guideline", "nodes_content_changed") == content_before + 1
    already = tools["supersede_edition"].invoke(
        {
            "node_id": "dx_alpha",
            "old_quote": _quote(TEXT_A, S3, source_version="2019"),
            "new_quote": _quote(TEXT_C, S4, source_version="2020"),
            "wording": "reworded",
        }
    )
    assert already.startswith("No change")

    _diagnosis(kg, texts, "dx_beta", "other criterion", S2, TEXT_B, display="Beta")
    linked = tools["link_cross_reference"].invoke(
        {
            "from": "dx_alpha",
            "to": "dx_beta",
            "relationship": "results_in",
            "from_section": _quote(TEXT_C, S4, source_version="2020"),
            "to_section": _quote(TEXT_B, S2),
        }
    )
    assert not linked.startswith("Error"), linked
    assert kg.G.get_edge_data("dx_alpha", "dx_beta")["relationship"] == "results_in"
    assert history.entries()[-1]["type"] == "edge_from_cross_reference"
    assert history.entries()[-1]["edge"]["from"] == "dx_alpha"
    assert history.entries()[-1]["edge"]["to"] == "dx_beta"
    edge_view = json.loads(tools["read_history"].invoke({"node_id": "dx_alpha->dx_beta"}))
    assert edge_view["entries"][0]["type"] == "edge_from_cross_reference"
    node_view = json.loads(tools["read_history"].invoke({"node_id": "dx_alpha", "edge_to": "dx_beta"}))
    assert node_view["target"] == "dx_alpha->dx_beta"
    repeated = tools["link_cross_reference"].invoke(
        {
            "from": "dx_alpha",
            "to": "dx_beta",
            "relationship": "results_in",
            "from_section": _quote(TEXT_C, S4, source_version="2020"),
            "to_section": _quote(TEXT_B, S2),
        }
    )
    assert repeated.startswith("No change")
    changed = tools["link_cross_reference"].invoke(
        {
            "from": "dx_alpha",
            "to": "dx_beta",
            "relationship": "qualifies",
            "from_section": _quote(TEXT_C, S4, source_version="2020"),
            "to_section": _quote(TEXT_B, S2),
        }
    )
    assert not changed.startswith("Error"), changed
    assert kg.G.get_edge_data("dx_alpha", "dx_beta")["relationship"] == "qualifies"
    assert _counter(tmp_path, "Guideline", "conflicts_resolved") == 0
    _assert_no_actor(history)


def test_split_and_merge_write_entries_and_failed_calls_do_not(tmp_path, monkeypatch):
    kg, history, tools, texts = _env(tmp_path, monkeypatch)
    _diagnosis(kg, texts, "dx_alpha", "old criterion", S1, TEXT_A, display="Alpha")
    _remember(texts, S2, TEXT_B)
    partial_name = kg.define_diagnosis_node(
        "dx_alpha_a",
        "group a when age under 40",
        [S1],
        quote=_quote(TEXT_A, S1),
        Name="Alpha A",
    )
    assert not partial_name.startswith("Error")
    blocked = tools["split_node"].invoke(
        {
            "node_id": "dx_alpha",
            "quote": _quote(TEXT_A, S1),
            "parts": [
                {"node_id": "dx_alpha_a", "Name": "Alpha A", "criterion": "group a", "conditions": "age under 40"},
                {"node_id": "dx_alpha_b", "Name": "Alpha B", "criterion": "group b"},
            ],
        }
    )
    assert blocked.startswith("Error")
    assert not kg.G.has_node("dx_alpha_b")
    assert history.entries() == []
    kg.delete_node("dx_alpha_a")

    split = tools["split_node"].invoke(
        {
            "node_id": "dx_alpha",
            "quote": _quote(TEXT_A, S1),
            "parts": [
                {"node_id": "dx_alpha_a", "Name": "Alpha A", "criterion": "group a", "conditions": "age under 40"},
                {"node_id": "dx_alpha_b", "Name": "Alpha B", "criterion": "group b"},
            ],
        }
    )
    assert not split.startswith("Error"), split
    assert kg.G.has_node("dx_alpha")
    assert kg.G.nodes["dx_alpha_a"]["description"] == "group a when age under 40"
    assert kg.G.nodes["dx_alpha_b"]["description"] == "group b"
    child_edge = kg.G.get_edge_data("dx_alpha_a", "dx_alpha")
    assert child_edge["relationship"] == "subtype_of"
    assert child_edge["relation"] == "subtype_of"
    assert S1 in child_edge["sources"]
    assert kg.G.get_edge_data("dx_alpha_b", "dx_alpha")["relationship"] == "subtype_of"
    entry = history.entries()[-1]
    assert entry["type"] == "split"
    assert entry["new_nodes"] == ["dx_alpha_a", "dx_alpha_b"]
    assert entry["entry_id"] == "h1"
    child_view = json.loads(tools["read_history"].invoke({"node_id": "dx_alpha_a"}))
    assert child_view["entries"][0]["entry_id"] == "h1"
    parent_ops = json.loads(
        tools["read_history"].invoke({"node_id": "dx_alpha", "include_operations": True})
    )
    assert any(op["node"] == "dx_alpha_a" and op["op"] == "created" for op in parent_ops["operations"])
    assert any(
        op.get("target") == "edge"
        and op.get("op") == "created"
        and op.get("edge") == {"from": "dx_alpha_a", "to": "dx_alpha", "relationship": "subtype_of"}
        for op in parent_ops["operations"]
    )
    assert _counter(tmp_path, "Guideline", "nodes_content_changed") == 1
    assert _counter(tmp_path, "Guideline", "nodes_created") == 2
    repeat = tools["split_node"].invoke(
        {
            "node_id": "dx_alpha",
            "quote": _quote(TEXT_A, S1),
            "parts": [
                {"node_id": "dx_alpha_a", "Name": "Alpha A", "criterion": "group a", "conditions": "age under 40"},
                {"node_id": "dx_alpha_b", "Name": "Alpha B", "criterion": "group b"},
            ],
        }
    )
    assert repeat.startswith("No change")

    _diagnosis(kg, texts, "dx_beta", "beta criterion", S2, TEXT_B, display="Beta")
    merged = tools["merge_nodes"].invoke(
        {
            "node_ids": ["dx_alpha_a", "dx_beta"],
            "new_node_id": "dx_joined",
            "new_description": "joined criterion",
            "Name": "Joined",
            "thoughts": "The two sections state one criterion.",
            "quote": [_quote(TEXT_A, S1), _quote(TEXT_B, S2, source_id="Companion")],
        }
    )
    assert not merged.startswith("Error"), merged
    assert kg.G.has_node("dx_joined")
    assert not kg.G.has_node("dx_alpha_a")
    assert not kg.G.has_node("dx_beta")
    merge_entry = history.entries()[-1]
    assert merge_entry["type"] == "merged"
    assert set(merge_entry["removed_nodes"]) == {"dx_alpha_a", "dx_beta"}
    assert TEXT_A in json.dumps(merge_entry["quotes"])
    assert TEXT_B in json.dumps(merge_entry["quotes"])
    deleted = [event for event in history.events() if event["op"] == "deleted" and event["target"] == "node"]
    assert deleted
    assert all(event["sources"] == [] for event in deleted)
    assert _counter(tmp_path, "Guideline", "nodes_merged") == 1
    assert _counter(tmp_path, "Companion", "nodes_merged") == 1
    assert _counter(tmp_path, "Guideline", "nodes_created") == 3
    assert _counter(tmp_path, "Companion", "nodes_created") == 1
    _assert_no_actor(history)


def test_new_merge_survivor_counts_nodes_created_and_an_existing_survivor_does_not(tmp_path, monkeypatch):
    kg, history, tools, texts = _env(tmp_path, monkeypatch)
    _diagnosis(kg, texts, "dx_alpha", "old criterion", S1, TEXT_A, display="Alpha")
    _diagnosis(kg, texts, "dx_beta", "beta criterion", S2, TEXT_B, display="Beta")
    _remember(texts, S2, TEXT_B)
    _remember(texts, S3, TEXT_C, source_version="2019")
    merged = tools["merge_nodes"].invoke(
        {
            "node_ids": ["dx_alpha", "dx_beta"],
            "new_node_id": "dx_joined",
            "new_description": "joined criterion",
            "Name": "Joined",
            "thoughts": "The two sections state one criterion.",
            "quote": [
                _quote(TEXT_A, S1),
                _quote(TEXT_C, S3, source_version="2019"),
                _quote(TEXT_B, S2, source_id="Companion"),
            ],
        }
    )
    assert not merged.startswith("Error"), merged
    assert history.entries()[-1]["type"] == "merged"
    assert _counter(tmp_path, "Guideline", "nodes_created") == 1
    assert _counter(tmp_path, "Companion", "nodes_created") == 1
    assert _counter(tmp_path, "Guideline", "nodes_merged") == 1
    assert _counter(tmp_path, "Companion", "nodes_merged") == 1
    assert load_provenance(tmp_path)["sources"]["Guideline"]["version"] == "2019"
    created = [
        event
        for event in history.events()
        if event.get("op") == "created" and event.get("node") == "dx_joined"
    ]
    assert len(created) == 1

    _diagnosis(kg, texts, "dx_gamma", "gamma criterion", S1, TEXT_A, display="Gamma")
    kept = tools["merge_nodes"].invoke(
        {
            "node_ids": ["dx_joined", "dx_gamma"],
            "new_node_id": "dx_joined",
            "new_description": "joined criterion still",
            "Name": "Joined",
            "thoughts": "The existing node keeps the criterion.",
            "quote": [_quote(TEXT_A, S1), _quote(TEXT_B, S2, source_id="Companion")],
        }
    )
    assert not kept.startswith("Error"), kept
    assert kg.G.has_node("dx_joined")
    assert not kg.G.has_node("dx_gamma")
    assert history.entries()[-1]["removed_nodes"] == ["dx_gamma"]
    survivor = [
        event
        for event in history.events()
        if event.get("node") == "dx_joined" and event.get("entry_id") == history.entries()[-1]["entry_id"]
    ]
    assert survivor and all(event.get("op") == "edited" for event in survivor if event.get("target") == "node")
    assert _counter(tmp_path, "Guideline", "nodes_created") == 1
    assert _counter(tmp_path, "Companion", "nodes_created") == 1
    assert _counter(tmp_path, "Guideline", "nodes_merged") == 2
    assert _counter(tmp_path, "Companion", "nodes_merged") == 2


def test_delete_writes_low_level_operations_only(tmp_path, monkeypatch):
    kg, history, tools, texts = _env(tmp_path, monkeypatch)
    _diagnosis(kg, texts, "dx_alpha", "old criterion", S1, TEXT_A, display="Alpha")
    _diagnosis(kg, texts, "dx_beta", "other criterion", S2, TEXT_B, display="Beta")
    _remember(texts, S2, TEXT_B)
    kg.add_or_update_edge("dx_alpha", "dx_beta", "results_in", [S1])
    before = len(history.events())
    missing = tools["delete_node"].invoke({"node_ids": "missing_node"})
    assert "failed" in missing
    assert len(history.events()) == before
    assert _skipped(tmp_path, "failed")
    removed = tools["delete_node"].invoke({"node_ids": "dx_alpha"})
    assert "OK dx_alpha" in removed
    assert not kg.G.has_node("dx_alpha")
    ops = history.events()
    assert any(event["op"] == "deleted" and event["target"] == "edge" for event in ops)
    assert any(event["op"] == "deleted" and event["target"] == "node" and event["node"] == "dx_alpha" for event in ops)
    assert history.entries() == []
    _assert_no_actor(history)


def test_builder_version_matches_git_snapshot_and_ids_survive_a_copy(tmp_path):
    kg, history, tools, texts = _env(tmp_path)
    _diagnosis(kg, texts, "dx_alpha", "old criterion", S1, TEXT_A, display="Alpha")
    _remember(texts, S2, TEXT_B)
    tools["add_citation"].invoke({"node_id": "dx_alpha", "quote": _quote(TEXT_B, S2)})
    entry = history.entries()[0]
    assert entry["builder_version"] == git_snapshot()
    assert entry["entry_id"] == "h1"
    dest = tmp_path / "history_copy.json"
    history.snapshot_to(dest)
    copied = json.loads(dest.read_text(encoding="utf-8"))
    assert copied["entries"][0]["entry_id"] == "h1"
    assert copied["schema_version"] == 2


def test_run_log_records_the_actor_and_history_does_not(tmp_path, monkeypatch):
    _kg, history, tools, texts = _env(tmp_path, monkeypatch)
    _remember(texts, S1, TEXT_A)
    _remember(texts, S2, TEXT_B)
    with bound_agent(tmp_path, agent_id="worker-1", role="role-should-not-appear", parent_id="parent-9"):
        failed = tools["resolve_conflict"].invoke(
            {
                "node_id": "missing_node",
                "quotes": [_quote(TEXT_A, S1), _quote(TEXT_B, S2)],
                "outcome": {"kind": "one_kept", "criterion": "keep alpha", "quote_index": 0},
                "reason": REASON,
            }
        )
    assert failed.startswith("Error")
    row = _skipped(tmp_path, "failed")[-1]
    assert row["agent_id"] == "worker-1"
    assert row["role"] == "role-should-not-appear"
    assert row["parent_id"] == "parent-9"
    assert "worker-1" not in json.dumps(history._payload())


def test_several_kept_does_not_rewrite_a_shared_formula(tmp_path, monkeypatch):
    kg, _history, tools, texts = _env(tmp_path, monkeypatch)
    _remember(texts, S1, TEXT_A)
    _remember(texts, S2, TEXT_B)
    made = kg.define_rule_node(
        "rate_rule",
        "heart_rate > 50",
        "old description",
        [S1],
        quote=_quote(TEXT_A, S1),
        Name="Rate Rule",
    )
    assert not made.startswith("Error"), made
    shared = "heart_rate > 50"
    result = tools["resolve_conflict"].invoke(
        {
            "node_id": "rate_rule",
            "field": "formula",
            "quotes": [
                _quote(TEXT_A, S1),
                _quote(TEXT_B, S2, source_id="Companion"),
            ],
            "outcome": {
                "kind": "several_kept",
                "kept": [
                    {"criterion": shared, "conditions": "age under 40", "quote_index": 0},
                    {"criterion": shared, "conditions": "age at least 40", "quote_index": 1},
                ],
            },
            "reason": REASON,
        }
    )
    assert not result.startswith("Error"), result
    assert kg.G.nodes["rate_rule"]["formula"] == shared
    assert kg.G.nodes["rate_rule"]["description"] == (
        "heart_rate > 50 when age under 40; heart_rate > 50 when age at least 40"
    )


def test_split_links_follow_relationship_rules(tmp_path, monkeypatch):
    kg, history, tools, texts = _env(tmp_path, monkeypatch)
    _remember(texts, S1, TEXT_A)
    quote = _quote(TEXT_A, S1)
    ecg = kg.define_ecg_node(
        "rate_band",
        float,
        "heart_rate > 50",
        "rate band",
        [S1],
        quote=quote,
        Name="Rate Band",
    )
    assert not ecg.startswith("Error"), ecg
    split_ecg = tools["split_node"].invoke(
        {
            "node_id": "rate_band",
            "field": "formula",
            "quote": quote,
            "parts": [
                {"node_id": "rate_low", "Name": "Rate Low", "criterion": "heart_rate > 40"},
                {"node_id": "rate_high", "Name": "Rate High", "criterion": "heart_rate > 90"},
            ],
        }
    )
    assert not split_ecg.startswith("Error"), split_ecg
    assert kg.G.has_node("rate_band")
    assert kg.G.get_edge_data("rate_low", "rate_band")["relationship"] == "derived_from"
    assert kg.G.get_edge_data("rate_high", "rate_band")["relationship"] == "derived_from"

    rule = kg.define_rule_node(
        "rate_rule",
        "heart_rate > 50",
        "rate rule",
        [S1],
        quote=quote,
        Name="Rate Rule",
    )
    assert not rule.startswith("Error"), rule
    split_rule = tools["split_node"].invoke(
        {
            "node_id": "rate_rule",
            "field": "description",
            "quote": quote,
            "parts": [
                {"node_id": "rate_rule_low", "Name": "Rate Rule Low", "criterion": "low band"},
                {"node_id": "rate_rule_high", "Name": "Rate Rule High", "criterion": "high band"},
            ],
        }
    )
    assert not split_rule.startswith("Error"), split_rule
    assert kg.G.has_node("rate_rule")
    assert kg.G.get_edge_data("rate_rule_low", "rate_rule")["relationship"] == "triggers"
    assert kg.G.nodes["rate_rule_low"]["formula"] == "heart_rate > 50"

    note = kg.define_qualifier_node(
        "pace_note",
        "pacing note",
        [S1],
        "always",
        quote=quote,
        Name="Pace Note",
    )
    assert not note.startswith("Error"), note
    split_note = tools["split_node"].invoke(
        {
            "node_id": "pace_note",
            "field": "text",
            "quote": quote,
            "parts": [
                {"node_id": "pace_early", "Name": "Pace Early", "criterion": "early note"},
                {"node_id": "pace_late", "Name": "Pace Late", "criterion": "late note"},
            ],
        }
    )
    assert not split_note.startswith("Error"), split_note
    assert kg.G.has_node("pace_note")
    assert kg.G.get_edge_data("pace_early", "pace_note")["relationship"] == "qualifies"

    _diagnosis(kg, texts, "dx_family", "family criterion", S1, TEXT_A, display="Family")
    split_dx = tools["split_node"].invoke(
        {
            "node_id": "dx_family",
            "quote": quote,
            "parts": [
                {"node_id": "dx_family_a", "Name": "Family A", "criterion": "group a"},
                {"node_id": "dx_family_b", "Name": "Family B", "criterion": "group b"},
            ],
        }
    )
    assert not split_dx.startswith("Error"), split_dx
    assert kg.G.has_node("dx_family")
    family_edge = kg.G.get_edge_data("dx_family_a", "dx_family")
    assert family_edge["relationship"] == "subtype_of"
    assert family_edge["relation"] == "subtype_of"
    edge_ops = [
        event
        for event in history.events()
        if event.get("target") == "edge" and event.get("tool") == "split_node"
    ]
    assert {event["edge"]["relationship"] for event in edge_ops} == {
        "derived_from",
        "triggers",
        "qualifies",
        "subtype_of",
    }


def test_link_cross_reference_records_subtype_of(tmp_path, monkeypatch):
    kg, history, tools, texts = _env(tmp_path, monkeypatch)
    _diagnosis(kg, texts, "dx_child", "specific criterion", S1, TEXT_A, display="Child")
    _diagnosis(kg, texts, "dx_parent", "broader criterion", S2, TEXT_B, display="Parent")
    _remember(texts, S4, TEXT_C, source_version="2020")
    linked = tools["link_cross_reference"].invoke(
        {
            "from": "dx_child",
            "to": "dx_parent",
            "relationship": "subtype_of",
            "from_section": _quote(TEXT_C, S4, source_version="2020"),
            "to_section": _quote(TEXT_B, S2),
        }
    )
    assert not linked.startswith("Error"), linked
    edge = kg.G.get_edge_data("dx_child", "dx_parent")
    assert edge["relationship"] == "subtype_of"
    assert edge["relation"] == "subtype_of"
    entry = history.entries()[-1]
    assert entry["type"] == "edge_from_cross_reference"
    assert entry["edge"] == {"from": "dx_child", "to": "dx_parent", "relationship": "subtype_of"}
    _assert_no_actor(history)
    cycle = tools["link_cross_reference"].invoke(
        {
            "from": "dx_parent",
            "to": "dx_child",
            "relationship": "subtype_of",
            "from_section": _quote(TEXT_B, S2),
            "to_section": _quote(TEXT_C, S4, source_version="2020"),
        }
    )
    assert cycle.startswith("Error")
    assert "cycle" in cycle
    assert not kg.G.has_edge("dx_parent", "dx_child")
    assert len(history.entries()) == 1


def test_viewer_projection_keeps_unattached_operations():
    payload = {
        "schema_version": 2,
        "events": [
            {
                "event_id": "e1",
                "op": "created",
                "target": "node",
                "node": "Rule_1",
                "agent": "V7",
                "thoughts": "Created the rule.",
                "quotes": [_quote("snippet", "2", source_id="Book", source_version="1")],
                "sources": ["2"],
            }
        ],
    }
    rows = viewer_history_events(payload)
    assert rows[0]["op"] == "created"
    assert rows[0]["quotes"][0]["text"] == "snippet"
    assert rows[0]["quotes"][0]["section_id"] == "2"
    assert "agent" not in rows[0]
