"""Global rules: record, verify, apply, and keep them off the reasoning pack."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx

from reasoning.pack import build_case_pack
from graph_building.GraphBuilder import GraphBuilder
from graph_building.checkpointing import CheckpointManager
from graph_building.continuation import ARTIFACTS, copy_continuation_artifacts
from graph_building.corpus import SourceCatalog
from graph_building.global_rules import get_global_rule_tools
from graph_building.run_state import RULES_STORE, store_payload
from graph_building.history_wrap import get_history_graph_tools
from graph_building.node_history import NodeHistoryLog
from graph_building.paths import GLOBAL_RULES_FILENAME, PLAYBOOK_FILENAME, SECTION_LEDGER_FILENAME
from kb.quote_spans import SectionRecord
from graph_building.runner import apply_fork

TEXT = "The criterion is stated once in this section."
SID = "Guide/V1/1"
OTHER = "Notes/V1/2"
OTHER_TEXT = "A second section states the same kind of criterion."
STATEMENT = "Define each shared measurement once and link the diagnoses that use it."
RULE_STATEMENT = "Link every diagnosis that uses a shared measurement to one criterion."


def _plant_legacy_playbook_in_manifest(run_dir: Path, bullets: list[dict]) -> None:
    """Simulate a pre-STA-410 manifest row without the live playbook store."""
    from graph_building.run_state import (
        PLAYBOOK_STORE,
        Persister,
        _sha256,
        dumps_json,
        write_bytes_atomic,
    )

    payload = {"schema_version": 1, "bullets": bullets}
    data = dumps_json(payload)
    persister = Persister(run_dir)
    listed = persister.list_manifest_paths()
    assert listed, "manifest required to plant legacy playbook"
    version, _path = listed[0]
    manifest_path = persister.state_dir / f"manifest.v{version:06d}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    relative = f"playbook.v{version:06d}.json"
    write_bytes_atomic(persister.state_dir / relative, data)
    files = manifest.get("files")
    if not isinstance(files, dict):
        files = {}
        manifest["files"] = files
    files[PLAYBOOK_STORE] = {
        "path": relative,
        "sha256": _sha256(data),
        "bytes": len(data),
    }
    write_bytes_atomic(manifest_path, dumps_json(manifest))


def _record() -> SectionRecord:
    return SectionRecord(
        section_id=SID,
        text=TEXT,
        source_id="Guide",
        source_version="2018",
        section="Criteria",
    )


def _lookup(*records: SectionRecord):
    index = {record.section_id: record for record in records}

    def lookup(section_id: str):
        return index.get(section_id)

    return lookup


def _span(text: str = TEXT, section_id: str = SID, source_id: str = "Guide") -> dict:
    return {
        "text": text,
        "source_id": source_id,
        "source_version": "2018",
        "section_id": section_id,
        "section": "Criteria",
        "start": 0,
        "end": len(text),
        "span_kind": "verbatim",
    }


def _tools(tmp_path: Path, lookup=None):
    if lookup is None:
        lookup = _lookup(_record())
    return {tool.name: tool for tool in get_global_rule_tools(tmp_path, lookup)}


def _args(**overrides):
    payload = {
        "rule_id": "shared_criterion",
        "statement": STATEMENT,
        "scope": "corpus",
        "applies_to": ["diagnosis"],
        "quote": {"section_id": SID, "start": 0, "end": len(TEXT)},
    }
    payload.update(overrides)
    return payload


def _rules(tmp_path: Path) -> list[dict]:
    return store_payload(tmp_path, RULES_STORE)["rules"]


def _status(tmp_path: Path, rule_id: str = "shared_criterion") -> str:
    for rule in _rules(tmp_path):
        if rule["id"] == rule_id:
            return str(rule["status"])
    raise AssertionError(rule_id)


def test_record_list_and_update_keep_a_verified_span(tmp_path: Path):
    tools = _tools(tmp_path)
    schema = tools["record_global_rule"].args_schema.model_json_schema()
    assert "scope" in schema["required"]
    assert "source_ids" not in schema["required"]

    missing_scope = tools["record_global_rule"].invoke(_args(scope=""))
    assert missing_scope.startswith("Error: field \"scope\":")
    assert "Allowed:" in missing_scope
    assert not (tmp_path / GLOBAL_RULES_FILENAME).exists()

    bad_id = tools["record_global_rule"].invoke(_args(rule_id="Shared"))
    assert bad_id.startswith("Error: field \"rule_id\":")
    assert "Allowed:" in bad_id

    two_sentences = tools["record_global_rule"].invoke(
        _args(statement="Use one node. Then use another.")
    )
    assert two_sentences.startswith("Error: field \"statement\":")
    assert "Allowed:" in two_sentences

    recorded = tools["record_global_rule"].invoke(_args())
    assert recorded.startswith("Recorded rule shared_criterion"), recorded
    stored = _rules(tmp_path)[0]
    assert stored["status"] == "proposed"
    assert stored["scope"] == "corpus"
    assert stored["source_ids"] == ["Guide"]
    quote = stored["quote"]
    assert quote["text"] == TEXT
    assert quote["source_id"] == "Guide"
    assert quote["source_version"] == "2018"
    assert quote["section_id"] == SID
    assert quote["start"] == 0
    assert quote["end"] == len(TEXT)
    assert quote["span_kind"] == "verbatim"

    listed = json.loads(tools["list_global_rules"].invoke({}))
    assert listed == [
        {
            "id": "shared_criterion",
            "scope": "corpus",
            "status": "proposed",
            "statement": STATEMENT,
            "applies_to": ["diagnosis"],
        }
    ]

    decimal = tools["record_global_rule"].invoke(
        _args(statement="Keep version 2.0.", quote=_span())
    )
    assert decimal.startswith("Updated rule"), decimal
    assert _status(tmp_path) == "proposed"
    assert _rules(tmp_path)[0]["statement"] == "Keep version 2.0."
    assert _rules(tmp_path)[0]["quote"]["text"] == TEXT


def test_bad_quote_span_is_rejected(tmp_path: Path):
    tools = _tools(tmp_path)
    out_of_range = tools["record_global_rule"].invoke(
        _args(quote={"section_id": SID, "start": 0, "end": len(TEXT) + 5})
    )
    assert out_of_range.startswith("Error: field \"quote\":")
    assert "out of range" in out_of_range
    assert "Allowed:" in out_of_range
    assert not (tmp_path / GLOBAL_RULES_FILENAME).exists()

    mismatch = tools["record_global_rule"].invoke(
        _args(quote={**_span(), "text": "not the section text"})
    )
    assert mismatch.startswith("Error: field \"quote\":")
    assert "Allowed:" in mismatch
    assert not (tmp_path / GLOBAL_RULES_FILENAME).exists()

    unknown = tools["record_global_rule"].invoke(
        _args(quote={"section_id": "missing/V1/1", "start": 0, "end": 1})
    )
    assert unknown.startswith("Error: field \"quote")
    assert "Allowed:" in unknown


def test_source_ids_come_from_spans_when_omitted(tmp_path: Path):
    other = SectionRecord(
        section_id=OTHER,
        text=OTHER_TEXT,
        source_id="Notes",
        source_version="2018",
        section="Notes",
    )
    tools = _tools(tmp_path, _lookup(_record(), other))
    omitted = tools["record_global_rule"].invoke(
        _args(
            quote=[
                {"section_id": SID, "start": 0, "end": len(TEXT)},
                {"section_id": OTHER, "start": 0, "end": len(OTHER_TEXT)},
            ]
        )
    )
    assert omitted.startswith("Recorded"), omitted
    stored = _rules(tmp_path)[0]
    assert stored["source_ids"] == ["Guide", "Notes"]
    assert isinstance(stored["quote"], list)
    assert stored["quote"][1]["source_id"] == "Notes"

    rejected = tools["record_global_rule"].invoke(
        _args(
            rule_id="partial_sources",
            source_ids=["Guide"],
            quote=[
                {"section_id": SID, "start": 0, "end": len(TEXT)},
                {"section_id": OTHER, "start": 0, "end": len(OTHER_TEXT)},
            ],
        )
    )
    assert rejected.startswith("Error: field \"source_ids\":")
    assert "Allowed:" in rejected
    assert [rule["id"] for rule in _rules(tmp_path)] == ["shared_criterion"]


def test_apply_needs_a_known_rule_and_marks_applied_only_after_a_real_entry(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "graph_building.node_history.git_snapshot",
        lambda: {"commit": "abc123", "dirty": False},
    )
    record = _record()
    lookup = _lookup(record)
    tools = _tools(tmp_path, lookup)
    assert tools["record_global_rule"].invoke(_args()).startswith("Recorded")

    kg = GraphBuilder()
    kg.set_persist_quotes(False)
    kg.set_section_record_lookup(lookup)
    created = kg.define_diagnosis_node(
        "dx_alpha",
        "old criterion",
        [SID],
        quote=_span(),
        Name="Alpha",
    )
    assert created.startswith("Diagnosis"), created
    history = NodeHistoryLog(tmp_path, agent_name="ShouldNotAppear")
    graph_tools = {tool.name: tool for tool in get_history_graph_tools(kg, history, tmp_path)}

    unknown = graph_tools["apply_global_rule"].invoke(
        {
            "node_id": "dx_alpha",
            "rule_id": "missing_rule",
            "field": "description",
            "old": "old criterion",
            "new": "shared criterion",
            "quote": _span(),
        }
    )
    assert unknown.startswith("Error: field \"rule_id\":")
    assert "shared_criterion" in unknown
    assert "Allowed:" in unknown
    assert _status(tmp_path) == "proposed"
    assert history.entries() == []

    noop = graph_tools["apply_global_rule"].invoke(
        {
            "node_id": "dx_alpha",
            "rule_id": "shared_criterion",
            "field": "description",
            "old": "old criterion",
            "new": "old criterion",
            "quote": _span(),
        }
    )
    assert noop.startswith("No change"), noop
    assert _status(tmp_path) == "proposed"
    assert history.entries() == []

    bad_quote = graph_tools["apply_global_rule"].invoke(
        {
            "node_id": "dx_alpha",
            "rule_id": "shared_criterion",
            "field": "description",
            "old": "old criterion",
            "new": "shared criterion",
            "quote": {**_span(), "end": len(TEXT) + 4},
        }
    )
    assert bad_quote.startswith("Error"), bad_quote
    assert _status(tmp_path) == "proposed"
    assert history.entries() == []

    applied = graph_tools["apply_global_rule"].invoke(
        {
            "node_id": "dx_alpha",
            "rule_id": "shared_criterion",
            "field": "description",
            "old": "old criterion",
            "new": "shared criterion",
            "quote": _span(),
        }
    )
    assert not applied.startswith("Error"), applied
    assert kg.G.nodes["dx_alpha"]["description"] == "shared criterion"
    assert history.entries()[-1]["type"] == "global_rule_applied"
    assert _status(tmp_path) == "applied"

    again = graph_tools["apply_global_rule"].invoke(
        {
            "node_id": "dx_alpha",
            "rule_id": "shared_criterion",
            "field": "description",
            "old": "shared criterion",
            "new": "shared criterion",
            "quote": _span(),
        }
    )
    assert again.startswith("No change"), again
    assert _status(tmp_path) == "applied"
    assert len(history.entries()) == 1

    locked = tools["record_global_rule"].invoke(_args(statement="Use a different shared node."))
    assert locked.startswith("Error: field \"rule_id\":")
    assert "applied" in locked
    assert _rules(tmp_path)[0]["statement"] == STATEMENT


def test_reasoning_pack_omits_rule_statements(tmp_path: Path):
    statement = "Keep a builder instruction out of the case file."
    (tmp_path / GLOBAL_RULES_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "rules": [
                    {
                        "id": "shared_criterion",
                        "statement": statement,
                        "scope": "source",
                        "applies_to": ["diagnosis"],
                        "source_ids": ["Guide"],
                        "quote": _span(),
                        "status": "proposed",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert statement in (tmp_path / GLOBAL_RULES_FILENAME).read_text(encoding="utf-8")
    history = NodeHistoryLog(tmp_path, agent_name="ShouldNotAppear")
    graph = nx.DiGraph()
    graph.add_node("dx_alpha", type="Diagnosis", description="A local description.")
    history.snapshot_to(tmp_path / "history_snapshot.json")
    pack = build_case_pack(graph, visualization=[], node_history=tmp_path / "history_snapshot.json")
    blob = json.dumps(pack)
    assert statement not in blob
    assert statement not in pack["case_file"]
    assert "shared_criterion" not in blob


def test_fork_copies_rules_but_not_playbook_or_ledger(tmp_path: Path):
    from graph_building.run_state import (
        LEDGER_STORE,
        PLAYBOOK_STORE,
        Persister,
        RunState,
        discard_run_state,
        labelled_manifests,
        persist_run,
        replace_store,
        state_dir,
    )

    parent = tmp_path / "runs" / "parent"
    parent.mkdir(parents=True)
    graph = GraphBuilder()

    state = RunState.load(parent)
    state.attach_graph(graph)
    persist_run(parent)
    discard_run_state(parent)
    assert str(GLOBAL_RULES_FILENAME) in set(ARTIFACTS.values())
    assert str(PLAYBOOK_FILENAME) not in set(ARTIFACTS.values())
    assert str(SECTION_LEDGER_FILENAME) in set(ARTIFACTS.values())

    rules = _tools(parent)
    recorded = rules["record_global_rule"].invoke(_args(statement=RULE_STATEMENT, scope="source"))
    assert recorded.startswith("Recorded"), recorded
    assert _rules(parent)[0]["statement"] == RULE_STATEMENT
    persist_run(parent)

    ledger = {
        "schema_version": 1,
        "sections": {SID: {"section_id": SID, "status": "done", "digest": "Kept."}},
    }
    replace_store(parent, LEDGER_STORE, ledger)
    persist_run(parent)
    discard_run_state(parent)

    _plant_legacy_playbook_in_manifest(
        parent,
        [{
            "id": "b1",
            "section": "strategy",
            "text": "Read the ledger before a new question.",
            "helpful": 0,
            "harmful": 0,
            "created_run": parent.name,
            "updated_run": parent.name,
        }],
    )
    parent_manifest = Persister(parent).list_manifest_paths()[0][1]
    parent_files = json.loads(parent_manifest.read_text(encoding="utf-8")).get("files") or {}
    assert PLAYBOOK_STORE in parent_files
    assert any(state_dir(parent).glob("global_rules.v*.json"))
    assert any(state_dir(parent).glob("playbook.v*.json"))
    assert any(state_dir(parent).glob("manifest.v*.json"))

    copied = tmp_path / "copied"
    copy_continuation_artifacts(parent, copied, skip=("messages.json",), status="forked")
    assert state_dir(copied).is_dir()
    assert not (copied / SECTION_LEDGER_FILENAME).exists()
    assert not (copied / GLOBAL_RULES_FILENAME).exists()
    assert not (copied / PLAYBOOK_FILENAME).exists()

    child = tmp_path / "runs" / "child"
    child.mkdir()
    child_graph = GraphBuilder()
    checkpoints = CheckpointManager(
        run_path=child,
        kg_builder=child_graph,
        memory_file=child / "memory.json",
        agent_name="V4",
    )
    apply_fork(
        child_graph,
        checkpoints,
        "parent",
        child,
        catalog=SourceCatalog(documents_root=tmp_path, files=[]),
        runs_dir=tmp_path / "runs",
    )
    assert not (child / SECTION_LEDGER_FILENAME).exists()
    assert state_dir(child).is_dir()

    assert labelled_manifests(child)
    assert not any(state_dir(child).glob("playbook.v*.json"))
    persist_run(child)
    assert not any(state_dir(child).glob("playbook.v*.json"))
    assert store_payload(child, RULES_STORE)["rules"][0]["statement"] == RULE_STATEMENT
    discard_run_state(child)

    fresh = tmp_path / "runs" / "fresh"
    fresh.mkdir()
    fresh_graph = GraphBuilder()
    RunState.load(fresh).attach_graph(fresh_graph)
    persist_run(fresh)
    assert not any(state_dir(fresh).glob("playbook.v*.json"))
    discard_run_state(fresh)
