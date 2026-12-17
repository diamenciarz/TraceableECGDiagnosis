"""Section allow-list, selection hash, closure gate, rejection reasons. Real wiring, no model.

Fixtures are made-up text in a tmp corpus. Nothing from data/literature is read or written.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from ecgpipeline.content_hash import compute_kb_hash
from ecgpipeline.llm_resilience import ResilientChatOpenAI
from graph_building.corpus import (
    SourceCatalog,
    check_selection_indices,
    compact_corpus_summary,
    load_latest_sections,
    load_section_by_source_id,
    scan_corpus,
    snapshot_builder_selection,
)
from graph_building.runner import AgentRunner
from graph_building.section_ledger import load_ledger, open_section_ids, seed_ledger
from graph_building.source_selection import (
    SOURCE_SELECTION_ENV,
    SelectionError,
    load_source_selection,
    parse_selection,
    selection_hash,
)
from graph_building.tools import get_book_tools, literature_search_tools
from tests.graph_building.kb_lead_harness import Lead, Recorder, Turn, builder, call_id, tool_results

CANARY = "ZXQCANARYEXCLUDEDSECTIONNINEFTHREEA"
PHRASE = "secret phrase of the excluded section"
NAME = "Demo_Source"
SECTION_TEXTS = {
    0: "Alpha section about a made-up wave pattern.",
    1: "Beta section about a made-up interval rule.",
    2: f"Gamma section. {CANARY} is the secret phrase of the excluded section.",
    3: "Delta section about a made-up lead rule.",
    4: "Epsilon section about a made-up window.",
}


def write_package(root: Path, name: str, version: str, texts: dict[int, str]) -> None:
    path = root / name / "generated_documents" / version / "book_documents.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"page_content": text, "metadata": {"index": index, "title": f"Heading {index}"}}
        for index, text in texts.items()
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def write_selection(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text(json.dumps({"files": rows}, indent=2), encoding="utf-8")
    return path


@pytest.fixture()
def corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "literature"
    write_package(root, NAME, "V1", SECTION_TEXTS)
    write_package(root, NAME, "V2", {0: f"Other edition. {CANARY} again."})
    monkeypatch.setattr("graph_building.paths.LITERATURE_ROOT", root)
    monkeypatch.setattr("graph_building.corpus.load_preferred_versions", lambda path=None: {})
    monkeypatch.setattr("graph_building.corpus.load_builder_enabled_sources", lambda path=None: None)
    monkeypatch.delenv(SOURCE_SELECTION_ENV, raising=False)
    return root


def _select(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sections: list[int], note: str = "") -> Path:
    row: dict[str, Any] = {"name": NAME, "version": "V1", "sections": sections}
    if note:
        row["note"] = note
    path = write_selection(tmp_path / "source_selection.json", [row])
    monkeypatch.setenv(SOURCE_SELECTION_ENV, str(path))
    return path


def _plain(text: str) -> str:
    return " ".join(str(text).split())


# --- D5: the allow-list is invisible, not just unlisted ----------------------------------


def test_lead_section_tools_refuse_an_excluded_section(
    tmp_path: Path, corpus: Path, monkeypatch: pytest.MonkeyPatch
):
    _select(tmp_path, monkeypatch, [0, 1, 3, 4])
    catalog = scan_corpus(corpus)
    documents = load_latest_sections(catalog)
    excluded = f"{NAME}/V1/2"
    missing = f"{NAME}/V1/99"
    seen_workers: list[str] = []

    def worker(**kwargs: Any) -> None:
        seen_workers.append(kwargs["section_id"])

    def request(section_id: str) -> dict[str, Any]:
        return {"requests": [{"section_id": section_id, "questions": ["What does it state?"]}]}

    plan = [
        ("list_files", {}),
        ("list_sections", {"file": NAME, "version": "V1"}),
        ("ask_sections", request(excluded)),
        ("ask_sections", request(missing)),
        ("find_sections", {"query": PHRASE, "match": "exact"}),
        ("find_sections", {"query": PHRASE, "match": "term"}),
    ]

    def script(i: int, bodies: list[dict[str, Any]]) -> Turn:
        return Turn([plan[i]]) if i < len(plan) else Turn([])

    lead = Lead(tmp_path / "run", builder(), script, documents=documents, catalog=catalog, worker_runner=worker)
    (tmp_path / "run").mkdir(exist_ok=True)
    lead.run()
    results = tool_results(lead.bodies[-1])
    listed = results[call_id(1)]
    for index in (0, 1, 3, 4):
        assert f"{NAME}/V1/{index}" in listed
    assert excluded not in listed
    # No prev or next link names the excluded section.
    assert f"/V1/2" not in listed
    refused = _plain(results[call_id(2)])
    nonexistent = _plain(results[call_id(3)])
    assert refused.replace(excluded, "X") == nonexistent.replace(missing, "X")
    assert seen_workers == []
    assert "hits=0" in results[call_id(4)], results[call_id(4)]
    for turn in (4, 5):
        assert excluded not in results[call_id(turn)]
    # Tools the lead does not hold are driven directly over the same corpus: sections, search, summary.
    tools = {t.name: t for t in get_book_tools(catalog=catalog, documents=documents, file_status=None)}
    direct = [
        tools["get_sections"].invoke({"file": NAME, "sections": [2]}) if "get_sections" in tools else "",
        tools["find_sections_mentioning"].invoke({"query": PHRASE}),
        tools["find_exact_text"].invoke({"query": PHRASE}),
        tools["list_sections"].invoke({"file": NAME, "version": "V1"}),
        tools["list_sections"].invoke({"file": NAME, "version": "V2"}),
        tools["list_versions"].invoke({"file": NAME}),
    ]
    versions = json.loads(direct[-1])
    assert [row["version"] for row in versions["versions"]] == ["V1"]
    summary = compact_corpus_summary(catalog, documents, None)
    assert "sections=4 with_content=4" in summary
    embedded: list[str] = []

    class Spy:
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            embedded.extend(texts)
            return [[float(len(t) % 7), 1.0] for t in texts]

        def embed_query(self, text: str) -> list[float]:
            return [1.0, 1.0]

    searches = {t.name: t for t in literature_search_tools(catalog, documents, embedder=Spy(), cache_dir=tmp_path / "idx")}
    about = searches["find_sections_about"].invoke({"query": PHRASE})
    assert CANARY not in "".join(embedded)
    assert load_section_by_source_id(excluded, catalog) is None
    assert load_section_by_source_id(f"{NAME}/V1/1", catalog) is not None
    everything = json.dumps([results, direct, about, summary], default=str)
    assert CANARY not in everything
    for body in lead.recorder.raw:
        assert CANARY.encode() not in body
    assert CANARY not in (tmp_path / "run" / "tool_args.jsonl").read_text(encoding="utf-8") if (
        tmp_path / "run" / "tool_args.jsonl"
    ).exists() else True


def _runner_failing_before_any_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, selection: Path | None = None
) -> tuple[AgentRunner, list[bytes]]:
    recorder = Recorder(lambda i, b: Turn([]))
    llm = ResilientChatOpenAI(
        model="openai/gpt-test",
        api_key="test",
        base_url="https://openrouter.test/api/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(recorder.handler)),
    )
    monkeypatch.setattr("graph_building.load_agents.chat_openai", lambda *a, **k: llm)
    monkeypatch.setattr(
        "graph_building.runner._model_info_from_env", lambda: {"model_name": "fake", "api_base": ""}
    )
    runner = AgentRunner(
        agent_name="V8", run_name=tmp_path / "run", source_selection=str(selection) if selection else None
    )
    return runner, recorder.raw


BAD_SELECTIONS = {
    "no_file": None,
    "no_sections": [{"name": NAME, "version": "V1"}],
    "empty_list": [{"name": NAME, "version": "V1", "sections": []}],
    "non_integer": [{"name": NAME, "version": "V1", "sections": [0, "1"]}],
    "duplicate": [{"name": NAME, "version": "V1", "sections": [0, 0]}],
    "unknown_index": [{"name": NAME, "version": "V1", "sections": [0, 77]}],
}


@pytest.mark.parametrize("case", sorted(BAD_SELECTIONS))
def test_selection_without_an_allow_list_is_an_error(
    case: str, tmp_path: Path, corpus: Path, monkeypatch: pytest.MonkeyPatch
):
    path = tmp_path / "source_selection.json"
    rows = BAD_SELECTIONS[case]
    if rows is not None:
        write_selection(path, rows)
    with pytest.raises(SelectionError) as raised:
        selection = load_source_selection(path)
        check_selection_indices(selection, corpus)
    assert "source_selection.json" in str(raised.value)
    if case not in {"no_file", "unknown_index"}:
        assert "sections" in str(raised.value) or "duplicate" in str(raised.value)
    # Starting the runner on it fails before the first model call.
    runner, requests = _runner_failing_before_any_request(tmp_path, monkeypatch, path)
    with pytest.raises(SelectionError):
        runner.run(documents=[], stream=False)
    assert requests == []


def test_snapshot_without_a_cut_lists_every_index(tmp_path: Path, corpus: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("graph_building.corpus.load_preferred_versions", lambda path=None: {NAME: "V1"})
    rows = snapshot_builder_selection(corpus)
    assert {row["name"]: row["sections"] for row in rows} == {NAME: [0, 1, 2, 3, 4]}


# --- D5: the allow-list is part of the KB identity -------------------------------------


def _sel(rows: list[dict[str, Any]]):
    return parse_selection({"files": rows})


def test_frozen_input_hash_changes_when_the_allow_list_changes(
    tmp_path: Path, corpus: Path, monkeypatch: pytest.MonkeyPatch
):
    base = [
        {"name": "A", "version": "V1", "sections": [0, 1, 2], "note": "n"},
        {"name": "B", "version": "V1", "sections": [5, 6]},
    ]
    h = selection_hash(_sel(base))
    added = [dict(base[0], sections=[0, 1, 2, 3]), base[1]]
    removed = [dict(base[0], sections=[0, 1]), base[1]]
    moved = [dict(base[0], sections=[0, 1]), dict(base[1], sections=[5, 6, 2])]
    noted = [dict(base[0], note="other"), base[1]]
    assert len({h, *[selection_hash(_sel(r)) for r in (added, removed, moved, noted)]}) == 5
    reordered = [
        {"sections": [2, 1, 0], "note": "n", "version": "V1", "name": "A"},
        {"version": "V1", "name": "B", "sections": [6, 5]},
    ]
    assert selection_hash(_sel(list(reversed(reordered)))) == h
    # compute_kb_hash takes it.
    assert compute_kb_hash("g", "s", "u", h) != compute_kb_hash("g", "s", "u", selection_hash(_sel(added)))
    assert compute_kb_hash("g", "s", "u", "") == compute_kb_hash("g", "s", "u", "")

    # Through the runner: the manifest, provenance and stamp carry it, and the kb_hash differs.
    from app.kb_identity import stamp_completed_run
    from run_records.provenance import load_provenance

    hashes = []
    for label, sections in (("one", [0, 1]), ("two", [0, 1, 3])):
        run = tmp_path / f"run_{label}"
        path = write_selection(run.parent / f"sel_{label}.json", [{"name": NAME, "version": "V1", "sections": sections}])
        monkeypatch.setattr("graph_building.load_agents.chat_openai", lambda *a, **k: _NoLLM())
        monkeypatch.setattr(
            "graph_building.runner._model_info_from_env", lambda: {"model_name": "fake", "api_base": ""}
        )
        runner = AgentRunner(agent_name="V8", run_name=run, source_selection=str(path))

        def body(active: AgentRunner) -> dict[str, Any]:
            active.loader.KG_builder.define_patient_node("a", "bool", "A", [-1], Name="A")
            return {"summary": "done"}

        runner.agent_module.run = lambda *a, **k: body(runner)
        runner.agent_module.open_sections = lambda run_path: []
        runner.run(documents=[], stream=False)
        manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
        expected = selection_hash(load_source_selection(path))
        assert manifest["extra"]["selection_hash"] == expected
        assert load_provenance(run)["selection_hash"] == expected
        stamp = stamp_completed_run(run, kb_uid="fixed")
        assert stamp["selection_hash"] == expected
        hashes.append((stamp["kb_hash"], stamp["graph_sha256"]))
    assert hashes[0][1] == hashes[1][1]  # same graph
    assert hashes[0][0] != hashes[1][0]  # different allow-list, different kb_hash


class _NoLLM:
    callbacks: list[Any] = []
    default_headers: dict[str, str] = {}


# Diagnosis-defining sections newly kept vs the superseded current4 cut (Researcher v2 section 2.1, D-A1).
NEWLY_KEPT_UDMI = {
    1: "myocardial injury",
    2: "clinical definition of MI",
    4: "injury = cTn > 99th URL (borderline keep)",
    5: "criteria for myocardial injury (F4/6 is a stub folded into 5)",
    7: "ischaemic-symptom criterion / chest_pain (borderline keep)",
    9: "MI type 1",
    11: "MI type 2 definition (borderline keep)",
    13: "type 2 MI vs non-ischaemic injury",
    14: "MI type 3",
    16: "coronary procedure-related injury (borderline keep)",
    17: "criteria for procedural myocardial injury",
    18: "type 4a MI",
    20: "type 4b MI",
    21: "type 4c MI",
    25: "recurrent MI",
    27: "injury with other cardiac procedures (borderline keep)",
    31: "MINOCA",
    37: "operational criteria of acute MI vs injury (STEMI/NSTEMI prose used in B2)",
}


def _selection(name: str) -> dict[tuple[str, str], set[int]]:
    path = Path(__file__).resolve().parents[2] / "data" / "graph_building" / "agents" / "V8" / name
    return {(r.name, r.version): set(r.sections) for r in load_source_selection(path).rows}


def check_selection_current5(by: dict[tuple[str, str], set[int]]) -> None:
    udmi = by[("Fourth_Definition_of_MI_2018", "V2")]
    aha09 = by[("AHA_Ischemia_Infarction_2009_PartVI", "V1")]
    aha07 = by[("AHA_Standard_Statements_2007_PartII", "V1")]
    wellens = by[("ECG_Emergency_Decision_Making", "V1")]
    assert [len(udmi), len(aha09), len(aha07), len(wellens)] == [37, 18, 6, 76]
    assert sum(map(len, by.values())) == 137
    assert udmi == {1, 2, 4, 5, *range(7, 24), 25, 26, 27, 30, 31, *range(37, 48)}
    assert set(NEWLY_KEPT_UDMI) <= udmi
    assert {1, 17, 31, 37, 5} <= udmi  # myocardial injury, procedural injury, MINOCA, operational criteria
    assert 6 not in udmi  # stub folded into 5
    assert aha09 == set(range(18))
    assert aha07 == {3, 4, 5, 6, 11, 12}
    assert wellens == {*range(0, 30), *range(33, 39), 41, 43, 47, *range(49, 78), *range(81, 89)}
    assert 39 not in wellens  # D-A1: ED/39 (risk index) stays out so the cut rule has no exceptions
    assert {6, 11, 61, 76, 82} <= wellens  # heading-only ids kept (D-B7)
    assert not wellens & {30, 44, 89}


def test_current5_selection_file_matches_the_decided_cut():
    path = Path(__file__).resolve().parents[2] / "data" / "graph_building" / "agents" / "V8" / "selection_current5.json"
    check_selection_current5(_selection("selection_current5.json"))
    assert "sections" in json.loads(path.read_text(encoding="utf-8"))["files"][0]
    assert ":" not in path.name


def test_pin_test_fails_on_the_superseded_current4_cut():
    with pytest.raises(AssertionError):
        check_selection_current5(_selection("selection_current4.json"))


def test_current5_is_what_the_generator_script_makes_from_researchers_file():
    import importlib.util

    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("gen5", root / "scripts" / "generate_selection_current5.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = json.loads(module.SOURCE.read_text(encoding="utf-8"))
    expected = module.build(source)
    assert json.loads(module.TARGET.read_text(encoding="utf-8")) == expected
    # the only difference from Researcher's final_allow_list is ED/39
    key = "ECG_Emergency_Decision_Making/V1"
    assert 39 in source["final_allow_list"][key]
    assert [f for f in expected["files"] if f["name"] == "ECG_Emergency_Decision_Making"][0]["sections"].count(39) == 0


# --- D5 forks ---------------------------------------------------------------------------


def test_fork_with_a_narrower_allow_list_fails_at_start(
    tmp_path: Path, corpus: Path, monkeypatch: pytest.MonkeyPatch
):
    from graph_building.source_selection import check_fork_selection

    parent = tmp_path / "parent"
    parent.mkdir()
    write_selection(parent / "source_selection.json", [{"name": NAME, "version": "V1", "sections": [0, 1, 2]}])
    ledger = {"schema_version": 1, "sections": {f"{NAME}/V1/{i}": {"status": "pending"} for i in (0, 1)}}
    ledger["sections"][f"{NAME}/V1/2"] = {"status": "done", "digest": "Covered.", "node_ids": []}
    narrow = parse_selection({"files": [{"name": NAME, "version": "V1", "sections": [0, 1]}]})
    with pytest.raises(SelectionError) as raised:
        check_fork_selection(narrow, parent, ledger)
    assert f"{NAME}/V1/2" in str(raised.value)
    wide = parse_selection({"files": [{"name": NAME, "version": "V1", "sections": [0, 1, 2, 3]}]})
    check_fork_selection(wide, parent, ledger)
    # Through the runner: zero model requests, SelectionError naming the id; the wide fork starts.
    from graph_building.run_state import LEDGER_STORE, persist_run, replace_store

    for label, sections in (("narrow", [0, 1]), ("wide", [0, 1, 2, 3])):
        path = write_selection(tmp_path / f"{label}.json", [{"name": NAME, "version": "V1", "sections": sections}])
        monkeypatch.setattr("graph_building.runner.resolve_parent_run", lambda ref, runs_dir=None: parent)
        runner, requests = _runner_failing_before_any_request(tmp_path / label, monkeypatch, path)
        runner.fork_from = "parent"
        replace_store(runner.loader.run_path, LEDGER_STORE, ledger)
        persist_run(runner.loader.run_path)
        if label == "narrow":
            with pytest.raises(SelectionError) as again:
                runner.run(documents=[], stream=False)
            assert f"{NAME}/V1/2" in str(again.value)
            assert requests == []
        else:
            def forked(*args: Any, **kwargs: Any) -> dict[str, Any]:
                runner.agent_module.prepare_ledger(
                    runner.loader.run_path, load_latest_sections(scan_corpus(corpus))
                )
                return {"summary": "forked"}

            runner.agent_module.run = forked
            runner.agent_module.open_sections = lambda run_path: []
            assert runner.run(documents=[], stream=False)["summary"] == "forked"
            sections = load_ledger(runner.loader.run_path)["sections"]
            assert sections[f"{NAME}/V1/2"]["status"] == "done"
            assert sections[f"{NAME}/V1/3"]["status"] == "pending"
            assert sections[f"{NAME}/V1/0"]["status"] == "pending"


# --- D6: every allowed section reaches a terminal ledger state -------------------------


def _not_found_worker(**kwargs: Any) -> None:
    tools = {item.name: item for item in kwargs["tools"]}
    tools["finalize"].invoke(
        {
            "digest": "Nothing in this section.",
            "answers": {question: "not_found_here" for question in kwargs["questions"]},
        }
    )


def _ask(section_id: str) -> dict[str, Any]:
    return {"requests": [{"section_id": section_id, "questions": ["What does it state?"]}]}


FEEDBACK = {"capabilities": "None missing.", "repeatability": "Same cut.", "context": "None missing."}


def _lead_over(tmp_path: Path, corpus: Path, monkeypatch: pytest.MonkeyPatch, sections: list[int], script):
    _select(tmp_path, monkeypatch, sections)
    catalog = scan_corpus(corpus)
    documents = load_latest_sections(catalog)
    run = tmp_path / "run"
    run.mkdir()
    lead = Lead(
        run, builder(), script, documents=documents, catalog=catalog, worker_runner=_not_found_worker, seed_ledger=True
    )
    return lead, run


def _state_text(body: dict[str, Any]) -> str:
    return str(body["messages"][-1]["content"])


def test_lead_sees_unstarted_sections_as_pending_and_cannot_finish_with_them(
    tmp_path: Path, corpus: Path, monkeypatch: pytest.MonkeyPatch
):
    s0, s1, s3 = (f"{NAME}/V1/{i}" for i in (0, 1, 3))
    plan = [
        ("ask_sections", _ask(s0)),
        ("finish_sections", {"section_ids": [s0]}),
        ("ask_sections", _ask(s1)),
        ("finish_sections", {"section_ids": [s1]}),
        ("feedback", FEEDBACK),
        ("fail_sections", {"items": [{"section_id": s3, "reason": "Nothing the graph can encode."}]}),
        ("feedback", FEEDBACK),
    ]

    def script(i: int, bodies: list[dict[str, Any]]) -> Turn:
        return Turn([plan[i]]) if i < len(plan) else Turn([])

    lead, run = _lead_over(tmp_path, corpus, monkeypatch, [0, 1, 3], script)
    lead.run()
    states = [_state_text(body) for body in lead.bodies]
    assert all("pending=" in text for text in states[:5]), states
    assert "pending=3" in states[0]
    assert "pending=1" in states[4]
    results = tool_results(lead.bodies[-1])
    refused = results[call_id(4)]
    assert refused.startswith("Error:") and s3 in refused and "1 sections have no terminal state" in refused
    assert "fail_sections" in refused
    assert results[call_id(5)].count('"ok": true') == 1
    assert results[call_id(6)] == "Feedback recorded."
    assert "pending=" not in states[-1]


def test_every_allowed_section_ends_terminal_with_a_reason(
    tmp_path: Path, corpus: Path, monkeypatch: pytest.MonkeyPatch
):
    write_package(corpus, NAME, "V1", {**SECTION_TEXTS, 3: ""})
    s0, s1, s3 = (f"{NAME}/V1/{i}" for i in (0, 1, 3))
    plan = [
        ("ask_sections", _ask(s0)),
        ("finish_sections", {"section_ids": [s0]}),
        ("ask_sections", _ask(s1)),
        ("finish_sections", {"section_ids": [s1]}),
        ("feedback", FEEDBACK),
    ]

    def script(i: int, bodies: list[dict[str, Any]]) -> Turn:
        return Turn([plan[i]]) if i < len(plan) else Turn([])

    lead, run = _lead_over(tmp_path, corpus, monkeypatch, [0, 1, 3], script)
    lead.run()
    assert tool_results(lead.bodies[-1])[call_id(4)] == "Feedback recorded."
    allowed = [s0, s1, s3]
    ledger = load_ledger(run)["sections"]
    assert set(ledger) == set(allowed)  # nothing outside the allow-list has an entry
    for sid in allowed:
        entry = ledger[sid]
        assert (entry["status"] == "done" and entry["digest"].strip()) or (
            entry["status"] == "failed" and entry["failure_reason"].strip()
        )
    # the empty section is closed by the ledger itself (case B / B7): no worker call, no lead call
    assert ledger[s3]["status"] == "done" and ledger[s3]["reason"] == "heading_only"
    assert open_section_ids(run, allowed) == []


def test_seed_ledger_keeps_existing_entries_on_a_fork(tmp_path: Path):
    from graph_building.run_state import LEDGER_STORE, replace_store

    done = {"status": "done", "digest": "Covered by the parent.", "node_ids": ["n1"]}
    replace_store(tmp_path, LEDGER_STORE, {"schema_version": 1, "sections": {"S/V1/0": done}})
    before = json.dumps(load_ledger(tmp_path)["sections"]["S/V1/0"], sort_keys=True)
    created = seed_ledger(tmp_path, ["S/V1/0", "S/V1/1", "S/V1/2"])
    assert created == ["S/V1/1", "S/V1/2"]
    sections = load_ledger(tmp_path)["sections"]
    assert json.dumps(sections["S/V1/0"], sort_keys=True) == before
    assert sections["S/V1/1"]["status"] == "pending" and sections["S/V1/2"]["status"] == "pending"
    assert seed_ledger(tmp_path, ["S/V1/0", "S/V1/1", "S/V1/2"]) == []
    assert open_section_ids(tmp_path, ["S/V1/0", "S/V1/1", "S/V1/2"]) == ["S/V1/1", "S/V1/2"]


def test_runner_does_not_complete_a_run_with_open_sections(
    tmp_path: Path, corpus: Path, monkeypatch: pytest.MonkeyPatch
):
    from graph_building.runner import OpenSectionsError

    path = _select(tmp_path, monkeypatch, [0, 1, 3])
    s0, s1, s3 = (f"{NAME}/V1/{i}" for i in (0, 1, 3))
    plan = [
        ("fail_sections", {"items": [{"section_id": s0, "reason": "A made-up caption."}, {"section_id": s1, "reason": "Also."}]})
    ]

    def script(i: int, bodies: list[dict[str, Any]]) -> Turn:
        return Turn([plan[i]]) if i < len(plan) else Turn([], text="I am done.")

    recorder = Recorder(script)
    llm = ResilientChatOpenAI(
        model="openai/gpt-test",
        api_key="test",
        base_url="https://openrouter.test/api/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(recorder.handler)),
    )
    monkeypatch.setattr("graph_building.load_agents.chat_openai", lambda *a, **k: llm)
    monkeypatch.setattr("graph_building.runner._model_info_from_env", lambda: {"model_name": "fake", "api_base": ""})
    run = tmp_path / "run"
    runner = AgentRunner(agent_name="V8", run_name=run, source_selection=str(path))
    with pytest.raises(OpenSectionsError):
        runner.run(documents=[], stream=False)
    assert len(recorder.bodies) == 2
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    assert manifest["extra"]["open_sections"] == [s3]
    assert "1 sections have no terminal state" in manifest["error"]["message"]
    assert not (run / "kb_stamp.json").exists()
    assert path.is_file()


# --- rejection reasons ------------------------------------------------------------------


def test_rejecting_a_finding_without_a_reason_is_refused(tmp_path: Path):
    from graph_building.run_state import FINDINGS_STORE, replace_store, store_payload

    fid = "worker-001/f1"
    row = {
        "id": fid, "section_id": "S/V1/0", "statement": "A made-up statement.", "spans": [],
        "relation": "", "target": "", "worker_id": "worker-001", "decision": "", "decision_target": "",
    }
    replace_store(tmp_path, FINDINGS_STORE, {"schema_version": 1, "next_worker": 2, "findings": {fid: row}, "sections": {}})
    plan = [
        ("decide_finding", {"finding_id": fid, "decision": "rejected"}),
        ("decide_finding", {"finding_id": fid, "decision": "rejected", "reason": ""}),
        ("decide_finding", {"finding_id": fid, "decision": "rejected", "reason": "   "}),
        ("read_findings", {"ids": [fid]}),
        ("decide_finding", {"finding_id": fid, "decision": "rejected", "reason": "A label list, not a criterion."}),
        ("read_findings", {"ids": [fid]}),
    ]

    def script(i: int, bodies: list[dict[str, Any]]) -> Turn:
        return Turn([plan[i]]) if i < len(plan) else Turn([])

    lead = Lead(tmp_path, builder(), script)
    lead.run()
    results = tool_results(lead.bodies[-1])
    for turn in (0, 1, 2):
        assert results[call_id(turn)].startswith("Error:") and "reason" in results[call_id(turn)]
    assert json.loads(results[call_id(3)])["findings"][0]["decision"] == "undecided"
    assert results[call_id(4)].startswith("Decided"), results[call_id(4)]
    shown = json.loads(results[call_id(5)])["findings"][0]
    assert shown["decision"] == "rejected" and shown["decision_reason"] == "A label list, not a criterion."
    stored = store_payload(tmp_path, FINDINGS_STORE)["findings"][fid]
    assert stored["decision_reason"] == "A label list, not a criterion."


# --- the warm builder worker: one process, many jobs -------------------------------------


@pytest.mark.no_selection_env_guard
def test_warm_worker_builds_each_job_from_its_own_selection(
    tmp_path: Path, corpus: Path, monkeypatch: pytest.MonkeyPatch
):
    """Jobs share one process. Job 2 must not inherit job 1's allow-list, with no conftest guard between."""
    import io
    import types

    from app.kb_identity import stamp_completed_run
    from graph_building.builder_worker import run_loop

    monkeypatch.setattr("graph_building.corpus.load_preferred_versions", lambda path=None: {NAME: "V1"})
    # Leaked state from an earlier job: it names a file that is not any of these runs'.
    leaked = write_selection(tmp_path / "leaked.json", [{"name": NAME, "version": "V1", "sections": [4]}])
    monkeypatch.setenv(SOURCE_SELECTION_ENV, str(leaked))
    monkeypatch.setattr("graph_building.load_agents.chat_openai", lambda *a, **k: _NoLLM())
    monkeypatch.setattr("graph_building.runner._model_info_from_env", lambda: {"model_name": "fake", "api_base": ""})

    seen: dict[str, list[str]] = {}

    def make_module() -> Any:
        def run(agent_loader: Any, **kwargs: Any) -> dict[str, Any]:
            seen[agent_loader.run_path.name] = [d.metadata["source_id"] for d in load_latest_sections(scan_corpus())]
            agent_loader.KG_builder.define_patient_node("a", "bool", "A", [-1], Name="A")
            return {"summary": "done"}

        return types.SimpleNamespace(run=run)

    monkeypatch.setattr("graph_building.runner._load_agent_module", lambda name, path: make_module())
    runs = {label: tmp_path / label for label in ("run1", "run2", "run3", "run4")}
    sel1 = write_selection(tmp_path / "sel1.json", [{"name": NAME, "version": "V1", "sections": [0, 1]}])
    sel2 = write_selection(tmp_path / "sel2.json", [{"name": NAME, "version": "V1", "sections": [0, 1, 3]}])
    runs["run3"].mkdir()
    write_selection(runs["run3"] / "source_selection.json", [{"name": NAME, "version": "V1", "sections": [4]}])
    jobs = [
        {"op": "run", "agent": "V8", "run_name": str(runs["run1"]), "source_selection": str(sel1)},
        {"op": "run", "agent": "V8", "run_name": str(runs["run2"]), "source_selection": str(sel2)},
        # A continue job whose selection path is empty uses its own run's file.
        {"op": "run", "agent": "V8", "run_name": str(runs["run3"]), "source_selection": ""},
        # An empty path and no file: the explicit list of every section, never a previous job's.
        {"op": "run", "agent": "V8", "run_name": str(runs["run4"]), "source_selection": ""},
        {"op": "shutdown"},
    ]
    out = io.StringIO()
    assert run_loop(stdin=io.StringIO("\n".join(json.dumps(j) for j in jobs) + "\n"), stdout=out) == 0
    events = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [e["op"] for e in events if e["op"] in {"finished", "failed"}] == ["finished"] * 4, events
    expected = {
        "run1": [f"{NAME}/V1/{i}" for i in (0, 1)],
        "run2": [f"{NAME}/V1/{i}" for i in (0, 1, 3)],
        "run3": [f"{NAME}/V1/4"],
        "run4": [f"{NAME}/V1/{i}" for i in (0, 1, 2, 3, 4)],
    }
    stamps = {}
    for label, run in runs.items():
        manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
        own = load_source_selection(run / "source_selection.json") if label in {"run3", "run4"} else None
        path = {"run1": sel1, "run2": sel2}.get(label, run / "source_selection.json")
        assert manifest["extra"]["selection_hash"] == selection_hash(load_source_selection(path)), label
        assert sorted(seen[label]) == sorted(expected[label]), label
        stamps[label] = stamp_completed_run(run, kb_uid="u")["kb_hash"]
        assert own is None or own.section_ids() == expected[label]
    assert len(set(stamps.values())) == 4


# --- a KB is never stamped with a silently missing selection identity -------------------


@pytest.mark.parametrize("case", ["missing", "garbled", "unreadable", "no_field"])
def test_stamp_refuses_a_run_whose_manifest_cannot_name_its_selection(tmp_path: Path, case: str):
    from app.kb_identity import SelectionIdentityError, stamp_completed_run

    run = tmp_path / "run"
    run.mkdir()
    graph = builder()
    graph.define_patient_node("a", "bool", "A", [-1], Name="A")
    graph.save_graph(run / "Graph.graphml")
    manifest = run / "run_manifest.json"
    if case == "garbled":
        manifest.write_text("{not json", encoding="utf-8")
    elif case == "unreadable":
        manifest.write_bytes(b"\xff\xfe\x00bad bytes")
    elif case == "no_field":
        manifest.write_text(json.dumps({"status": "completed", "extra": {}}), encoding="utf-8")
    with pytest.raises(SelectionIdentityError) as raised:
        stamp_completed_run(run, kb_uid="u")
    assert "run" in str(raised.value) and "run_manifest.json" in str(raised.value)
    assert not (run / "kb_stamp.json").exists()
    assert list(run.rglob("kb_stamp.json")) == []


def test_a_kb_not_built_from_a_selection_hashes_with_an_explicit_empty_selection(tmp_path: Path):
    from app.kb_identity import live_kb_hash, selection_hash_for_graph

    graph = builder()
    graph.define_patient_node("a", "bool", "A", [-1], Name="A")
    graph.save_graph(tmp_path / "Graph.graphml")
    assert selection_hash_for_graph(tmp_path / "Graph.graphml") == ""
    assert live_kb_hash(tmp_path / "Graph.graphml").startswith("kb1:")
