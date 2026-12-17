"""Run manifest, episodic log, search log, provenance, and progress hooks."""

from __future__ import annotations

import asyncio
import json
import re
import threading
from pathlib import Path

import pytest
from tests.helpers.step_fixtures import builder_lead_rows
from langchain_core.documents import Document

from graph_building.continuation import write_progress
from graph_building.corpus import CorpusFile, SourceCatalog
from graph_building.progress import RunProgressLogger
from graph_building.runner import _roles_for_manifest, _sources_for_manifest
from graph_building.run_metadata import note_run_finished, note_run_started, write_manifest
from graph_building.tools import literature_search_tools
from run_records import (
    ProgressHooks,
    add_conflict_without_new_source,
    add_provenance,
    bound_agent,
    finalize_manifest,
    git_snapshot,
    load_manifest,
    load_provenance,
    log_relation_decision,
    log_revisit,
    log_search,
    log_tool_call,
    notify,
    read_run_log,
    read_search_log,
    redact,
    set_progress_hooks,
    start_manifest,
    update_manifest,
)

_GIT = {"commit": "abc123", "dirty": False}


def _manifest(run: Path) -> dict:
    return json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))


def _raw_logs(run: Path) -> str:
    parts = []
    for name in ("run_log.jsonl", "search_log.jsonl", "run_manifest.json", "provenance.json"):
        path = run / name
        if path.is_file():
            parts.append(path.read_text(encoding="utf-8"))
    return "\n".join(parts)


def test_start_update_finalize_manifest(tmp_path: Path):
    started = start_manifest(
        tmp_path,
        roles={
            "builder": {
                "model": "test-model",
                "settings": {"temperature": 0, "api_key": "sk-secret-value-123456"},
            }
        },
        sources=[{"name": "Fourth_Definition_of_MI_2018", "version": "V2"}, "Notes"],
        metadata={"delineator": "ground_truth"},
        kind="evaluation",
        run_id="eval-1",
        git=_GIT,
    )
    assert started["run_id"] == "eval-1"
    assert started["kind"] == "evaluation"
    assert started["status"] == "running"
    assert started["ended_at"] is None
    assert started["git"] == _GIT
    assert started["sources"] == [
        {"id": "Fourth_Definition_of_MI_2018", "version": "V2"},
        {"id": "Notes", "version": ""},
    ]
    assert started["roles"]["builder"]["model"] == "test-model"
    assert started["roles"]["builder"]["settings"]["temperature"] == 0
    assert started["roles"]["builder"]["settings"]["api_key"] == "[redacted]"
    assert started["metadata"]["delineator"] == "ground_truth"
    assert started["tokens"] == {"prompt": 0, "completion": 0, "total": 0}
    assert started["cost_usd"] is None
    assert started["conflicts_resolved_without_new_source"] == 0
    assert "sk-secret-value-123456" not in (tmp_path / "run_manifest.json").read_text(encoding="utf-8")

    updated = update_manifest(
        tmp_path,
        roles={"builder": {"settings": {"timeout_s": 30}}, "reader": {"model": "small"}},
        metadata={"note": "held-out"},
        tokens={"prompt": 10, "completion": 4},
        cost_usd=0.5,
    )
    assert updated["roles"]["builder"]["model"] == "test-model"
    assert updated["roles"]["builder"]["settings"]["temperature"] == 0
    assert updated["roles"]["builder"]["settings"]["timeout_s"] == 30
    assert updated["roles"]["reader"]["model"] == "small"
    assert updated["metadata"]["delineator"] == "ground_truth"
    assert updated["metadata"]["note"] == "held-out"
    assert updated["tokens"]["total"] == 14
    assert updated["cost_usd"] == 0.5
    assert updated["conflicts_resolved_without_new_source"] == 0

    finished = finalize_manifest(tmp_path, status="completed", cost_usd=1.25)
    assert finished["status"] == "completed"
    assert finished["ended_at"]
    assert finished["cost_usd"] == 1.25
    assert finished["metadata"]["delineator"] == "ground_truth"
    assert finished["conflicts_resolved_without_new_source"] == 0
    assert load_manifest(tmp_path)["kind"] == "evaluation"


def test_manifest_keeps_existing_builder_fields(tmp_path: Path):
    write_manifest(tmp_path, "V2", {"model_name": "test"}, "running")
    start_manifest(
        tmp_path,
        roles={"builder": {"model": "m"}},
        sources=[{"id": "Book", "version": "V1"}],
        git=_GIT,
        reset=True,
    )
    note_run_started(tmp_path)
    running = _manifest(tmp_path)
    assert running["agent_name"] == "V2"
    assert running["model"]["model_name"] == "test"
    assert running["segment_started_at"]
    assert running["git"]["dirty"] is False
    assert running["sources"][0]["id"] == "Book"
    note_run_finished(tmp_path)
    finalize_manifest(tmp_path, status="completed", tokens=10, cost_usd=None)
    finished = _manifest(tmp_path)
    assert finished["status"] == "completed"
    assert finished["agent_name"] == "V2"
    assert finished["elapsed_s"] >= 0
    assert finished["tokens"] == {"prompt": 0, "completion": 0, "total": 10}
    assert finished["cost_usd"] is None
    assert finished["ended_at"]


def test_restart_keeps_start_time_until_reset(tmp_path: Path):
    first = start_manifest(tmp_path, metadata={"keep": True}, git=_GIT)
    update_manifest(tmp_path, tokens=8, cost_usd=2)
    again = start_manifest(tmp_path, metadata={"more": 1}, git=_GIT, reset=False)
    assert again["started_at"] == first["started_at"]
    assert again["ended_at"] is None
    assert again["status"] == "running"
    assert again["tokens"]["total"] == 8
    assert again["metadata"]["keep"] is True
    assert again["metadata"]["more"] == 1
    reset = start_manifest(tmp_path, git=_GIT, reset=True)
    assert reset["tokens"]["total"] == 0
    assert reset["cost_usd"] is None
    assert reset["metadata"] == {}
    assert reset["conflicts_resolved_without_new_source"] == 0


def test_conflict_without_new_source_is_a_run_total(tmp_path: Path):
    started = start_manifest(tmp_path, git=_GIT)
    assert started["records_schema_version"] == 2
    assert started["conflicts_resolved_without_new_source"] == 0
    added = add_conflict_without_new_source(tmp_path)
    assert added["conflicts_resolved_without_new_source"] == 1
    again = add_conflict_without_new_source(tmp_path, 2)
    assert again["conflicts_resolved_without_new_source"] == 3
    kept = start_manifest(tmp_path, git=_GIT, reset=False)
    assert kept["conflicts_resolved_without_new_source"] == 3
    assert kept["started_at"] == started["started_at"]
    updated = update_manifest(tmp_path, tokens=4)
    assert updated["conflicts_resolved_without_new_source"] == 3
    finished = finalize_manifest(tmp_path, status="completed", tokens=4, cost_usd=0)
    assert finished["conflicts_resolved_without_new_source"] == 3
    assert load_provenance(tmp_path)["sources"] == {}
    reset = start_manifest(tmp_path, git=_GIT, reset=True)
    assert reset["conflicts_resolved_without_new_source"] == 0

    bare = tmp_path / "bare"
    written = add_conflict_without_new_source(bare)
    assert written["conflicts_resolved_without_new_source"] == 1
    assert "started_at" not in written
    opened = start_manifest(bare, git=_GIT)
    assert opened["conflicts_resolved_without_new_source"] == 0
    with pytest.raises(ValueError):
        add_conflict_without_new_source(tmp_path, -1)


def test_load_manifest_rejects_a_missing_or_invalid_conflict_total(tmp_path: Path):
    assert load_manifest(tmp_path / "no-such-run") == {}

    run = tmp_path / "run"
    run.mkdir()
    path = run / "run_manifest.json"
    path.write_text(json.dumps({"status": "running"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="conflicts_resolved_without_new_source"):
        load_manifest(run)

    for value in (-1, True, False, 1.2, "3", None):
        path.write_text(
            json.dumps({"status": "running", "conflicts_resolved_without_new_source": value}) + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="conflicts_resolved_without_new_source"):
            load_manifest(run)

    path.write_text(
        json.dumps({"status": "running", "conflicts_resolved_without_new_source": 0}) + "\n",
        encoding="utf-8",
    )
    assert load_manifest(run)["conflicts_resolved_without_new_source"] == 0

    path.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="conflicts_resolved_without_new_source"):
        add_conflict_without_new_source(run)
    assert json.loads(path.read_text(encoding="utf-8")) == {}

    created = tmp_path / "created"
    assert load_manifest(created) == {}
    assert add_conflict_without_new_source(created)["conflicts_resolved_without_new_source"] == 1

    reopened = tmp_path / "reopened"
    reopened.mkdir()
    (reopened / "run_manifest.json").write_text(
        json.dumps({"started_at": "2020-01-01T00:00:00+00:00", "status": "completed"}) + "\n",
        encoding="utf-8",
    )
    before = (reopened / "run_manifest.json").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="conflicts_resolved_without_new_source"):
        start_manifest(reopened, git=_GIT, reset=False)
    assert (reopened / "run_manifest.json").read_text(encoding="utf-8") == before

    fresh = tmp_path / "fresh"
    fresh.mkdir()
    (fresh / "run_manifest.json").write_text(json.dumps({"status": "running"}) + "\n", encoding="utf-8")
    opened = start_manifest(fresh, git=_GIT)
    assert opened["conflicts_resolved_without_new_source"] == 0


def test_update_and_finalize_require_a_manifest(tmp_path: Path):
    missing = tmp_path / "absent"
    with pytest.raises(FileNotFoundError):
        update_manifest(missing, status="running")
    with pytest.raises(FileNotFoundError):
        finalize_manifest(missing)


def test_git_failure_records_nulls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def boom(*_args, **_kwargs):
        raise OSError("git missing")

    monkeypatch.setattr("run_records.gitinfo.subprocess.run", boom)
    manifest = start_manifest(tmp_path)
    assert manifest["git"] == {"commit": None, "dirty": None}


def test_git_snapshot_reads_head():
    info = git_snapshot()
    assert info["commit"] is None or re.fullmatch(r"[0-9a-f]{7,40}", info["commit"])
    assert info["dirty"] is None or isinstance(info["dirty"], bool)


def test_tool_call_summary_hides_secrets_and_full_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("API_KEY", "supersecret-value")
    secret = "sk-live-abcdefghijklmnop"
    body = secret + ("x" * 5000)
    row = log_tool_call(
        tmp_path,
        agent_id="agent-1",
        parent_id="agent-0",
        role="builder",
        tool="get_section",
        arguments={
            "api_key": secret,
            "note": f"prefix {secret} suffix",
            "prompt_tokens": 3,
            "query": "use supersecret-value please",
            "environment": {"API_KEY": "supersecret-value", "PATH": "/tmp"},
            "base_url": "https://user:supersecret-value@example.com/v1?api_key=abc&x=1",
        },
        result=body,
        tokens={"prompt": 2, "completion": 1},
        cost_usd=0.01,
    )
    assert row["event"] == "tool_call"
    assert row["agent_id"] == "agent-1"
    assert row["parent_id"] == "agent-0"
    assert row["role"] == "builder"
    assert row["result_bytes"] == len(body.encode("utf-8"))
    assert len(row["result_summary"]) <= 241
    assert "result" not in row
    assert row["arguments"]["prompt_tokens"] == 3
    assert row["arguments"]["api_key"] == "[redacted]"
    assert row["arguments"]["environment"] == "[redacted]"
    assert row["tokens"]["total"] == 3
    assert row["cost_usd"] == 0.01
    raw = _raw_logs(tmp_path)
    assert secret not in raw
    assert "supersecret-value" not in raw
    assert "example.com" in row["arguments"]["base_url"]
    assert "x=1" in row["arguments"]["base_url"]
    lines = (tmp_path / "run_log.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["tool"] == "get_section"


def test_long_arguments_are_truncated_after_redaction(tmp_path: Path):
    row = log_tool_call(
        tmp_path,
        agent_id="a",
        tool="read",
        arguments={"text": "z" * 5000},
        result=None,
    )
    assert row["arguments"]["text"].startswith("z" * 2000)
    assert "[+3000 chars]" in row["arguments"]["text"]
    assert row["result_bytes"] == 0
    assert row["result_summary"] == ""


def test_revisit_and_relation_decision(tmp_path: Path):
    with pytest.raises(ValueError):
        log_revisit(
            tmp_path,
            section_id="Book/V1/1",
            reason="open conflict",
            questions=[],
            agent_id="a1",
        )
    revisit = log_revisit(
        tmp_path,
        section_id="Book/V1/1",
        reason="open conflict",
        questions=["Which threshold applies?", ""],
        agent_id="a1",
        parent_id="a0",
        role="builder",
    )
    decision = log_relation_decision(
        tmp_path,
        hint_agent_id="w1",
        decision_agent_id="a1",
        hint="conflicts_with",
        decision="adds_to",
        hint_target="node-1",
        decision_target="node-2",
        section_id="Book/V1/1",
        finding_id="f1",
        role="builder",
    )
    assert revisit["questions"] == ["Which threshold applies?"]
    assert revisit["reason"] == "open conflict"
    assert decision["hint"] == "conflicts_with"
    assert decision["decision"] == "adds_to"
    for row in (revisit, decision):
        assert "lead" not in row
        assert "worker" not in row
    events = [row["event"] for row in read_run_log(tmp_path)]
    assert events == ["revisit", "relation_decision"]


def test_search_log_records_tool_method_and_scores(tmp_path: Path):
    with pytest.raises(ValueError):
        log_search(
            tmp_path,
            query="st",
            tool="search_documents",
            method="exact_match",
            section_ids=["a"],
        )
    with pytest.raises(ValueError):
        log_search(
            tmp_path,
            query="st",
            tool="find_exact_text",
            method="keyword",
            section_ids=["a"],
        )
    with pytest.raises(ValueError):
        log_search(
            tmp_path,
            query=" ",
            tool="find_exact_text",
            method="exact_match",
            section_ids=["a"],
        )
    with pytest.raises(ValueError):
        log_search(
            tmp_path,
            query="st",
            tool="find_exact_text",
            method="exact_match",
            section_ids=["a"],
            scores=[0.1, 0.2],
        )
    exact = log_search(
        tmp_path,
        query="ST elevation",
        tool="Find_Exact_Text",
        method="exact_match",
        section_ids=["Book/V1/2", "Book/V1/4"],
        scores={"Book/V1/4": 0.2, "Book/V1/2": 0.9},
        agent_id="a1",
        role="builder",
    )
    closest = log_search(
        tmp_path,
        query="ischaemia",
        tool="find_sections_mentioning",
        method="closest_match",
        section_ids=["Book/V1/8"],
        scores=[0.4],
        agent_id="a1",
    )
    meaning = log_search(
        tmp_path,
        query="bundle branch",
        tool="find_sections_about",
        method="meaning_match",
        section_ids=["Book/V1/9"],
        agent_id="a1",
    )
    assert exact["tool"] == "find_exact_text"
    assert exact["method"] == "exact_match"
    assert exact["scores"] == [0.9, 0.2]
    assert closest["method"] == "closest_match"
    assert meaning["scores"] == [None]
    assert "mode" not in exact
    run_rows = read_run_log(tmp_path)
    search_rows = read_search_log(tmp_path)
    assert [row["event_id"] for row in run_rows] == [row["event_id"] for row in search_rows]
    assert [row["tool"] for row in search_rows] == [
        "find_exact_text",
        "find_sections_mentioning",
        "find_sections_about",
    ]
    assert [row["method"] for row in search_rows] == [
        "exact_match",
        "closest_match",
        "meaning_match",
    ]


def test_provenance_aggregates_per_page(tmp_path: Path):
    with pytest.raises(ValueError):
        add_provenance(tmp_path, "Book", nodes_created=-1)
    first = add_provenance(
        tmp_path,
        "Book",
        version="V2",
        pages=4,
        nodes_created=2,
        nodes_merged=1,
        nodes_recited=3,
        nodes_content_changed=1,
        conflicts_resolved=1,
        tokens=40,
        cost_usd=0.8,
    )
    assert first["nodes_recited"] == 3
    assert first["tokens_per_page"] == 10
    assert first["cost_usd_per_page"] == 0.2
    second = add_provenance(tmp_path, "Book", nodes_created=1, tokens=20, cost_usd=0.4)
    assert second["nodes_created"] == 3
    assert second["pages"] == 4
    assert second["version"] == "V2"
    assert second["tokens_per_page"] == 15
    assert second["cost_usd_per_page"] == 0.3
    other = add_provenance(tmp_path, "Notes", nodes_merged=2)
    assert other["tokens_per_page"] is None
    document = load_provenance(tmp_path)
    assert set(document["sources"]) == {"Book", "Notes"}
    events = [row for row in read_run_log(tmp_path) if row["event"] == "provenance"]
    assert events[0]["nodes_created"] == 2
    assert events[1]["tokens"] == 20
    assert "lead" not in events[0]


def test_concurrent_appends_keep_whole_json_lines(tmp_path: Path):
    from graph_building.run_state import RunState, discard_run_state

    RunState.load(tmp_path)
    errors: list[BaseException] = []

    def tools(index: int) -> None:
        try:
            for step in range(30):
                log_tool_call(
                    tmp_path,
                    agent_id=f"a{index}",
                    parent_id="parent",
                    tool="read",
                    arguments={"i": index, "j": step},
                    result=f"ok-{index}-{step}",
                )
        except BaseException as exc:
            errors.append(exc)

    def counts() -> None:
        try:
            for _ in range(30):
                add_provenance(tmp_path, "Book", nodes_created=1, tokens=2, pages=5, cost_usd=0.1)
        except BaseException as exc:
            errors.append(exc)

    workers = [threading.Thread(target=tools, args=(index,)) for index in range(6)]
    workers.append(threading.Thread(target=counts))
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert errors == []
    rows = read_run_log(tmp_path)
    assert len(rows) == 6 * 30 + 30
    assert len({row["event_id"] for row in rows}) == len(rows)
    book = load_provenance(tmp_path)["sources"]["Book"]
    assert book["nodes_created"] == 30
    assert book["tokens"] == 60
    assert book["tokens_per_page"] == 12
    assert book["cost_usd"] == 3
    discard_run_state(tmp_path)


def test_async_appends(tmp_path: Path):
    from graph_building.run_state import RunState, discard_run_state

    RunState.load(tmp_path)

    async def main() -> None:
        async def one(index: int) -> None:
            await asyncio.to_thread(
                log_tool_call,
                tmp_path,
                agent_id=f"a{index}",
                tool="read",
                arguments={"i": index},
                result="x",
            )

        await asyncio.gather(*(one(index) for index in range(24)))

    asyncio.run(main())
    rows = read_run_log(tmp_path)
    assert len(rows) == 24
    assert {row["agent_id"] for row in rows} == {f"a{index}" for index in range(24)}
    discard_run_state(tmp_path)


def test_hooks_are_optional_and_never_raise(tmp_path: Path):
    seen: list[str] = []

    class Recorder(ProgressHooks):
        def on_manifest(self, run_dir: Path, manifest: dict) -> None:
            seen.append(str(manifest["status"]))

        def on_log(self, run_dir: Path, event: dict) -> None:
            seen.append(str(event["event"]))

    set_progress_hooks(Recorder())
    start_manifest(tmp_path, git=_GIT)
    log_tool_call(tmp_path, agent_id="a", tool="read", arguments={}, result="ok")
    assert "running" in seen
    assert "tool_call" in seen

    class Boom:
        def on_progress(self, *_args, **_kwargs):
            raise RuntimeError("ui down")

        def on_log(self, *_args, **_kwargs):
            raise RuntimeError("ui down")

        def on_manifest(self, *_args, **_kwargs):
            raise RuntimeError("ui down")

        def on_status(self, *_args, **_kwargs):
            raise RuntimeError("ui down")

        def on_cost(self, *_args, **_kwargs):
            raise RuntimeError("ui down")

    set_progress_hooks(Boom())
    payload = write_progress(tmp_path, 15, "halfway")
    assert payload["percent"] == 15
    log_tool_call(tmp_path, agent_id="a", tool="read", arguments={}, result="still ok")
    finalize_manifest(tmp_path, status="completed", tokens=1, cost_usd=0)
    notify("on_progress", tmp_path, 15, "halfway")
    set_progress_hooks(object())
    notify("missing", tmp_path)
    set_progress_hooks(None)
    notify("on_progress", tmp_path, 1, "")
    assert load_manifest(tmp_path)["status"] == "completed"


def test_progress_logger_records_tool_calls(tmp_path: Path):
    logger = RunProgressLogger(tmp_path, print_to_stdout=False, agent_id="V9", role="builder")
    logger.on_tool_start(
        "get_section",
        {"source_id": "Book/V1/1", "api_key": "sk-secret-abcdefghij"},
        call_id="c-get",
    )
    logger.on_tool_start("list_files", {}, call_id="c-list")
    logger.on_tool_end("list_files", "files", call_id="c-list")
    logger.on_tool_end("get_section", "section body", call_id="c-get")
    logger.on_tool_end("orphan", "x", call_id="c-orphan")
    rows = read_run_log(tmp_path)
    assert [row["tool"] for row in rows] == ["list_files", "get_section", "orphan"]
    assert rows[0]["result_summary"] == "files"
    assert rows[0]["agent_id"] == "V9"
    assert rows[0]["role"] == "builder"
    assert rows[1]["arguments"]["source_id"] == "Book/V1/1"
    assert rows[1]["arguments"]["api_key"] == "[redacted]"
    assert rows[2]["arguments"] is None
    assert "sk-secret-abcdefghij" not in _raw_logs(tmp_path)
    assert not (tmp_path / "execution_log.jsonl").exists()
    execution = builder_lead_rows(tmp_path)
    assert "sk-secret-abcdefghij" not in json.dumps(execution)
    assert [row["kind"] for row in execution].count("tool_call") == 2
    assert [row["kind"] for row in execution].count("tool_result") == 3


def test_search_tool_logs_only_when_a_run_is_bound(tmp_path: Path):
    document = Document(
        page_content="ST elevation criteria",
        metadata={
            "file_name": "Book",
            "version": "V1",
            "index": 0,
            "title": "ST",
            "source_id": "Book/V1/0",
            "virtual_path": "data/Book",
        },
    )
    catalog = SourceCatalog(
        documents_root=tmp_path,
        files=[CorpusFile("Book", "V1", ("V1",), tmp_path / "Book.jsonl")],
    )
    tools = {
        item.name: item
        for item in literature_search_tools(catalog, [document])
    }
    unbound = tools["find_exact_text"].invoke({"query": "elevation"})
    assert "ST elevation" in unbound
    assert not (tmp_path / "search_log.jsonl").is_file()

    run = tmp_path / "run"
    run.mkdir()
    with bound_agent(run, agent_id="V2", parent_id="parent-1", role="builder"):
        found = tools["find_exact_text"].invoke({"query": "elevation"})
        tools["find_sections_mentioning"].invoke({"query": "elevation", "top_k": 3})
    assert "ST elevation" in found
    rows = read_search_log(run)
    assert [row["tool"] for row in rows] == ["find_exact_text", "find_sections_mentioning"]
    assert [row["method"] for row in rows] == ["exact_match", "closest_match"]
    assert rows[0]["query"] == "elevation"
    assert rows[0]["section_ids"] == ["Book/V1/0"]
    assert rows[0]["scores"] == [1.0]
    assert rows[0]["agent_id"] == "V2"
    assert rows[0]["parent_id"] == "parent-1"
    assert rows[0]["role"] == "builder"
    assert [row["event"] for row in read_run_log(run)] == ["search", "search"]


def test_builder_status_reports_through_hooks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from app import builder_service

    monkeypatch.setattr(builder_service, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(builder_service, "_HOOK_SNAPSHOT", {})
    run = tmp_path / "run1"
    run.mkdir()
    seen: list[tuple] = []

    class Recorder(ProgressHooks):
        def on_progress(self, run_dir: Path, percent: float, note: str = "") -> None:
            seen.append(("progress", percent, note))

        def on_status(self, run_dir: Path, status: str, note: str = "") -> None:
            seen.append(("status", status))

    set_progress_hooks(Recorder())
    write_progress(run, 40, "halfway")
    assert ("progress", 40.0, "halfway") in seen
    seen.clear()
    payload = builder_service.builder_run_status("run1")
    assert payload["progress"]["percent"] == 40
    assert ("status", payload["status"]) in seen
    assert ("progress", 40.0, "halfway") in seen
    seen.clear()
    again = builder_service.builder_run_status("run1")
    assert again["status"] == payload["status"]
    assert seen == []

    class Boom(ProgressHooks):
        def on_status(self, *_args, **_kwargs):
            raise RuntimeError("ui down")

        def on_progress(self, *_args, **_kwargs):
            raise RuntimeError("ui down")

    set_progress_hooks(Boom())
    monkeypatch.setattr(builder_service, "_HOOK_SNAPSHOT", {})
    assert builder_service.builder_run_status("run1")["progress"]["percent"] == 40


def test_manifest_roles_and_sources_from_the_current_builder(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("API_KEY", "supersecret-value")
    roles = _roles_for_manifest()
    blob = json.dumps(roles)
    assert "supersecret-value" not in blob
    assert "api_key" not in blob
    assert roles["builder"]["settings"]["temperature"] == 0
    assert "model" in roles["builder"]
    sources = _sources_for_manifest(
        {"files": [{"name": "Book", "latest_version": "V3"}, {"name": ""}, "skip"]}
    )
    assert sources == [{"id": "Book", "version": "V3"}]


def test_redact_keeps_token_counts():
    assert redact({"max_tokens": 100, "prompt_tokens": 5, "password": "hidden"}) == {
        "max_tokens": 100,
        "prompt_tokens": 5,
        "password": "[redacted]",
    }
