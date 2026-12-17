"""STA-331: KB build runs in the inspector (manifest adapter, workers.jsonl fold)."""

from __future__ import annotations

import ast
import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from run_records.reader import read_run, run_as_dict
from tests.helpers.step_fixtures import builder_cost_rows, write_builder_cost_rows, write_builder_lead_rows

client = TestClient(app)
REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
COMMITTED = REPO / "data" / "graph_building" / "runs" / "run_20261028_175641"

RESULT_CANARY = "RESULT_SUMMARY_CANARY_331"
ARG_CANARY = "ARGUMENT_VALUE_CANARY_331"
GRAPH_CANARY = "GRAPHML_BODY_CANARY_331"
QUESTION_CANARY = "CACHE_QUESTION_CANARY_331"


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _charge(**extra: object) -> dict:
    row = {
        "usd": 0.0,
        "usd_source": "provider",
        "prompt_tokens": 10,
        "completion_tokens": 1,
        "cached_tokens": 0,
    }
    row.update(extra)
    return row


def _write_build(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "run_manifest.json").write_text(
        json.dumps(
            {
                "run_id": root.name,
                "kind": "kb_build",
                "status": "completed",
                "cost_usd": 0.35,
                "started_at": "2026-01-01T00:00:00+00:00",
                "ended_at": "2026-01-01T01:00:00+00:00",
                "git": {"commit": "abc123def", "dirty": True},
                "agent_name": "V5",
                "metadata": {"agent_name": "V5"},
            }
        ),
        encoding="utf-8",
    )
    (root / "continuation.json").write_text(
        json.dumps({"status": "completed", "note": "Extraction completed."}),
        encoding="utf-8",
    )
    # progress.json still says started. The reader must not use it for status.
    (root / "progress.json").write_text(
        json.dumps({"percent": 0.0, "note": "started"}),
        encoding="utf-8",
    )
    (root / "Graph.graphml").write_text(GRAPH_CANARY, encoding="utf-8")
    _jsonl(
        root / "workers.jsonl",
        [
            {
                "event": "started",
                "worker_id": "worker-001",
                "parent_id": "V5",
                "role": "worker",
                "section_id": "sec/1",
                "turn": 1,
                "checkpoint_index": 0,
            },
            {
                "event": "tool_call",
                "worker_id": "worker-001",
                "tool": "submit_finding",
                "call_id": "c1",
                "arguments": {"claim": ARG_CANARY},
            },
            {
                "event": "tool",
                "worker_id": "worker-001",
                "tool": "submit_finding",
                "call_id": "c1",
                "arguments": {"claim": ARG_CANARY},
                "result_summary": RESULT_CANARY,
            },
            {
                "event": "finished",
                "worker_id": "worker-001",
                "parent_id": "V5",
                "role": "worker",
            },
            {
                "event": "cache_hit",
                "question": QUESTION_CANARY,
                "section_id": "sec/1",
                "checkpoint_index": 0,
                "turn": 1,
            },
        ],
    )
    write_builder_cost_rows(
        root,
        [
            _charge(role="builder", agent_id="V5", usd=0.2),
            _charge(role="worker", agent_id="worker-001", parent_id="V5", usd=0.1),
            _charge(role="finding_check", agent_id="worker-001", parent_id="V5", usd=0.05),
        ],
    )
    write_builder_lead_rows(
        root,
        [
            {
                "kind": "tool_call",
                "name": "read_skill",
                "call_id": "lead-1",
                "turn": 0,
                "body": {"skill_name": ARG_CANARY},
            },
            {
                "kind": "tool_result",
                "name": "read_skill",
                "call_id": "lead-1",
                "turn": 0,
                "body": RESULT_CANARY,
            },
        ],
    )


def _snapshot(root: Path) -> list[tuple[str, int]]:
    rows = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            rows.append((path.relative_to(root).as_posix(), path.stat().st_mtime_ns))
    return rows


def _isolate(monkeypatch, build: Path, reasoning: Path) -> None:
    empty = build.parent / "_empty_sources"
    empty.mkdir(exist_ok=True)
    monkeypatch.setattr("app.inspector_service.build_runs_root", lambda: build)
    monkeypatch.setattr("app.inspector_service.reasoning_runs_root", lambda: reasoning)
    for name in (
        "evaluation_runs_root",
        "mapping_runs_root",
        "mapping_lead_runs_root",
        "case_runs_root",
    ):
        monkeypatch.setattr(f"app.inspector_service.{name}", lambda path=empty: path)


def test_synthetic_build_tree_workers_finding_check_and_cache_hits(tmp_path: Path) -> None:
    from graph_building.cost import cost_breakdowns
    from graph_building.workers import subagents_payload

    run_dir = tmp_path / "run_synth"
    _write_build(run_dir)
    before = _snapshot(run_dir)
    tree = read_run(run_dir)
    assert _snapshot(run_dir) == before

    assert tree.kind == "kb_build"
    assert tree.status == "completed"
    assert tree.git is not None
    assert tree.git.commit == "abc123def"
    assert tree.git.dirty is True
    assert not (run_dir / "cost.jsonl").exists()
    assert not (run_dir / "execution_log.jsonl").exists()
    rows = builder_cost_rows(run_dir)
    breakdown = cost_breakdowns(rows)
    assert tree.cost_usd == pytest.approx(breakdown["total_usd"])
    assert tree.cost_usd == pytest.approx(0.35)

    phase = tree.phases[0]
    assert phase.phase_id == "kb_build"
    assert phase.counts["cache_hit"] == 1
    assert phase.counts["done"] == 1
    assert {ref.path for ref in phase.outputs} == {"Graph.graphml"}
    by_id = {agent.agent_id: agent for agent in phase.agents}
    assert set(by_id) == {"builder", "worker-001", "worker-001/finding_check"}
    assert by_id["builder"].kind == "builder"
    assert by_id["builder"].parent_id is None
    assert by_id["builder"].cost_usd == pytest.approx(breakdown["lead_usd"])
    assert by_id["builder"].cost_usd == pytest.approx(0.2)
    assert by_id["worker-001"].kind == "worker"
    assert by_id["worker-001"].parent_id == "builder"
    assert by_id["worker-001"].section_id == "sec/1"
    assert by_id["worker-001"].status == "finished"
    assert by_id["worker-001"].cost_usd == pytest.approx(0.1)
    finding = by_id["worker-001/finding_check"]
    assert finding.kind == "finding_check"
    assert finding.parent_id == "worker-001"
    assert finding.cost_usd == pytest.approx(0.05)
    sub = (by_id["worker-001"].cost_usd or 0) + (finding.cost_usd or 0)
    assert sub == pytest.approx(breakdown["subagents_usd"])

    worker_calls = by_id["worker-001"].calls
    assert len(worker_calls) == 1
    assert worker_calls[0].tool == "submit_finding"
    assert worker_calls[0].call_id == "c1"
    assert worker_calls[0].arg_keys == ("claim",)
    assert worker_calls[0].result_bytes is None
    payload = subagents_payload(run_dir, rows)
    assert [worker["id"] for worker in payload["workers"]] == ["worker-001"]
    assert len(payload["cache_hits"]) == 1

    blob = json.dumps(run_as_dict(tree), ensure_ascii=False)
    for canary in (RESULT_CANARY, ARG_CANARY, GRAPH_CANARY, QUESTION_CANARY):
        assert canary not in blob
    assert "result_summary" not in blob
    assert '"arguments"' not in blob


def test_reader_writes_nothing_and_legacy_manifest_is_not_a_run(tmp_path: Path, monkeypatch) -> None:
    build = tmp_path / "builds"
    legacy = build / "old_only"
    legacy.mkdir(parents=True)
    (legacy / "manifest.json").write_text('{"status": "completed"}\n', encoding="utf-8")
    (legacy / "continuation.json").write_text('{"status": "completed"}\n', encoding="utf-8")
    real = build / "run_real"
    _write_build(real)
    reasoning = tmp_path / "reasoning"
    marker = reasoning / "kbA" / "offline" / "ds" / "1" / "V7"
    marker.mkdir(parents=True)
    (marker / "continuation.json").write_text('{"status": "completed", "agent_name": "V7"}\n', encoding="utf-8")
    # A manifest-kind build folder parked under the reasoning root is not a reasoning row.
    parked = reasoning / "run_parked"
    _write_build(parked)
    # A folder with only a per-run cost.jsonl is a run nowhere: no run writes that file any more.
    (build / "cost_only").mkdir()
    (build / "cost_only" / "cost.jsonl").write_text(
        json.dumps(_charge(role="worker", agent_id="w", usd=0.01)) + "\n",
        encoding="utf-8",
    )
    (reasoning / "cost_only").mkdir()
    (reasoning / "cost_only" / "cost.jsonl").write_text(
        json.dumps(_charge(role="worker", agent_id="w", usd=0.01)) + "\n",
        encoding="utf-8",
    )
    # A reasoning folder with no manifest is not a build row.
    (build / "reason_only").mkdir()
    (build / "reason_only" / "continuation.json").write_text(
        '{"status": "completed"}\n',
        encoding="utf-8",
    )
    _isolate(monkeypatch, build, reasoning)

    before = _snapshot(build)
    listed = client.get("/api/runs", params={"source": "build"})
    assert listed.status_code == 200
    assert _snapshot(build) == before
    ids = [row["run_id"] for row in listed.json()["runs"]]
    assert ids == ["build:run_real"]
    assert listed.json()["runs"][0]["kind"] == "kb_build"

    reasoning_rows = client.get("/api/runs", params={"source": "reasoning"}).json()["runs"]
    reasoning_ids = [row["run_id"] for row in reasoning_rows]
    assert "reasoning:run_parked" not in reasoning_ids
    assert "reasoning:kbA/offline/ds/1/V7" in reasoning_ids
    assert "reasoning:cost_only" not in reasoning_ids
    assert all(row["kind"] != "kb_build" for row in reasoning_rows)

    unknown = client.get("/api/runs", params={"source": "nope"})
    assert unknown.status_code == 400


def test_manifest_name_constant_is_gone_and_not_imported() -> None:
    import graph_building.paths as paths
    from graph_building.paths import RUN_MANIFEST_NAME
    from graph_building.run_metadata import MANIFEST_NAME

    assert not hasattr(paths, "MANIFEST_NAME")
    assert MANIFEST_NAME == RUN_MANIFEST_NAME
    offenders: list[str] = []
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "graph_building.paths":
                for alias in node.names:
                    if alias.name == "MANIFEST_NAME":
                        offenders.append(f"{path.relative_to(SRC)}:{node.lineno}")
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id == "paths" and node.attr == "MANIFEST_NAME":
                    offenders.append(f"{path.relative_to(SRC)}:{node.lineno}")
    assert offenders == []
    package = SRC / "run_records"
    layer: list[str] = []
    for path in package.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("graph_building"):
                layer.append(f"{path.relative_to(SRC)}:{node.lineno}")
    assert layer == []


def test_api_build_tree_hides_summaries_and_argument_values(tmp_path: Path, monkeypatch) -> None:
    build = tmp_path / "builds"
    _write_build(build / "run_synth")
    _isolate(monkeypatch, build, tmp_path / "reasoning")
    tree = client.get("/api/runs/build:run_synth/tree")
    assert tree.status_code == 200
    body = tree.text
    for canary in (RESULT_CANARY, ARG_CANARY, GRAPH_CANARY, QUESTION_CANARY):
        assert canary not in body
    assert "result_summary" not in body
    payload = tree.json()
    assert payload["run_id"] == "build:run_synth"
    assert payload["status"] == "completed"
    assert payload["cost_usd"] == pytest.approx(0.35)
    assert payload["git"]["commit"] == "abc123def"
    agents = {agent["agent_id"]: agent for agent in payload["phases"][0]["agents"]}
    assert "calls" not in agents["worker-001"]
    page = client.get("/api/runs/build:run_synth/agents/worker-001/calls")
    assert page.status_code == 200
    assert RESULT_CANARY not in page.text
    assert ARG_CANARY not in page.text
    call = page.json()["calls"][0]
    assert call["arg_keys"] == ["claim"]
    assert call["result_bytes"] is None
    assert "arguments" not in call
    assert "result_summary" not in call


def test_manifest_adapter_groups_stages_and_does_not_add_child_cost(tmp_path: Path) -> None:
    job = tmp_path / "job-1"
    job.mkdir()
    (job / "run_manifest.json").write_text(
        json.dumps(
            {
                "run_id": "job-1",
                "kind": "evaluation_job",
                "status": "interrupted",
                "git": {"commit": "deadbeef", "dirty": False},
                "metadata": {"setup_id": "setup-a"},
            }
        ),
        encoding="utf-8",
    )
    _jsonl(
        job / "run_log.jsonl",
        [
            {"event": "stage", "stage": "mapping", "state": "start"},
            {"event": "stage", "stage": "mapping", "state": "end", "status": "ok", "cache_hit": False, "usd": 0.2},
            {"event": "child_run", "stage": "mapping", "run_ref": "mapping:patient/doc"},
            {"event": "stage", "stage": "reasoning", "state": "start"},
        ],
    )
    _jsonl(
        job / "cost.jsonl",
        [
            _charge(role="lead", agent_id="lead", phase="mapping", usd=0.2),
        ],
    )
    child = job / "child"
    child.mkdir()
    (child / "cost.jsonl").write_text(
        json.dumps(_charge(role="worker", agent_id="hidden", usd=9.0)) + "\n",
        encoding="utf-8",
    )
    tree = read_run(job)
    assert tree.kind == "evaluation_job"
    assert tree.status == "interrupted"
    assert tree.cost_usd == pytest.approx(0.2)
    assert tree.cost_usd != pytest.approx(9.2)
    assert [phase.phase_id for phase in tree.phases] == ["mapping", "reasoning"]
    assert tree.phases[0].counts["done"] == 1
    assert tree.phases[0].child_runs[0].run_id == "mapping:patient/doc"
    assert tree.phases[1].status == "interrupted"
    assert tree.phases[1].counts["running"] == 1
    blob = json.dumps(run_as_dict(tree))
    assert "hidden" not in blob


def _committed_as_builder_run(dest: Path) -> Path:
    """The committed run's files, with its calls and lead turns as step records of a test-made builder run.

    The tracked run is data and stays as it is (it still has the old ``cost.jsonl`` and
    ``execution_log.jsonl``); the copy carries the same calls and turns in ``work/steps``.
    """
    dest.mkdir(parents=True)
    for path in COMMITTED.iterdir():
        if path.is_file() and path.name not in {"cost.jsonl", "execution_log.jsonl"}:
            shutil.copy2(path, dest / path.name)
    write_builder_cost_rows(dest, _read_jsonl_rows(COMMITTED / "cost.jsonl"))
    write_builder_lead_rows(dest, _read_jsonl_rows(COMMITTED / "execution_log.jsonl"))
    return dest


def _read_jsonl_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.mark.skipif(not COMMITTED.is_dir(), reason="committed KB run is not in this checkout")
def test_committed_run_matches_build_window_totals(tmp_path: Path) -> None:
    from graph_building.cost import cost_breakdowns, load_cost_series
    from graph_building.workers import is_subagent_row, subagents_payload

    run = _committed_as_builder_run(tmp_path / "run_committed")
    before = _snapshot(run)
    rows = load_cost_series(run)
    breakdown = cost_breakdowns(rows)
    payload = subagents_payload(run, rows)
    again = subagents_payload(run, rows)
    assert json.dumps(again, sort_keys=True, default=str) == json.dumps(payload, sort_keys=True, default=str)
    tree = read_run(run)
    assert _snapshot(run) == before

    assert tree.status == "completed"
    assert tree.kind == "kb_build"
    assert tree.cost_usd == pytest.approx(breakdown["total_usd"])
    assert tree.cost_usd == pytest.approx(0.78640113)
    by_id = {agent.agent_id: agent for agent in tree.phases[0].agents}
    assert by_id["builder"].cost_usd == pytest.approx(breakdown["lead_usd"])
    assert by_id["builder"].cost_usd == pytest.approx(0.49676593)
    workers = [agent for agent in tree.phases[0].agents if agent.kind != "finding_check" and agent.agent_id != "builder"]
    checks = [agent for agent in tree.phases[0].agents if agent.kind == "finding_check"]
    assert [agent.agent_id for agent in workers] == [worker["id"] for worker in payload["workers"]]
    assert len(workers) == 192
    assert len(checks) == 180
    assert tree.phases[0].counts["cache_hit"] == 122
    assert len(payload["cache_hits"]) == 122
    sub = sum(agent.cost_usd or 0 for agent in (*workers, *checks))
    assert sub == pytest.approx(breakdown["subagents_usd"])
    assert sub == pytest.approx(0.2896352)
    worker_usd = sum(agent.cost_usd or 0 for agent in workers)
    check_usd = sum(agent.cost_usd or 0 for agent in checks)
    assert worker_usd == pytest.approx(0.2491142)
    assert check_usd == pytest.approx(0.040521)
    assert sum(1 for row in rows if not is_subagent_row(row)) == 223
    blob = json.dumps(run_as_dict(tree), ensure_ascii=False)
    assert "quote text was not found in the section" not in blob
    assert "result_summary" not in blob
