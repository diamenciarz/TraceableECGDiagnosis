"""STA-330: inspector runs API reads only through run_records.reader."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from tests.run_records.test_sta329_reader import PATIENT_CANARY, _jsonl, _write, v7_complete_folder

client = TestClient(app)


def _isolate_sources(monkeypatch, reasoning: Path) -> None:
    """Keep listing on the fixture. Other sources must not see the real data roots."""
    empty = reasoning / "_empty_sources"
    empty.mkdir(exist_ok=True)
    monkeypatch.setattr("app.inspector_service.reasoning_runs_root", lambda: reasoning)
    for name in (
        "build_runs_root",
        "evaluation_runs_root",
        "mapping_runs_root",
        "mapping_lead_runs_root",
        "case_runs_root",
    ):
        monkeypatch.setattr(
            f"app.inspector_service.{name}",
            lambda path=empty: path,
        )


def test_inspector_list_tree_and_paginated_calls(tmp_path: Path, monkeypatch) -> None:
    v7_complete_folder(tmp_path)
    _isolate_sources(monkeypatch, tmp_path)

    listed = client.get("/api/runs")
    assert listed.status_code == 200
    runs = listed.json()["runs"]
    assert len(runs) == 1
    run_id = runs[0]["run_id"]
    assert run_id == "reasoning:kbA/offline/mitdb/100/V7"
    assert "phases" not in runs[0]
    assert runs[0]["documents"]
    assert PATIENT_CANARY not in listed.text

    tree = client.get(f"/api/runs/{run_id}/tree")
    assert tree.status_code == 200
    payload = tree.json()
    assert payload["status"] == "completed"
    assert payload["cost_usd"] is not None
    agents = payload["phases"][0]["agents"]
    assert "calls" not in agents[0]
    assert agents[0]["call_count"] >= 1
    assert PATIENT_CANARY not in tree.text
    assert "report.md" in {doc["path"] for doc in payload["phases"][0]["outputs"]}

    lead_id = agents[0]["agent_id"]
    page = client.get(
        f"/api/runs/{run_id}/agents/{lead_id}/calls",
        params={"offset": 0, "limit": 1},
    )
    assert page.status_code == 200
    body = page.json()
    assert body["total"] >= 1
    assert len(body["calls"]) == 1
    assert body["calls"][0]["arg_keys"] is not None
    assert PATIENT_CANARY not in page.text

    missing = client.get(f"/api/runs/{run_id}/agents/no-such-agent/calls")
    assert missing.status_code == 404


def test_inspector_shows_cost_stop_on_run_and_phase(tmp_path: Path, monkeypatch) -> None:
    run_dir = tmp_path / "kbS" / "offline" / "ds" / "stop" / "V7"
    run_dir.mkdir(parents=True)
    (run_dir / "continuation.json").write_text(
        '{"status": "completed", "note": "Stopped: cost limit reached", "extra": {"stop_reason": "cost limit reached"}}',
        encoding="utf-8",
    )
    (run_dir / "progress.json").write_text(
        '{"percent": 40.0, "note": "cost limit reached"}',
        encoding="utf-8",
    )
    _isolate_sources(monkeypatch, tmp_path)
    bare = client.get("/api/runs/kbS/offline/ds/stop/V7/tree")
    assert bare.status_code == 400
    tree = client.get("/api/runs/reasoning:kbS/offline/ds/stop/V7/tree").json()
    assert tree["stop"]["reason"] == "cost limit reached"
    assert tree["phases"][0]["stop"]["reason"] == "cost limit reached"


def test_inspector_rejects_path_escape(tmp_path: Path, monkeypatch) -> None:
    _isolate_sources(monkeypatch, tmp_path)
    response = client.get("/api/runs/../secret/tree")
    assert response.status_code in {400, 404}


def test_inspector_tree_and_calls_for_encoded_colon_worker(tmp_path: Path, monkeypatch) -> None:
    from ecgpipeline.worker_threads import worker_dir_name

    worker_id = "tree:Long_QT"
    folder = worker_dir_name(worker_id)
    assert ":" not in folder
    assert folder != worker_id

    run_dir = tmp_path / "kbA" / "offline" / "mitdb" / "enc" / "V7"
    _write(run_dir, "continuation.json", {"status": "completed", "agent_name": "V7"})
    _write(
        run_dir,
        "workers/index.json",
        {
            "workers": [
                {
                    "id": worker_id,
                    "diagnosis": "Long_QT",
                    "state": "finished",
                    "worker_kind": "tree",
                }
            ]
        },
    )
    _jsonl(
        run_dir,
        f"workers/{folder}/events.jsonl",
        [
            {"kind": "started", "diagnosis": "Long_QT"},
            {"kind": "turn", "turn": 0, "call_id": "enc-turn"},
            {"kind": "result", "call_id": "enc-result", "verdict": "present"},
        ],
    )
    assert not (run_dir / "workers" / worker_id).exists()

    _isolate_sources(monkeypatch, tmp_path)
    run_id = "reasoning:kbA/offline/mitdb/enc/V7"

    tree = client.get(f"/api/runs/{run_id}/tree")
    assert tree.status_code == 200
    agents = {agent["agent_id"]: agent for agent in tree.json()["phases"][0]["agents"]}
    assert worker_id in agents
    assert agents[worker_id]["kind"] == "tree"
    assert agents[worker_id]["diagnosis_id"] == "Long_QT"
    assert agents[worker_id]["call_count"] >= 1
    assert "calls" not in agents[worker_id]

    page = client.get(f"/api/runs/{run_id}/agents/{worker_id}/calls")
    assert page.status_code == 200
    body = page.json()
    assert body["agent_id"] == worker_id
    assert body["total"] >= 1
    assert {call["tool"] for call in body["calls"]} >= {"turn", "result"}
    assert {call["call_id"] for call in body["calls"]} >= {"enc-turn", "enc-result"}
