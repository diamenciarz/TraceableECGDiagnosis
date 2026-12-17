"""STA-144 / W3 per-worker logging."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from ecgpipeline.step_records import cost_rows
from reasoning.worker_log import (
    load_worker_events,
    load_worker_index,
    record_worker_event,
    accumulate_worker_usage_index,
    rebuild_worker_index,
    workers_present,
)

client = TestClient(app)


@pytest.fixture
def reasoning_root(tmp_path, monkeypatch):
    root = tmp_path / "reasoning_runs"
    root.mkdir()
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", root)
    monkeypatch.setattr("app.reasoning_service.REASONING_RUNS_ROOT", root)
    return root


def test_worker_event_round_trip_and_index(reasoning_root):
    run_dir = reasoning_root / "g1/offline/ds1/run_workers"
    run_dir.mkdir(parents=True)

    record_worker_event(run_dir, "dx-a", "started", {"wave": 0, "diagnosis": "Long_QT"})
    record_worker_event(run_dir, "dx-b", "started", {"wave": 1, "diagnosis": "STEMI"})
    record_worker_event(run_dir, "dx-b", "wait_edge", {"from": "dx-b", "on": "dx-a"})
    record_worker_event(run_dir, "dx-b", "question", {"depends_on": "dx-a"})
    record_worker_event(
        run_dir,
        "dx-a",
        "result",
        {"verdict": "present", "refs": ["rule:x"], "argument": "supported"},
    )

    events_a = load_worker_events(run_dir, "dx-a")
    assert [row["kind"] for row in events_a] == ["started", "result"]
    assert events_a[0]["diagnosis"] == "Long_QT"

    index = load_worker_index(run_dir)
    by_id = {row["id"]: row for row in index["workers"]}
    assert by_id["dx-a"]["state"] == "finished"
    assert by_id["dx-b"]["state"] == "suspended"
    assert index["wait_edges"] == [{"from": "dx-b", "on": "dx-a"}]

    rebuilt = rebuild_worker_index(run_dir)
    assert rebuilt["wait_edges"] == index["wait_edges"]
    assert {row["id"] for row in rebuilt["workers"]} == {"dx-a", "dx-b"}


def test_worker_usage_updates_index_totals_only(reasoning_root):
    run_dir = reasoning_root / "g1/offline/ds1/run_cost"
    run_dir.mkdir(parents=True)
    record_worker_event(run_dir, "worker-1", "started", {"wave": 0, "diagnosis": "Long_QT"})

    accumulate_worker_usage_index(
        run_dir,
        "worker-1",
        {
            "model": "fake/model",
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "cached_tokens": 40,
            "context_length": 128000,
            "context_tokens": 900,
            "usd": 0.01,
        },
    )
    accumulate_worker_usage_index(
        run_dir,
        "worker-2",
        {
            "prompt_tokens": 50,
            "completion_tokens": 5,
            "usd": 0.005,
        },
    )

    # The index update is not a ledger writer: no row, no model_call (STA-469).
    assert cost_rows(run_dir) == []
    assert not list(run_dir.rglob("cost.jsonl")), "a worker call has no per-run cost file"

    index = load_worker_index(run_dir)
    totals = index["totals"]
    assert totals["prompt_tokens"] == 150
    assert totals["completion_tokens"] == 25
    assert totals["cached_tokens"] == 40
    assert totals["cost_known"] is True
    assert totals["usd"] == pytest.approx(0.015)


def test_compare_script_with_and_without_workers(reasoning_root):
    empty = reasoning_root / "empty"
    empty.mkdir()
    with_workers = reasoning_root / "with_workers"
    with_workers.mkdir()
    record_worker_event(with_workers, "dx-a", "started", {"wave": 0, "diagnosis": "Long_QT"})
    accumulate_worker_usage_index(with_workers, "dx-a", {"prompt_tokens": 10, "completion_tokens": 1, "usd": 0.001})

    script = Path(__file__).resolve().parents[2] / "scripts" / "compare_reasoning_runs.py"
    empty_out = subprocess.check_output(
        [sys.executable, str(script), str(empty)],
        text=True,
    )
    assert "worker costs:" not in empty_out

    worker_out = subprocess.check_output(
        [sys.executable, str(script), str(with_workers)],
        text=True,
    )
    assert "worker costs:" in worker_out
    assert "total:" in worker_out
    assert workers_present(with_workers)


def test_reasoning_workers_api(reasoning_root):
    rel = "g1/offline/ds1/run_api"
    run_dir = reasoning_root.joinpath(*rel.split("/"))
    run_dir.mkdir(parents=True)
    record_worker_event(run_dir, "dx-a", "started", {"wave": 0, "diagnosis": "Long_QT"})

    response = client.get("/api/reasoning/workers", params={"path": rel})
    assert response.status_code == 200
    payload = response.json()
    assert payload["workers"][0]["id"] == "dx-a"
    assert payload["workers"][0]["diagnosis"] == "Long_QT"
    assert payload["workers"][0]["events"][0]["kind"] == "started"


def test_reasoning_workers_api_returns_start_error(reasoning_root):
    rel = "g1/offline/ds1/run_start_err"
    run_dir = reasoning_root.joinpath(*rel.split("/"))
    run_dir.mkdir(parents=True)
    record_worker_event(
        run_dir,
        "_start",
        "start_error",
        {"message": "RuntimeError: worker fan-out failed"},
    )

    index = load_worker_index(run_dir)
    assert index.get("start_error") == "RuntimeError: worker fan-out failed"

    response = client.get("/api/reasoning/workers", params={"path": rel})
    assert response.status_code == 200
    payload = response.json()
    assert payload.get("start_error") == "RuntimeError: worker fan-out failed"
    assert payload.get("workers") == []
