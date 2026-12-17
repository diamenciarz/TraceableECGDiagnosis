"""STA-504: scripts/time_live_update.py drives the real live HTTP routes.

No paid calls. The reasoning model is replaced by a scripted runner that writes
a run folder (cost rows, timings.jsonl) and finishes at once; everything else is
the real route -> live session -> scheduler path.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import live_session
from app.config import settings
from app.live_session import clear_sessions, get_live_session, set_live_root
from graph_building.continuation import write_continuation
from ecgpipeline import step_records
from tests.helpers.step_fixtures import write_cost_rows
from tests.viewer.sta414_helpers import _firing_graph, _isolate_caches

REPO = Path(__file__).resolve().parents[2]
FS = 100


def _load_script():
    spec = importlib.util.spec_from_file_location("time_live_update", REPO / "scripts" / "time_live_update.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["time_live_update"] = module
    spec.loader.exec_module(module)
    return module


script = _load_script()


class ClientHttp:
    """The script's ``request`` interface over a TestClient: same routes, no sockets."""

    def __init__(self, client: TestClient) -> None:
        self.client = client
        self.calls: list[tuple[str, str]] = []

    def request(self, method, path, body=None):
        self.calls.append((method, path))
        response = self.client.request(method, path, json=body)
        if response.status_code >= 400:
            raise script.TimingError(f"{method} {path} -> HTTP {response.status_code}: {response.text[:300]}")
        return response.json()


def _write_record(uploaded: Path, name: str, seconds: float) -> None:
    folder = uploaded / "demo" / name
    folder.mkdir(parents=True)
    n = int(seconds * FS)
    np.save(folder / "signal.npy", np.random.default_rng(1).normal(size=(2, n)).astype(np.float32))
    (folder / "label.json").write_text(
        json.dumps({"dataset": "demo", "record_id": name, "fs": FS, "channels": ["I", "II"], "n_samples": n}),
        encoding="utf-8",
    )


@pytest.fixture
def env(tmp_path, monkeypatch):
    _isolate_caches(tmp_path, monkeypatch)
    uploaded = tmp_path / "uploaded"
    uploaded.mkdir()
    monkeypatch.setattr(settings, "uploaded_signal_root", uploaded)
    set_live_root(uploaded / "live")
    runs = tmp_path / "reasoning_runs"
    runs.mkdir()
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", runs)
    monkeypatch.setattr("app.reasoning_service.REASONING_RUNS_ROOT", runs)
    graph = _firing_graph(tmp_path / "graphs")
    monkeypatch.setattr(settings, "graph_root", tmp_path / "graphs")
    seen: list[dict] = []
    cost = {"usd": 0.002}

    def scripted_runner(request: dict) -> dict:
        """Stand-in for the paid model: a finished run folder with cost rows and timings."""
        sid = str(request["signal_id"]).split("/")[-1]
        session = get_live_session(sid)
        n = len(seen) + 1
        seen.append({"request": request, "n_samples": session.n_samples})
        run_id = f"g1/live/uploaded/{sid}-run-{n}"
        run_dir = runs.joinpath(*run_id.split("/"))
        run_dir.mkdir(parents=True)
        write_continuation(run_dir, status="completed", agent_name="V8", note="scripted")
        write_cost_rows(
            run_dir,
            [
                {
                    "prompt_tokens": 100,
                    "completion_tokens": 10,
                    "cached_tokens": 0,
                    "cache_write_tokens": 0,
                    "usd": cost["usd"],
                    "usd_source": "provider",
                    "turn": 0,
                    "checkpoint_index": 0,
                    "category": "tools",
                    "role": "lead",
                }
            ],
        )
        step_records.mark_finished(run_dir, "lead")  # a real lead step ends with a finished record
        warm = n > 1
        with step_records.timings_scope(run_dir, record_id="rec"):
            with step_records.timed("mapping", parent=None, cache_hit=warm):
                pass
            with step_records.timed("delineation", parent=None, cache_hit=warm):
                pass
            with step_records.timed("reasoning", parent=None):
                with step_records.timed("lead", parent="reasoning"):
                    pass
        return {"tokens": 110, "id": run_id, "status": "completed"}

    monkeypatch.setattr(live_session, "_default_reasoning_runner", scripted_runner)
    real_start = live_session.start_replay_session

    def start(*args, **kwargs):
        # Cheap scripted delineation; the route, session, slots and scheduler stay real.
        kwargs.update(beat_fn=lambda start, end: [], evaluate_fn=lambda *_a: {"ranking": []})
        return real_start(*args, **kwargs)

    monkeypatch.setattr("app.routes.live.start_replay_session", start)
    from app.main import app

    clear_sessions()
    yield SimpleNamespace(
        uploaded=uploaded, runs=runs, graph=graph, seen=seen, cost=cost, http=ClientHttp(TestClient(app)), tmp=tmp_path
    )
    clear_sessions()
    set_live_root(None)


def _argv(env, out: Path, *extra: str) -> list[str]:
    return [
        "--record", "demo/synth", "--kb", str(env.graph), "--output", str(out),
        "--runs-root", str(env.runs), "--poll-seconds", "0.05", "--ingest-timeout", "60",
        "--run-timeout", "60", *extra,
    ]  # fmt: skip


def test_initial_then_update_through_real_routes(env):
    _write_record(env.uploaded, "synth", 24)  # 10 s window + 2 s lookahead + 10 s chunk
    out = env.tmp / "out dir" / "summary.json"  # a space: Windows-style path handling
    code = script.main(_argv(env, out), http=env.http)
    assert code == 0
    summary = json.loads(out.read_text(encoding="utf-8"))

    assert summary["status"] == "ok" and summary["exit_code"] == 0
    assert summary["record"] == "demo/synth" and summary["kb_graph_path"] == env.graph.name
    assert summary["chunk_seconds"] == 10.0 and summary["session_id"]
    initial, update = summary["initial"], summary["update"]
    assert initial["status"] == update["status"] == "completed"
    assert initial["run_id"] != update["run_id"] and summary["run_ids"] == [initial["run_id"], update["run_id"]]

    # The update path was really hit: two runs, the second after new samples, scoped to the new range.
    assert [row["n_samples"] for row in env.seen] == [1200, 2200]
    assert env.seen[0]["request"]["previous_run_id"] is None
    assert env.seen[1]["request"]["previous_run_id"] == initial["run_id"]
    assert env.seen[1]["request"]["new_range"] == {"start_sample": 1000, "end_sample": 2000}
    assert summary["update_scope_before"]["last_run_end_sample"] == 1000

    # Metrics, spans, ran/skipped.
    assert initial["wall_seconds"] > 0 and update["wall_seconds"] > 0
    assert initial["cost_usd"] == pytest.approx(0.002) and update["cost_usd"] == pytest.approx(0.002)
    assert initial["timings_source"] == "timings.jsonl"
    assert {row["step"] for row in update["spans"]} == {"mapping", "delineation", "reasoning", "lead"}
    steps = summary["comparison"]["steps"]
    assert steps["initial_ran"] == ["delineation", "lead", "mapping", "reasoning"]
    assert steps["update_ran"] == ["lead", "reasoning"]
    assert steps["update_skipped"] == ["delineation", "mapping"]
    assert steps["per_step"]["mapping"] == {"initial": "ran", "update": "cached"}
    assert summary["comparison"]["wall_seconds"]["update_over_initial"] is not None
    assert summary["spent_usd"] == pytest.approx(0.004)

    # Only HTTP, and the session was stopped; the temporary prefix record is gone.
    paths = [path for _method, path in env.http.calls]
    assert "/api/live/replay" in paths and paths.count(f"/api/live/{summary['session_id']}/run") == 2
    assert f"/api/live/{summary['session_id']}/chunks" in paths
    assert env.http.calls[-1] == ("POST", f"/api/live/{summary['session_id']}/stop")
    assert get_live_session(summary["session_id"]).public_state()["status"] != "running"
    assert not (env.uploaded / script.TMP_DATASET).exists() or not list((env.uploaded / script.TMP_DATASET).iterdir())


def test_chunk_record_supplies_beats_when_the_record_is_only_the_window(env):
    _write_record(env.uploaded, "synth", 10)
    _write_record(env.uploaded, "later", 12)
    out = env.tmp / "summary.json"
    code = script.main(_argv(env, out, "--chunk-record", "demo/later"), http=env.http)
    assert code == 0
    assert [row["n_samples"] for row in env.seen] == [1200, 2200]


def test_record_too_short_is_a_usage_error_and_still_writes_a_summary(env):
    _write_record(env.uploaded, "synth", 10)
    out = env.tmp / "summary.json"
    code = script.main(_argv(env, out), http=env.http)
    assert code == script.EXIT_USAGE
    summary = json.loads(out.read_text(encoding="utf-8"))
    assert summary["status"] == "failed" and "--chunk-record" in summary["error"]
    assert env.http.calls == []


def test_cost_watchdog_stops_session_and_exits_nonzero(env):
    _write_record(env.uploaded, "synth", 24)
    env.cost["usd"] = 0.002  # stubbed spend; no model is called
    out = env.tmp / "summary.json"
    code = script.main(_argv(env, out, "--cost-limit", "0.001"), http=env.http)
    assert code == script.EXIT_WATCHDOG
    summary = json.loads(out.read_text(encoding="utf-8"))
    assert summary["status"] == "watchdog" and "watchdog" in summary["error"]
    assert summary["spent_usd"] >= 0.001
    assert len(env.seen) == 1 and "update" not in summary  # stopped before the update run
    sid = summary["session_id"]
    assert env.http.calls[-1] == ("POST", f"/api/live/{sid}/stop")
    assert get_live_session(sid).public_state()["status"] != "running"
    # The watchdog is not spend: nothing but the scripted run's own rows exists.
    assert len(summary["run_ids"]) == 1
    assert not (env.uploaded / script.TMP_DATASET).exists() or not list((env.uploaded / script.TMP_DATASET).iterdir())


def _step(run_dir, step_id, *kinds):
    from ecgpipeline import step_records

    for kind in kinds:
        step_records.write_record(run_dir, step_id, kind, ts_start="2026-01-01T00:00:00Z")


def test_run_is_finished_only_when_progress_and_every_step_are_finished(tmp_path):
    run_dir = tmp_path / "run_1"
    run_dir.mkdir()
    (run_dir / "progress.json").write_text(json.dumps({"percent": 100, "note": "completed"}), encoding="utf-8")
    _step(run_dir, "lead", "started", "finished")
    _step(run_dir, "tree:x", "started")  # the HTTP status was terminal, this tree is still running
    done, why = script.run_fully_finished("run_1", tmp_path)
    assert not done and "tree:x" in why
    _step(run_dir, "tree:x", "finished")
    assert script.run_fully_finished("run_1", tmp_path) == (True, "finished")
    (run_dir / "progress.json").write_text(json.dumps({"percent": 5, "note": "Running"}), encoding="utf-8")
    assert not script.run_fully_finished("run_1", tmp_path)[0]
    assert script.run_fully_finished("run_1", None)[0]  # no run folder: nothing more to wait for


def test_timed_run_waits_past_the_first_terminal_status_and_reports_both(tmp_path):
    run_dir = tmp_path / "run_1"
    run_dir.mkdir()
    (run_dir / "progress.json").write_text(json.dumps({"percent": 100, "note": "completed"}), encoding="utf-8")
    _step(run_dir, "tree:x", "started")

    class Http:
        def request(self, method, path, body=None):
            if path.endswith("/run"):
                return {"reasoning": {"id": "run_1"}}
            threading.Timer(0.3, _step, args=(run_dir, "tree:x", "finished")).start()
            return {"status": "completed", "cost": {}}

    driver = script.Driver(Http(), cost_limit=1.0, poll_seconds=0.02, ingest_timeout=1, run_timeout=5, runs_root=tmp_path)
    driver.session_id = "x"
    result = driver.timed_run("update")
    assert result["wall_seconds"] >= result["first_terminal_seconds"] + 0.2
