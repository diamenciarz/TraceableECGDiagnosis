"""STA-505: POST /api/live/{id}/run hands V10 a non-null budget; the timing script sends it.

The route, live session and ``_default_reasoning_runner`` are real. Only the paid
``start_click_time_reasoning_run`` is replaced by a recorder.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.live_session import clear_sessions, get_live_session, set_live_root
from tests.viewer.sta414_helpers import _firing_graph, _isolate_caches
from tests.viewer.test_sta504_time_live_update import FS, _write_record, script


@pytest.fixture
def rig(tmp_path, monkeypatch):
    _isolate_caches(tmp_path, monkeypatch)
    uploaded = tmp_path / "uploaded"
    uploaded.mkdir()
    monkeypatch.setattr(settings, "uploaded_signal_root", uploaded)
    set_live_root(uploaded / "live")
    graph = _firing_graph(tmp_path / "graphs")
    monkeypatch.setattr(settings, "graph_root", tmp_path / "graphs")
    caps: list[dict] = []

    def fake_start(**kwargs):
        caps.append(kwargs)
        return {"id": f"g1/live/run-{len(caps)}", "status": "completed", "log": {}}

    monkeypatch.setattr("app.reasoning_service.start_click_time_reasoning_run", fake_start)
    monkeypatch.setattr("app.mapping_service.artifact_for_signal", lambda *a, **k: {})
    import app.live_session as live_session

    real_start = live_session.start_replay_session

    def start(*args, **kwargs):
        kwargs.update(beat_fn=lambda start, end: [], evaluate_fn=lambda *_a: {"ranking": []})
        return real_start(*args, **kwargs)

    monkeypatch.setattr("app.routes.live.start_replay_session", start)
    from app.main import app

    clear_sessions()
    client = TestClient(app)
    _write_record(uploaded, "synth", 14)
    started = client.post(
        "/api/live/replay",
        json={
            "record": "demo/synth", "speed": 1000.0, "chunk_seconds": 12.0, "window_seconds": 10.0,
            "reasoning_auto": False, "graph_path": graph.name,
        },
    ).json()
    sid = started["id"]
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and client.get(f"/api/live/{sid}").json().get("analysed_end", 0) < 1000:
        time.sleep(0.05)
    yield type("Rig", (), {"client": client, "sid": sid, "caps": caps, "graph": graph})
    clear_sessions()
    set_live_root(None)


def test_run_without_body_uses_two_dollar_default(rig):
    response = rig.client.post(f"/api/live/{rig.sid}/run")
    assert response.status_code == 200, response.text
    assert [c["cost_limit_usd"] for c in rig.caps] == [2.0]


def test_run_body_cost_limit_reaches_v10(rig):
    response = rig.client.post(f"/api/live/{rig.sid}/run", json={"cost_limit_usd": 0.75})
    assert response.status_code == 200, response.text
    assert [c["cost_limit_usd"] for c in rig.caps] == [0.75]


def test_run_rejects_negative_budget(rig):
    assert rig.client.post(f"/api/live/{rig.sid}/run", json={"cost_limit_usd": -1}).status_code == 422
    assert rig.caps == []


def test_script_sends_cost_limit_as_run_budget(rig):
    seen: list = []

    class Spy:
        def request(self, method, path, body=None):
            if path.endswith("/run"):
                seen.append(body)
            return {}

    driver = script.Driver(
        Spy(), cost_limit=1.25, poll_seconds=0.01, ingest_timeout=1, run_timeout=1, runs_root=None
    )
    driver.session_id = "x"
    with pytest.raises(script.TimingError):  # the spy returns no run id; the POST is what matters
        driver.timed_run("initial")
    assert seen == [{"cost_limit_usd": 1.25}]


def test_kb_absolute_under_graph_root_is_made_relative(tmp_path):
    root = tmp_path / "graphs"
    (root / "run_20261203_051654").mkdir(parents=True)
    kb = root / "run_20261203_051654" / "Graph.graphml"
    assert script.normalize_kb(str(kb), root) == "run_20261203_051654/Graph.graphml"
    assert script.normalize_kb("run_20261203_051654/Graph.graphml", root) == "run_20261203_051654/Graph.graphml"


def test_kb_absolute_outside_graph_root_names_relative_form(tmp_path, capsys):
    with pytest.raises(script.TimingError) as err:
        script.normalize_kb("/elsewhere/Graph.graphml", tmp_path)
    assert "run_20261203_051654/Graph.graphml" in str(err.value)
    assert err.value.exit_code == script.EXIT_USAGE
    assert script.main(["--record", "demo/x", "--kb", "/elsewhere/Graph.graphml", "--output", str(tmp_path / "o.json")]) == script.EXIT_USAGE
    assert "relative form" in capsys.readouterr().err
