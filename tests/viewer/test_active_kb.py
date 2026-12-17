from pathlib import Path

from fastapi.testclient import TestClient

from app import active_kb
from app.config import settings
from app.main import app

client = TestClient(app)


def _write_graph(graph_root: Path, name: str) -> str:
    graph_root.mkdir(parents=True, exist_ok=True)
    path = graph_root / name
    path.write_text('<?xml version="1.0"?><graphml></graphml>', encoding="utf-8")
    return name


def test_active_kb_set_get_and_invalid_path(tmp_path: Path, monkeypatch):
    graph_root = tmp_path / "graphs"
    older = _write_graph(graph_root, "older.graphml")
    newer = _write_graph(graph_root, "newer.graphml")
    (graph_root / newer).touch()
    settings_path = tmp_path / "active_kb.json"
    monkeypatch.setattr(active_kb, "SETTINGS_PATH", settings_path)
    monkeypatch.setattr(settings, "graph_root", graph_root)

    unset = client.get("/api/active-kb")
    assert unset.status_code == 200
    body = unset.json()
    assert body["source"] == "fallback"
    assert body["path"] in {older, newer}
    assert body["kb_id"] == body["path"].removesuffix(".graphml")

    saved = client.post("/api/active-kb", json={"path": older})
    assert saved.status_code == 200
    assert saved.json() == {"path": older, "source": "stored", "kb_id": "older"}

    loaded = client.get("/api/active-kb")
    assert loaded.status_code == 200
    assert loaded.json() == {"path": older, "source": "stored", "kb_id": "older"}

    rejected = client.post("/api/active-kb", json={"path": "../outside.graphml"})
    assert rejected.status_code == 400


def test_active_kb_fallback_when_stored_missing(tmp_path: Path, monkeypatch):
    graph_root = tmp_path / "graphs"
    live = _write_graph(graph_root, "live.graphml")
    settings_path = tmp_path / "active_kb.json"
    settings_path.write_text('{"path": "missing.graphml"}\n', encoding="utf-8")
    monkeypatch.setattr(active_kb, "SETTINGS_PATH", settings_path)
    monkeypatch.setattr(settings, "graph_root", graph_root)

    response = client.get("/api/active-kb")
    assert response.status_code == 200
    payload = response.json()
    assert payload["source"] == "fallback"
    assert payload["path"] == live
    assert payload["kb_id"] == "live"
