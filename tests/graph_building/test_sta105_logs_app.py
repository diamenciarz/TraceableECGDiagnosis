"""Issue 4 (STA-105): append-only logs and app-side state readers."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from graph_building.run_files import current_state, read_run_file
from graph_building.paths import RUN_DIR
from tests.helpers.step_fixtures import write_builder_lead_rows
from graph_building.run_state import (
    GRAPH_STORE,
    LEDGER_STORE,
    LOG_STREAM_EXECUTION,
    RULES_STORE,
    RunState,
    RunStateError,
    discard_run_state,
    dumps_json,
    write_bytes_atomic,
)
from graph_building.run_state import Persister, versioned_filename
from graph_building.GraphBuilder import GraphBuilder

client = TestClient(app)


def _write_manifest(run_dir: Path, version: int, stores: dict[str, bytes]) -> None:
    from graph_building.run_state import STORES, _sha256

    persister = Persister(run_dir)
    persister.state_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, object]] = {}
    for name, data in stores.items():
        spec = STORES[name]
        relative = versioned_filename(spec.stem, version, spec.ext)
        dest = persister.state_dir / relative
        write_bytes_atomic(dest, data)
        files[name] = {"path": relative, "sha256": _sha256(data), "bytes": len(data)}
    manifest = {
        "format": 1,
        "version": version,
        "created_at": "2026-10-28T00:00:00Z",
        "label": None,
        "files": files,
    }
    manifest_path = persister.state_dir / f"manifest.v{version:06d}.json"
    write_bytes_atomic(manifest_path, dumps_json(manifest))


def test_concurrent_log_appends_are_all_parseable(tmp_path: Path) -> None:
    state = RunState.load(tmp_path)
    errors: list[BaseException] = []

    def worker(n: int) -> None:
        try:
            for i in range(500):
                state.logs.append(LOG_STREAM_EXECUTION, {"worker": n, "i": i})
        except BaseException as exc:  # pragma: no cover - surfaced via errors
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(idx,)) for idx in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
    log_path = state.logs.path_for(LOG_STREAM_EXECUTION)
    lines = [line for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 4000
    for line in lines:
        json.loads(line)
    discard_run_state(tmp_path)


def test_read_run_file_retries_permission_and_re_resolves_store(tmp_path: Path) -> None:
    from graph_building.run_state import LEDGER_STORE, dumps_json as _dumps

    payload = _dumps({"schema_version": 1, "sections": {}})
    _write_manifest(tmp_path, 1, {LEDGER_STORE: payload, RULES_STORE: payload})
    cs = current_state(tmp_path)
    assert cs is not None
    path_v1 = cs.files[LEDGER_STORE]
    calls = {"count": 0}

    original = Path.read_bytes

    def fake_read_bytes(self):  # type: ignore[no-untyped-def]
        calls["count"] += 1
        if calls["count"] <= 2:
            raise PermissionError("busy")
        return original(self)

    with patch.object(Path, "read_bytes", fake_read_bytes):
        data = read_run_file(path_v1, run_dir=tmp_path, store_name=LEDGER_STORE)
    assert json.loads(data.decode("utf-8"))["sections"] == {}

    # Simulate prune: drop v1 ledger file, add v2 manifest only.
    path_v1.unlink()
    payload2 = _dumps({"schema_version": 1, "sections": {"s1": {"status": "open"}}})
    _write_manifest(tmp_path, 2, {LEDGER_STORE: payload2, RULES_STORE: payload})
    cs2 = current_state(tmp_path)
    assert cs2 is not None and cs2.version == 2

    original = Path.read_bytes

    def fake_read_missing(self):  # type: ignore[no-untyped-def]
        if self == path_v1:
            raise FileNotFoundError(self)
        return original(self)

    with patch.object(Path, "read_bytes", fake_read_missing):
        data2 = read_run_file(path_v1, run_dir=tmp_path, store_name=LEDGER_STORE)
    loaded = json.loads(data2.decode("utf-8"))
    assert "s1" in loaded.get("sections", {})


def test_current_state_ignores_partial_version_without_manifest(tmp_path: Path) -> None:
    from graph_building.run_state import FINDINGS_STORE, STORES

    persister = Persister(tmp_path)
    persister.state_dir.mkdir(parents=True, exist_ok=True)
    spec = STORES[FINDINGS_STORE]
    orphan = persister.state_dir / versioned_filename(spec.stem, 99, spec.ext)
    write_bytes_atomic(orphan, dumps_json({"schema_version": 1, "findings": {}, "sections": {}}))
    assert current_state(tmp_path) is None


def test_second_builder_on_same_run_dir_is_refused(tmp_path: Path) -> None:
    import os

    from graph_building.paths import BUILDER_PID_FILENAME

    (tmp_path / BUILDER_PID_FILENAME).write_text(json.dumps({"pid": os.getppid()}), encoding="utf-8")
    with pytest.raises(RunStateError, match="another builder"):
        RunState.load(tmp_path)


def test_same_process_can_reload_run_state(tmp_path: Path) -> None:
    RunState.load(tmp_path)
    RunState.load(tmp_path)
    discard_run_state(tmp_path)


def test_stale_builder_pid_from_a_dead_process_is_taken_over(tmp_path: Path) -> None:
    import psutil

    from graph_building.paths import BUILDER_PID_FILENAME

    dead = 2**22 + 12345
    while psutil.pid_exists(dead):
        dead += 1
    (tmp_path / BUILDER_PID_FILENAME).write_text(json.dumps({"pid": dead}), encoding="utf-8")
    RunState.load(tmp_path)
    holder = json.loads((tmp_path / BUILDER_PID_FILENAME).read_text(encoding="utf-8"))
    assert holder["pid"] != dead
    discard_run_state(tmp_path)


def test_empty_builder_pid_left_by_a_crash_is_taken_over(tmp_path: Path) -> None:
    from graph_building.paths import BUILDER_PID_FILENAME

    (tmp_path / BUILDER_PID_FILENAME).write_text("", encoding="utf-8")
    RunState.load(tmp_path)
    discard_run_state(tmp_path)


def test_builder_pid_held_by_a_live_process_is_refused(tmp_path: Path) -> None:
    import os

    from graph_building.paths import BUILDER_PID_FILENAME

    (tmp_path / BUILDER_PID_FILENAME).write_text(json.dumps({"pid": os.getppid()}), encoding="utf-8")
    with pytest.raises(RunStateError, match="another builder"):
        RunState.load(tmp_path)


def test_builder_graph_stats_survive_transient_read_errors(tmp_path: Path) -> None:
    run_dir = RUN_DIR / "_test_sta105_stats"
    run_dir.mkdir(parents=True, exist_ok=True)
    gb = GraphBuilder()
    from graph_building.run_state import dumps_graph_store

    graph_bytes = dumps_graph_store(gb)
    write_builder_lead_rows(
        run_dir,
        [{"kind": "tool_call", "checkpoint_index": 0, "turn": 0, "title": "Called get_section", "name": "get_section"}],
    )
    rules = dumps_json({"schema_version": 1, "rules": []})
    ledger = dumps_json({"schema_version": 1, "sections": {}})
    _write_manifest(
        run_dir,
        1,
        {
            RULES_STORE: rules,
            LEDGER_STORE: ledger,
            GRAPH_STORE: graph_bytes,
        },
    )
    try:
        original = Path.read_bytes
        calls = {"n": 0}

        def flaky_read_bytes(self):  # type: ignore[no-untyped-def]
            calls["n"] += 1
            if calls["n"] <= 2:
                raise PermissionError("scan")
            return original(self)

        with patch.object(Path, "read_bytes", flaky_read_bytes):
            response = client.get(
                "/api/builder/graph-stats",
                params={"path": "_test_sta105_stats/Graph.graphml"},
            )
        assert response.status_code == 200
        assert response.json()["history"]["checkpoints"]
    finally:
        import shutil

        shutil.rmtree(run_dir, ignore_errors=True)
