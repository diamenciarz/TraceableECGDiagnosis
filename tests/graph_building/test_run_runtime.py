"""Run manifest runtime segments after interrupted builder runs."""

from __future__ import annotations

from tests.helpers.step_fixtures import write_builder_cost_rows

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from graph_building.run_metadata import (
    note_run_finished,
    note_run_started,
    run_last_activity_at,
    run_runtime,
    write_manifest,
)


def _write_manifest_segment(
    run_path: Path,
    *,
    elapsed_s: float,
    segment_started_at: str,
) -> None:
    write_manifest(run_path, "V2", {"model_name": "test"}, "running")
    manifest_path = run_path / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["elapsed_s"] = elapsed_s
    manifest["segment_started_at"] = segment_started_at
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def test_killed_run_closes_segment_at_last_activity(tmp_path: Path) -> None:
    start = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    activity = start + timedelta(seconds=90)
    _write_manifest_segment(tmp_path, elapsed_s=5.0, segment_started_at=start.isoformat())
    write_builder_cost_rows(tmp_path, [{"at": activity.isoformat(), "prompt_tokens": 1}])

    note_run_finished(tmp_path, ended_at=run_last_activity_at(tmp_path))
    stopped = run_runtime(tmp_path, process_alive=lambda _path: False)

    assert stopped["running"] is False
    assert stopped["elapsed_s"] == 95.0


def test_run_runtime_repairs_stale_open_segment(tmp_path: Path) -> None:
    start = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    activity = start + timedelta(minutes=2)
    _write_manifest_segment(tmp_path, elapsed_s=10.0, segment_started_at=start.isoformat())
    (tmp_path / "workers.jsonl").write_text(
        json.dumps({"at": activity.isoformat(), "event": "started", "worker_id": "w1"}) + "\n",
        encoding="utf-8",
    )

    first = run_runtime(tmp_path, process_alive=lambda _path: False)
    second = run_runtime(tmp_path, process_alive=lambda _path: False)

    assert first["running"] is False
    assert first["elapsed_s"] == 130.0
    assert second == first


def test_run_runtime_counts_while_process_alive(tmp_path: Path) -> None:
    start = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    _write_manifest_segment(tmp_path, elapsed_s=4.0, segment_started_at=start.isoformat())
    now = start + timedelta(seconds=20)

    with patch("graph_building.run_metadata._utc_now", return_value=now):
        payload = run_runtime(tmp_path, process_alive=lambda _path: True)

    assert payload["running"] is True
    assert payload["elapsed_s"] == 24.0


def test_normal_finish_unchanged(tmp_path: Path) -> None:
    write_manifest(tmp_path, "V2", {"model_name": "test"}, "running")
    note_run_started(tmp_path)
    running = run_runtime(tmp_path, process_alive=lambda _path: True)
    assert running["running"] is True
    note_run_finished(tmp_path)
    stopped = run_runtime(tmp_path, process_alive=lambda _path: False)
    assert stopped["running"] is False
    again = run_runtime(tmp_path, process_alive=lambda _path: False)
    note_run_finished(tmp_path)
    assert run_runtime(tmp_path, process_alive=lambda _path: False)["elapsed_s"] == again["elapsed_s"]
