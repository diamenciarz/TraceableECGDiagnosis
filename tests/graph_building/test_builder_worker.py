"""Persistent builder worker: reuse one process and skip the agents CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from graph_building.builder_worker import run_loop

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_stub_loop_runs_two_jobs_without_importing_runner(tmp_path, monkeypatch):
    import graph_building.builder_worker as worker

    monkeypatch.delitem(sys.modules, "graph_building.runner", raising=False)
    marker_a = tmp_path / "a.txt"
    marker_b = tmp_path / "b.txt"
    incoming = [
        json.dumps({"op": "run", "run_name": "r1", "marker": str(marker_a)}),
        json.dumps({"op": "run", "run_name": "r2", "marker": str(marker_b)}),
        json.dumps({"op": "shutdown"}),
    ]
    stdin = type("S", (), {"__iter__": lambda self: iter(line + "\n" for line in incoming)})()
    stdout_lines: list[str] = []

    class Out:
        def write(self, text: str) -> None:
            stdout_lines.append(text)

        def flush(self) -> None:
            return None

    assert run_loop(stub=True, stdin=stdin, stdout=Out()) == 0
    assert marker_a.read_text(encoding="utf-8").strip() == "ok"
    assert marker_b.read_text(encoding="utf-8").strip() == "ok"
    ops = [json.loads(line)["op"] for line in stdout_lines if line.strip()]
    assert ops[0] == "ready"
    assert ops.count("finished") == 2
    assert "graph_building.runner" not in sys.modules
    assert worker is not None


def test_worker_process_reuses_pid(tmp_path):
    env = os.environ.copy()
    src = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        [sys.executable, "-m", "graph_building.builder_worker", "--stub"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=str(REPO_ROOT),
        env=env,
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        ready = json.loads(proc.stdout.readline())
        assert ready["op"] == "ready"
        pid = proc.pid
        marker_a = tmp_path / "a.txt"
        marker_b = tmp_path / "b.txt"
        for name, marker in (("r1", marker_a), ("r2", marker_b)):
            proc.stdin.write(
                json.dumps({"op": "run", "run_name": name, "marker": str(marker)}) + "\n"
            )
            proc.stdin.flush()
            msg = json.loads(proc.stdout.readline())
            assert msg["op"] == "finished"
            assert marker.read_text(encoding="utf-8").strip() == "ok"
        assert proc.pid == pid
        assert proc.poll() is None
        proc.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
        proc.stdin.flush()
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
