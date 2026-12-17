"""Synthetic fixtures only. Never touch data/graph_building/archivized_runs."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from graph_building.GraphBuilder import GraphBuilder
from graph_building.run_state import (
    GRAPH_STORE,
    MEMORY_STORE,
    NODE_HISTORY_STORE,
    STORES,
    RunState,
    discard_run_state,
    state_dir,
)

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "migrate_run_state.py"
_SPEC = importlib.util.spec_from_file_location("migrate_run_state", _SCRIPTS)
_MOD = importlib.util.module_from_spec(_SPEC)
assert _SPEC is not None and _SPEC.loader is not None
_SPEC.loader.exec_module(_MOD)
convert_archived_copies = _MOD.convert_archived_copies
convert_run_dir = _MOD.convert_run_dir
convert_runs_tree = _MOD.convert_runs_tree


def _flat_run(root: Path, name: str = "run_flat") -> Path:
    run = root / name
    run.mkdir(parents=True)
    GraphBuilder().save_graph(run / "Graph.graphml")
    (run / "memory.json").write_text(json.dumps({"memory": [{"note": "keep"}]}) + "\n", encoding="utf-8")
    (run / "node_history.json").write_text(
        json.dumps({"schema_version": 2, "run_id": name, "events": [], "entries": [], "extracted": {}})
        + "\n",
        encoding="utf-8",
    )
    (run / "findings.json").write_text(
        json.dumps({"schema_version": 1, "next_worker": 1, "findings": {}, "sections": {}}) + "\n",
        encoding="utf-8",
    )
    (run / "section_ledger.json").write_text(
        json.dumps({"schema_version": 1, "sections": {}}) + "\n",
        encoding="utf-8",
    )
    return run


def test_convert_run_dir_writes_state_manifest_and_leaves_root_files(tmp_path: Path):
    run = _flat_run(tmp_path)
    written = convert_run_dir(run)
    assert MEMORY_STORE in written
    assert GRAPH_STORE in written
    assert NODE_HISTORY_STORE in written
    folder = state_dir(run)
    assert (folder / "manifest.v000001.json").is_file()
    payload = json.loads((folder / "manifest.v000001.json").read_text(encoding="utf-8"))
    assert payload["format"] == 1
    assert payload["version"] == 1
    assert "memory" in payload["files"]
    assert (run / "memory.json").is_file()
    discard_run_state(run)
    state = RunState.load(run)
    assert state.read().payload(MEMORY_STORE)["memory"][0]["note"] == "keep"


def test_convert_runs_tree_and_archived_copies_never_touch_source(tmp_path: Path):
    runs = tmp_path / "runs"
    archived = tmp_path / "archivized_runs"
    dest = tmp_path / "archivized_runs_v2"
    _flat_run(runs, "run_live")
    source = _flat_run(archived, "run_old")
    marker = source / "do_not_touch.txt"
    marker.write_text("original", encoding="utf-8")
    before = marker.read_bytes()
    convert_runs_tree(runs)
    convert_archived_copies(archived, dest)
    assert (runs / "run_live" / "state" / "manifest.v000001.json").is_file()
    copied = dest / "run_old"
    assert (copied / "state" / "manifest.v000001.json").is_file()
    assert marker.read_bytes() == before
    assert not (archived / "run_old" / "state").exists()
    assert set(STORES).issuperset(json.loads(
        (copied / "state" / "manifest.v000001.json").read_text(encoding="utf-8")
    )["files"])


def test_convert_run_dir_refuses_archivized_runs(tmp_path: Path):
    archived = tmp_path / "archivized_runs" / "run_old"
    archived.mkdir(parents=True)
    (archived / "memory.json").write_text(json.dumps({"memory": []}) + "\n", encoding="utf-8")
    try:
        convert_run_dir(archived)
        raise AssertionError("expected refusal")
    except ValueError as exc:
        assert "archivized_runs" in str(exc)
    assert not (archived / "state").exists()
