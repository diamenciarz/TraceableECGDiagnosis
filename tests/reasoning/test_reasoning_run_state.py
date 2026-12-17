"""ReasoningRunState stores, manifests, Stop/Continue, crash-safe reload (STA-113 / R3)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from graph_building.control import clear_stop, request_stop
from graph_building.paths import WORKERS_FILENAME
from graph_building.run_state import manifest_filename, state_dir, thaw
from reasoning.paths import REASONING_PID_FILENAME, reasoning_run_dir
from reasoning.run_state import (
    CASE_STORE,
    CHECKS_STORE,
    EVIDENCE_STORE,
    LEDGER_STORE,
    MEMORY_STORE,
    REASONING_STORES,
    REPORT_STORE,
    TASKS_STORE,
    UNLOCKED_TOOLS_STORE,
    FROZEN_STORE,
    OVERRIDES_STORE,
    QUALIFIER_FACTS_STORE,
    WIKI_GENERATED_STORE,
    CONTEXT_TABS_STORE,
    ReasoningRunState,
    discard_reasoning_run_state,
    persist_reasoning_run,
)


def _sample_payloads() -> dict[str, dict]:
    return {
        CASE_STORE: {
            "schema_version": 1,
            "candidates": [{"id": "Long_QT", "math_status": "open"}],
            "beat_index": {"count": 12},
            "evaluability": {"analysable_beats": 12},
            "fingerprints": {"Long_QT": "fp1"},
        },
        LEDGER_STORE: {
            "schema_version": 1,
            "rows": {
                "Long_QT": {
                    "status": "present",
                    "decided_by": "code",
                    "evidence_ids": ["E1"],
                    "previous": None,
                }
            },
        },
        EVIDENCE_STORE: {
            "schema_version": 1,
            "items": {
                "E1": {
                    "direction": "supports",
                    "claim": "QT interval prolonged",
                    "refs": ["feature:qt_interval@all:V2"],
                }
            },
        },
        REPORT_STORE: {
            "schema_version": 1,
            "sections": {
                "findings": {"markdown": "Borderline QT [E1].", "word_count": 3},
            },
            "decision_changes": [],
        },
        CHECKS_STORE: {
            "schema_version": 1,
            "by_evidence_id": {"E1": {"ref_resolved": True}},
            "by_embed": {},
        },
        MEMORY_STORE: {"memory": [{"category": "review", "note": "check QTc"}]},
        TASKS_STORE: {"tasks": [{"id": "t1", "text": "read V2", "status": "open"}]},
        UNLOCKED_TOOLS_STORE: {"skills": ["ecg_report"], "tools": ["describe_figure"]},
        OVERRIDES_STORE: {
            "schema_version": 1,
            "entries": [],
            "summary": "",
            "finished": False,
            "reran": False,
        },
        QUALIFIER_FACTS_STORE: {"schema_version": 1, "facts": {}},
        FROZEN_STORE: {
            "schema_version": 1,
            "frozen": False,
            "pending": [],
            "reeval": {"signal_check": False, "trees": {}},
            "case": None,
            "overrides": None,
            "facts": None,
            "ledger": None,
        },
        WIKI_GENERATED_STORE: {"schema_version": 1, "blocks": {}},
        CONTEXT_TABS_STORE: {"schema_version": 1, "tabs": []},
    }


def test_reasoning_store_registry_has_no_workers() -> None:
    assert "workers" not in REASONING_STORES
    assert WORKERS_FILENAME.name not in {spec.stem for spec in REASONING_STORES.values()}


def test_all_stores_round_trip_manifest(tmp_path: Path) -> None:
    run = tmp_path / "graph_key" / "offline" / "ds1" / "run_a"
    payloads = _sample_payloads()

    state = ReasoningRunState.load(run)
    try:
        with state.write("seed") as tx:
            for name, payload in payloads.items():
                tx.replace(name, payload)
        outcome = state.persist()
        assert outcome.ok and not outcome.skipped
        assert outcome.version == 1
        assert not (run / WORKERS_FILENAME.name).is_file()
    finally:
        discard_reasoning_run_state(run)

    reloaded = ReasoningRunState.load(run)
    try:
        assert reloaded.version == 1
        for name, expected in payloads.items():
            assert thaw(reloaded.stores[name]) == expected
        manifest_path = state_dir(run) / manifest_filename(1)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert set(manifest["files"]) == set(REASONING_STORES)
    finally:
        discard_reasoning_run_state(run)


def test_memory_is_not_shared_across_runs(tmp_path: Path) -> None:
    run_a = tmp_path / "a"
    run_b = tmp_path / "b"
    for folder in (run_a, run_b):
        folder.mkdir(parents=True)

    state_a = ReasoningRunState.load(run_a)
    try:
        with state_a.write("mem") as tx:
            tx.replace(MEMORY_STORE, {"memory": [{"category": "plan", "note": "only run a"}]})
        state_a.persist()
    finally:
        discard_reasoning_run_state(run_a)

    state_b = ReasoningRunState.load(run_b)
    try:
        assert state_b.read().payload(MEMORY_STORE)["memory"] == []
    finally:
        discard_reasoning_run_state(run_b)

    reloaded_a = ReasoningRunState.load(run_a)
    try:
        assert reloaded_a.read().payload(MEMORY_STORE)["memory"][0]["note"] == "only run a"
    finally:
        discard_reasoning_run_state(run_a)


def test_crash_mid_persist_loads_previous_manifest(tmp_path: Path) -> None:
    run = tmp_path / "crash_run"
    payloads = _sample_payloads()
    state = ReasoningRunState.load(run)
    try:
        with state.write("v1") as tx:
            tx.replace(CASE_STORE, payloads[CASE_STORE])
        first = state.persist()
        assert first.ok
        previous = first.version
        with state.write("v2") as tx:
            for name, payload in payloads.items():
                tx.replace(name, payload)
        with pytest.raises(SystemExit):
            persist_reasoning_run(run, crash_after_files=3)
    finally:
        discard_reasoning_run_state(run)

    reloaded = ReasoningRunState.load(run)
    try:
        assert reloaded.version == previous
        case = thaw(reloaded.stores[CASE_STORE])
        assert case["candidates"] == payloads[CASE_STORE]["candidates"]
        assert thaw(reloaded.stores[LEDGER_STORE])["rows"] == {}
    finally:
        discard_reasoning_run_state(run)


def test_stop_continue_matches_pre_stop_snapshot(tmp_path: Path) -> None:
    run = tmp_path / "stop_run"
    state = ReasoningRunState.load(run)
    try:
        with state.write("before stop") as tx:
            tx.replace(MEMORY_STORE, {"memory": [{"category": "plan", "note": "keep"}]})
        state.persist()
        snapshot = state.read()
        version = snapshot.version

        request_stop(run, mode="checkpoint")
        labelled = state.persist(label="1_stop")
        assert labelled.ok
        clear_stop(run)

        with state.write("after continue") as tx:
            tx.replace(TASKS_STORE, {"tasks": [{"id": "t2", "text": "resume", "status": "open"}]})
        state.persist()
    finally:
        discard_reasoning_run_state(run)

    resumed = ReasoningRunState.load(run)
    try:
        assert resumed.version >= version
        assert resumed.read().payload(MEMORY_STORE)["memory"][0]["note"] == "keep"
        assert resumed.read().payload(TASKS_STORE)["tasks"][0]["text"] == "resume"
        assert (run / REASONING_PID_FILENAME).is_file()
    finally:
        discard_reasoning_run_state(run)


def test_reasoning_run_dir_layout() -> None:
    path = reasoning_run_dir("g1", "live", "rec_039c", "slot_3")
    assert path.parts[-5:] == ("g1", "live", "rec_039c", "slot_3", "V10")
    assert "reasoning_runs" in path.parts
