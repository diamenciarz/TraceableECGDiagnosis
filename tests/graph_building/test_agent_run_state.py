"""AgentRunState: pluggable store set and run lock (STA-111 / R2)."""

from __future__ import annotations

import json
from pathlib import Path

from graph_building.run_state import (
    AgentRunState,
    StoreSpec,
    dumps_json,
    loads_json,
    manifest_filename,
    state_dir,
    thaw,
)

DEMO_STORE = "demo"
AGENT_LOCK = "reasoning.pid"


def _demo_stores() -> dict[str, StoreSpec]:
    return {
        DEMO_STORE: StoreSpec(
            name=DEMO_STORE,
            stem="demo_payload",
            blank=lambda: {"schema_version": 1, "note": ""},
            serializer=dumps_json,
            loader=loads_json,
        )
    }


def test_agent_run_state_custom_stores_round_trip_manifest(tmp_path: Path) -> None:
    stores = _demo_stores()
    run = tmp_path / "agent_run"
    run.mkdir()

    state = AgentRunState.load(run, stores=stores, lock_filename=AGENT_LOCK)
    try:
        with state.write("seed") as tx:
            tx.replace(DEMO_STORE, {"schema_version": 1, "note": "round-trip"})
        outcome = state.persist()
        assert outcome.ok and not outcome.skipped
        assert outcome.version == 1
    finally:
        state.release_lock()

    reloaded = AgentRunState.load(run, stores=stores, lock_filename=AGENT_LOCK)
    try:
        assert reloaded.version == 1
        payload = thaw(reloaded.stores[DEMO_STORE])
        assert payload["note"] == "round-trip"
        manifest_path = state_dir(run) / manifest_filename(1)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert set(manifest["files"]) == {DEMO_STORE}
        assert manifest["files"][DEMO_STORE]["path"].startswith("demo_payload.v")
    finally:
        reloaded.release_lock()
