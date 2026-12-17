"""STA-272 fixed setup: registry guard stays local to the sta272 fixture."""

from __future__ import annotations

import json

from app.evaluation_agents import guard_setup


def test_guard_setup_refuses_when_judge_version_leaves_registry(sta272_agent_registry) -> None:
    registry = json.loads(sta272_agent_registry.read_text(encoding="utf-8"))
    registry["judge"].pop("v1", None)
    sta272_agent_registry.write_text(json.dumps(registry), encoding="utf-8")
    setup = {
        "agents": {
            "patient_values": {"version": "V2", "model": "frozen-map"},
            "reasoning": {"version": "V9", "model": "frozen-reason"},
            "judge": {"version": "v1", "model": "frozen-judge"},
        }
    }
    err = guard_setup(setup)
    assert err is not None
    assert "not in the registry" in err
