"""Replay of run_20261130_235430: existing-node lists stay short and ranked.

Fixtures: ``Graph.v000293.graphml`` (172 nodes) and ``overlap_findings.json``
(the six findings the lead merged, then the 50 findings of the turn-69
``ask_sections`` call, which listed 5,400 candidates and 1.58 MB).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import networkx as nx

from graph_building.content_overlap import (
    MAX_CANDIDATES,
    overlap_lines_for_written,
    overlap_payload,
)

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "v8_run_20261130"
SRC = Path(__file__).resolve().parent.parent.parent / "src"
MAX_BYTES = 40 * 1024


def _graph() -> nx.Graph:
    return nx.read_graphml(str(FIXTURES / "Graph.v000293.graphml"))


def _findings() -> list[dict[str, Any]]:
    text = (FIXTURES / "overlap_findings.json").read_text(encoding="utf-8")
    return json.loads(text)


def _replay_ids(graph: nx.Graph) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for row in _findings():
        payload = overlap_payload(graph, row["statement"], section_id=row["section_id"])
        out[row["id"]] = [item["node_id"] for item in payload.get("existing_nodes", [])]
    return out


def test_true_duplicates_listed():
    graph = _graph()
    merged = [row for row in _findings() if row["expected_node_id"]]
    assert len(merged) == 6
    for row in merged:
        payload = overlap_payload(graph, row["statement"], section_id=row["section_id"])
        ids = [item["node_id"] for item in payload["existing_nodes"]]
        assert row["expected_node_id"] in ids, (row["id"], ids)


def test_candidate_cap_turn69():
    graph = _graph()
    rows = [row for row in _findings() if not row["expected_node_id"]]
    assert len(rows) == 50
    total = 0
    for row in rows:
        payload = overlap_payload(graph, row["statement"], section_id=row["section_id"])
        existing = payload.get("existing_nodes", [])
        assert len(existing) <= MAX_CANDIDATES, (row["id"], len(existing))
        total += len(json.dumps(existing))
    assert total < MAX_BYTES, total


def test_tie_order_deterministic():
    script = Path(__file__).resolve()
    runs = []
    for seed in ("0", "1"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = seed
        env["PYTHONPATH"] = str(SRC)
        done = subprocess.run(
            [sys.executable, str(script)],
            env=env,
            capture_output=True,
            encoding="utf-8",
            check=True,
        )
        runs.append(json.loads(done.stdout))
    assert runs[0] == runs[1]
    assert any(runs[0].values())
    for finding_id, expected in PINNED_ORDER.items():
        assert runs[0][finding_id] == expected, finding_id


PINNED_ORDER = {
    "worker-084/f4": [
        "R_amplitude_lead_aVF",
        "R_amplitude_lead_aVL",
        "P_amplitude_lead_aVF",
        "P_amplitude_lead_aVL",
        "S_amplitude_lead_aVF",
    ],
    "worker-082/f4": [
        "inferior_right_lead_recording_trigger",
        "posterior_right_lead_thresholds_unavailable",
        "normal_st_junction_context",
        "right_ventricular_infarction_right_lead_context",
        "lbbb_concordant_st_depression_v1_v3",
    ],
    "worker-014/f1": [
        "ST_deviation_J_point_lead_V2",
        "ST_deviation_J_point_lead_V4",
        "lead_nomenclature_caveat",
        "ST_deviation_60ms_lead_V2",
        "ST_deviation_60ms_lead_V4",
        "deep_anterior_t_wave_inversion_context",
    ],
}


def test_payload_fields():
    graph = _graph()
    seen = 0
    for row in _findings():
        payload = overlap_payload(graph, row["statement"], section_id=row["section_id"])
        for item in payload.get("existing_nodes", []):
            assert set(item) == {"node_id", "type", "reason"}, item
            seen += 1
    assert seen > 0


def test_propose_tree_overlap_block_capped():
    graph = _graph()
    row = next(item for item in _findings() if item["id"] == "worker-011/f3")
    written = [
        {
            "action": "add",
            "node_name": "new_qualifier_for_replay",
            "raw": {
                "text": row["statement"],
                "sources": [row["section_id"]],
            },
        }
    ]
    lines = overlap_lines_for_written(graph, written)
    assert lines
    body = [ln for block in lines for ln in block.splitlines() if "|" in ln]
    assert 0 < len(body) <= MAX_CANDIDATES
    assert not any("formula:" in ln or "text:" in ln or "sources:" in ln for ln in body)


if __name__ == "__main__":
    sys.stdout.write(json.dumps(_replay_ids(_graph()), sort_keys=True))
