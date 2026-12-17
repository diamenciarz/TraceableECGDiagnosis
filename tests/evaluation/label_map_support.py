"""Helpers for the label-map tests: the V8 diagnosis set and maps written for a test graph.

The committed map is tied to the real V8 graph by ``graph_sha256``. A test graph is
a different graph, so a test that scores through the map writes a copy of the
committed map whose ``kb_hash`` and ``graph_sha256`` name the test graph. The entries
are the committed ones unless a test passes its own.
"""

from __future__ import annotations

import copy
import json
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import networkx as nx
import pytest

from ecgpipeline.content_hash import graph_content_sha256
from evaluation import label_map as LM

REPO = Path(__file__).resolve().parents[2]
DATASETS = REPO / "data" / "datasets"
KB_HASH = "kb1:e65a9c90ffae8dcd"
# The canonical graph_sha256 in kb_stamp.json of run_20261201_160701, committed on
# branch runs/v8-full-20261201 (commit dab94315).
REAL_GRAPH_SHA256 = "cb4a80bcadcc397c4d4717a6c6b412fa044c7e534dc5cddd6835f3cc4b91548c"
NODES = json.loads(
    (REPO / "tests" / "fixtures" / "label_map" / "kb1_e65a9c90ffae8dcd_diagnoses.json").read_text(encoding="utf-8")
)["diagnoses"]

ANTERIOR = "anterior_stemi_localization"
POSTEROLATERAL = "posterolateral_ischemia_suggested"
STEMI = "st_elevation_myocardial_infarction"
PRIOR_MI = "prior_or_silent_mi"
# Every KB node whose definition asserts acute ischaemia, infarction or occlusion (README, "Negative labels").
NEGATIVE_NODES = (
    "anterior_stemi_localization",
    "posterolateral_ischemia_suggested",
    "inferobasal_ischemia_suspected",
    "st_elevation_myocardial_infarction",
    "acute_myocardial_infarction",
    "proximal_lad_occlusion_suggested",
    "intermediate_lad_occlusion_suggested",
    "distal_lad_occlusion_suggested",
    "suspected_left_main_coronary_occlusion",
    "suspected_r_c_a_occlusion_in_inferior_mi",
    "suspected_circumflex_occlusion_in_inferior_mi",
    "multivessel_or_left_main_ischemia",
    "large_ischemic_area_at_risk",
)


def v8_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    for node, name in NODES.items():
        graph.add_node(node, type="Diagnosis", Name=name, label=node, description=f"Description of {name}.")
    return graph


def committed_map() -> dict[str, Any]:
    return json.loads(next(LM.LABEL_MAP_DIR.glob("*.json")).read_text(encoding="utf-8"))


def entry(
    dataset: str, group: str, label: str, diagnosis: str, relation: str, description_sha256: str = "0" * 64
) -> dict[str, Any]:
    """A test entry. ``write_map`` replaces the hash with the node's own when the graph has the node."""
    return {
        "dataset": dataset, "group": group, "label": label, "diagnosis": diagnosis, "relation": relation,
        "description_sha256": description_sha256,
        "source": {"file": "tests/evaluation/label_map_support.py"}, "rationale": "test entry",
    }


def write_map(
    folder: Path,
    *,
    kb_hash: str = KB_HASH,
    graph: nx.Graph,
    entries: list[dict[str, Any]] | None = None,
    name: str = "map.json",
) -> str:
    """Write a stamped map for ``graph`` into ``folder``: its graph_sha256 and, per entry, the
    description_sha256 of the entry's node in ``graph`` (as the map writer computes it). Returns the digest."""
    payload = copy.deepcopy(committed_map())
    payload["kb_hash"] = kb_hash
    payload["graph_sha256"] = graph_content_sha256(graph)
    if entries is not None:
        payload["entries"] = entries
    for row in payload["entries"]:
        if row["diagnosis"] in graph.nodes:
            row["description_sha256"] = LM.description_sha256(graph.nodes[row["diagnosis"]].get("description"))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(json.dumps(payload), encoding="utf-8")
    return LM.stamp(folder / name)


_HOLDERS: list[tempfile.TemporaryDirectory] = []


@lru_cache(maxsize=1)
def _v8_map_folder() -> Path:
    holder = tempfile.TemporaryDirectory(prefix="label-map-v8-")
    _HOLDERS.append(holder)
    folder = Path(holder.name)
    write_map(folder, graph=v8_graph())
    return folder



def v8_index(kb_hash: str = KB_HASH):
    """The scoring index of the V8 diagnosis set, with the committed entries tied to that test graph."""
    from evaluation.scoring import subtype_index_from_graph

    return subtype_index_from_graph(v8_graph(), kb_hash, label_map_root=_v8_map_folder())


def install_map(
    monkeypatch: pytest.MonkeyPatch,
    folder: Path,
    graph_file: Path,
    *,
    entries: list[dict[str, Any]] | None = None,
) -> dict[str, str]:
    """Make the scorer find a map for ``graph_file``: its ``kb_hash`` and ``graph_sha256``."""
    from app.kb_identity import kb_hash_for_graph

    kb_hash = kb_hash_for_graph(graph_file)
    digest = write_map(folder, kb_hash=kb_hash, graph=nx.read_graphml(graph_file), entries=entries)
    monkeypatch.setattr(LM, "LABEL_MAP_DIR", folder)
    return {"kb_hash": kb_hash, "digest": digest}


def fires(*nodes: str, value: bool = True) -> dict[str, Any]:
    """A rules output in which every named diagnosis has one rule with this value."""
    return {
        "rules": {
            "visualization": [
                {"rule_name": f"R_{node}", "value": value, "satisfied": value, "resulting_diagnoses": [node]}
                for node in nodes
            ]
        },
        "diagnosis_ranking": [
            {"name": node, "active": True, "citations": [{"kind": "rule", "id": f"R_{node}"}]}
            for node in nodes
            if value
        ],
    }
