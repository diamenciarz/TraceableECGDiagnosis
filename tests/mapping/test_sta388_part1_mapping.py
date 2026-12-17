"""STA-388 part 1: mapping cache ownership on shared legacy entries.

Real wiring through ``run_patient_mapping``. All writes stay under pytest
``tmp_path``; nothing touches the repo data root.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.mapping.test_sta394_review_scope import PATIENT, _map_graph, review_root  # noqa: F401


def _artifact_bytes(key: str) -> str:
    from app.mapping_service import _path_for

    return _path_for(key).read_text(encoding="utf-8")


def _legacy_shared(root: Path, signal: str, *, graph: str | None, label: str = "legacy") -> tuple[str, dict]:
    """Build what a pre-PR artifact looks like: saved under the graph-less key.

    ``graph=None`` omits ``graph_path``. A graph string is the path the old
    code wrote when that graph finished the mapping.
    """
    from app.mapping_service import _load_artifact, _save_artifact

    made = _map_graph(root, label, signal, "")
    key = str(made["request_key"])
    stored = _load_artifact(key)
    assert stored is not None
    stored.pop("graph_path", None)
    if graph is not None:
        stored["graph_path"] = graph
    _save_artifact(key, stored)
    return key, stored


def test_shared_legacy_owned_by_a_is_not_taken_or_overwritten_by_b(review_root: Path) -> None:
    """Graph B must not adopt a shared entry that already stores graph A's path."""
    from app.mapping_service import artifact_for_signal

    signal = "uploaded:p1/sig-p2"
    key, _ = _legacy_shared(review_root, signal, graph="kb/A.graphml")
    before = _artifact_bytes(key)
    a_hit = _map_graph(review_root, "a-hit", signal, "kb/A.graphml")
    assert a_hit["cache_hit"] is True and a_hit["request_key"] == key
    b = _map_graph(review_root, "b-run", signal, "kb/B.graphml")
    assert b.get("cache_hit") is not True, "B adopted A's shared artifact"
    assert b["request_key"] != key
    assert b["graph_path"] == "kb/B.graphml"
    assert _artifact_bytes(key) == before, "A's shared artifact was rewritten"
    assert json.loads(_artifact_bytes(str(b["request_key"])))["graph_path"] == "kb/B.graphml"
    fa = artifact_for_signal(signal, patient_id=PATIENT, graph_path="kb/A.graphml")
    fb = artifact_for_signal(signal, patient_id=PATIENT, graph_path="kb/B.graphml")
    assert fa is not None and fa["graph_path"] == "kb/A.graphml"
    assert fb is not None and fb["graph_path"] == "kb/B.graphml"
    assert _map_graph(review_root, "b-again", signal, "kb/B.graphml")["request_key"] == b["request_key"]
    assert _map_graph(review_root, "a-again", signal, "kb/A.graphml")["request_key"] == key
    assert _artifact_bytes(key) == before
