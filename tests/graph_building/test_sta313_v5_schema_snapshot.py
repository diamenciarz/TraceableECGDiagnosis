"""STA-313: V5 builder bound JSON schemas stay byte-identical to master."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from ecgpipeline.paths import AGENTS_DIR, REPO_ROOT
from graph_building.GraphBuilder import GraphBuilder
from graph_building.checkpointing import CheckpointManager
from graph_building.corpus import SourceCatalog
from graph_building.node_history import NodeHistoryLog
from graph_building.runner import _load_agent_module
from graph_building.tool_schema import tool_json_schema

SNAPSHOT = (
    REPO_ROOT / "tests" / "graph_building" / "snapshots" / "v5_builder_bound_schemas.json"
)
V5 = AGENTS_DIR / "V5"


def _dump(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def _v5_bound_schemas(tmp_path: Path) -> dict:
    config = yaml.safe_load((V5 / "config.yaml").read_text(encoding="utf-8"))
    module = _load_agent_module("V5", V5)
    graph = GraphBuilder()
    graph.set_persist_quotes(False)
    history = NodeHistoryLog(tmp_path, agent_name="V5")
    checkpoints = CheckpointManager(
        run_path=tmp_path,
        kg_builder=graph,
        memory_file=tmp_path / "memory.json",
        agent_name="V5",
    )
    tools = module.build_tools(
        kg=graph,
        history=history,
        run_path=tmp_path,
        run_name=tmp_path,
        catalog=SourceCatalog(documents_root=tmp_path, files=[]),
        documents=[],
        file_status=None,
        checkpoint_manager=checkpoints,
        prefix_skills=list(config.get("prefix_skills") or []),
    )
    return {item.name: tool_json_schema(item) for item in tools}


def test_v5_builder_bound_schemas_match_master_snapshot(tmp_path: Path) -> None:
    live = _dump(_v5_bound_schemas(tmp_path))
    assert live == SNAPSHOT.read_text(encoding="utf-8")


def test_v5_builder_still_uses_named_wrapper() -> None:
    source = (V5 / "run.py").read_text(encoding="utf-8")
    assert "apply_v5_tool_contracts" in source
    assert "ToolContract.apply" not in source


def test_v7_builder_binds_through_tool_contract() -> None:
    source = (AGENTS_DIR / "V7" / "run.py").read_text(encoding="utf-8")
    assert "ToolContract.apply" in source
    assert "apply_v5_tool_contracts" not in source
