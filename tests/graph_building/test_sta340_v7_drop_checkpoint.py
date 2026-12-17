"""STA-340: V7 builder drops create_checkpoint; V5 keeps it."""

from __future__ import annotations

import yaml
from pathlib import Path

from ecgpipeline.paths import AGENTS_DIR
from graph_building.GraphBuilder import GraphBuilder
from graph_building.checkpointing import CheckpointManager
from graph_building.corpus import SourceCatalog
from graph_building.node_history import NodeHistoryLog
from graph_building.runner import _load_agent_module
from graph_building.tool_catalog import catalog_for_agent
from graph_building.tool_schema import V5_LEAD_TOOLS, V7_LEAD_TOOLS

V5 = AGENTS_DIR / "V5"
V7 = AGENTS_DIR / "V7"
V3 = AGENTS_DIR / "V3"

_V5_CHECKPOINTING = """\
Checkpoint after a coherent set of diagnoses (dx_<label>). You decide when
that set is coherent. Also before a risky merge. Final label: final, after audit.
"""


def _lead_tools(agent: str, tmp_path: Path) -> set[str]:
    path = AGENTS_DIR / agent
    config = yaml.safe_load((path / "config.yaml").read_text(encoding="utf-8"))
    module = _load_agent_module(agent, path)
    graph = GraphBuilder()
    graph.set_persist_quotes(False)
    history = NodeHistoryLog(tmp_path, agent_name=agent)
    checkpoints = CheckpointManager(
        run_path=tmp_path,
        kg_builder=graph,
        memory_file=tmp_path / "memory.json",
        agent_name=agent,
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
    return {item.name for item in tools}


def test_v5_lead_tool_set_unchanged(tmp_path: Path) -> None:
    assert "create_checkpoint" in V5_LEAD_TOOLS
    assert len(V5_LEAD_TOOLS) == 44
    assert _lead_tools("V5", tmp_path) == V5_LEAD_TOOLS


def test_v3_single_agent_catalog_still_exposes_create_checkpoint() -> None:
    catalog = catalog_for_agent(V3)
    lead = next(agent for agent in catalog if agent["id"] == "lead")
    run_group = next(group for group in lead["groups"] if group["id"] == "run")
    ids = [row["id"] for row in run_group["tools"]]
    assert "create_checkpoint" in ids


def test_v7_lead_tools_drop_create_checkpoint_only(tmp_path: Path) -> None:
    assert V7_LEAD_TOOLS == V5_LEAD_TOOLS - frozenset({"create_checkpoint"})
    assert len(V7_LEAD_TOOLS) == 43
    mounted = _lead_tools("V7", tmp_path)
    assert mounted == V7_LEAD_TOOLS
    assert "create_checkpoint" not in mounted


def test_v5_checkpointing_config_and_prompt_unchanged() -> None:
    config = yaml.safe_load((V5 / "config.yaml").read_text(encoding="utf-8"))
    assert config["checkpointing_instructions"].strip() == _V5_CHECKPOINTING.strip()
    source = (V5 / "run.py").read_text(encoding="utf-8")
    assert "create_checkpoint_tool" in source
    assert "Checkpointing:" in source


def test_v7_has_no_checkpointing_config_or_prompt_section() -> None:
    config = yaml.safe_load((V7 / "config.yaml").read_text(encoding="utf-8"))
    assert "checkpointing_instructions" not in config
    source = (V7 / "run.py").read_text(encoding="utf-8")
    assert "create_checkpoint_tool" not in source
    assert "Checkpointing:" not in source
    assert "V7_LEAD_TOOLS" in source


def test_v7_catalog_omits_create_checkpoint() -> None:
    catalog = catalog_for_agent(V7)
    lead = next(agent for agent in catalog if agent["id"] == "lead")
    ids = {row["id"] for group in lead["groups"] for row in group["tools"]}
    assert "create_checkpoint" not in ids
    assert "save_graph" in ids
