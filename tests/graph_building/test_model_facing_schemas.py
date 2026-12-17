"""STA-95: every V5 lead, worker, and judge tool says how to call it."""

from __future__ import annotations

from pathlib import Path

import jsonschema
import yaml

from ecgpipeline.paths import AGENTS_DIR
from graph_building.GraphBuilder import GraphBuilder
from graph_building.checkpointing import CheckpointManager
from graph_building.corpus import SourceCatalog
from graph_building.lead_worker import make_worker_tools
from graph_building.node_history import NodeHistoryLog
from kb.quote_spans import SectionRecord
from graph_building.runner import _load_agent_module
from graph_building.tool_catalog import make_judge_tools
from graph_building.tool_schema import (
    TOOL_SPECS,
    V5_JUDGE_TOOLS,
    V5_LEAD_TOOLS,
    V5_WORKER_TOOLS,
    extract_examples,
    model_facing_schema_problems,
    tool_json_schema,
)

V5 = AGENTS_DIR / "V5"
SID = "Demo_Source/V1/1"


def _lead_tools(tmp_path: Path):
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
    return {
        item.name: item
        for item in module.build_tools(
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
    }


def _worker_tools():
    return {
        item.name: item
        for item in make_worker_tools(
            lookup=lambda section_id: SectionRecord(
                section_id=section_id,
                text=(
                    "ST elevation in leads II, III and aVF is the inferior pattern. "
                    "A zedq-token match is diagnostic of the zedq pattern."
                ),
            )
            if section_id == SID
            else None,
            section_ids={SID},
            questions=["What diagnostic criterion does this section state?"],
            holder={},
        )
    }


def _collect_problems(agent: str, tools: dict) -> list[str]:
    problems: list[str] = []
    for name, item in sorted(tools.items()):
        schema = tool_json_schema(item)
        for problem in model_facing_schema_problems(schema):
            problems.append(f"{agent}.{name}: {problem}")
    return problems


def test_model_facing_tool_schemas_are_unambiguous(tmp_path: Path):
    lead = _lead_tools(tmp_path)
    worker = _worker_tools()
    judge = {item.name: item for item in make_judge_tools()}
    assert set(lead) == V5_LEAD_TOOLS
    assert set(worker) == V5_WORKER_TOOLS
    assert set(judge) == V5_JUDGE_TOOLS
    problems = (
        _collect_problems("lead", lead)
        + _collect_problems("worker", worker)
        + _collect_problems("judge", judge)
    )
    for name, spec in sorted(TOOL_SPECS.items()):
        for problem in model_facing_schema_problems(spec.get("schema")):
            problems.append(f"spec.{name}: {problem}")
    assert problems == []


def test_skill_and_tool_examples_still_match_mounted_schemas(tmp_path: Path):
    lead = _lead_tools(tmp_path)
    worker = _worker_tools()
    judge = {item.name: item for item in make_judge_tools()}
    mounted = {**lead, **worker, **judge}
    invalid: list[str] = []
    for name, item in mounted.items():
        schema = tool_json_schema(item)
        for index, example in enumerate(extract_examples(item.description or "")):
            try:
                jsonschema.validate(instance=example, schema=schema)
            except jsonschema.ValidationError as exc:
                invalid.append(f"{name}[{index}]: {exc.message}")
    for path in sorted((V5 / "skills").glob("*.md")):
        for index, example in enumerate(extract_examples(path.read_text(encoding="utf-8"))):
            matched = False
            for item in mounted.values():
                try:
                    jsonschema.validate(instance=example, schema=tool_json_schema(item))
                except jsonschema.ValidationError:
                    continue
                matched = True
                break
            if not matched:
                invalid.append(f"{path.name}[{index}]")
    assert invalid == []
