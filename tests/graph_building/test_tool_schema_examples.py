"""Every V5 lead/worker tool description carries a valid input example."""

from __future__ import annotations

import json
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
from graph_building.tool_schema import (
    TOOL_SPECS,
    extract_examples,
    tool_json_schema,
)

V5 = AGENTS_DIR / "V5"
SID = "Demo_Source/V1/1"
# Search and dispatch tools may call embeddings or start workers.
_SKIP_INVOKE = frozenset(
    {
        "ask_sections",
        "find_sections",
        "find_sections_about",
        "find_sections_mentioning",
        "find_exact_text",
    }
)


def _accepting_judge(_claim: str, _quotes: list[str]) -> dict:
    return {"supported": True, "reason": "quotes support the claim"}


def test_every_spec_has_a_schema_valid_example():
    missing = []
    invalid = []
    for name, spec in TOOL_SPECS.items():
        examples = extract_examples(spec["description"])
        if not examples:
            missing.append(name)
            continue
        for index, example in enumerate(examples):
            try:
                jsonschema.validate(instance=example, schema=spec["schema"])
            except jsonschema.ValidationError as exc:
                invalid.append(f"{name}[{index}]: {exc.message}")
    assert missing == []
    assert invalid == []


def test_v5_lead_and_worker_examples_run_through_the_real_tools(tmp_path: Path):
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
    tools = {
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
    unspecced = sorted(name for name in tools if name not in TOOL_SPECS)
    assert unspecced == []
    for name, item in tools.items():
        examples = extract_examples(item.description or "")
        assert examples, name
        schema = tool_json_schema(item)
        dumped = json.dumps(schema)
        assert '"items": {}' not in dumped
        assert "list | dict" not in (item.description or "")
        for example in examples:
            jsonschema.validate(instance=example, schema=schema)
            if name in _SKIP_INVOKE:
                continue
            item.invoke(example)

    holder: dict = {}
    worker = {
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
            holder=holder,
            finding_judge=_accepting_judge,
            worker_id="worker-001",
            section_id=SID,
        )
    }
    for name in ("submit_finding", "finalize"):
        item = worker[name]
        examples = extract_examples(item.description or "")
        assert examples, name
        for example in examples:
            jsonschema.validate(instance=example, schema=tool_json_schema(item))
            item.invoke(example)


def test_unknown_arguments_are_tool_errors_not_raises(tmp_path: Path):
    holder: dict = {}
    worker = {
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
            holder=holder,
            finding_judge=_accepting_judge,
            worker_id="worker-001",
            section_id=SID,
        )
    }
    result = worker["submit_finding"].invoke(
        {
            "claim": "ST elevation in leads II, III and aVF is the inferior pattern.",
            "quotes": ["ST elevation in leads II, III and aVF"],
            "digest": "oops",
            "answers": {"1": "worker-001/f1"},
        }
    )
    assert isinstance(result, str)
    assert result.startswith("Error:")
    assert "digest" in result
    assert "answers" in result
    assert "finalize" in result
    assert "claim" in result
    assert "quotes" in result
    assert holder.get("findings") in (None, [])

    finalize = worker["finalize"].invoke(
        {
            "digest": "Inferior ST elevation in II, III and aVF.",
            "claim": "not a finalize argument",
        }
    )
    assert isinstance(finalize, str)
    assert finalize.startswith("Error:")
    assert "claim" in finalize
    assert "submit_finding" in finalize
    assert "digest" in finalize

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
    tools = {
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
    lead = tools["add_citation"].invoke(
        {
            "node_id": "inferior_st_elevation",
            "findings": ["worker-001/f1"],
            "digest": "belongs to finalize",
        }
    )
    assert isinstance(lead, str)
    assert lead.startswith("Error:")
    assert "digest" in lead
    assert "finalize" in lead
    assert "node_id" in lead


def test_object_schemas_forbid_additional_properties():
    for name, spec in TOOL_SPECS.items():
        schema = spec["schema"]
        assert schema.get("additionalProperties") is False, name
