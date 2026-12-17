"""STA-416: ECG_SCRIPTS_ENABLED turns the builder's numeric programs off.

The builder-surface and rule-key goldens are the master snapshot taken at
53abc90b, before this switch. Unset must match them byte for byte.
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import logging
import re
import multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest
import yaml
from langchain_core.messages import SystemMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

from app.cache_keys import (
    build_reasoning_inputs,
    build_rule_inputs,
    reasoning_key_hash,
    rule_key_hash,
)
from app.kb_identity import (
    graph_sha256,
    live_kb_hash,
    scripts_hash_for_graph as stamp_scripts_hash,
    write_stamp,
)
from ecgpipeline.atomic_io import write_text_atomic
from ecgpipeline.content_hash import compute_kb_hash
from evaluation.diagnosis_metrics import states_from_rules
from evaluation.setup import rules_dependencies, stage_key
from graph_building.GraphBuilder import GraphBuilder
from graph_building.checkpointing import CheckpointManager
from graph_building.context_editing import ContextEditingMiddleware
from graph_building.corpus import load_latest_sections, scan_corpus
from graph_building.ecg_script_tools import make_ecg_script_tools
from graph_building.history_wrap import get_history_graph_tools
from graph_building.node_history import NodeHistoryLog
from graph_building.runner import AgentCallbacks
from graph_building.skill_index import (
    fill_skill_index,
    format_skill_index,
    gated_tool_names,
    load_skill_catalog,
)
from graph_building.tools import get_graph_building_tools, list_skills_tool, read_skill_tool
from graph_building.v7_context import BuilderStatePanel
from kb.quote_spans import SectionRecord
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call
from reasoning.mapped_context import v10_key_inputs
from symptom_detection.AnomalyDetector import AnomalyDetector
from symptom_detection.beat_ir import BeatBoundary, DelineationIR, HeartbeatRecord
from symptom_detection.ecg_script_sandbox import (
    SCRIPTS_DISABLED_ERROR,
    SCRIPTS_DISABLED_LINE,
    ScriptWorker,
    get_script_worker,
    run_sandboxed,
    scripts_enabled,
    shutdown_script_worker,
    with_scripts_notice,
)
from symptom_detection.ecg_scripts import BeatView, EcgScriptInputs, ScriptError, scripts_hash
from symptom_detection.signal_eval import scripts_hash_for_graph as signal_scripts_hash

ROOT = Path(__file__).resolve().parents[2]
SURFACE = Path(__file__).resolve().parent / "goldens" / "sta416_builder_surface.json"
from symptom_detection.ecg_scripts import NO_SCRIPTS_HASH

KEYS = Path(__file__).resolve().parent / "goldens" / "sta416_rule_keys.json"
MASTER_PROMPTS = ROOT / "tests" / "agent_harness" / "goldens" / "master_prompts.json"
SAMPLE = ROOT / "tests" / "viewer" / "data" / "sample.graphml"
MASTER_PROMPTS_SHA256 = "43efcf8c94769fa5a412b17bb60ac37e9277993898e3ffa950d4f733066b6bde"
S1 = "ECG_Emergency_Decision_Making/V1/1"
SCRIPT_BODY = "R in V1 on each beat."
RECORDING_CODE = "def compute(ecg):\n    return True\n"
SCRIPT_TOOLS = ("define_ecg_script", "revise_ecg_script", "write_ecg_script")
DOCS = (
    ROOT / "docs" / "graph_building" / "SCHEMA.md",
    ROOT / "data" / "graph_building" / "agents" / "V7" / "README.md",
    ROOT / "thesis" / "KnowledgeBaseBuilder.md",
    ROOT / "thesis" / "Evaluation.md",
)


def _load_run(agent: str):
    path = ROOT / "data" / "graph_building" / "agents" / agent / "run.py"
    spec = importlib.util.spec_from_file_location(f"sta416_{agent}_run", path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _config(agent: str) -> dict:
    path = ROOT / "data" / "graph_building" / "agents" / agent / "config.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _dump(tools) -> list[dict]:
    rows = []
    for tool in tools:
        function = convert_to_openai_tool(tool)["function"]
        rows.append(
            {
                "name": function["name"],
                "description": function["description"],
                "schema": function["parameters"],
            }
        )
    rows.sort(key=lambda row: row["name"])
    return rows


def _quote_span() -> dict:
    text = "R in V1"
    start = SCRIPT_BODY.find(text)
    return {
        "section_id": S1,
        "source_id": "Book",
        "source_version": "1",
        "section": "Criteria",
        "start": start,
        "end": start + len(text),
        "span_kind": "verbatim",
        "text": text,
    }


def _bind(graph: GraphBuilder) -> None:
    def lookup(section_id: str):
        if section_id != S1:
            return None
        return SectionRecord(section_id=section_id, text=SCRIPT_BODY, source_version="1")

    graph.set_section_record_lookup(lookup)


def _example() -> EcgScriptInputs:
    from delineation.signal_utils import _STANDARD_12_LEAD_ORDER

    beats = [BeatView(1, 0, 40, {"II": {"R_peaks": 10}})]
    return EcgScriptInputs(
        np.zeros((12, 80), dtype=np.float64),
        list(_STANDARD_12_LEAD_ORDER),
        250,
        beats,
        40.0,
        {"II": 40.0},
    )


def _invoke(tool, **overrides):
    payload = {
        "node_id": "v1_has_r",
        "Name": "V1 Has R",
        "feature_scope": "recording",
        "code": RECORDING_CODE,
        "description": "Recording has an R wave",
        "thoughts": "The section asks for an R in V1.",
        "quote": _quote_span(),
        "sources": [S1],
    }
    payload.update(overrides)
    if getattr(tool, "name", "") == "write_ecg_script":
        payload.setdefault("action", "add")
    return tool.invoke(payload)


def _tool(tools, name: str):
    return next(item for item in tools if getattr(item, "name", None) == name)


def _ir() -> DelineationIR:
    beats = [
        HeartbeatRecord(beat_id=i, boundary=BeatBoundary(i * 10, i * 10 + 10), anchor=i * 10 + 5)
        for i in range(3)
    ]
    return DelineationIR(beats=beats, lead_names=["II"], fs=250, signal_length=30)


def _signal() -> dict[str, np.ndarray]:
    return {"II": np.zeros(30)}


def _message_text(message) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text") or ""))
        return "".join(parts)
    return str(content or "")


def _system_texts(model: ScriptedChatModel) -> list[str]:
    found = []
    for batch in model.captured_messages:
        for message in batch:
            if isinstance(message, SystemMessage) or getattr(message, "type", "") == "system":
                found.append(_message_text(message))
    return found


def _assemble(tmp_path: Path) -> dict:
    from agent_harness.prompt_loader import load_prompt, load_skills

    v7 = _load_run("V7")
    v5 = _load_run("V5")
    cfg7 = _config("V7")
    cfg5 = _config("V5")
    graph = GraphBuilder()
    history = NodeHistoryLog(tmp_path, agent_name="V7")
    catalog = scan_corpus()
    documents = load_latest_sections(catalog)
    prefix7 = v7.prefix_skill_names(cfg7)
    on_demand7 = v7.on_demand_skill_names(cfg7)
    tools7 = v7.build_tools(
        kg=graph,
        history=history,
        run_path=tmp_path,
        run_name=tmp_path,
        catalog=catalog,
        documents=documents,
        file_status=None,
        checkpoint_manager=None,
        prefix_skills=prefix7,
    )
    agent7 = ROOT / "data" / "graph_building" / "agents" / "V7"
    index7 = format_skill_index(
        load_skill_catalog(agent7 / "skills"),
        prefix_skills=prefix7,
        on_demand_skills=on_demand7,
    )
    main7 = fill_skill_index(load_prompt(agent7, "main_agent"), index7)
    prefix_text7 = with_scripts_notice(
        f"{main7}\n\n"
        f"## Built-in skills\n\n{load_skills(agent7, prefix7)}\n\n"
        f"## Configuration instructions\n\n"
        f"Auditing:\n{cfg7.get('audit_instructions', '')}\n"
    )
    panel = BuilderStatePanel(
        tmp_path,
        graph=graph,
        documents=documents,
        file_status=None,
        memory_file=tmp_path / "memory.json",
        package_skills_dir=agent7 / "skills",
        prefix_skills=prefix7,
    )
    prefix5 = v5.prefix_skill_names(cfg5)
    tools5 = v5.build_tools(
        kg=graph,
        history=history,
        run_path=tmp_path,
        run_name=tmp_path,
        catalog=catalog,
        documents=documents,
        file_status=None,
        checkpoint_manager=None,
        prefix_skills=prefix5,
    )
    agent5 = ROOT / "data" / "graph_building" / "agents" / "V5"
    index5 = format_skill_index(
        load_skill_catalog(agent5 / "skills"),
        prefix_skills=prefix5,
        on_demand_skills=v5.on_demand_skill_names(cfg5),
    )
    main5 = fill_skill_index(load_prompt(agent5, "main_agent"), index5)
    prefix_text5 = with_scripts_notice(
        f"{main5}\n\n"
        f"## Built-in skills\n\n{load_skills(agent5, prefix5)}\n\n"
        f"## Configuration instructions\n\n"
        f"Checkpointing:\n{cfg5.get('checkpointing_instructions', '')}\n\n"
        f"Auditing:\n{cfg5.get('audit_instructions', '')}\n"
    )
    editing = ContextEditingMiddleware(
        tmp_path,
        memory_file=tmp_path / "memory.json",
        graph=graph,
        documents=documents,
        package_skills_dir=agent5 / "skills",
        prefix_skills=prefix5,
    )
    return {
        "v7_static_prefix": prefix_text7,
        "v7_tool_names": sorted(tool.name for tool in tools7),
        "v7_model_facing": _dump(panel.model_facing_tools(tools7)),
        "v7_registered": _dump(tools7),
        "v5_static_prefix": prefix_text5,
        "v5_tool_names": sorted(tool.name for tool in tools5),
        "v5_model_facing": _dump(editing.model_facing_tools(tools5)),
        "v5_registered": _dump(tools5),
        "v7_gated_tools": sorted(gated_tool_names(load_skill_catalog(agent7 / "skills"))),
        "v7_skill_index": index7,
    }


def _loader(tmp_path: Path, model: ScriptedChatModel) -> SimpleNamespace:
    graph = GraphBuilder()
    graph.set_persist_quotes(False)
    graph.set_formula_policy("v11")
    return SimpleNamespace(
        run_path=tmp_path,
        run_name=tmp_path,
        llm=model,
        KG_builder=graph,
    )


def _run_v7(tmp_path: Path, model: ScriptedChatModel) -> dict:
    v7 = _load_run("V7")
    loader = _loader(tmp_path, model)
    callbacks = AgentCallbacks(
        CheckpointManager(
            tmp_path,
            loader.KG_builder,
            tmp_path / "memory.json",
            agent_name="V7",
        )
    )
    return v7.run(loader, [], _config("V7"), callbacks)


def _script_names(tools) -> set[str]:
    return {getattr(item, "name", "") for item in tools} & set(SCRIPT_TOOLS)


def _rule_row(result: dict, name: str) -> dict:
    return next(row for row in result["trace"]["rules"] if row["rule_name"] == name)


def _reduced(row: dict):
    return AnomalyDetector.reduce_stored_rule_value(
        row.get("value"),
        unavailable=row.get("unavailable") is True,
    )


def _plant_script_kb(tmp_path: Path) -> Path:
    graph_path = tmp_path / "graph.graphml"
    write_text_atomic(graph_path, SAMPLE.read_text(encoding="utf-8"))
    write_text_atomic(tmp_path / "ecg_features" / "leaf.py", RECORDING_CODE)
    return graph_path


def _spawn_graph_names(tmp_path: Path, *, wrap: bool) -> set[str]:
    from graph_building.subagents import make_spawn_tools

    model = ScriptedChatModel(responses=[ai_stop("No graph writes.")])
    loader = _loader(tmp_path, model)
    history = NodeHistoryLog(tmp_path, agent_name="V4") if wrap else None
    callbacks = AgentCallbacks(
        CheckpointManager(tmp_path, loader.KG_builder, tmp_path / "memory.json", agent_name="V4")
    )
    spawned = make_spawn_tools(
        loader,
        callbacks,
        "Read the section.",
        "Write the graph.",
        history=history,
        wrap_graph_history=wrap,
    )
    graph_spawn = _tool(spawned, "spawn_graph_subagent")
    graph_spawn.invoke({"goal": "Encode the finding.", "findings_brief": "One finding."})
    return set(model.captured_tool_names)


def _pack_tools(rows: list[dict]) -> dict[str, dict]:
    return {row["name"]: {"description": row["description"], "schema": row["schema"]} for row in rows}


def _compact_surface(live: dict) -> dict:
    """One copy of each tool. propose_tree differs for V5 string patients and V7 enums."""
    v7 = _pack_tools(live["v7_registered"])
    v5 = _pack_tools(live["v5_registered"])
    shared_names = (set(v7) & set(v5)) - {"propose_tree"}
    for name in shared_names:
        assert v7[name] == v5[name], name
    tools = {name: body for name, body in {**v5, **v7}.items() if name != "propose_tree"}
    for row in live["v7_model_facing"]:
        body = v7[row["name"]]
        assert body == {"description": row["description"], "schema": row["schema"]}
    for row in live["v5_model_facing"]:
        body = v5[row["name"]]
        assert body == {"description": row["description"], "schema": row["schema"]}
    return {
        "tools": tools,
        "propose_tree_v5": v5["propose_tree"],
        "propose_tree_v7": v7["propose_tree"],
        "v5_model_facing": [row["name"] for row in live["v5_model_facing"]],
        "v5_registered": [row["name"] for row in live["v5_registered"]],
        "v5_static_prefix": live["v5_static_prefix"],
        "v5_tool_names": live["v5_tool_names"],
        "v7_gated_tools": live["v7_gated_tools"],
        "v7_model_facing": [row["name"] for row in live["v7_model_facing"]],
        "v7_registered": [row["name"] for row in live["v7_registered"]],
        "v7_skill_index": live["v7_skill_index"],
        "v7_static_prefix": live["v7_static_prefix"],
        "v7_tool_names": live["v7_tool_names"],
    }


def _master_prompts_sha256(path: Path = MASTER_PROMPTS) -> str:
    """LF digest of ``path``. A Windows checkout that converts line endings still matches."""
    text = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(text).hexdigest()


def _mentions_script(text: str) -> bool:
    """``description`` contains the letters script. Everything else counts."""
    stripped = re.sub(r"description", "", text, flags=re.I)
    return re.search(r"script", stripped, re.I) is not None


def _assert_no_script_mentions(tools) -> None:
    hits = []
    for tool in tools:
        text = json.dumps(convert_to_openai_tool(tool)["function"])
        if _mentions_script(text):
            hits.append(getattr(tool, "name", ""))
    assert hits == [], hits


def test_ac1_unset_matches_master_surface(tmp_path: Path) -> None:
    assert "ECG_SCRIPTS_ENABLED" not in __import__("os").environ
    golden = json.loads(SURFACE.read_text(encoding="utf-8"))
    live = _compact_surface(_assemble(tmp_path))
    assert live == golden
    assert _master_prompts_sha256() == MASTER_PROMPTS_SHA256
    model = ScriptedChatModel(responses=[ai_stop("Done.")])
    _run_v7(tmp_path / "on-run", model)
    systems = _system_texts(model)
    assert systems
    assert golden["v7_static_prefix"] in systems[0]
    assert SCRIPTS_DISABLED_LINE not in systems[0]


def test_ac1_prompt_hash_ignores_crlf(tmp_path: Path) -> None:
    raw = MASTER_PROMPTS.read_bytes().replace(b"\n", b"\r\n")
    assert b"\r\n" in raw
    copy = tmp_path / "master_prompts.json"
    copy.write_bytes(raw)
    assert hashlib.sha256(raw).hexdigest() != MASTER_PROMPTS_SHA256
    assert _master_prompts_sha256(copy) == MASTER_PROMPTS_SHA256


def test_ac2_parse_table_is_read_on_every_call(monkeypatch: pytest.MonkeyPatch) -> None:
    cases = [
        (None, True),
        ("", True),
        ("1", True),
        ("TRUE", True),
        ("yes", True),
        ("On", True),
        ("1 ", True),
        ("On\t", True),
        ("0", False),
        ("false", False),
        ("NO", False),
        ("off", False),
        ("0 ", False),
    ]
    for raw, expected in cases:
        if raw is None:
            monkeypatch.delenv("ECG_SCRIPTS_ENABLED", raising=False)
        else:
            monkeypatch.setenv("ECG_SCRIPTS_ENABLED", raw)
        assert scripts_enabled() is expected
    monkeypatch.setenv("ECG_SCRIPTS_ENABLED", "1")
    assert scripts_enabled() is True
    monkeypatch.setenv("ECG_SCRIPTS_ENABLED", "0")
    assert scripts_enabled() is False


def test_ac2_unknown_value_warns_once(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    from symptom_detection import ecg_script_sandbox as sandbox

    sandbox._unknown_warned = False
    monkeypatch.setenv("ECG_SCRIPTS_ENABLED", "banana")
    caplog.set_level(logging.WARNING, logger=sandbox.logger.name)
    assert scripts_enabled() is False
    assert scripts_enabled() is False
    warnings = [record for record in caplog.records if record.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert "banana" in warnings[0].getMessage()


def test_ac3_off_hides_skill_and_refuses_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ECG_SCRIPTS_ENABLED", "0")
    skills = ROOT / "data" / "graph_building" / "agents" / "V7" / "skills"
    catalog = load_skill_catalog(skills)
    assert "ecg_scripts" not in catalog
    assert "write_ecg_script" not in gated_tool_names(catalog)
    listed = list_skills_tool(tmp_path, skills).invoke({})
    assert "ecg_scripts" not in listed
    assert read_skill_tool(tmp_path, skills).invoke({"skill_name": "ecg_scripts"}) == "Skill not found: ecg_scripts"
    index = format_skill_index(catalog, on_demand_skills=["ecg_scripts", "audit_quality"])
    assert "ecg_scripts" not in index
    assert "audit_quality" in index

    graph = GraphBuilder()
    graph.set_persist_quotes(False)
    _bind(graph)
    history = NodeHistoryLog(tmp_path, agent_name="V7")
    direct = make_ecg_script_tools(graph, tmp_path, history)
    for name in SCRIPT_TOOLS:
        result = _invoke(_tool(direct, name))
        assert result == f"Error: {SCRIPTS_DISABLED_ERROR}"
    assert not (tmp_path / "ecg_features").exists()
    assert not any(attrs.get("feature_script") for _, attrs in graph.G.nodes(data=True))

    registered = get_history_graph_tools(graph, history, tmp_path)
    assert _script_names(registered) == set()
    v7 = _load_run("V7")
    built = v7.build_tools(
        kg=graph,
        history=history,
        run_path=tmp_path,
        run_name=tmp_path,
        catalog=scan_corpus(),
        documents=[],
        file_status=None,
        checkpoint_manager=None,
        prefix_skills=v7.prefix_skill_names(_config("V7")),
    )
    assert _script_names(built) == set()
    v5 = _load_run("V5")
    built5 = v5.build_tools(
        kg=graph,
        history=history,
        run_path=tmp_path,
        run_name=tmp_path,
        catalog=scan_corpus(),
        documents=[],
        file_status=None,
        checkpoint_manager=None,
        prefix_skills=v5.prefix_skill_names(_config("V5")),
    )
    assert _script_names(built5) == set()
    _assert_no_script_mentions(registered)
    _assert_no_script_mentions(built)
    _assert_no_script_mentions(built5)
    _assert_no_script_mentions(get_graph_building_tools(graph))
    assert _spawn_graph_names(tmp_path / "wrap", wrap=True) & set(SCRIPT_TOOLS) == set()
    assert _spawn_graph_names(tmp_path / "plain", wrap=False) & set(SCRIPT_TOOLS) == set()

    model = ScriptedChatModel(responses=[ai_stop("Done.")])
    _run_v7(tmp_path / "prompt", model)
    systems = _system_texts(model)
    assert systems
    assert systems[0].startswith(SCRIPTS_DISABLED_LINE + "\n\n")


def test_ac4_and_ac6_off_run_writes_nothing_and_does_not_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ECG_SCRIPTS_ENABLED", "0")
    starts: list[str] = []

    def refuse_start(self) -> None:
        starts.append("start")
        raise AssertionError("script worker start")

    monkeypatch.setattr(mp.get_context("spawn").Process, "start", refuse_start)
    model = ScriptedChatModel(
        responses=[
            ai_tool_call(
                "write_ecg_script",
                {
                    "action": "add",
                    "node_id": "v1_has_r",
                    "Name": "V1 Has R",
                    "feature_scope": "recording",
                    "code": RECORDING_CODE,
                    "description": "Recording has an R wave",
                    "thoughts": "The section asks for an R in V1.",
                    "findings": ["worker-001/f1"],
                },
                thought="Write the numeric program.",
            ),
            ai_stop("Saved."),
        ]
    )
    result = _run_v7(tmp_path, model)
    assert result["summary"] == "Extraction completed."
    assert starts == []
    assert not (tmp_path / "ecg_features").exists()
    saved = list(tmp_path.rglob("*.graphml"))
    for path in saved:
        loaded = nx.read_graphml(path)
        assert not any(attrs.get("feature_script") for _, attrs in loaded.nodes(data=True))
    assert model.captured_tool_names
    assert "write_ecg_script" not in model.captured_tool_names
    assert "define_ecg_script" not in model.captured_tool_names
    assert "revise_ecg_script" not in model.captured_tool_names
    worker = ScriptWorker()
    with pytest.raises(ScriptError, match=re.escape(SCRIPTS_DISABLED_ERROR)):
        worker._ensure_started()
    with pytest.raises(ScriptError, match=re.escape(SCRIPTS_DISABLED_ERROR)):
        get_script_worker()
    with pytest.raises(ScriptError, match=re.escape(SCRIPTS_DISABLED_ERROR)):
        run_sandboxed(RECORDING_CODE, _example(), 1.0)
    assert starts == []


def _prepare_script_graph(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[GraphBuilder, Path]:
    monkeypatch.setattr("symptom_detection.ecg_scripts.load_example_ecg", _example)
    monkeypatch.delenv("ECG_SCRIPTS_ENABLED", raising=False)
    source = tmp_path / "source.graphml"
    write_text_atomic(source, SAMPLE.read_text(encoding="utf-8"))
    graph = GraphBuilder()
    graph.set_persist_quotes(False)
    graph.load_graph(source)
    _bind(graph)
    history = NodeHistoryLog(tmp_path, agent_name="V2")
    tools = get_history_graph_tools(graph, history, tmp_path)
    written = _invoke(_tool(tools, "write_ecg_script"))
    assert not str(written).startswith("Error"), written
    script = tmp_path / "ecg_features" / "v1_has_r.py"
    assert script.is_file()
    g = graph.G.copy()
    g.add_node("plain_leaf", type="ECG", formula="1 > 0")
    g.add_node("rule_not", type="Rule", formula="not v1_has_r")
    g.add_node("rule_or", type="Rule", formula="v1_has_r or 1 == 1")
    g.add_node("rule_and", type="Rule", formula="v1_has_r and 1 == 0")
    g.add_node("rule_plain", type="Rule", formula="plain_leaf")
    g.add_node("dx_unknown", type="Diagnosis")
    g.add_edge("v1_has_r", "rule_not", relationship="triggers")
    g.add_edge("plain_leaf", "rule_plain", relationship="triggers")
    g.add_edge("rule_not", "dx_unknown", relationship="results_in")
    return g, script


def _evaluate(graph: nx.DiGraph, script_root: Path) -> dict:
    return AnomalyDetector(graph, script_root=script_root).evaluate_rules(
        _signal(), 250, _ir(), include_trace=True, subject={}
    )


def test_ac5_and_ac6_existing_script_is_unknown_without_a_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph, script = _prepare_script_graph(tmp_path, monkeypatch)
    on_result = _evaluate(graph, tmp_path)
    assert _reduced(_rule_row(on_result, "rule_not")) is False
    assert _reduced(_rule_row(on_result, "rule_plain")) is True
    shutdown_script_worker()
    before_script = script.read_bytes()
    before_node = dict(graph.nodes["v1_has_r"])

    monkeypatch.setenv("ECG_SCRIPTS_ENABLED", "0")
    starts: list[str] = []

    def refuse_start(self) -> None:
        starts.append("start")
        raise AssertionError("script worker start")

    monkeypatch.setattr(mp.get_context("spawn").Process, "start", refuse_start)
    off_result = _evaluate(graph, tmp_path)
    assert starts == []
    assert script.read_bytes() == before_script
    assert dict(graph.nodes["v1_has_r"]) == before_node

    leaf = next(
        item
        for item in _rule_row(off_result, "rule_not")["triggered_symptoms"]
        if item.get("node_name") == "v1_has_r"
    )
    assert leaf["source"] == "script"
    assert leaf["available"] is False
    assert leaf["error"] == SCRIPTS_DISABLED_ERROR
    assert leaf.get("feature_script")
    assert _reduced(_rule_row(off_result, "rule_not")) is None
    assert _reduced(_rule_row(off_result, "rule_or")) is True
    assert _reduced(_rule_row(off_result, "rule_and")) is False
    assert _reduced(_rule_row(off_result, "rule_plain")) == _reduced(_rule_row(on_result, "rule_plain"))
    assert "dx_unknown" not in off_result["resulting_diagnoses"]
    assert AnomalyDetector.reduce_stored_rule_value(off_result["trace"]["diagnoses"]["dx_unknown"]) is None
    states = states_from_rules({"rules": {"visualization": off_result["trace"]["rules"]}})
    assert states["dx_unknown"] == "unknown"
    non_script = {"rule_plain"}
    for name in non_script:
        assert _reduced(_rule_row(off_result, name)) == _reduced(_rule_row(on_result, name))
    with pytest.raises(ScriptError, match=re.escape(SCRIPTS_DISABLED_ERROR)):
        ScriptWorker()._ensure_started()
    with pytest.raises(ScriptError, match=re.escape(SCRIPTS_DISABLED_ERROR)):
        get_script_worker()
    with pytest.raises(ScriptError, match=re.escape(SCRIPTS_DISABLED_ERROR)):
        run_sandboxed(RECORDING_CODE, _example(), 1.0)
    assert starts == []
    shutdown_script_worker()


def test_ac7_rule_keys_gain_the_token_only_when_scripts_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    golden = json.loads(KEYS.read_text(encoding="utf-8"))
    with_scripts = build_rule_inputs(
        values_key="values",
        kb_hash="kb",
        scripts_hash="scripts",
        delineation_key="delin",
        strategy="NeurokitDwt",
        rule_logic_version="2",
    )
    without = build_rule_inputs(
        values_key="values",
        kb_hash="kb",
        scripts_hash=NO_SCRIPTS_HASH,
        delineation_key="delin",
        strategy="NeurokitDwt",
        rule_logic_version="2",
    )
    assert with_scripts == golden["build_rule_inputs_with_scripts"]
    assert without == golden["build_rule_inputs_without_scripts"]
    assert rule_key_hash(with_scripts) == golden["rule_key_hash_with_scripts"]
    assert rule_key_hash(without) == golden["rule_key_hash_without_scripts"]
    deps_with = rules_dependencies(
        delineation_output_digest="d",
        mapping_projection_digest="m",
        kb_hash="kb",
        scripts_hash="scripts",
        rule_logic_version="2",
    )
    deps_without = rules_dependencies(
        delineation_output_digest="d",
        mapping_projection_digest="m",
        kb_hash="kb",
        scripts_hash=NO_SCRIPTS_HASH,
        rule_logic_version="2",
    )
    assert deps_with == golden["rules_dependencies_with_scripts"]
    assert deps_without == golden["rules_dependencies_without_scripts"]
    assert stage_key(deps_with) == golden["stage_key_with_scripts"]
    assert stage_key(deps_without) == golden["stage_key_without_scripts"]
    from symptom_detection.rule_cache import _rule_key

    assert (
        _rule_key("uploaded:demo/rec", "run/Graph.graphml", "NeurokitDwt", "scripts", "values", "digest")
        == golden["rule_cache_key_with_scripts"]
    )
    assert (
        _rule_key("uploaded:demo/rec", "run/Graph.graphml", "NeurokitDwt", NO_SCRIPTS_HASH, "values", "digest")
        == golden["rule_cache_key_without_scripts"]
    )
    # Moved off master (03e67cd) by the shared batch bumps.
    assert golden["rule_cache_key_with_scripts"] != "ck1:36df77cb197eddd9"
    assert golden["rule_cache_key_without_scripts"] != "ck1:b29bc9df5029f7b2"
    assert golden["stage_key_with_scripts"] != (
        "ck2:667d82d54bf7c1176d9f217d113ffbd27c156c471e7538bea08011fbd2f0f5b0"
    )
    assert golden["stage_key_without_scripts"] != (
        "ck2:c859c1def9f66568cc1e450989a5688c5beabb1a1997ebd3e7c9107768948d9a"
    )

    monkeypatch.setenv("ECG_SCRIPTS_ENABLED", "0")
    off_with = build_rule_inputs(
        values_key="values",
        kb_hash="kb",
        scripts_hash="scripts",
        delineation_key="delin",
        strategy="NeurokitDwt",
        rule_logic_version="2",
    )
    off_without = build_rule_inputs(
        values_key="values",
        kb_hash="kb",
        scripts_hash=NO_SCRIPTS_HASH,
        delineation_key="delin",
        strategy="NeurokitDwt",
        rule_logic_version="2",
    )
    assert off_with["ecg_scripts"] == "disabled"
    assert "ecg_scripts" not in off_without
    assert off_without == without
    assert rule_key_hash(off_with) != golden["rule_key_hash_with_scripts"]
    assert rule_key_hash(off_without) == golden["rule_key_hash_without_scripts"]
    off_deps = rules_dependencies(
        delineation_output_digest="d",
        mapping_projection_digest="m",
        kb_hash="kb",
        scripts_hash="scripts",
        rule_logic_version="2",
    )
    off_deps_empty = rules_dependencies(
        delineation_output_digest="d",
        mapping_projection_digest="m",
        kb_hash="kb",
        scripts_hash=NO_SCRIPTS_HASH,
        rule_logic_version="2",
    )
    assert off_deps["ecg_scripts"] == "disabled"
    assert stage_key(off_deps) != golden["stage_key_with_scripts"]
    assert off_deps_empty == deps_without
    assert stage_key(off_deps_empty) == golden["stage_key_without_scripts"]
    off_rule = _rule_key("uploaded:demo/rec", "run/Graph.graphml", "NeurokitDwt", "scripts", "values", "digest")
    assert off_rule != golden["rule_cache_key_with_scripts"]
    assert (
        _rule_key("uploaded:demo/rec", "run/Graph.graphml", "NeurokitDwt", NO_SCRIPTS_HASH, "values", "digest")
        == golden["rule_cache_key_without_scripts"]
    )

    on_rules = rule_key_hash(with_scripts)
    off_rules = rule_key_hash(off_with)
    shared = dict(
        signal_content="signal",
        documents=[{"name": "note", "text": "same"}],
        annotations=[],
        kb_hash="kb",
        model_id="model",
        prompt_version="V9",
        delineation_key="delin",
        values_key="values",
    )
    v9_on = reasoning_key_hash(build_reasoning_inputs(**shared, rules_key=on_rules, labels_digest="lb1:test"))
    v9_off = reasoning_key_hash(build_reasoning_inputs(**shared, rules_key=off_rules, labels_digest="lb1:test"))
    assert v9_on != v9_off
    v10_common = dict(
        values={"age": 70},
        items=[],
        clinician_block="",
        kb_hash="kb",
        model_id="model",
        prompt_version="V10",
        signal_content="signal",
        delineation_key="delin",
        strategy="NeurokitDwt",
    )
    v10_on = reasoning_key_hash(v10_key_inputs(**v10_common, rules_key=on_rules, labels_digest="lb1:test"))
    v10_off = reasoning_key_hash(v10_key_inputs(**v10_common, rules_key=off_rules, labels_digest="lb1:test"))
    assert v10_on != v10_off
    empty_rules = rule_key_hash(without)
    assert reasoning_key_hash(build_reasoning_inputs(**shared, rules_key=empty_rules, labels_digest="lb1:test")) == reasoning_key_hash(
        build_reasoning_inputs(**shared, rules_key=rule_key_hash(off_without), labels_digest="lb1:test")
    )
    assert reasoning_key_hash(v10_key_inputs(**v10_common, rules_key=empty_rules, labels_digest="lb1:test")) == reasoning_key_hash(
        v10_key_inputs(**v10_common, rules_key=rule_key_hash(off_without), labels_digest="lb1:test")
    )

    graph_path = _plant_script_kb(tmp_path)
    monkeypatch.delenv("ECG_SCRIPTS_ENABLED", raising=False)
    content_scripts = scripts_hash(tmp_path)
    assert content_scripts
    assert stamp_scripts_hash(graph_path) == content_scripts
    assert signal_scripts_hash(graph_path) == content_scripts
    on_hash = live_kb_hash(graph_path)
    assert on_hash == compute_kb_hash(graph_sha256(graph_path), content_scripts, "", "")
    on_stamp = write_stamp(
        tmp_path / "on" / "kb_stamp.json",
        graph_path=graph_path,
        kb_uid="sta416",
        finished_at="2020-01-01T00:00:00+00:00",
    )
    monkeypatch.setenv("ECG_SCRIPTS_ENABLED", "0")
    assert scripts_hash(tmp_path) == content_scripts
    assert stamp_scripts_hash(graph_path) == content_scripts
    assert signal_scripts_hash(graph_path) == content_scripts
    assert live_kb_hash(graph_path) == on_hash
    assert "disabled" not in on_hash
    off_stamp = write_stamp(
        tmp_path / "off" / "kb_stamp.json",
        graph_path=graph_path,
        kb_uid="sta416",
        finished_at="2020-01-01T00:00:00+00:00",
    )
    assert on_stamp["kb_hash"] == off_stamp["kb_hash"]
    assert on_stamp["kb_hash"] == compute_kb_hash(on_stamp["graph_sha256"], content_scripts, "sta416", "")
    assert on_hash == compute_kb_hash(graph_sha256(graph_path), content_scripts, "", "")
    assert on_stamp["scripts_hash"] == off_stamp["scripts_hash"] == content_scripts
    assert on_stamp["graph_sha256"] == off_stamp["graph_sha256"]


def _complete_reasoning_inputs(payload: dict) -> dict:
    out = dict(payload)
    out.setdefault("documents_hash", "docs")
    out.setdefault("values_key", "values")
    out.setdefault("signal_content", out.get("signal_content") or "signal")
    out.setdefault("kb_hash", out.get("kb_hash") or "kb")
    out.setdefault("model_id", out.get("model_id") or "model")
    out.setdefault("prompt_version", out.get("prompt_version") or "V9")
    return out


def _save_rule_marker(save_rule_cache, RuleCacheEntry, GraphRuleStore, signal_id, graph_path, digest, marker):
    entry = RuleCacheEntry(
        store=GraphRuleStore(
            graph_path=str(graph_path),
            graph_mtime=1.0,
            snapshots={"0": {"marker": marker}},
        ),
        scripts_hash=digest,
        strategy="NeurokitDwt",
        identity_digest="digest",
        patient_values_key="values",
    )
    save_rule_cache(signal_id, str(graph_path.parent), entry)


def _load_rule_marker(get_rule_cache, signal_id, graph_path, digest):
    loaded = get_rule_cache(
        signal_id,
        str(graph_path),
        1.0,
        None,
        "NeurokitDwt",
        digest,
        "",
        "values",
        identity_digest="digest",
    )
    return loaded.store.snapshots


def _assert_rule_cache_round_trip(
    monkeypatch, graph_path, digest, rule_mem, save_rule_cache, get_rule_cache, RuleCacheEntry, GraphRuleStore
) -> None:
    monkeypatch.delenv("ECG_SCRIPTS_ENABLED", raising=False)
    signal_on = "uploaded:sta416/rules-on"
    _save_rule_marker(
        save_rule_cache, RuleCacheEntry, GraphRuleStore, signal_on, graph_path, digest, "on"
    )
    rule_mem.clear()
    assert _load_rule_marker(get_rule_cache, signal_on, graph_path, digest) == {"0": {"marker": "on"}}
    monkeypatch.setenv("ECG_SCRIPTS_ENABLED", "0")
    rule_mem.clear()
    assert _load_rule_marker(get_rule_cache, signal_on, graph_path, digest) == {}

    signal_off = "uploaded:sta416/rules-off"
    _save_rule_marker(
        save_rule_cache, RuleCacheEntry, GraphRuleStore, signal_off, graph_path, digest, "off"
    )
    rule_mem.clear()
    assert _load_rule_marker(get_rule_cache, signal_off, graph_path, digest) == {"0": {"marker": "off"}}
    monkeypatch.delenv("ECG_SCRIPTS_ENABLED", raising=False)
    rule_mem.clear()
    assert _load_rule_marker(get_rule_cache, signal_off, graph_path, digest) == {}


def _assert_reasoning_round_trip(
    monkeypatch,
    graph_path,
    app_reasoning,
    DiagnosisReasoning,
    ReasoningCacheEntry,
    get_reasoning_cache,
    save_reasoning_cache,
) -> None:
    def live(signal_id: str, version: str) -> dict:
        return _complete_reasoning_inputs(
            app_reasoning._reasoning_inputs(
                signal_id,
                str(graph_path),
                agent_version=version,
                strategy="NeurokitDwt",
            )
        )

    def save(signal_id: str, version: str, name: str, inputs: dict) -> None:
        entry = ReasoningCacheEntry(
            diagnoses={name: DiagnosisReasoning(action="kept")},
            graph_path=str(graph_path),
            agent_version=version,
            signal_id=signal_id,
            inputs=dict(inputs),
        )
        save_reasoning_cache(signal_id, str(graph_path.parent), entry)

    def names(signal_id: str, version: str) -> set[str]:
        app_reasoning._MEM.clear()
        got = get_reasoning_cache(
            signal_id,
            str(graph_path),
            1.0,
            None,
            "NeurokitDwt",
            agent_version=version,
        )
        return set(got.diagnoses)

    for version in ("V9", "V10"):
        monkeypatch.delenv("ECG_SCRIPTS_ENABLED", raising=False)
        signal_on = f"uploaded:sta416/{version}-on"
        on_inputs = live(signal_on, version)
        assert on_inputs.get("delineation_key"), version
        assert "ecg_scripts" not in on_inputs
        save(signal_on, version, f"dx_{version}_on", on_inputs)
        assert f"dx_{version}_on" in names(signal_on, version)

        signal_edit = f"uploaded:sta416/{version}-edit"
        edited = dict(live(signal_edit, version))
        edited["rules_key"] = "ck1:patient-edit"
        edited.pop("ecg_scripts", None)
        save(signal_edit, version, f"dx_{version}_edit", edited)
        assert f"dx_{version}_edit" in names(signal_edit, version)

        monkeypatch.setenv("ECG_SCRIPTS_ENABLED", "0")
        assert f"dx_{version}_on" not in names(signal_on, version)

        signal_off = f"uploaded:sta416/{version}-off"
        off_inputs = live(signal_off, version)
        assert off_inputs.get("delineation_key"), version
        assert off_inputs.get("ecg_scripts") == "disabled"
        assert off_inputs["rules_key"] != on_inputs["rules_key"]
        save(signal_off, version, f"dx_{version}_off", off_inputs)
        assert f"dx_{version}_off" in names(signal_off, version)
        monkeypatch.delenv("ECG_SCRIPTS_ENABLED", raising=False)
        assert f"dx_{version}_off" not in names(signal_off, version)


def test_ac7_caches_miss_across_the_switch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.experiment_run import confirm_experiment, run_record
    from app.reasoning_cache import (
        DiagnosisReasoning,
        ReasoningCacheEntry,
        get_reasoning_cache,
        save_reasoning_cache,
    )
    from reasoning.preclose import resolve_preclose_config
    from symptom_detection import rule_cache as rule_mod
    from symptom_detection.rule_cache import (
        RULE_MEM,
        GraphRuleStore,
        RuleCacheEntry,
        get_rule_cache,
        save_rule_cache,
    )

    import app.reasoning_cache as app_reasoning

    monkeypatch.setattr(rule_mod, "CACHE_DIR", tmp_path / "rule_cache")
    monkeypatch.setattr(app_reasoning, "CACHE_DIR", tmp_path / "reasoning_cache")
    RULE_MEM.clear()
    app_reasoning._MEM.clear()

    calls = {"rules": 0}

    def produce_rules(**_kwargs):
        calls["rules"] += 1
        return {"status": "complete", "usage": {"usd": 0, "calls": 0, "usd_known": True}}

    def confirm(root: Path):
        return confirm_experiment(
            root,
            actual_kb_hash="kb-real",
            kb_locator="graphs/demo.graphml",
            dataset_namespace="synthetic",
            import_fingerprint="import-1",
            split_id="split-1",
            split_fingerprint="split-fp",
            cohort_record_ids=["dataset:synthetic/rec1"],
            delineator={"strategy": "NeurokitProminence", "version": "prominence", "package_version": "0"},
            agents={
                "patient_values": {"version": "V2", "model": "fake-map"},
                "reasoning": {"version": "V9", "model": "fake-reason"},
                "judge": {"version": "v1", "model": "fake-judge"},
            },
            mode="rules_only",
            preclose=resolve_preclose_config(
                {"enabled": False, "min_beats": 3, "margin_fraction": 0.1, "margin_by_feature": {}}
            ),
            git_commit="abc",
        )

    root = tmp_path / "job"
    manifest = confirm(root)
    kwargs = dict(
        dataset_namespace="synthetic",
        record_id="dataset:synthetic/rec1",
        actual_kb_hash="kb-real",
        scripts_hash="scripts-digest",
        waveform_digest="wave-1",
        fs=500,
        lead_order=["I", "II"],
        produce_delineation=lambda **_k: {"status": "complete", "usage": {"usd": 0, "calls": 0, "usd_known": True}},
        produce_mapping=lambda **_k: {
            "status": "complete",
            "usage": {"usd": 0, "calls": 0, "usd_known": True},
            "rules_projection": {"values": {}, "unknown": []},
            "rules_projection_digest": "proj-1",
            "context_digest": "ctx-1",
            "documents": [],
            "digest": "map-1",
        },
        produce_rules=produce_rules,
        requested_stages=["delineation", "mapping", "rules"],
    )
    first = run_record(root, manifest, **kwargs, labels_digest="lb1:test")
    second = run_record(root, manifest, **kwargs, labels_digest="lb1:test")
    assert second["result"]["stages"]["rules"]["cache_hit"] is True
    assert calls["rules"] == 1
    monkeypatch.setenv("ECG_SCRIPTS_ENABLED", "0")
    third = run_record(root, manifest, **kwargs, labels_digest="lb1:test")
    assert third["result"]["stages"]["rules"]["cache_hit"] is False
    assert calls["rules"] == 2
    assert third["stage_keys"]["rules"] != first["stage_keys"]["rules"]
    monkeypatch.delenv("ECG_SCRIPTS_ENABLED", raising=False)
    fourth = run_record(root, manifest, **kwargs, labels_digest="lb1:test")
    assert fourth["result"]["stages"]["rules"]["cache_hit"] is True
    assert calls["rules"] == 2

    graph_path = _plant_script_kb(tmp_path / "kb")
    digest = scripts_hash(tmp_path / "kb")
    assert digest
    _assert_rule_cache_round_trip(monkeypatch, graph_path, digest, RULE_MEM, save_rule_cache, get_rule_cache, RuleCacheEntry, GraphRuleStore)
    _assert_reasoning_round_trip(
        monkeypatch,
        graph_path,
        app_reasoning,
        DiagnosisReasoning,
        ReasoningCacheEntry,
        get_reasoning_cache,
        save_reasoning_cache,
    )


def test_ac8_plain_environ_and_tests_start_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    assert "ECG_SCRIPTS_ENABLED" not in os.environ
    assert scripts_enabled() is True
    monkeypatch.setenv("ECG_SCRIPTS_ENABLED", "0")
    assert scripts_enabled() is False
    monkeypatch.delenv("ECG_SCRIPTS_ENABLED", raising=False)
    assert scripts_enabled() is True
    source = inspect.getsource(scripts_enabled)
    assert "os.environ" in source
    lowered = source.lower()
    assert "platform" not in lowered
    assert "win32" not in lowered
    assert "windows" not in lowered


def test_ac9_docs_state_the_switch() -> None:
    for path in DOCS:
        text = path.read_text(encoding="utf-8")
        assert "ECG_SCRIPTS_ENABLED" in text
        assert "numeric programs disabled (ECG_SCRIPTS_ENABLED)" in text
        assert "0" in text


def _run_builder(agent: str, tmp_path: Path, model: ScriptedChatModel) -> None:
    module = _load_run(agent)
    loader = _loader(tmp_path, model)
    callbacks = AgentCallbacks(
        CheckpointManager(
            tmp_path,
            loader.KG_builder,
            tmp_path / "memory.json",
            agent_name=agent,
        )
    )
    module.run(loader, [], _config(agent), callbacks)


def test_v2_and_v5_off_line_is_wired(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for agent in ("V2", "V5"):
        monkeypatch.delenv("ECG_SCRIPTS_ENABLED", raising=False)
        on_model = ScriptedChatModel(responses=[ai_stop("Done.")])
        _run_builder(agent, tmp_path / f"{agent}-on", on_model)
        on_systems = _system_texts(on_model)
        assert on_systems
        assert not on_systems[0].startswith(SCRIPTS_DISABLED_LINE)
        monkeypatch.setenv("ECG_SCRIPTS_ENABLED", "0")
        off_model = ScriptedChatModel(responses=[ai_stop("Done.")])
        _run_builder(agent, tmp_path / f"{agent}-off", off_model)
        off_systems = _system_texts(off_model)
        assert off_systems
        assert off_systems[0].startswith(SCRIPTS_DISABLED_LINE + "\n\n")
