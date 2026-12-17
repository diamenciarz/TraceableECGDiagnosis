"""STA-381 builder V8: real tool wiring, audit worker, and run-manifest audit."""

from __future__ import annotations

from tests.helpers.step_fixtures import builder_cost_rows

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from agent_harness.worker_pool import WorkerPool
from ecgpipeline.paths import AGENTS_DIR
from graph_building.GraphBuilder import GraphBuilder
from graph_building.paths import BUILTIN_SOURCE_ID
from graph_building.audit_worker import review_inferences
from graph_building.checkpointing import CheckpointManager
from graph_building.control import RunStopped
from graph_building.corpus import SourceCatalog
from graph_building.formula_cutoffs import formula_grouping_error
from graph_building.kb_checks import flag_id, number_provenance_flags, resolve_flags, save_with_gate
from graph_building.node_history import NodeHistoryLog
from graph_building.progress import history_outline, history_window, read_execution_rows
from graph_building.run_state import (
    AUDIT_FLAGS_STORE,
    LEDGER_STORE,
    RunState,
    discard_run_state,
    get_run_state,
)
from graph_building.runner import AgentRunner, _load_agent_module
from graph_building.tool_schema import (
    P1_GROUPING,
    P2_LEAD_NUMBERS,
    P2_WORKER_NUMBERS,
    P3_BRANCHES,
    P5_RESOLVE,
    V8_LEAD_TOOLS,
    builder_tool_contract_spec,
)
from graph_building.workers import load_worker_events
from run_records.reader import read_run

V8 = AGENTS_DIR / "V8"
SECTION = "book/v9/1"
SECTION_TEXT = "The window is 48 hours and the quote body is QUOTEBODYTOKEN."


def _lookup(section_id: str):
    if section_id == SECTION:
        return {
            "text": SECTION_TEXT,
            "section_id": section_id,
            "source_id": "book",
            "source_version": "v9",
        }
    return None


def _builder() -> GraphBuilder:
    graph = GraphBuilder()
    graph.set_persist_quotes(False)
    graph.set_formula_policy("v11")
    graph.set_patient_datatypes(("bool", "number", "enum"))
    graph.set_kb_checks(
        ["formula_grouping", "number_provenance", "inferred_branch_stale"]
    )
    return graph


def _patients(graph: GraphBuilder) -> None:
    for name in ("a", "b", "c"):
        result = graph.define_patient_node(
            name, "bool", name.upper(), [BUILTIN_SOURCE_ID], Name=name.upper()
        )
        assert not str(result).startswith("Error:"), result


def _tools(tmp_path: Path, graph: GraphBuilder):
    module = _load_agent_module("V8", V8)
    history = NodeHistoryLog(tmp_path, agent_name="V8")
    checkpoints = CheckpointManager(
        run_path=tmp_path,
        kg_builder=graph,
        memory_file=tmp_path / "memory.json",
        agent_name="V8",
    )
    catalog = SourceCatalog(documents_root=tmp_path, files=[])
    tools = module.build_tools(
        kg=graph,
        history=history,
        run_path=tmp_path,
        run_name=tmp_path,
        catalog=catalog,
        documents=[{"section_id": SECTION, "text": SECTION_TEXT, "file": "book", "version": "v9"}],
        file_status=None,
        checkpoint_manager=checkpoints,
        prefix_skills=[],
    )
    RunState.for_run(tmp_path).enable_store(AUDIT_FLAGS_STORE)
    RunState.for_run(tmp_path).attach_graph(graph)
    return {item.name: item for item in tools}, module


def test_v8_package_mounts_audit_tools_and_prevention_text():
    spec = builder_tool_contract_spec("V8")
    description = spec.tools["propose_tree"].description
    assert P1_GROUPING in description
    assert P2_LEAD_NUMBERS in description
    assert P3_BRANCHES in spec.tools["split_node"].description
    assert P2_WORKER_NUMBERS in spec.tools["submit_finding"].description
    assert P5_RESOLVE in spec.tools["validate_graph"].description
    schema = json.dumps(spec.tools["propose_tree"].schema)
    assert "inferred_branches" in schema
    v7 = builder_tool_contract_spec("V7")
    assert "inferred_branches" not in json.dumps(v7.tools["propose_tree"].schema)
    assert P1_GROUPING not in v7.tools["propose_tree"].description
    source = (V8 / "run.py").read_text(encoding="utf-8")
    assert "V8_LEAD_TOOLS" in source
    assert "enable_store" in source
    prompt = (V8 / "prompts" / "main_agent.txt").read_text(encoding="utf-8")
    node_types = (V8 / "skills" / "node_types.md").read_text(encoding="utf-8")
    audit_quality = (V8 / "skills" / "audit_quality.md").read_text(encoding="utf-8")
    worker = (V8 / "prompts" / "worker.txt").read_text(encoding="utf-8")
    window = (
        "When a criteria box or its title states a time window, "
        "write it as a Patient window node and use it in the Rule."
    )
    assert P1_GROUPING in prompt and P2_LEAD_NUMBERS in prompt
    assert P1_GROUPING in node_types and P2_LEAD_NUMBERS in node_types
    assert P3_BRANCHES in node_types and window in node_types
    assert P5_RESOLVE in audit_quality
    assert P2_WORKER_NUMBERS in worker
    assert P1_GROUPING in spec.tools["refine_criterion"].description
    assert P3_BRANCHES in spec.tools["refine_criterion"].description
    resolve_doc = source[source.index("def resolve_flags") : source.index("return resolve_flags")]
    assert P5_RESOLVE in resolve_doc
    banned = ("reinfarction", "type 4a", "type4a")
    for text in (prompt, node_types, audit_quality, worker, description, spec.tools["split_node"].description):
        lowered = text.lower()
        assert all(term not in lowered for term in banned)
    # Case B (B1): the Patient-input definition names troponin in the node-type skill and the schema,
    # but main_agent.txt and the worker prompt carry no such sentence.
    assert "troponin" not in prompt.lower() and "troponin" not in worker.lower()
    description_md = (AGENTS_DIR / "DESCRIPTION.md").read_text(encoding="utf-8")
    assert "builder V8" in description_md
    assert set(V8_LEAD_TOOLS) >= {"audit_hints", "resolve_flags", "review_inferences"}


def test_formula_grouping_refuses_then_accepts_parentheses(tmp_path: Path):
    graph = _builder()
    _patients(graph)
    mixed = graph.define_rule_node("mixed", "a and b or c", "Mixed", [BUILTIN_SOURCE_ID], Name="Mixed")
    assert "formula_grouping" in str(mixed)
    grouped = graph.define_rule_node(
        "grouped", "(a and b) or c", "Grouped", [BUILTIN_SOURCE_ID], Name="Grouped"
    )
    assert not str(grouped).startswith("Error:"), grouped
    assert graph.G.nodes["grouped"]["formula"] == "(a and b) or c"
    graph.define_patient_node("d", "bool", "D", [BUILTIN_SOURCE_ID], Name="D")
    called = graph.define_rule_node(
        "called", "max(a and b, c or d)", "Called", [BUILTIN_SOURCE_ID], Name="Called"
    )
    assert "defined successfully" in str(called), called
    assert formula_grouping_error("max(a and b, c or d)") is None
    accepted = graph.define_rule_node(
        "any_grouped",
        "any([a or b, c and d])",
        "Any",
        [BUILTIN_SOURCE_ID],
        Name="Any grouped",
    )
    assert "defined successfully" in str(accepted), accepted
    assert graph.G.nodes["any_grouped"]["formula"] == "any([a or b, c and d])"
    assert formula_grouping_error("any([a or b, c and d])") is None
    assert formula_grouping_error("max(a and b or c, d)") is not None


def test_inferred_branch_modify_merge_and_stale_flag(tmp_path: Path):
    graph = _builder()
    _patients(graph)
    created = graph.define_rule_node(
        "zedq_branch_rule", "a or b or c", "A rule.", [BUILTIN_SOURCE_ID], Name="Branch Rule"
    )
    assert "defined successfully" in str(created), created
    graph.G.nodes["zedq_branch_rule"]["sources"] = [SECTION]
    tools, _module = _tools(tmp_path, graph)
    added = tools["propose_tree"].invoke(
        {
            "thoughts": "The section states two branches and one is inferred.",
            "nodes": {
                "node_id": "zedq_branch_rule",
                "action": "modify",
                "formula": "a or b or c",
                "inferred_branches": [{"branch": "b or c", "why": "The middle pair is the unstated arm."}],
            },
        }
    )
    assert str(added).startswith("Wrote"), added
    assert graph.G.nodes["zedq_branch_rule"]["inferred_branches"][0]["branch"] == "b or c"
    refused = tools["propose_tree"].invoke(
        {
            "thoughts": "Drop b without updating the inferred list.",
            "nodes": {
                "node_id": "zedq_branch_rule",
                "action": "modify",
                "formula": "a or c",
            },
        }
    )
    assert "inferred_branches is stale" in str(refused)
    assert graph.G.nodes["zedq_branch_rule"]["formula"] == "a or b or c"
    from graph_building.history_changes import perform_refine_criterion

    via_refine = perform_refine_criterion(
        graph,
        NodeHistoryLog(tmp_path, agent_name="V8"),
        node="zedq_branch_rule",
        field="formula",
        old="a or b or c",
        new="a or c",
        quote="not consulted",
    )
    assert "use propose_tree modify with inferred_branches to set new branches" in str(via_refine)
    assert graph.G.nodes["zedq_branch_rule"]["formula"] == "a or b or c"
    from graph_building.history_changes import perform_split_node

    via_split = perform_split_node(
        graph,
        NodeHistoryLog(tmp_path, agent_name="V8"),
        node="zedq_branch_rule",
        field="formula",
        parts=[
            {"node_id": "zedq_low", "Name": "Low", "criterion": "a"},
            {"node_id": "zedq_high", "Name": "High", "criterion": "b or c"},
        ],
        quote="not consulted",
    )
    assert "use propose_tree modify with inferred_branches to set new branches" in str(via_split)
    assert graph.G.nodes["zedq_branch_rule"]["formula"] == "a or b or c"
    graph.define_patient_node("d", "bool", "D", [BUILTIN_SOURCE_ID], Name="D")
    graph.define_rule_node("other", "d", "Other", [BUILTIN_SOURCE_ID], Name="Other")
    graph.G.nodes["other"]["sources"] = [SECTION]
    graph.G.nodes["other"]["inferred_branches"] = [{"branch": "d", "why": "only on the other rule"}]
    graph.G.nodes["zedq_branch_rule"]["inferred_branches"] = []
    merged = graph.merge_nodes("zedq_branch_rule", "other", "zedq_branch_rule", "merged")
    assert not str(merged).startswith("Error:"), merged
    assert graph.G.nodes["zedq_branch_rule"].get("inferred_branches") in (None, [])
    graph.G.nodes["zedq_branch_rule"]["inferred_branches"] = [{"branch": "a and b", "why": "not in the formula"}]
    flags = graph.validate_graph()
    stale = [row for row in flags if "inferred_branch" in str(row.get("issue") or "") or "a and b" in str(row.get("issue"))]
    from graph_building.kb_checks import inferred_branch_flags

    assert inferred_branch_flags(graph)


def _window_rule(graph: GraphBuilder, name: str) -> None:
    _patients(graph)
    created = graph.define_rule_node(
        name, "a or b", "within 48 hours", [BUILTIN_SOURCE_ID], Name="Window rule"
    )
    assert "defined successfully" in str(created), created
    graph.define_patient_node(
        "hours_note", "bool", "48 hours elsewhere", [BUILTIN_SOURCE_ID], Name="Elsewhere"
    )


def _window_hints(tmp_path: Path, graph: GraphBuilder) -> list[dict]:
    tools, _module = _tools(tmp_path, graph)
    payload = json.loads(tools["audit_hints"].invoke({}))
    return [row for row in payload["hints"] if row.get("check") == "criteria_windows"]


def test_criteria_window_hint_when_no_parent_states_it(tmp_path: Path):
    graph = _builder()
    _window_rule(graph, "window_rule")
    hints = _window_hints(tmp_path, graph)
    assert any(row.get("item") == "window_rule" for row in hints)
    discard_run_state(tmp_path)


def test_criteria_window_hint_is_silent_when_a_non_patient_parent_states_it(tmp_path: Path):
    graph = _builder()
    _window_rule(graph, "window_rule")
    graph.G.add_node(
        "zedq_ecg_window",
        type="ECG",
        description="The change is present for 48 hours.",
        formula="",
    )
    graph.G.add_edge("zedq_ecg_window", "window_rule", relationship="triggers")
    hints = _window_hints(tmp_path, graph)
    assert not any(row.get("item") == "window_rule" for row in hints)
    discard_run_state(tmp_path)


def test_number_provenance_uses_live_spans_and_resolve_is_one_batch(tmp_path: Path):
    graph = _builder()
    graph.G.add_node(
        "hours_48",
        type="Patient",
        datatype="number",
        description="within 48 hours",
        formula="",
        sources=[SECTION],
        Name="Hours",
    )
    history = NodeHistoryLog(tmp_path, agent_name="V8")
    history.bind_sections(_lookup)
    quote = {
        "text": "48 hours",
        "source_id": "book",
        "source_version": "v9",
        "section_id": SECTION,
        "section": "Window",
        "start": SECTION_TEXT.index("48"),
        "end": SECTION_TEXT.index("48") + len("48 hours"),
        "span_kind": "verbatim",
    }
    history.record_entry(
        {
            "type": "citation_added",
            "tool": "add_citation",
            "node": "hours_48",
            "quotes": [quote],
            "source_versions": [{"source_id": "book", "version": "v9"}],
        },
        [
            {
                "op": "edited",
                "target": "node",
                "node": "hours_48",
                "tool": "add_citation",
                "thoughts": "Cite the 48 hour window.",
                "quotes": [quote],
                "sources": [SECTION],
            }
        ],
    )
    RunState.for_run(tmp_path).enable_store(AUDIT_FLAGS_STORE)
    RunState.for_run(tmp_path).attach_graph(graph)
    tools, _module = _tools(tmp_path, graph)
    listed = json.loads(tools["validate_graph"].invoke({}))
    numbers = [row for row in listed["flags"] if row.get("check") == "number_provenance"]
    assert numbers == []
    graph.G.nodes["hours_48"]["description"] = "within 99 hours"
    listed = json.loads(tools["validate_graph"].invoke({}))
    numbers = [row for row in listed["flags"] if row.get("check") == "number_provenance"]
    assert len(numbers) == 1
    assert numbers[0]["issue"] == "99 hours_48"
    fid = numbers[0]["flag_id"]
    assert fid == flag_id("number_provenance", "hours_48", "99 hours_48")
    hints = json.loads(tools["audit_hints"].invoke({}))
    assert all(item["check"] != "number_provenance" for item in hints["hints"])
    saved = tools["save_graph"].invoke({})
    assert saved.startswith("Error:")
    assert fid in saved
    assert "After 2 refusals" in saved
    still = tools["save_graph"].invoke({})
    assert still.startswith("Error:")
    proceeded = tools["save_graph"].invoke({})
    assert proceeded.startswith("Final graph saved")
    payload = get_run_state(tmp_path).stores[AUDIT_FLAGS_STORE]
    from graph_building.run_state import thaw

    assert thaw(payload)["status"] == "completed_with_open_flags"
    graph.G.nodes["hours_48"]["description"] = "within 48 hours"
    batch = resolve_flags(
        graph,
        tmp_path,
        [
            {"flag_id": fid, "outcome": "fixed", "reason": "The description now quotes 48."},
            {"flag_id": "fl-missing", "outcome": "false_flag", "reason": ""},
        ],
    )
    assert batch["results"][0]["ok"] is True
    assert batch["results"][1]["ok"] is False
    discard_run_state(tmp_path)


def test_audit_worker_reviews_through_the_shared_pool(tmp_path: Path):
    graph = _builder()
    _patients(graph)
    graph.define_rule_node("reviewed", "a or b or c", "Reviewed", [BUILTIN_SOURCE_ID], Name="Reviewed")
    graph.G.nodes["reviewed"]["inferred_branches"] = [
        {"branch": "b or c", "why": "The quote states the middle pair separately."}
    ]
    state = RunState.for_run(tmp_path)
    state.enable_store(AUDIT_FLAGS_STORE)
    state.attach_graph(graph)
    with state.write("ledger") as tx:
        def _done(payload):
            payload["sections"] = {SECTION: {"status": "done"}}
            return payload
        tx.mutate(LEDGER_STORE, _done)
    catalog = SourceCatalog(documents_root=tmp_path, files=[])
    pool = WorkerPool.from_config({"worker_pool": {"start_width": 1, "max_width": 2}})
    assert pool is not None

    def worker_runner(**kwargs):
        tools = {item.name: item for item in kwargs["tools"]}
        topic = tools["find_sections"].invoke({"query": "window", "match": "topic"})
        assert "term" in topic and "exact" in topic
        whole = tools["get_sections"].invoke({"file": "book", "sections": True})
        assert isinstance(whole, str)
        from graph_building.cost import RunCostCallback

        RunCostCallback(tmp_path, "fake").on_llm_end(
            {"token_usage": {"prompt_tokens": 3, "completion_tokens": 1}}
        )
        kept = tools["submit_verdict"].invoke(
            {
                "branch_index": 0,
                "verdict": "rewrite",
                "reason": "The quote states this pair.",
                "proposed_branch": "b or c",
                "quotes": [{"text": "QUOTEBODYTOKEN", "section_id": SECTION}],
            }
        )
        assert not str(kept).startswith("Error:"), kept
        finalized = tools["finalize"].invoke({})
        assert finalized == "Finalized."
        return finalized

    try:
        answer = review_inferences(
            graph,
            tmp_path,
            lookup=_lookup,
            documents=[{"section_id": SECTION, "text": SECTION_TEXT, "file": "book"}],
            catalog=catalog,
            worker_runner=worker_runner,
            worker_pool=pool,
            system_prompt="Review the branch.",
        )
        assert answer.startswith("Reviewed 1")
        events = load_worker_events(tmp_path)
        audit_events = [row for row in events if row.get("role") == "audit_worker"]
        assert audit_events
        assert all("section_id" not in row for row in audit_events)
        assert any(
            row.get("event") == "queued" and row.get("role") == "audit_worker" and row.get("rule_id") == "reviewed"
            for row in audit_events
        )
        assert any(row.get("event") == "started" and row.get("rule_id") == "reviewed" for row in audit_events)
        threads = list((tmp_path / "workers").glob("*/thread.json"))
        assert len(threads) == 1
        review = graph.G.nodes["reviewed"]["review"]
        assert review["verdict"] == "rewrite"
        assert review["worker_id"].startswith("worker-")
        history = NodeHistoryLog(tmp_path, agent_name="V8")
        reviewed = [row for row in history.entries() if row.get("type") == "inference_reviewed"]
        assert len(reviewed) == 1
        from graph_building.run_state import thaw

        flags = thaw(state.stores[AUDIT_FLAGS_STORE])["rows"]
        open_review = [
            row for row in flags.values() if row.get("check") == "inference_review" and not row.get("outcome")
        ]
        assert open_review
        tool_rows = [row for row in events if row.get("event") == "tool"]
        whole_file = [
            row
            for row in tool_rows
            if row.get("tool") == "get_sections" and (row.get("arguments") or {}).get("sections") is True
        ]
        assert whole_file
        assert all(row.get("role") == "audit_worker" and "section_id" not in row for row in tool_rows)
        assert any(row.get("tool") == "submit_verdict" and row.get("parent_call_id") for row in tool_rows)
        from run_records.workers_log import fold_worker_events

        folded = [row for row in fold_worker_events(events) if row.get("role") == "audit_worker"]
        assert folded
        assert all(not str(row.get("section_id") or "").strip() for row in folded)
        costs = builder_cost_rows(tmp_path)
        assert any(row.get("role") == "audit_worker" for row in costs)
        from graph_building.kb_checks import resolve_flags

        closed = resolve_flags(
            graph,
            tmp_path,
            [{"flag_id": open_review[0]["flag_id"], "outcome": "overruled", "reason": "The lead kept the formula."}],
        )
        assert closed["results"][0]["ok"] is True
        grouping = resolve_flags(
            graph,
            tmp_path,
            [{"flag_id": "fl-not-a-review", "outcome": "overruled", "reason": "no", "check": "formula_grouping"}],
        )
        assert grouping["results"][0]["ok"] is False
        ledger = thaw(state.stores[LEDGER_STORE])["sections"][SECTION]["status"]
        assert ledger == "done"
        again = review_inferences(
            graph,
            tmp_path,
            lookup=_lookup,
            documents=[{"section_id": SECTION, "text": SECTION_TEXT}],
            catalog=catalog,
            worker_runner=worker_runner,
            worker_pool=pool,
        )
        assert again == "No unreviewed inferred branches."
    finally:
        pool.shutdown(wait=True)
        discard_run_state(tmp_path)


def _patch_runner(monkeypatch):
    class _FakeLLM:
        callbacks = []
        default_headers = {}

    monkeypatch.setattr("graph_building.load_agents.chat_openai", lambda *args, **kwargs: _FakeLLM())
    monkeypatch.setattr(
        "graph_building.runner._model_info_from_env",
        lambda: {"model_name": "fake", "api_base": ""},
    )


def _script(runner: AgentRunner, body):
    def run(*args, **kwargs):
        return body(runner)

    runner.agent_module.run = run
    # These runs script the audit, not the sections; section closure has its own tests.
    runner.agent_module.open_sections = lambda run_path: []


def test_runner_records_audit_without_a_new_run_status(tmp_path: Path, monkeypatch):
    _patch_runner(monkeypatch)
    runner = AgentRunner(agent_name="V8", run_name=tmp_path)

    def clean(active: AgentRunner):
        state = RunState.for_run(active.loader.run_path)
        state.enable_store(AUDIT_FLAGS_STORE)
        graph = _builder()
        state.attach_graph(graph)
        active.loader.KG_builder = graph
        return {"summary": "clean"}

    _script(runner, clean)
    result = runner.run(documents=[], stream=False)
    assert result["summary"] == "clean"
    manifest = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["extra"]["audit"]["status"] == "complete"
    assert manifest["extra"]["audit"]["open_count"] == 0
    execution = read_execution_rows(tmp_path)
    outline = history_outline(execution)
    window = history_window(execution, 0, 0, 20)
    blob = json.dumps({"outline": outline, "window": window}, default=str)
    assert "Audit: 0 open flags" in blob
    assert any(
        row.get("kind") == "complete" and row.get("name") == "audit" for row in execution
    )
    record = read_run(tmp_path)
    assert record is not None
    assert record.status == "completed"
    assert record.audit["status"] == "complete"
    discard_run_state(tmp_path)


def test_runner_stop_and_crash_keep_audit_best_effort(tmp_path: Path, monkeypatch):
    _patch_runner(monkeypatch)
    stopped = AgentRunner(agent_name="V8", run_name=tmp_path)

    def stop_run(active: AgentRunner):
        state = RunState.for_run(active.loader.run_path)
        state.enable_store(AUDIT_FLAGS_STORE)
        state.attach_graph(_builder())
        raise RunStopped("stop")

    _script(stopped, stop_run)
    result = stopped.run(documents=[], stream=False)
    assert result["stopped"] is True
    manifest = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "stopped"
    assert manifest["extra"]["stopped"] is True
    assert manifest["extra"]["audit"]["status"] == "stopped"
    discard_run_state(tmp_path)

    crashed_dir = tmp_path / "crashed"
    crashed = AgentRunner(agent_name="V8", run_name=crashed_dir)

    def crash(active: AgentRunner):
        state = RunState.for_run(active.loader.run_path)
        state.enable_store(AUDIT_FLAGS_STORE)
        state.attach_graph(_builder())
        raise RuntimeError("boom")

    _script(crashed, crash)
    with pytest.raises(RuntimeError, match="boom"):
        crashed.run(documents=[], stream=False)
    failed = json.loads((crashed_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert failed["status"] == "failed"
    assert failed["extra"]["audit"]["status"] == "failed"
    discard_run_state(crashed_dir)

    masked = tmp_path / "masked"
    masking = AgentRunner(agent_name="V8", run_name=masked)

    def stop_again(active: AgentRunner):
        raise RunStopped("stop")

    _script(masking, stop_again)

    def explode(*args, **kwargs):
        raise RuntimeError("hook failed")

    masking.agent_module.audit_summary = explode
    # The store is not enabled, so the runner skips the hook. Enable it and still swallow.
    RunState.for_run(masked).enable_store(AUDIT_FLAGS_STORE)
    result = masking.run(documents=[], stream=False)
    assert result["stopped"] is True
    masked_manifest = json.loads((masked / "run_manifest.json").read_text(encoding="utf-8"))
    assert masked_manifest["extra"]["stopped"] is True
    assert "audit" not in masked_manifest["extra"]
    discard_run_state(masked)


def test_v7_run_has_no_audit_field(tmp_path: Path, monkeypatch):
    _patch_runner(monkeypatch)
    runner = AgentRunner(agent_name="V7", run_name=tmp_path)
    runner.agent_module.run = lambda *args, **kwargs: {"summary": "v7"}
    runner.run(documents=[], stream=False)
    manifest = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert "audit" not in manifest.get("extra", {})
    assert list((tmp_path / "state").glob("audit_flags.v*.json")) == []
    record = read_run(tmp_path)
    assert record.audit is None
    discard_run_state(tmp_path)


def test_runner_open_flags_stay_inside_extra_audit(tmp_path: Path, monkeypatch):
    _patch_runner(monkeypatch)
    runner = AgentRunner(agent_name="V8", run_name=tmp_path)

    def leave_one_open(active: AgentRunner):
        state = RunState.for_run(active.loader.run_path)
        state.enable_store(AUDIT_FLAGS_STORE)
        graph = active.loader.KG_builder
        graph.set_persist_quotes(False)
        graph.set_formula_policy("v11")
        graph.set_patient_datatypes(("bool", "number", "enum"))
        graph.set_kb_checks(["formula_grouping", "number_provenance", "inferred_branch_stale"])
        with state.write("test setup") as tx:
            tx.touch_graph()  # an unfrozen draft; builder.G is that draft for this thread
            for name in ("zedq_a", "zedq_b", "zedq_c"):
                made = graph.define_patient_node(name, "bool", name, [BUILTIN_SOURCE_ID], Name=name)
                assert "defined successfully" in str(made), made
            created = graph.define_rule_node(
                "zedq_bare", "zedq_a or zedq_b", "Bare", [BUILTIN_SOURCE_ID], Name="Bare"
            )
            assert "defined successfully" in str(created), created
            graph.G.nodes["zedq_bare"]["formula"] = "zedq_a and zedq_b or zedq_c"
            graph.G.nodes["zedq_bare"]["sources"] = [SECTION]
        return {"summary": "left open"}

    _script(runner, leave_one_open)
    runner.run(documents=[], stream=False)
    manifest = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["extra"]["audit"]["status"] == "completed_with_open_flags"
    assert manifest["extra"]["audit"]["open_count"] == 1
    execution = read_execution_rows(tmp_path)
    assert "Audit: 1 open flags" in json.dumps(history_window(execution, 0, 0, 20), default=str)
    discard_run_state(tmp_path)


def test_runner_crash_still_raises_when_the_audit_hook_fails(tmp_path: Path, monkeypatch):
    _patch_runner(monkeypatch)
    runner = AgentRunner(agent_name="V8", run_name=tmp_path)

    def crash(active: AgentRunner):
        state = RunState.for_run(active.loader.run_path)
        state.enable_store(AUDIT_FLAGS_STORE)
        state.attach_graph(_builder())
        raise RuntimeError("boom")

    _script(runner, crash)

    def explode(*_args, **_kwargs):
        raise RuntimeError("hook failed")

    runner.agent_module.audit_summary = explode
    with pytest.raises(RuntimeError, match="boom"):
        runner.run(documents=[], stream=False)
    failed = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert failed["status"] == "failed"
    assert "audit" not in failed.get("extra", {})
    discard_run_state(tmp_path)


def test_v8_fork_resets_the_gate_and_continue_keeps_it(tmp_path: Path, monkeypatch):
    _patch_runner(monkeypatch)
    monkeypatch.setattr("graph_building.continuation.RUN_DIR", tmp_path)
    parent = tmp_path / "parent"
    state = RunState.for_run(parent)
    state.enable_store(AUDIT_FLAGS_STORE)
    graph = _builder()
    state.attach_graph(graph)

    def _seed(body):
        body["refusals"] = 2
        body["status"] = "completed_with_open_flags"
        body["rows"] = {
            "fl-kept": {
                "flag_id": "fl-kept",
                "check": "number_provenance",
                "outcome": "false_flag",
                "reason": "The number is the cited one.",
            }
        }
        return body

    with state.write("seed") as tx:
        tx.mutate(AUDIT_FLAGS_STORE, _seed)
    state.persist()

    child = tmp_path / "child"
    AgentRunner(agent_name="V8", fork_from=str(parent), run_name=child)
    from graph_building.run_state import thaw

    forked = get_run_state(child)
    forked.enable_store(AUDIT_FLAGS_STORE)
    payload = thaw(forked.stores[AUDIT_FLAGS_STORE])
    assert payload["refusals"] == 0
    assert payload["status"] == ""
    assert payload["rows"]["fl-kept"]["outcome"] == "false_flag"

    continued_dir = tmp_path / "continued"
    AgentRunner(agent_name="V8", continue_from=str(parent), run_name=continued_dir)
    continued = get_run_state(continued_dir)
    continued.enable_store(AUDIT_FLAGS_STORE)
    kept = thaw(continued.stores[AUDIT_FLAGS_STORE])
    assert kept["refusals"] == 2
    assert kept["rows"]["fl-kept"]["outcome"] == "false_flag"
    child_graph = _builder()
    _patients(child_graph)
    child_graph.define_rule_node("bare", "a or b", "Bare", [BUILTIN_SOURCE_ID], Name="Bare")
    child_graph.G.nodes["bare"]["formula"] = "a and b or c"
    child_graph.G.nodes["bare"]["sources"] = [SECTION]
    assert save_with_gate(child_graph, child, limit=2).startswith("Error:")
    discard_run_state(parent)
    discard_run_state(child)
    discard_run_state(continued_dir)


def test_flag_id_is_stable_when_closest_matches_change(tmp_path: Path):
    from graph_building.kb_checks import annotate_flags

    graph = _builder()
    _patients(graph)
    created = graph.define_rule_node("bare", "a or b", "Bare", [BUILTIN_SOURCE_ID], Name="Bare")
    assert "defined successfully" in str(created), created
    graph.G.nodes["bare"]["formula"] = "missing_var"
    graph.G.nodes["bare"]["sources"] = [SECTION]
    before = [
        row
        for row in annotate_flags(list(graph.validate_graph()))
        if "missing_var" in str(row.get("issue") or "")
    ]
    assert before
    graph.define_patient_node(
        "missing_variable", "bool", "Closer name", [BUILTIN_SOURCE_ID], Name="Closer"
    )
    after = [
        row
        for row in annotate_flags(list(graph.validate_graph()))
        if "missing_var" in str(row.get("issue") or "")
    ]
    assert after[0]["flag_id"] == before[0]["flag_id"]
    assert after[0]["issue"] != before[0]["issue"]
    refused = resolve_flags(
        graph,
        tmp_path,
        [{"flag_id": before[0]["flag_id"], "outcome": "overruled", "reason": "not a review"}],
    )
    assert refused["results"][0]["ok"] is False


def test_save_gate_text_uses_the_configured_limit(tmp_path: Path):
    graph = _builder()
    _patients(graph)
    created = graph.define_rule_node("bare", "a or b", "Bare", [BUILTIN_SOURCE_ID], Name="Bare")
    assert not str(created).startswith("Error:"), created
    graph.G.nodes["bare"]["formula"] = "a and b or c"
    graph.G.nodes["bare"]["sources"] = [SECTION]
    state = RunState.for_run(tmp_path)
    state.enable_store(AUDIT_FLAGS_STORE)
    state.attach_graph(graph)
    text = save_with_gate(graph, tmp_path, limit=2)
    assert "After 2 refusals" in text
    assert "resolve_flags" in text
    loaded = yaml.safe_load((V8 / "config.yaml").read_text(encoding="utf-8"))
    assert loaded["save_gate_refusals"] == 2
    digest = hashlib.sha1(b"formula_grouping\x00bare\x00" + b"x").hexdigest()[:10]
    assert not digest.startswith("The closest")
    issue = "Variable 'nope' in formula does not correspond to any existing node. The closest matches are: ['a']"
    assert flag_id("hygiene", "bare", issue) == flag_id(
        "hygiene",
        "bare",
        "Variable 'nope' in formula does not correspond to any existing node.",
    )
    discard_run_state(tmp_path)


def test_troponin_script_prints_audit_and_detects_a_byte_change(tmp_path: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "check_kb_troponin",
        Path(__file__).resolve().parents[2] / "scripts" / "check_kb_troponin.py",
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    graph = _builder()
    _patients(graph)
    graph.define_rule_node(
        "type_4a_mi",
        "(a and b) or c",
        "Autopsy thrombus stands alone.",
        [BUILTIN_SOURCE_ID],
        Name="Type 4a",
    )
    graph.G.nodes["type_4a_mi"]["formula"] = "(a and b) or autopsy_thrombus or within_48_hours"
    graph.define_patient_node(
        "within_48_hours", "number", "within 48 hours", [BUILTIN_SOURCE_ID], Name="48 hours"
    )
    graph.define_rule_node(
        "reinfarction",
        "a or b or c",
        "Reinfarction.",
        [BUILTIN_SOURCE_ID],
        Name="Reinfarction",
    )
    graph.G.nodes["reinfarction"]["inferred_branches"] = [
        {"branch": "b or c", "why": "Unstated arm."}
    ]
    graph.G.nodes["reinfarction"]["review"] = {
        "verdict": "overruled",
        "reason": "The lead kept the stated formula.",
        "worker_id": "worker-001",
    }
    graph.define_rule_node(
        "stable_or_falling_one", "a or b", "20 percent", [BUILTIN_SOURCE_ID], Name="Stable one"
    )
    graph.define_rule_node(
        "stable_or_falling_two", "a or c", "20 percent", [BUILTIN_SOURCE_ID], Name="Stable two"
    )
    graph.G.nodes["stable_or_falling_one"]["formula"] = "a > 20"
    graph.G.nodes["stable_or_falling_two"]["formula"] = "b > 20"
    state = RunState.for_run(tmp_path)
    state.attach_graph(graph)
    state.persist()
    graph.save_graph(tmp_path / "Graph.graphml")
    # The evaluation compares the root file with the persisted graph store.
    stores = list((tmp_path / "state").glob("Graph.v*.graphml"))
    assert stores, sorted(p.name for p in (tmp_path / "state").glob("*"))
    store = stores[-1]
    store.write_bytes((tmp_path / "Graph.graphml").read_bytes())
    from graph_building.run_state import Persister, _sha256

    persister = Persister(tmp_path)
    _version, _stores, manifest = persister.load_latest()
    data = store.read_bytes()
    manifest["files"]["graph"]["sha256"] = _sha256(data)
    manifest["files"]["graph"]["bytes"] = len(data)
    from ecgpipeline.atomic_io import replace_text

    manifests = sorted((tmp_path / "state").glob("manifest.v*.json"))
    replace_text(manifests[-1], json.dumps(manifest))
    (tmp_path / "run_manifest.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "extra": {"audit": {"status": "complete", "open_count": 0, "open_by_check": {}}},
            }
        ),
        encoding="utf-8",
    )
    report = module.evaluate(tmp_path)
    assert report["audit"]["status"] == "complete"
    assert report["problems"] == [], report["problems"]
    assert report["graph_check"] is None
    original = (tmp_path / "Graph.graphml").read_bytes()
    (tmp_path / "Graph.graphml").write_bytes(original + b" ")
    changed = module.manifest_graph_check(tmp_path)
    assert changed
    (tmp_path / "Graph.graphml").write_bytes(original)


def test_grouping_brackets_are_frames_and_every_write_site_refuses():
    assert formula_grouping_error('kind == "x or y" and a') is None
    assert formula_grouping_error("brand_or_x and a") is None
    assert formula_grouping_error("(a and b) or [c and d]") is None
    assert formula_grouping_error("any([a and b or c])") is not None
    graph = _builder()
    _patients(graph)
    refused = graph.define_patient_node(
        "p_mixed", "bool", "P", [BUILTIN_SOURCE_ID], Name="P", formula="a and b or c"
    )
    assert "formula_grouping" in str(refused), refused
    refused = graph.define_ecg_node(
        "e_mixed", float, "a and b or c", "E", [BUILTIN_SOURCE_ID], Name="E"
    )
    assert "formula_grouping" in str(refused), refused
    refused = graph.define_rule_node("r_mixed", "a and b or c", "R", [BUILTIN_SOURCE_ID], Name="R")
    assert "formula_grouping" in str(refused), refused


def test_replaced_quote_no_longer_backs_a_number(tmp_path: Path):
    """A number survives only in a quote the next write replaced, so validate flags it."""
    body = "The first window is 99 hours. The revised window is 48 hours."
    section_id = "book/v9/9"

    def lookup(section_id_arg: str):
        if section_id_arg == section_id:
            return {
                "text": body,
                "section_id": section_id_arg,
                "source_id": "book",
                "source_version": "v9",
            }
        return None

    def span(text: str) -> dict[str, object]:
        start = body.index(text)
        return {
            "text": text,
            "source_id": "book",
            "source_version": "v9",
            "section_id": section_id,
            "section": "Window",
            "start": start,
            "end": start + len(text),
            "span_kind": "verbatim",
        }

    graph = _builder()
    graph.G.add_node(
        "hours_99",
        type="Patient",
        datatype="number",
        description="within 99 hours",
        formula="",
        sources=[section_id],
        Name="Hours",
    )
    history = NodeHistoryLog(tmp_path, agent_name="V8")
    history.bind_sections(lookup)

    def cite(text: str, thoughts: str) -> None:
        quote = span(text)
        history.record_entry(
            {
                "type": "citation_added",
                "tool": "rewrite_node",
                "node": "hours_99",
                "quotes": [quote],
                "source_versions": [{"source_id": "book", "version": "v9"}],
            },
            [
                {
                    "op": "edited",
                    "target": "node",
                    "node": "hours_99",
                    "tool": "rewrite_node",
                    "thoughts": thoughts,
                    "quotes": [quote],
                    "sources": [section_id],
                }
            ],
        )

    cite("99 hours", "Cite the current 99 hour window.")
    RunState.for_run(tmp_path).enable_store(AUDIT_FLAGS_STORE)
    RunState.for_run(tmp_path).attach_graph(graph)
    tools, _module = _tools(tmp_path, graph)
    listed = tools["validate_graph"].invoke({})
    if listed.startswith("OK"):
        current = []
    else:
        current = [
            row
            for row in json.loads(listed)["flags"]
            if row.get("check") == "number_provenance"
        ]
    assert current == []
    cite("48 hours", "Replace the quote with the revised 48 hour window.")
    listed = tools["validate_graph"].invoke({})
    flags = [
        row
        for row in json.loads(listed)["flags"]
        if row.get("check") == "number_provenance" and row.get("item") == "hours_99"
    ]
    assert len(flags) == 1
    assert flags[0]["issue"] == "99 hours_99"
    discard_run_state(tmp_path)


def test_p07_pre_rewrite_quote_does_not_count():
    """AC1(c) bullet 2: a number only in a pre-rewrite quote is flagged.

    Ported from Mike's p07 probe. The latest node event replaces the quote set,
    so the created quote no longer backs the description number.
    """
    graph = _builder()
    graph.G.add_node(
        "n1",
        type="Patient",
        datatype="number",
        description="within 99 hours",
        formula="",
        sources=[SECTION],
        Name="N",
    )

    def quote(text: str) -> list[dict[str, str]]:
        return [{"text": text, "section_id": SECTION}]

    events = [
        {"op": "created", "target": "node", "node": "n1", "quotes": quote("99 hours"), "event_id": "e1"},
        {
            "op": "edited",
            "target": "node",
            "node": "n1",
            "quotes": quote("48 hours"),
            "event_id": "e2",
            "tool": "rewrite_node",
        },
    ]
    flags, _hints = number_provenance_flags(graph, events, [])
    assert [row["issue"] for row in flags] == ["99 n1"]


def test_number_provenance_filters_and_builtin_hints():
    from graph_building.kb_checks import number_provenance_flags

    graph = _builder()
    graph.G.add_node(
        "n1",
        type="Patient",
        datatype="number",
        description="within 99 hours",
        formula="",
        sources=[SECTION],
        Name="N",
    )

    def quote(text, section=SECTION):
        return [{"text": text, "section_id": section}]

    flags, _hints = number_provenance_flags(
        graph,
        [
            {"op": "created", "target": "node", "node": "n1", "quotes": quote("48 hours"), "event_id": "e1"},
            {"op": "edited", "target": "edge", "node": "n1", "quotes": quote("99 hours"), "event_id": "e2"},
        ],
        [],
    )
    assert [row["issue"] for row in flags] == ["99 n1"]
    flags, _hints = number_provenance_flags(
        graph,
        [
            {"op": "created", "target": "node", "node": "n1", "quotes": quote("99 hours"), "event_id": "e1"},
            {"op": "deleted", "target": "node", "node": "n1", "quotes": [], "event_id": "e2"},
            {"op": "created", "target": "node", "node": "n1", "quotes": quote("48 hours"), "event_id": "e3"},
        ],
        [],
    )
    assert [row["issue"] for row in flags] == ["99 n1"]
    flags, _hints = number_provenance_flags(
        graph,
        [
            {
                "op": "created",
                "target": "node",
                "node": "n1",
                "quotes": quote("48 hours") + quote("99 hours", "other/v9/1"),
                "event_id": "e1",
            }
        ],
        [],
    )
    assert [row["issue"] for row in flags] == ["99 n1"]
    bare = _builder()
    bare.G.add_node(
        "bare_num",
        type="Patient",
        datatype="number",
        description="within 99 hours",
        formula="",
        sources=[SECTION],
        Name="Bare",
    )
    flags, hints = number_provenance_flags(bare, [], [])
    assert flags == []
    assert [row["check"] for row in hints if row["item"] == "bare_num"] == ["no_quote_spans"]
    fresh = _builder()
    fresh.initiate_graph()
    _flags, fresh_hints = number_provenance_flags(fresh, [], [])
    assert fresh_hints == []


def test_gate_tracks_only_high_flags_and_persists_the_counter(tmp_path: Path):
    graph = _builder()
    graph.define_diagnosis_node("dx_only", "A diagnosis.", [BUILTIN_SOURCE_ID], Name="Dx")
    graph.G.nodes["dx_only"]["sources"] = [SECTION]
    state = RunState.for_run(tmp_path)
    state.enable_store(AUDIT_FLAGS_STORE)
    state.attach_graph(graph)
    try:
        from graph_building.kb_checks import collect_check_rows
        from graph_building.run_state import thaw

        rows, _hints = collect_check_rows(graph, tmp_path)
        assert rows
        assert save_with_gate(graph, tmp_path, limit=2).startswith("Final graph saved")
    finally:
        discard_run_state(tmp_path)
    graph = _builder()
    _patients(graph)
    graph.define_rule_node("bare", "a or b", "Bare", [BUILTIN_SOURCE_ID], Name="Bare")
    graph.G.nodes["bare"]["formula"] = "a and b or c"
    graph.G.nodes["bare"]["sources"] = [SECTION]
    state = RunState.for_run(tmp_path)
    state.enable_store(AUDIT_FLAGS_STORE)
    state.attach_graph(graph)
    try:
        from graph_building.kb_checks import collect_check_rows
        from graph_building.run_state import thaw

        rows, _hints = collect_check_rows(graph, tmp_path)
        grouping = [row for row in rows if row["check"] == "formula_grouping"]
        assert grouping
        fid = grouping[0]["flag_id"]
        empty = resolve_flags(graph, tmp_path, [{"flag_id": fid, "outcome": "fixed", "reason": ""}])
        assert empty["results"][0]["ok"] is False
        still = resolve_flags(graph, tmp_path, [{"flag_id": fid, "outcome": "fixed", "reason": "grouped"}])
        assert still["results"][0]["ok"] is False
        unknown = resolve_flags(
            graph, tmp_path, [{"flag_id": "fl-missing", "outcome": "fixed", "reason": "gone"}]
        )
        assert unknown["results"][0]["ok"] is False
        assert unknown["results"][0]["error"] == "unknown flag"
        assert save_with_gate(graph, tmp_path, limit=2).startswith("Error:")
        discard_run_state(tmp_path)
        again = RunState.for_run(tmp_path)
        again.enable_store(AUDIT_FLAGS_STORE)
        assert thaw(again.stores[AUDIT_FLAGS_STORE])["refusals"] == 1
        graph.G.nodes["bare"]["formula"] = "(a and b) or c"
        assert resolve_flags(
            graph, tmp_path, [{"flag_id": fid, "outcome": "fixed", "reason": "grouped"}]
        )["results"][0]["ok"]
        graph.G.nodes["bare"]["formula"] = "a and b or c"
        assert save_with_gate(graph, tmp_path, limit=2).startswith("Error:")
    finally:
        discard_run_state(tmp_path)


def test_save_gate_limit_is_read_from_v8_config():
    module = _load_agent_module("V8", V8)
    config = V8 / "config.yaml"
    original = config.read_text(encoding="utf-8")
    config.write_text(original.replace("save_gate_refusals: 2", "save_gate_refusals: 3"), encoding="utf-8")
    try:
        assert module._save_gate_limit() == 3
    finally:
        config.write_text(original, encoding="utf-8")


def test_open_flags_are_on_the_run_list_and_status(tmp_path: Path, monkeypatch):
    from app import builder_service

    monkeypatch.setattr(builder_service, "RUNS_DIR", tmp_path)
    run = tmp_path / "run-a"
    run.mkdir()
    (run / "run_manifest.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "agent_name": "V8",
                "extra": {"audit": {"open_count": 4, "status": "completed_with_open_flags"}},
            }
        ),
        encoding="utf-8",
    )
    listed = builder_service.list_builder_runs()["runs"]
    assert listed[0]["open_flags"] == 4
    detail = builder_service.builder_run_status("run-a")
    assert detail["open_flags"] == 4


def test_audit_worker_is_a_subagent_role():
    from run_records.workers_log import SUBAGENT_ROLES

    assert "audit_worker" in SUBAGENT_ROLES


def test_audit_task_message_and_tool_list_are_exact():
    from graph_building.audit_worker import _prepare_audit

    def lookup(sid):
        if sid == SECTION:
            return {"text": "SECTIONBODYTOKEN", "section_id": sid}
        return None

    shown = "a or b"
    prepared = _prepare_audit(
        {
            "rule_id": "r1",
            "name": "Rule Name",
            "description": "Rule description",
            "branch_index": 0,
            "branch": "b",
            "why": "w",
            "formula": shown,
            "known_section_ids": [SECTION],
            "lookup": lookup,
            "documents": [],
            "catalog": None,
            "holder": {},
        }
    )
    assert prepared["message"] == (
        "Review inferred branch 0 of rule r1.\n"
        "Name: Rule Name\n"
        "Description: Rule description\n"
        "Formula: a or b\n"
        "Inferred branch: b\n"
        "Why the lead inferred it: w\n"
        "\n"
        f"Cited section {SECTION}:\n"
        "SECTIONBODYTOKEN\n"
        "\n"
        "Use find_sections with term or exact, and get_sections. submit_verdict, then finalize."
    )
    assert [item.name for item in prepared["tools"]] == [
        "find_sections",
        "get_sections",
        "submit_verdict",
        "finalize",
    ]


def test_two_rules_commit_one_history_entry_or_nothing(tmp_path: Path, monkeypatch):
    graph = _builder()
    _patients(graph)
    for rule_id, formula in (("rule_a", "a or b"), ("rule_b", "a or c")):
        graph.define_rule_node(rule_id, formula, f"{rule_id} desc", [BUILTIN_SOURCE_ID], Name=rule_id)
        graph.G.nodes[rule_id]["sources"] = [SECTION]
        graph.G.nodes[rule_id]["inferred_branches"] = [{"branch": formula.split()[-1], "why": "quoted"}]
    state = RunState.for_run(tmp_path)
    state.enable_store(AUDIT_FLAGS_STORE)
    state.attach_graph(graph)
    writes = []
    original_write = RunState.write

    def counting(self, label="", *args, **kwargs):
        writes.append(label)
        return original_write(self, label, *args, **kwargs)

    monkeypatch.setattr(RunState, "write", counting)
    catalog = SourceCatalog(documents_root=tmp_path, files=[])

    def worker_runner(**kwargs):
        tools = {item.name: item for item in kwargs["tools"]}
        tools["submit_verdict"].invoke(
            {"branch_index": 0, "verdict": "keep", "reason": "The quote states this branch."}
        )
        tools["finalize"].invoke({})
        return "Finalized."

    answer = review_inferences(
        graph,
        tmp_path,
        lookup=_lookup,
        documents=[{"section_id": SECTION, "text": SECTION_TEXT, "file": "book"}],
        catalog=catalog,
        worker_runner=worker_runner,
    )
    assert answer == "Reviewed 2 inferred branch(es)."
    assert writes.count("inference-review") == 1
    history = NodeHistoryLog(tmp_path, agent_name="V8")
    reviewed = [row for row in history.entries() if row.get("type") == "inference_reviewed"]
    assert len(reviewed) == 1
    nodes = {str(event.get("node") or "") for event in history.events()}
    assert {"rule_a", "rule_b"} <= nodes
    from graph_building.run_state import thaw

    payload = thaw(state.stores[AUDIT_FLAGS_STORE])
    stored = payload["rows"]
    keep_rows = [row for row in stored.values() if row.get("check") == "inference_review"]
    assert len(keep_rows) == 2
    assert all(row.get("outcome") == "keep" for row in keep_rows)
    from graph_building.kb_checks import open_tracked_ids

    assert not any(row["flag_id"] in open_tracked_ids(graph, tmp_path) for row in keep_rows)

    import graph_building.audit_worker as audit_worker

    calls = {"n": 0, "armed": True}
    real = audit_worker._cited_sections

    def boom(graph_arg, rule_id):
        calls["n"] += 1
        if calls["armed"] and calls["n"] >= 4:
            raise RuntimeError("mid-review")
        return real(graph_arg, rule_id)

    monkeypatch.setattr(audit_worker, "_cited_sections", boom)
    for rule_id, formula in (("rule_c", "b or c"), ("rule_d", "c or b")):
        graph.define_rule_node(rule_id, formula, f"{rule_id} desc", [BUILTIN_SOURCE_ID], Name=rule_id)
        graph.G.nodes[rule_id]["sources"] = [SECTION]
        graph.G.nodes[rule_id]["inferred_branches"] = [{"branch": formula.split()[-1], "why": "quoted"}]
    before = len(history.entries())
    with pytest.raises(RuntimeError, match="mid-review"):
        review_inferences(
            graph,
            tmp_path,
            lookup=_lookup,
            documents=[{"section_id": SECTION, "text": SECTION_TEXT, "file": "book"}],
            catalog=catalog,
            rule_ids=["rule_c", "rule_d"],
            worker_runner=worker_runner,
        )
    assert "review" not in graph.G.nodes["rule_c"]
    assert "review" not in graph.G.nodes["rule_d"]
    assert len(NodeHistoryLog(tmp_path, agent_name="V8").entries()) == before
    rolled = thaw(state.stores[AUDIT_FLAGS_STORE])
    assert not [
        row
        for row in (rolled.get("rows") or {}).values()
        if row.get("item") in {"rule_c", "rule_d"}
    ]
    assert not [
        row
        for row in (rolled.get("reviews") or {}).values()
        if row.get("rule_id") in {"rule_c", "rule_d"}
    ]
    calls["armed"] = False
    again = review_inferences(
        graph,
        tmp_path,
        lookup=_lookup,
        documents=[{"section_id": SECTION, "text": SECTION_TEXT, "file": "book"}],
        catalog=catalog,
        rule_ids=["rule_c", "rule_d"],
        worker_runner=worker_runner,
    )
    assert again == "Reviewed 2 inferred branch(es)."
    discard_run_state(tmp_path)


def test_finished_run_stays_completed_when_the_audit_hook_raises(tmp_path: Path, monkeypatch):
    _patch_runner(monkeypatch)
    runner = AgentRunner(agent_name="V8", run_name=tmp_path)

    def clean(active: AgentRunner):
        state = RunState.for_run(active.loader.run_path)
        state.enable_store(AUDIT_FLAGS_STORE)
        graph = _builder()
        state.attach_graph(graph)
        active.loader.KG_builder = graph
        return {"summary": "clean"}

    _script(runner, clean)

    def boom(*_args, **_kwargs):
        raise RuntimeError("audit hook failed")

    monkeypatch.setattr(runner.agent_module, "audit_summary", boom)
    result = runner.run(documents=[], stream=False)
    assert result["summary"] == "clean"
    manifest = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    discard_run_state(tmp_path)


def test_default_builder_skips_grouping_and_write_sites_refuse_it(tmp_path: Path):
    plain = GraphBuilder()
    plain.set_persist_quotes(False)
    plain.set_formula_policy("v11")
    plain.set_patient_datatypes(("bool", "number", "enum"))
    assert plain.kb_checks == ()
    _patients(plain)
    accepted = plain.define_rule_node(
        "ungated", "a and b or c", "Ungated", [BUILTIN_SOURCE_ID], Name="Ungated"
    )
    assert "defined successfully" in str(accepted), accepted

    graph = _builder()
    _patients(graph)
    mixed = "a and b or c"
    tools, _module = _tools(tmp_path, graph)
    added = tools["propose_tree"].invoke(
        {
            "thoughts": "Add a rule whose formula mixes and with or.",
            "nodes": {
                "action": "add",
                "type": "Rule",
                "node_id": "added_mixed",
                "Name": "Added mixed",
                "description": "Added",
                "formula": mixed,
            },
        }
    )
    assert "formula_grouping" in str(added), added
    assert "added_mixed" not in graph.G
    created = graph.define_rule_node("plain", "a or b", "Plain", [BUILTIN_SOURCE_ID], Name="Plain")
    assert "defined successfully" in str(created), created
    graph.G.nodes["plain"]["sources"] = [SECTION]
    modified = tools["propose_tree"].invoke(
        {
            "thoughts": "Change the formula without grouping it.",
            "nodes": {
                "node_id": "plain",
                "action": "modify",
                "formula": mixed,
            },
        }
    )
    assert "formula_grouping" in str(modified), modified
    typed = graph.modify_node("plain", new_formula=mixed)
    assert "formula_grouping" in str(typed), typed
    assert graph.G.nodes["plain"]["formula"] == "a or b"
    from graph_building.history_changes import perform_split_node

    graph.set_section_record_lookup(
        lambda section_id: {
            "text": SECTION_TEXT,
            "source_id": "book",
            "source_version": "v9",
            "section": "1",
        }
        if section_id == SECTION
        else None
    )
    quote = {
        "text": SECTION_TEXT,
        "source_id": "book",
        "source_version": "v9",
        "section_id": SECTION,
        "section": "1",
        "start": 0,
        "end": len(SECTION_TEXT),
    }
    via_split = perform_split_node(
        graph,
        NodeHistoryLog(tmp_path, agent_name="V8"),
        node="plain",
        field="formula",
        parts=[
            {"node_id": "split_low", "Name": "Low", "criterion": "a"},
            {"node_id": "split_high", "Name": "High", "criterion": mixed},
        ],
        quote=[quote],
    )
    assert "formula_grouping" in str(via_split), via_split
    assert "split_high" not in graph.G
    graph.G.nodes["plain"]["formula"] = mixed
    listed = json.loads(tools["validate_graph"].invoke({}))
    grouping = [row for row in listed["flags"] if row.get("check") == "formula_grouping"]
    assert grouping
    refused = resolve_flags(
        graph,
        tmp_path,
        [{"flag_id": grouping[0]["flag_id"], "outcome": "false_flag", "reason": "not a grouping outcome"}],
    )
    assert refused["results"][0]["ok"] is False
    discard_run_state(tmp_path)


def test_resolve_flags_is_one_batch_and_empty_reason_is_refused(tmp_path: Path):
    graph = _builder()
    _patients(graph)
    graph.define_rule_node("bare", "a or b", "Bare", [BUILTIN_SOURCE_ID], Name="Bare")
    graph.G.nodes["bare"]["formula"] = "a and b or c"
    graph.G.nodes["bare"]["sources"] = [SECTION]
    state = RunState.for_run(tmp_path)
    state.enable_store(AUDIT_FLAGS_STORE)
    known = "fl-knownnumber"
    with state.write("seed") as tx:
        tx.mutate(
            AUDIT_FLAGS_STORE,
            lambda body: {
                **body,
                "rows": {
                    known: {
                        "flag_id": known,
                        "check": "number_provenance",
                        "item": "bare",
                        "issue": "99 bare",
                        "severity": "high",
                    }
                },
            },
        )
    from graph_building.kb_checks import collect_check_rows

    rows, _hints = collect_check_rows(graph, tmp_path)
    grouping = [row for row in rows if row["check"] == "formula_grouping"]
    assert grouping
    fid = grouping[0]["flag_id"]
    before = {name: dict(data) for name, data in graph.G.nodes(data=True)}
    labels: list[str] = []
    real_write = state.write

    def _counting(label: str = ""):
        labels.append(label)
        return real_write(label)

    state.write = _counting  # type: ignore[method-assign]
    batch = resolve_flags(
        graph,
        tmp_path,
        [
            {"flag_id": fid, "outcome": "fixed", "reason": "grouped"},
            {"flag_id": known, "outcome": "false_flag", "reason": "The cited number is 48."},
            {"flag_id": known, "outcome": "false_flag", "reason": ""},
            {"flag_id": fid, "outcome": "overruled", "reason": "not a review"},
            {"flag_id": "fl-missing", "outcome": "fixed", "reason": "gone"},
        ],
    )
    assert labels == ["resolve-flags"]
    assert [row["ok"] for row in batch["results"]] == [False, True, False, False, False]
    assert batch["results"][2]["error"] == "reason is empty"
    assert batch["results"][4]["error"] == "unknown flag"
    assert {name: dict(data) for name, data in graph.G.nodes(data=True)} == before
    empty = resolve_flags(
        graph, tmp_path, [{"flag_id": known, "outcome": "false_flag", "reason": ""}]
    )
    assert empty["results"][0]["ok"] is False
    assert empty["results"][0]["error"] == "reason is empty"
    discard_run_state(tmp_path)


def test_audit_flags_survive_more_than_three_persists(tmp_path: Path):
    state = RunState.for_run(tmp_path)
    state.enable_store(AUDIT_FLAGS_STORE)

    def _seed(body):
        body["rows"] = {
            "fl-one": {"flag_id": "fl-one", "check": "hygiene", "outcome": "false_flag", "reason": "kept"},
            "fl-two": {"flag_id": "fl-two", "check": "number_provenance"},
        }
        return body

    with state.write("seed") as tx:
        tx.mutate(AUDIT_FLAGS_STORE, _seed)
    for index in range(4):
        with state.write(f"persist-{index}") as tx:
            tx.mutate(AUDIT_FLAGS_STORE, lambda body: body)
        state.persist()
    discard_run_state(tmp_path)
    again = RunState.for_run(tmp_path)
    again.enable_store(AUDIT_FLAGS_STORE)
    from graph_building.run_state import thaw

    rows = thaw(again.stores[AUDIT_FLAGS_STORE])["rows"]
    assert set(rows) == {"fl-one", "fl-two"}
    assert rows["fl-one"]["outcome"] == "false_flag"
    discard_run_state(tmp_path)


def test_validate_remembers_a_flag_so_a_later_fixed_is_recorded(tmp_path: Path):
    graph = _builder()
    _patients(graph)
    created = graph.define_rule_node("bare", "a or b", "Bare", [BUILTIN_SOURCE_ID], Name="Bare")
    assert "defined successfully" in str(created), created
    mixed = "a and b or c"
    graph.G.nodes["bare"]["formula"] = mixed
    graph.G.nodes["bare"]["sources"] = [SECTION]
    tools, _module = _tools(tmp_path, graph)
    listed = json.loads(tools["validate_graph"].invoke({}))
    grouping = [row for row in listed["flags"] if row.get("check") == "formula_grouping"]
    assert grouping
    fid = grouping[0]["flag_id"]
    graph.G.nodes["bare"]["formula"] = "(a and b) or c"
    recorded = resolve_flags(
        graph, tmp_path, [{"flag_id": fid, "outcome": "fixed", "reason": "grouped"}]
    )
    assert recorded["results"][0]["ok"] is True, recorded["results"][0]
    from graph_building.run_state import thaw

    stored = thaw(get_run_state(tmp_path).stores[AUDIT_FLAGS_STORE])["rows"][fid]
    assert stored["outcome"] == "fixed"
    discard_run_state(tmp_path)


def test_review_message_comes_from_the_dispatched_rule(tmp_path: Path):
    graph = _builder()
    _patients(graph)
    created = graph.define_rule_node(
        "rule_named", "a or b", "Distinct description", [BUILTIN_SOURCE_ID], Name="Alpha Rule"
    )
    assert "defined successfully" in str(created), created
    graph.G.nodes["rule_named"]["sources"] = [SECTION]
    graph.G.nodes["rule_named"]["inferred_branches"] = [{"branch": "b", "why": "quoted"}]
    state = RunState.for_run(tmp_path)
    state.enable_store(AUDIT_FLAGS_STORE)
    state.attach_graph(graph)
    seen: dict[str, str] = {}

    def worker_runner(**kwargs):
        seen["message"] = str(kwargs.get("message") or "")
        tools = {item.name: item for item in kwargs["tools"]}
        tools["submit_verdict"].invoke({"branch_index": 0, "verdict": "keep", "reason": "stated"})
        tools["finalize"].invoke({})
        return "Finalized."

    answer = review_inferences(
        graph,
        tmp_path,
        lookup=_lookup,
        documents=[{"section_id": SECTION, "text": SECTION_TEXT, "file": "book"}],
        catalog=SourceCatalog(documents_root=tmp_path, files=[]),
        worker_runner=worker_runner,
    )
    assert answer.startswith("Reviewed 1"), answer
    assert "Name: Alpha Rule\n" in seen["message"]
    assert "Description: Distinct description\n" in seen["message"]
    discard_run_state(tmp_path)


def test_a_failed_audit_worker_drops_its_verdicts(tmp_path: Path):
    graph = _builder()
    _patients(graph)
    created = graph.define_rule_node("rule_fail", "a or b", "Fails", [BUILTIN_SOURCE_ID], Name="Fails")
    assert "defined successfully" in str(created), created
    graph.G.nodes["rule_fail"]["sources"] = [SECTION]
    graph.G.nodes["rule_fail"]["inferred_branches"] = [{"branch": "b", "why": "quoted"}]
    state = RunState.for_run(tmp_path)
    state.enable_store(AUDIT_FLAGS_STORE)
    state.attach_graph(graph)

    def worker_runner(**kwargs):
        tools = {item.name: item for item in kwargs["tools"]}
        tools["submit_verdict"].invoke({"branch_index": 0, "verdict": "keep", "reason": "stated"})
        raise RuntimeError("worker failed")

    answer = review_inferences(
        graph,
        tmp_path,
        lookup=_lookup,
        documents=[{"section_id": SECTION, "text": SECTION_TEXT, "file": "book"}],
        catalog=SourceCatalog(documents_root=tmp_path, files=[]),
        worker_runner=worker_runner,
    )
    assert answer == "Reviewed 0 inferred branch(es)."
    assert "review" not in graph.G.nodes["rule_fail"]
    from graph_building.run_state import thaw

    body = thaw(state.stores[AUDIT_FLAGS_STORE])
    assert not [row for row in (body.get("rows") or {}).values() if row.get("check") == "inference_review"]
    assert not body.get("reviews")
    discard_run_state(tmp_path)
