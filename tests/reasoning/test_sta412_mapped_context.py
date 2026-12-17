"""STA-412: reasoning reads patient context only through mapping.

Scripted models only. Review picks are a real saved file. Routing is the
production function on a seeded case.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx
import pytest
from langchain_core.messages import AIMessage
from pydantic import Field, PrivateAttr

from mapping.cache import extraction_cache_key
from mapping.merge import content_item_identity, merge_worker_results, note_id_for, note_identity
from mapping.store import ExtractionStore
from mapping.tools import make_mapping_tools
from reasoning.decide import decide
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call
from reasoning.live_rerun import apply_live_rerun
from reasoning.mapped_context import (
    assign_routing,
    delivery_text,
    evaluation_visible_digest,
    install_on_case,
    render_clinician_block,
    v10_key_inputs,
)
from reasoning.read_tools import make_read_tools
from reasoning.report_render import assemble_report_document, render_code_sections
from reasoning.resolve import resolve_ref
from reasoning.run_state import (
    CASE_STORE,
    EVIDENCE_STORE,
    LEDGER_STORE,
    QUALIFIER_FACTS_STORE,
    ReasoningRunState,
    discard_reasoning_run_state,
)
from reasoning.seed import seed_reasoning_run
from reasoning.workers import worker_own_message, run_worker

DOC_CANARY = "STA412_DOC_CANARY"
QUOTE_CANARY = "STA412_QUOTE_CANARY"
ITEM_TEXT = "paced rhythm changes the reading"
WHY = "it changes which rules apply"
CLINICIAN_CANARY = "STA412_CLINICIAN_CANARY"
PATIENT = "sta412_patient"
SIGNAL = "uploaded:sta412/rec"


def _graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("wide_qrs", type="Diagnosis", Name="Wide QRS")
    graph.add_node("other_dx", type="Diagnosis", Name="Other")
    graph.add_node("not_candidate", type="Diagnosis", Name="Not a candidate")
    graph.add_node("age", type="Patient", Name="Age", subject_key="age", datatype="number")
    graph.add_node("q_paced", type="Qualifier", Name="Paced", activation="text", text="paced", targets=["age"])
    graph.add_node("q_only", type="Qualifier", Name="Only qualifier", activation="text", text="only", targets=["q_only"])
    graph.add_edge("age", "wide_qrs")
    return graph


def _note(note_id: str, text: str, links: list[str], *, quotes: list[str] | None = None) -> dict[str, Any]:
    return {
        "note_id": note_id,
        "text": text,
        "why_relevant": WHY,
        "quotes": quotes if quotes is not None else [QUOTE_CANARY],
        "spans": [{"start": 0, "end": 4}],
        "document_id": "clerking",
        "links": links,
        "subject_keys": [],
        "origin": "agent",
    }


def _bundle(notes: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "patient_id": PATIENT,
        "notes": notes,
        "documents": [
            {
                "document_id": "clerking",
                "name": "clerking",
                "link": "clerking",
                "text": f"{DOC_CANARY} {QUOTE_CANARY}",
            }
        ],
        "conflict_nodes": ["age"],
    }


def _isolate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import mapping.paths as mapping_paths

    monkeypatch.setattr(mapping_paths, "REVIEWS_DIR", tmp_path / "reviews")
    monkeypatch.setattr(mapping_paths, "CACHE_DIR", tmp_path / "extract")
    monkeypatch.setattr(mapping_paths, "RESOLUTION_CACHE_DIR", tmp_path / "resolve")
    monkeypatch.setattr(mapping_paths, "LEAD_RUNS_DIR", tmp_path / "leads")
    monkeypatch.setattr(mapping_paths, "RUNS_DIR", tmp_path / "mapping-runs")
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", tmp_path / "reasoning_runs")


def _seed(tmp_path: Path, bundle: dict[str, Any], *, agent: str = "V10") -> ReasoningRunState:
    return seed_reasoning_run(
        tmp_path / "run",
        graph=_graph(),
        beats=[],
        documents=list(bundle.get("documents") or []),
        signal_id=SIGNAL,
        graph_path="sta412/Graph.graphml",
        agent_name=agent,
        mapping_bundle=bundle,
        labels={"patient_values": {"age": 70}},
        persist=False,
    )


def _open(state: ReasoningRunState, diagnoses: list[str], *, closed: list[str] | None = None) -> None:
    with state.write("open") as tx:
        ledger = tx.current(LEDGER_STORE)
        if not isinstance(ledger, dict):
            ledger = {"rows": {}}
        rows = ledger.setdefault("rows", {})
        for name in diagnoses:
            rows[name] = {"status": "open", "evidence_ids": [], "note": ""}
        for name in closed or []:
            rows[name] = {"status": "absent", "evidence_ids": [], "note": ""}
        tx.replace(LEDGER_STORE, ledger)
    case = state.read().payload(CASE_STORE)
    assign_routing(case, _graph(), state.read().payload(LEDGER_STORE))
    with state.write("route") as tx:
        tx.replace(CASE_STORE, case)


def _human_text(batch: Any) -> str:
    chunks: list[str] = []
    for message in batch:
        if getattr(message, "type", "") == "human":
            chunks.append(str(getattr(message, "content", "") or ""))
    return "\n".join(chunks)


def _tree_sha256(rel: str) -> str:
    """Stable digest of the git-tracked files under ``rel``. A package edit fails it."""
    import hashlib
    import subprocess

    listed = subprocess.run(
        ["git", "ls-files", "--", rel],
        check=True,
        capture_output=True,
        text=True,
    )
    digest = hashlib.sha256()
    for name in listed.stdout.splitlines():
        if not name:
            continue
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(Path(name).read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _messages_text(model: ScriptedChatModel) -> str:
    chunks: list[str] = []
    for batch in model.captured_messages:
        for message in batch:
            chunks.append(str(getattr(message, "content", "") or ""))
            for call in getattr(message, "tool_calls", None) or []:
                chunks.append(json.dumps(call, default=str))
    return "\n".join(chunks)


_TOOL_FIRST = (
    "read_patient",
    "read_context_note",
    "missing_info",
    "decide",
    "return_result",
    "return_condition",
    "finish_signal_check",
    "finish_tabs",
)
_TOOL_LAST = ("ask_worker", "submit_report")


def _tool_args(name: str) -> dict[str, Any]:
    if name == "read_patient":
        return {"fields": []}
    if name == "read_context_note":
        return {"id": "note_tree"}
    if name == "missing_info":
        return {"diagnosis": "wide_qrs"}
    if name == "decide":
        return {
            "diagnosis": "wide_qrs",
            "status": "present",
            "evidence_items": [{
                "direction": "supports",
                "claim": "the routed item supports it",
                "refs": ["note:note_tree"],
            }],
        }
    if name == "ask_worker":
        return {"worker_id": "wide_qrs", "question": "Does the routed item change this tree?"}
    if name == "return_result":
        return {
            "verdict": "undetermined",
            "reasoning": "The routed item does not settle the tree.",
            "concerns": [],
            "report_snippet": "The reading is not settled.",
        }
    if name == "return_condition":
        return {"outcome": "does_not_apply", "reason": "the routed item does not establish it", "evidence": []}
    if name == "finish_signal_check":
        return {"summary": "No fiducial moved."}
    if name in {"finish_tabs", "submit_report"}:
        return {}
    return {}


class _CallEachTool(ScriptedChatModel):
    """Calls each newly bound tool once, then stops. No network."""

    responses: list[Any] = Field(default_factory=list)
    invoked: list[str] = Field(default_factory=list)
    _pending: list[str] = PrivateAttr(default_factory=list)
    _plans: dict[tuple[str, ...], list[str]] = PrivateAttr(default_factory=dict)
    _active_key: tuple[str, ...] = PrivateAttr(default=())

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_CallEachTool":
        super().bind_tools(tools, **kwargs)
        key = tuple(self.captured_tool_names)
        if key not in self._plans:
            names = list(key)
            first = [item for item in _TOOL_FIRST if item in names]
            last = [item for item in _TOOL_LAST if item in names]
            middle = [item for item in names if item not in first and item not in last]
            self._plans[key] = first + middle + last
        if key != self._active_key:
            self._active_key = key
            self._pending = self._plans[key]
        return self

    def _generate(self, messages: list[Any], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> Any:
        if self._pending:
            name = self._pending.pop(0)
            self.invoked.append(name)
            message = ai_tool_call(name, _tool_args(name), call_id=f"c{len(self.invoked)}")
        else:
            message = ai_stop("done")
        self.responses = [message]
        self.cursor = 0
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def _bound_tool_names(agent: str) -> list[str]:
    import tempfile

    from reasoning.read_tools import make_read_tools_from_case
    from reasoning.turn_loop import load_package_config, package_extra_tools

    config = load_package_config(agent)
    mapped = bool(config.get("mapped_context_only"))
    case = {"schema_version": 1, "candidates": [], "mapped_context_only": mapped}
    read_tools = make_read_tools_from_case(case, mapped_context_only=mapped)
    with tempfile.TemporaryDirectory(prefix="sta412-tools-") as raw:
        state = ReasoningRunState.load(Path(raw))
        extras = package_extra_tools(state, agent_name=agent, config=config)
    return [tool.name for tool in [*read_tools, *extras]]


def test_v10_package_and_tool_lists_drop_document_paths() -> None:
    from reasoning.tool_catalog import _lead_groups

    names = _bound_tool_names("V10")
    assert "read_document" not in names
    assert "read_mapping_evidence" not in names
    assert "read_context_note" in names
    case_group = next(group for group_id, _title, group in _lead_groups("V10") if group_id == "case")
    assert "read_document" not in case_group
    assert "read_context_note" in case_group
    v9 = _bound_tool_names("V9")
    assert "read_document" in v9
    assert "read_mapping_evidence" in v9
    v9_case = next(group for group_id, _title, group in _lead_groups("V9") if group_id == "case")
    assert "read_document" in v9_case
    root = Path("data/reasoning_agents/V10")
    forbidden = ("read_document", "read_mapping_evidence", "search_context", "read_span", "doc:")
    hits = []
    text_suffixes = {".py", ".md", ".txt", ".yaml", ".yml", ".json"}
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in text_suffixes and "__pycache__" not in path.parts:
            text = path.read_text(encoding="utf-8")
            for token in forbidden:
                if token in text:
                    hits.append(f"{path.name}:{token}")
    assert hits == []
    for rel in (
        "README.md",
        "prompts/worker.txt",
        "prompts/qualifier_eval.txt",
        "skills/case_inputs.md",
        "skills/default_review.md",
        "skills/qualifier_eval.md",
    ):
        assert (root / rel).is_file()
        assert "read_document" not in (root / rel).read_text(encoding="utf-8")
    assert "Prefer rule and patient evidence" in (root / "prompts/worker.txt").read_text(encoding="utf-8")
    assert "Context items" in Path("src/reasoning/coverage.py").read_text(encoding="utf-8")
    assert "mapped context" in Path("docs/reasoning_agent/REASONING_AGENT.md").read_text(encoding="utf-8").lower()
    import subprocess

    unchanged = subprocess.run(
        ["git", "diff", "--exit-code", "fe659f0b", "HEAD", "--", "data/reasoning_agents/V9", "data/mapping_agents/V2"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert unchanged.returncode == 0, unchanged.stdout
    golden_path = Path(__file__).resolve().parent / "goldens" / "sta412_package_keys.json"
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    from evaluation.plan import REASONING_INPUT_FIELDS, V10_REASONING_KEY_FIELDS

    assert list(REASONING_INPUT_FIELDS) == golden["V9_key_fields"]
    assert list(V10_REASONING_KEY_FIELDS) == golden["V10_key_fields"]
    assert _tree_sha256("data/reasoning_agents/V9") == golden["V9_tree_sha256"]
    assert _tree_sha256("data/reasoning_agents/V10") == golden["V10_tree_sha256"]
    assert _tree_sha256("data/mapping_agents/V2") == golden["V2_tree_sha256"]


def test_seeded_case_has_no_document_text_and_routes_items(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _isolate(monkeypatch, tmp_path)
    notes = [
        _note("note_tree", ITEM_TEXT, ["wide_qrs"]),
        _note("note_unlinked", "no link here", []),
        _note("note_missing", "missing kb node", ["not_in_kb"]),
        _note("note_qualifier", "qualifier only", ["q_only"]),
        _note("note_other", "not a candidate diagnosis", ["not_candidate"]),
        _note("note_closed", "closed tree item", ["other_dx"]),
        _note("note_excluded", "excluded item", ["wide_qrs"]),
    ]
    bundle = _bundle(notes)
    state = _seed(tmp_path, bundle)
    try:
        case = state.read().payload(CASE_STORE)
        blob = json.dumps(case)
        assert DOC_CANARY not in blob
        assert "text" not in json.dumps((case.get("reads") or {}).get("documents") or {})
        ids = [row.get("note_id") for row in ((case.get("reads") or {}).get("mapping") or {}).get("notes") or []]
        assert "note_excluded" in ids
        assert "note_tree" in ids
        _open(state, ["wide_qrs"], closed=["other_dx", "not_candidate"])
        case = state.read().payload(CASE_STORE)
        routing = case["item_routing"]
        assert "note_tree" in routing["by_tree"]["wide_qrs"]
        assert "note_excluded" in routing["by_tree"]["wide_qrs"]
        assert "note_tree" not in routing["by_tree"]["other_dx"]
        assert "note_excluded" not in routing["lead"]
        assert "note_tree" not in routing["lead"]
        for item_id in ("note_unlinked", "note_missing", "note_qualifier", "note_other", "note_closed"):
            assert item_id in routing["lead"]
        assert "note_unlinked" in routing["by_qualifier"]["q_paced"]
        assert "note_qualifier" in routing["by_qualifier"]["q_only"]
        lead = delivery_text(case, "lead")
        assert "no link here" in lead
        assert "missing kb node" in lead
        assert ITEM_TEXT not in lead
        assert "note_tree -> wide_qrs" in lead
        worker = worker_own_message(state, "wide_qrs", graph=_graph()).content
        other = worker_own_message(state, "other_dx", graph=_graph()).content
        assert ITEM_TEXT in worker
        assert "excluded item" in worker
        assert ITEM_TEXT not in other
        assert QUOTE_CANARY not in worker
        assert "Also included, read by id" in worker
        from reasoning.qualifier_judge import qualifier_tail

        qualifier = qualifier_tail(_graph(), "q_paced", case)
        assert "no link here" in qualifier
        assert QUOTE_CANARY not in qualifier
        tools = {tool.name: tool for tool in make_read_tools(state)}
        assert "read_document" not in tools
        read = tools["read_context_note"].invoke({"id": "note_tree"})
        assert ITEM_TEXT in read
        assert QUOTE_CANARY not in read
        kept = tools["read_context_note"].invoke({"id": "note_excluded"})
        assert not kept.startswith("Error:")
        assert "excluded item" in kept
        resolved, err = resolve_ref(case, "note:note_tree")
        assert err is None
        assert "quotes" not in resolved
        unknown, err = resolve_ref(case, "doc:clerking")
        assert resolved is not None
        assert unknown is None and err and "not a known ref" in err
        from reasoning.ledger_view import render_ledger_view

        status = render_ledger_view(state.read().payload(LEDGER_STORE), case)
        assert ITEM_TEXT not in status
        answer = {"node": "age", "value": True, "comment": "age stands", "trees": ["wide_qrs"], "qualifiers": ["q_paced"]}
        case["clinician"] = {
            "annotations": CLINICIAN_CANARY,
            "answers": [answer],
            "text": render_clinician_block(CLINICIAN_CANARY, [answer]),
        }
        lead_block = delivery_text(case, "lead")
        tree_block = delivery_text(case, "tree", "wide_qrs")
        other_block = delivery_text(case, "tree", "other_dx")
        paced_block = delivery_text(case, "qualifier", "q_paced")
        only_block = delivery_text(case, "qualifier", "q_only")
        assert CLINICIAN_CANARY in lead_block
        assert CLINICIAN_CANARY in tree_block
        assert CLINICIAN_CANARY in other_block
        assert "age stands" in lead_block
        assert "age stands" in tree_block
        assert "age stands" not in other_block
        assert "age stands" in paced_block
        assert CLINICIAN_CANARY not in paced_block
        assert "age stands" not in only_block
        assert CLINICIAN_CANARY not in only_block
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_notes_only_verdict_is_allowed_and_report_folds_quotes(tmp_path: Path) -> None:
    case = {
        "mapped_context_only": True,
        "candidates": [{"id": "wide_qrs", "label": "Wide QRS"}],
        "evaluability": {"analysable_beats": 4},
        "reads": {
            "mapping": {
                "notes": [
                    {
                        **_note("note_tree", ITEM_TEXT, ["wide_qrs"]),
                        "resolved_links": [{"id": "wide_qrs", "name": "Wide QRS", "type": "Diagnosis"}],
                        "unresolved_ids": [],
                    },
                    {
                        **_note("note_free", "unlinked context", []),
                        "resolved_links": [],
                        "unresolved_ids": [],
                    },
                ]
            }
        },
    }
    state = ReasoningRunState.load(tmp_path / "decide")
    try:
        with state.write("seed") as tx:
            tx.replace(CASE_STORE, case)
        result = decide(
            state,
            "wide_qrs",
            "present",
            evidence_items=[{
                "direction": "supports",
                "claim": "the item says so",
                "refs": ["note:note_tree"],
            }],
        )
        assert not result.startswith("Error:"), result
        assert QUOTE_CANARY not in result
        ledger = {"rows": {"wide_qrs": {"status": "undetermined", "evidence_ids": [], "note": ""}}}
        sections = render_code_sections(case=case, ledger=ledger, evidence={"items": {}}, graph=_graph())
        rendered = json.dumps(sections["needs_confirmation"])
        assert "note_tree" in rendered
        other = sections["other_context"]
        assert other["title"] == "Other context from documents"
        assert other["folded"] is True
        assert QUOTE_CANARY not in other["body"]
        assert any(QUOTE_CANARY in json.dumps(fold.get("notes")) for fold in other["folds"])
        document = assemble_report_document(
            case=case,
            ledger=ledger,
            evidence={"items": {}},
            report_store={"sections": {}},
            graph=_graph(),
        )
        assert "Other context from documents" in document["markdown"]
        assert QUOTE_CANARY not in document["markdown"]
    finally:
        discard_reasoning_run_state(state.run_dir)


def _assert_no_document_canary(text: str) -> None:
    assert DOC_CANARY not in text
    assert QUOTE_CANARY not in text


def test_scripted_requests_hide_document_and_quote_canaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _isolate(monkeypatch, tmp_path)
    bundle = _bundle([
        _note("note_tree", ITEM_TEXT, ["wide_qrs"]),
        _note("note_drop", "drop this item", ["wide_qrs"]),
        _note("note_loose", "UNROUTED_LEAD_ITEM", []),
    ])
    state = _seed(tmp_path, bundle)
    models: list[_CallEachTool] = []
    try:
        _open(state, ["wide_qrs"])
        case = state.read().payload(CASE_STORE)
        answer = {
            "node": "age",
            "value": True,
            "comment": "age stands sta412",
            "trees": ["wide_qrs"],
            "qualifiers": ["q_paced"],
        }
        case["clinician"] = {
            "annotations": f"{CLINICIAN_CANARY} sta412",
            "answers": [answer],
            "text": render_clinician_block(f"{CLINICIAN_CANARY} sta412", [answer]),
        }
        with state.write("clinician") as tx:
            tx.replace(CASE_STORE, case)
        from reasoning.context_tabs import run_context_tabs_worker
        from reasoning.qualifier_judge import judge_qualifier
        from reasoning.report_patch import patch_report
        from reasoning.signal_check import run_signal_check_worker
        from reasoning.turn_loop import load_package_config, package_extra_tools, run_turn_loop
        from reasoning.workers import run_worker

        config = load_package_config("V10")
        config["max_iterations"] = 80
        graph = _graph()
        tree = _CallEachTool()
        reopened = _CallEachTool()
        lead = _CallEachTool()
        qualifier = _CallEachTool()
        report = _CallEachTool()
        tabs = _CallEachTool()
        signal = _CallEachTool()
        models.extend([tree, reopened, lead, qualifier, report, tabs, signal])
        run_worker(state, "wide_qrs", llm=tree, graph=graph, agent_name="V10", config=config, model_name="fake-test-model")
        run_worker(state, "wide_qrs", llm=reopened, graph=graph, agent_name="V10", config=config, model_name="fake-test-model")
        judge_qualifier(state, "q_paced", llm=qualifier, graph=graph, agent_name="V10")
        extras = package_extra_tools(
            state,
            agent_name="V10",
            config=config,
            llm=lead,
            graph=graph,
            model_name="fake-test-model",
        )
        run_turn_loop(
            state,
            llm=lead,
            model_name="fake-test-model",
            agent_name="V10",
            config=config,
            recording_id=SIGNAL,
            graph_label="sta412/Graph.graphml",
            slot_range="all",
            extra_tools=extras,
            graph=graph,
        )
        patch_report(state, report, previous_findings="Findings.", previous_conclusion="Conclusion.", changed_rows={}, new_values={}, agent_name="V10")
        run_context_tabs_worker(state, llm=tabs, graph=graph, records={}, model_name="fake-test-model")
        run_signal_check_worker(state, llm=signal, graph=graph, agent_name="V10", model_name="fake-test-model")
        text = "\n".join(_messages_text(model) for model in models)
        _assert_no_document_canary(text)
        assert "drop this item" in text
        assert ITEM_TEXT in text
        assert CLINICIAN_CANARY in text
        assert "sta412" not in text
        lead_first = _human_text(lead.captured_messages[0])
        assert "UNROUTED_LEAD_ITEM" in lead_first
        assert "sta412" not in lead_first
        for model in (tree, reopened, lead, qualifier, report, tabs, signal):
            assert model.captured_messages, model
        for model in (tree, reopened, lead, qualifier, tabs, signal):
            missing = [name for name in model.captured_tool_names if name not in model.invoked]
            assert not missing, missing
        assert "read_patient" in lead.invoked
        assert "read_context_note" in lead.invoked
        assert "missing_info" in lead.invoked
        assert "decide" in lead.invoked
        assert "ask_worker" in lead.invoked
        assert "return_result" in tree.invoked
        assert "return_result" in reopened.invoked
        assert qualifier.invoked == ["return_condition"]
        forbidden = {"read_document", "read_mapping_evidence", "search_context", "read_span"}
        for model in models:
            assert forbidden.isdisjoint(model.invoked)
            assert forbidden.isdisjoint(model.captured_tool_names)
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_rerun_reopens_on_items_qualifiers_and_comments(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    graph = _graph()
    previous = ReasoningRunState.load(tmp_path / "prev")
    current = ReasoningRunState.load(tmp_path / "next")
    try:
        base = {
            "mapped_context_only": True,
            "signal_id": SIGNAL,
            "candidates": [
                {"id": "wide_qrs", "label": "Wide QRS"},
                {"id": "other_dx", "label": "Other"},
            ],
            "reads": {"mapping": {"notes": [_note("note_tree", ITEM_TEXT, ["wide_qrs"])]}},
            "clinician": {"annotations": "", "answers": [], "text": render_clinician_block("", [])},
        }
        assign_routing(base, graph, {"rows": {"wide_qrs": {"status": "present"}, "other_dx": {"status": "present"}}})
        with previous.write("seed") as tx:
            tx.replace(CASE_STORE, base)
            tx.replace(LEDGER_STORE, {"rows": {
                "wide_qrs": {"status": "present", "evidence_ids": ["E1"]},
                "other_dx": {"status": "present", "evidence_ids": []},
            }})
            tx.replace(EVIDENCE_STORE, {"items": {"E1": {"refs": ["note:note_tree"], "claim": "cited"}}})
            tx.replace(QUALIFIER_FACTS_STORE, {"schema_version": 1, "facts": {"q_paced": {"applies": False, "reason": "copied"}}})
            from reasoning.run_state import FROZEN_STORE

            tx.replace(FROZEN_STORE, {
                "schema_version": 1,
                "frozen": True,
                "pending": [],
                "reeval": {"signal_check": False, "trees": {}},
                "facts": {"q_paced": {"applies": False, "reason": "copied"}},
            })
        changed = json.loads(json.dumps(base))
        changed["reads"]["mapping"]["notes"] = [_note("note_tree", "changed item text", ["q_paced"])]
        assign_routing(changed, graph, {"rows": {"wide_qrs": {"status": "present"}, "other_dx": {"status": "present"}}})
        with current.write("seed") as tx:
            tx.replace(CASE_STORE, changed)
        calls: list[str] = []

        class _Model:
            def invoke(self, messages: Any) -> AIMessage:
                calls.append("model")
                return AIMessage(content="ok")

            def bind_tools(self, *_a: Any, **_k: Any) -> "_Model":
                return self

        changes = apply_live_rerun(current, previous, llm=None, graph=graph)
        assert "wide_qrs" in changes["diagnoses"]
        assert any("q_paced" in reason for reason in changes["reasons"])
        facts = current.read().payload(QUALIFIER_FACTS_STORE)["facts"]
        assert "q_paced" not in facts
        comment_prev = json.loads(json.dumps(base))
        comment_next = json.loads(json.dumps(base))
        answer = {"node": "age", "value": True, "comment": "", "trees": ["wide_qrs"], "qualifiers": ["q_paced"]}
        comment_prev["clinician"] = {"annotations": "", "answers": [answer], "text": render_clinician_block("", [answer])}
        edited = dict(answer)
        edited["comment"] = "clinic prefers true"
        comment_next["clinician"] = {"annotations": "", "answers": [edited], "text": render_clinician_block("", [edited])}
        assign_routing(comment_prev, graph, {"rows": {}})
        assign_routing(comment_next, graph, {"rows": {}})
        left = ReasoningRunState.load(tmp_path / "comment-prev")
        right = ReasoningRunState.load(tmp_path / "comment-next")
        with left.write("seed") as tx:
            tx.replace(CASE_STORE, comment_prev)
            tx.replace(LEDGER_STORE, {"rows": {"wide_qrs": {"status": "present", "evidence_ids": []}}})
        with right.write("seed") as tx:
            tx.replace(CASE_STORE, comment_next)
        comment_changes = apply_live_rerun(right, left, llm=None, graph=graph)
        assert "wide_qrs" in comment_changes["diagnoses"]
        assert comment_changes["nodes"] == []
        assert any("conflict answer" in reason for reason in comment_changes["reasons"])
        from reasoning.run_scope import format_changes_for_prompt

        listed = format_changes_for_prompt(changes)
        assert "wide_qrs" in listed
        assert "q_paced" in listed
        rerun_model = _CallEachTool()
        order: list[str] = []
        import reasoning.live_rerun as live_mod
        import reasoning.qualifier_judge as qual_mod

        real_worker = live_mod.run_worker
        real_qualifier = qual_mod.judge_qualifier

        def _spy_worker(*args: Any, **kwargs: Any) -> Any:
            order.append("tree")
            return real_worker(*args, **kwargs)

        def _spy_qualifier(*args: Any, **kwargs: Any) -> Any:
            order.append("qualifier")
            return real_qualifier(*args, **kwargs)

        monkeypatch.setattr(live_mod, "run_worker", _spy_worker)
        monkeypatch.setattr(qual_mod, "judge_qualifier", _spy_qualifier)
        apply_live_rerun(current, previous, llm=rerun_model, graph=graph, agent_name="V10")
        assert "qualifier" in order and "tree" in order
        assert order.index("qualifier") < order.index("tree")
        rerun_text = _messages_text(rerun_model)
        assert "q_paced" in rerun_text or any(name == "return_condition" for name in rerun_model.invoked)
        assert "changed item text" in rerun_text
        assert QUOTE_CANARY not in rerun_text
    finally:
        for folder in ("prev", "next", "comment-prev", "comment-next"):
            discard_reasoning_run_state(tmp_path / folder)


def test_v3_links_ids_and_extraction_key(tmp_path: Path) -> None:
    document = {"name": "clerking", "text": f"preface {QUOTE_CANARY} tail"}
    nodes = [{"node_name": "age", "subject_key": "age", "datatype": "number", "label": "Age"}]
    store = ExtractionStore(document, nodes)
    catalog = [
        {"id": "wide_qrs", "name": "Wide QRS", "type": "Diagnosis", "subject_key": ""},
        {"id": "age", "name": "Age", "type": "Patient", "subject_key": "age"},
    ]
    tools = {tool.name: tool for tool in make_mapping_tools(store, page_chars=2000, kb_nodes=catalog, proposal_links=True)}
    message = tools["submit_context_note"].invoke(
        {
            "text": ITEM_TEXT,
            "quotes": [QUOTE_CANARY],
            "nodes": ["wide_qrs", "missing_node"],
            "why_relevant": WHY,
        }
    )
    assert "not refused" in message
    assert "missing_node" in message
    note = store.notes[0]
    assert note["links"] == ["wide_qrs", "missing_node"]
    assert note["unresolved_ids"] == ["missing_node"]
    same = dict(note)
    same["spans"] = [{"start": 9, "end": 12}]
    same["links"] = ["age"]
    assert note_id_for(note, content_only=True) == note_id_for(same, content_only=True)
    changed = dict(note)
    changed["text"] = "different text"
    assert note_id_for(changed, content_only=True) != note_id_for(note, content_only=True)
    from mapping.types import DocumentResult

    first = DocumentResult(document_id="clerking", document_name="clerking", notes=[dict(note, links=["wide_qrs"])], status="read")
    second = DocumentResult(document_id="clerking", document_name="clerking", notes=[dict(note, links=["age"])], status="read")
    merged = merge_worker_results([first, second], nodes, documents=[document], content_only=True)
    assert len(merged.notes) == 1
    assert set(merged.notes[0]["links"]) == {"wide_qrs", "age"}
    v2 = note_id_for(note)
    assert v2 == note_id_for({**note, "links": ["age"]})
    assert "links" not in note_identity(note)
    assert set(content_item_identity(note)) == {"text", "why_relevant", "quotes", "document_id", "origin"}
    left = extraction_cache_key(
        document_sha256_hex="abc",
        nodes_hash="patients",
        prompt_version="V3",
        model="fake",
        kb_catalog=[{"id": "wide_qrs"}],
    )
    right = extraction_cache_key(
        document_sha256_hex="abc",
        nodes_hash="patients",
        prompt_version="V3",
        model="fake",
        kb_catalog=[{"id": "other"}],
    )
    assert left == right
    assert left != extraction_cache_key(
        document_sha256_hex="abc",
        nodes_hash="patients-changed",
        prompt_version="V3",
        model="fake",
        kb_catalog=[{"id": "wide_qrs"}],
    )


def test_v10_cache_key_ignores_documents_and_keeps_sibling_keys() -> None:
    from app.cache_keys import (
        CONTEXT_TABS_INPUT_FIELDS,
        RULE_INPUT_FIELDS,
        build_context_tabs_inputs,
        build_rule_inputs,
        context_tabs_key,
        reasoning_key_hash,
        rule_key_hash,
    )
    from evaluation.plan import REASONING_INPUT_FIELDS

    base = v10_key_inputs(
        values={"age": 70},
        items=[{"id": "note_tree", "text": ITEM_TEXT, "why_relevant": WHY, "links": [], "unresolved": []}],
        clinician_block=render_clinician_block("", []),
        kb_hash="kb1:abc",
        model_id="fake",
        prompt_version="V10",
        labels_digest="lb1:test",
    )
    key = reasoning_key_hash(base)
    edited_doc = dict(base)
    edited_doc["documents_hash"] = "different"
    assert reasoning_key_hash(edited_doc) == key
    from evaluation.plan import step_cache_key
    from evaluation.setup import reasoning_dependencies, stage_key
    from reasoning.mapped_context import evaluation_visible_digest

    assert step_cache_key("reasoning", edited_doc) == key
    same_notes = {"rules_projection": {"values": {"age": 70}}, "notes": [_note("note_tree", ITEM_TEXT, ["wide_qrs"])], "documents": [{"document_id": "a", "text": DOC_CANARY}]}
    other_doc = {"rules_projection": {"values": {"age": 70}}, "notes": [_note("note_tree", ITEM_TEXT, ["wide_qrs"])], "documents": [{"document_id": "a", "text": "different body"}]}
    assert evaluation_visible_digest(same_notes) == evaluation_visible_digest(other_doc)
    changed_item = {"rules_projection": {"values": {"age": 70}}, "notes": [_note("note_tree", "different item", ["wide_qrs"])]}
    assert evaluation_visible_digest(changed_item) != evaluation_visible_digest(same_notes)
    commented = dict(same_notes)
    commented["clinician_block"] = render_clinician_block(
        "",
        [{"node": "age", "value": None, "unknown": True, "comment": "clinic unsure"}],
    )
    assert evaluation_visible_digest(commented) != evaluation_visible_digest(same_notes)
    empty_block = v10_key_inputs(
        values={"age": 70},
        items=[{"id": "note_tree", "text": ITEM_TEXT, "why_relevant": WHY, "links": [], "unresolved": []}],
        clinician_block=render_clinician_block("", []),
        kb_hash="kb1:abc",
        model_id="fake",
        prompt_version="V10",
        signal_content="sig-a",
        delineation_key="delin-a",
        strategy="OpenEcg",
        labels_digest="lb1:test",
    )
    noted_block = v10_key_inputs(
        values={"age": 70},
        items=[{"id": "note_tree", "text": ITEM_TEXT, "why_relevant": WHY, "links": [], "unresolved": []}],
        clinician_block=render_clinician_block("STA412_NOTE", []),
        kb_hash="kb1:abc",
        model_id="fake",
        prompt_version="V10",
        signal_content="sig-a",
        delineation_key="delin-a",
        strategy="OpenEcg",
        labels_digest="lb1:test",
    )
    assert reasoning_key_hash(empty_block) != reasoning_key_hash(noted_block)
    signaled = v10_key_inputs(
        values={"age": 70},
        items=[{"id": "note_tree", "text": ITEM_TEXT, "why_relevant": WHY, "links": [], "unresolved": []}],
        clinician_block=render_clinician_block("", []),
        kb_hash="kb1:abc",
        model_id="fake",
        prompt_version="V10",
        signal_content="sig-a",
        delineation_key="delin-a",
        strategy="OpenEcg",
        labels_digest="lb1:test",
    )
    assert reasoning_key_hash(signaled) != reasoning_key_hash(
        v10_key_inputs(
            values={"age": 70},
            items=[{"id": "note_tree", "text": ITEM_TEXT, "why_relevant": WHY, "links": [], "unresolved": []}],
            clinician_block=render_clinician_block("", []),
            kb_hash="kb1:abc",
            model_id="fake",
            prompt_version="V10",
            signal_content="sig-b",
            delineation_key="delin-a",
            strategy="OpenEcg",
            labels_digest="lb1:test",
        )
    )
    assert reasoning_key_hash(signaled) != reasoning_key_hash(
        v10_key_inputs(
            values={"age": 70},
            items=[{"id": "note_tree", "text": ITEM_TEXT, "why_relevant": WHY, "links": [], "unresolved": []}],
            clinician_block=render_clinician_block("", []),
            kb_hash="kb1:abc",
            model_id="fake",
            prompt_version="V10",
            signal_content="sig-a",
            delineation_key="delin-b",
            strategy="dwt",
            labels_digest="lb1:test",
        )
    )
    visible = evaluation_visible_digest(same_notes)
    kwargs = dict(
        rules_output_digest="rules",
        delineation_output_digest="delin",
        kb_hash="kb",
        version="V10",
        model="fake",
        config_digest="cfg",
        preclose={},
    )
    assert stage_key(reasoning_dependencies(mapping_context_digest=visible, document_bundle_digest=visible, **kwargs, labels_digest="lb1:test")) == stage_key(
        reasoning_dependencies(mapping_context_digest=evaluation_visible_digest(other_doc), document_bundle_digest=evaluation_visible_digest(other_doc), **kwargs, labels_digest="lb1:test")
    )
    excluded = dict(base)
    excluded["items_rendered"] = "[]"
    assert reasoning_key_hash(excluded) != key
    model = dict(base)
    model["model_id"] = "other"
    assert reasoning_key_hash(model) != key
    comment = dict(base)
    comment["clinician_block"] = render_clinician_block("", [{"node": "age", "value": True, "comment": "note"}])
    assert reasoning_key_hash(comment) != key
    annotated = dict(base)
    annotated["clinician_block"] = render_clinician_block(CLINICIAN_CANARY, [])
    assert reasoning_key_hash(annotated) != key
    relinked = dict(base)
    relinked["items_rendered"] = json.dumps(
        [{"id": "note_tree", "text": ITEM_TEXT, "why_relevant": WHY, "links": [{"id": "age", "name": "Age", "type": "Patient"}], "unresolved": []}],
        sort_keys=True,
    )
    assert reasoning_key_hash(relinked) != key
    v9 = {
        "signal_content": "sh1:" + "ab" * 32,
        "documents_hash": "dh1:abc",
        "annotations_hash": "dh1:ann",
        "kb_hash": "kb1:abc",
        "model_id": "fake",
        "prompt_version": "V9",
        "delineation_key": "delin",
        "values_key": "values",
        "rules_key": "rules",
        "labels_digest": "lb1:abc",
    }
    assert reasoning_key_hash(v9) == reasoning_key_hash(dict(v9))
    # STA-423: the app key hashes the annotations; the shared field list does not carry them.
    assert "annotations_hash" not in REASONING_INPUT_FIELDS
    assert reasoning_key_hash(v9) != reasoning_key_hash({**v9, "annotations_hash": "dh1:other"})
    # An 8-field dict (no annotations_hash) is incomplete.
    from app.cache_keys import IncompleteCacheInputs

    eight = {k: v for k, v in v9.items() if k != "annotations_hash"}
    with pytest.raises(IncompleteCacheInputs):
        reasoning_key_hash(eight)
    assert "documents_hash" in REASONING_INPUT_FIELDS
    assert RULE_INPUT_FIELDS == (
        "values_key",
        "kb_hash",
        "scripts_hash",
        "delineation_key",
        "strategy",
        "rule_logic_version",
    )
    rules = build_rule_inputs(
        values_key="v",
        kb_hash="k",
        scripts_hash="s",
        delineation_key="d",
        strategy="OpenEcg",
    )
    assert rule_key_hash(rules) == rule_key_hash(dict(rules))
    tabs = build_context_tabs_inputs(
        kind="patient",
        kb_hash="k",
        model_id="m",
        prompt_version="V2",
        records_hash="r",
        signal_content="sig",
        mapped_context_hash="map",
        candidates="wide_qrs",
    )
    assert context_tabs_key(tabs) == context_tabs_key(dict(tabs))
    assert "records_hash" in CONTEXT_TABS_INPUT_FIELDS


def test_dataset_case_gets_no_annotations_and_v9_ids_stay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np
    from app.config import settings
    from app.evaluation_service import DEFAULT_AGENT, _run_v5_reasoning
    from ecgpipeline.paths import UPLOADED_LABEL_FILENAME, UPLOADED_SIGNAL_FILENAME
    from reasoning.mapped_context import annotations_text_for_signal
    from reasoning.seed import WindowInputs

    _isolate(monkeypatch, tmp_path)
    datasets = tmp_path / "datasets"
    record = datasets / "tiny" / "records" / "rec"
    record.mkdir(parents=True)
    np.save(record / UPLOADED_SIGNAL_FILENAME, np.zeros((12, 8), dtype=np.float32))
    (record / UPLOADED_LABEL_FILENAME).write_text(json.dumps({"fs": 500, "n_samples": 8}), encoding="utf-8")
    (record / "annotations.json").write_text(
        json.dumps({"schema": 1, "diagnoses": [{"label": CLINICIAN_CANARY}]}),
        encoding="utf-8",
    )
    monkeypatch.setattr("ecgpipeline.paths.DATASETS_ROOT", datasets)
    monkeypatch.setattr(settings, "signal_root", tmp_path / "builtin")
    monkeypatch.setattr(settings, "uploaded_signal_root", tmp_path / "uploaded")
    assert annotations_text_for_signal("dataset:tiny/rec") == ""
    graph_root = tmp_path / "graphs"
    graph_dir = graph_root / "sta412"
    graph_dir.mkdir(parents=True)
    (graph_dir / "Graph.graphml").write_text("<graphml/>", encoding="utf-8")
    notes = [_note("note_tree", ITEM_TEXT, ["wide_qrs"])]
    bundle = _bundle(notes)
    documents = list(bundle["documents"])

    def _window(**_kwargs: Any) -> WindowInputs:
        return WindowInputs(
            graph=_graph(),
            beats=[],
            documents=documents,
            signal_id="dataset:tiny/rec",
            graph_path="sta412/Graph.graphml",
            graph_file=graph_dir / "Graph.graphml",
            slot_range="all",
        )

    monkeypatch.setattr("reasoning.seed.load_window_inputs", _window)
    monkeypatch.setattr("app.reasoning_service._execute_run", lambda *_a, **_k: None)
    monkeypatch.setattr("app.reasoning_service._stamp_run_kb_hash", lambda *_a, **_k: None)
    monkeypatch.setattr("app.evaluation_service._v5_result_payload", lambda _run_dir: {"status": "done"})
    result = _run_v5_reasoning(
        graph_relative_path="sta412/Graph.graphml",
        signal_id="dataset:tiny/rec",
        graph_root=graph_root,
        signal_root=tmp_path / "builtin",
        uploaded_root=tmp_path / "uploaded",
        agent_name=DEFAULT_AGENT,
        origin="evaluation",
        run_dir=tmp_path / "eval-run",
        documents=documents,
        mapping_bundle=bundle,
    )
    assert DEFAULT_AGENT == "V10"
    assert result["status"] == "done"
    stored = ReasoningRunState.load(tmp_path / "eval-run").read().payload(CASE_STORE)
    blob = json.dumps(stored)
    assert DOC_CANARY not in blob
    assert CLINICIAN_CANARY not in blob
    assert stored.get("mapped_context_only") is True
    clinician = stored.get("clinician") if isinstance(stored.get("clinician"), dict) else {}
    assert clinician.get("annotations") == ""
    note = {
        "text": "same",
        "quotes": ["q"],
        "spans": [{"doc_id": "d", "start": 1, "end": 2}],
        "document_id": "d",
        "why_relevant": "",
        "subject_keys": ["age"],
        "origin": "agent",
    }
    assert note_id_for(note) == note_id_for({**note, "links": ["wide_qrs"]})
    relinked = dict(note)
    relinked["spans"] = [{"doc_id": "d", "start": 3, "end": 4}]
    assert note_id_for(relinked) != note_id_for(note)
    kept = note_id_for(note, content_only=True)
    assert kept == note_id_for(relinked, content_only=True)
    untouched = [_note("note_keep", ITEM_TEXT, ["wide_qrs"]), _note("note_other", "also kept", [])]
    all_bundle = _bundle(untouched)
    all_bundle["patient_id"] = "sta412_all"
    included = _seed(tmp_path / "all", all_bundle)
    try:
        stored = included.read().payload(CASE_STORE)
        ids = [row.get("note_id") for row in ((stored.get("reads") or {}).get("mapping") or {}).get("notes") or []]
        assert ids == ["note_keep", "note_other"]
    finally:
        discard_reasoning_run_state(included.run_dir)


def _publish_split_review(
    patient: str,
    notes: list[dict[str, Any]],
    *,
    scope_id: str,
    age_comment: str,
    diabetes_value: bool = True,
    diabetes_comment: str = "decided only",
) -> dict[str, Any]:
    """Real review file: age is escalated and unknown, diabetes is a decided override."""
    from mapping.merge import MergeResult
    from mapping.review import accept_review, publish_review

    merged = MergeResult(
        assignments=[],
        conflicts=[],
        notes=notes,
        resolutions=[
            {"subject_key": "age", "status": "escalated", "candidates": [{"value": 70}]},
            {"subject_key": "diabetes", "status": "conflict", "value": False, "candidates": [{"value": False}]},
        ],
    )
    nodes = [
        {"subject_key": "age", "node_name": "age", "datatype": "number", "label": "Age"},
        {"subject_key": "diabetes", "node_name": "diabetes", "datatype": "bool", "label": "Diabetes"},
    ]
    publish_review(patient, merged, nodes, [], scope_id=scope_id)
    accepted = accept_review(
        patient,
        [
            {"kind": "node", "node_name": "age", "value": None, "unknown": True, "comment": age_comment},
            {"kind": "node", "node_name": "diabetes", "value": diabetes_value, "comment": diabetes_comment},
        ],
        scope_id=scope_id,
    )
    assert accepted.get("error") in (None, ""), accepted
    return accepted


def test_v10_app_key_follows_signal_scope_and_reviewed_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate(monkeypatch, tmp_path)
    patient = "sta412key"
    signal = f"uploaded:{patient}/rec"
    scope = "scope412"
    notes = [_note("note_keep", ITEM_TEXT, ["wide_qrs"])]
    _publish_split_review(patient, notes, scope_id=scope, age_comment="clinic unsure")
    assignments = {"age": 70, "diabetes": False}

    def _assignments(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {
            "status": "ok",
            "assignments": [{"subject_key": key, "value": value} for key, value in assignments.items()],
        }

    content = {"value": "sig-a"}
    monkeypatch.setattr("app.patient_assignment_cache.load_assignment_cache", _assignments)
    monkeypatch.setattr("app.cache_resolve.signal_content_for", lambda _signal_id: content["value"])
    monkeypatch.setattr(
        "app.cache_resolve.delineation_key_for",
        lambda _signal_id, strategy: f"delin-{strategy}-{content['value']}",
    )
    monkeypatch.setattr(
        "app.mapping_service.artifact_for_signal",
        lambda *_args, **_kwargs: {"scope_id": scope, "signal_id": signal, "status": "complete"},
    )
    from app.reasoning_cache import _content_key
    from reasoning.mapped_context import cache_view, evaluation_visible_digest

    graph = "sta412/Graph.graphml"
    first = _content_key(signal, graph, agent_version="V10", strategy="OpenEcg")
    values, _items, block = cache_view(signal, graph, scope_id=scope)
    assert "clinic unsure" in block
    assert "decided only" not in block
    assert values.get("diabetes") is True
    assert "age" not in values
    content["value"] = "sig-b"
    assert _content_key(signal, graph, agent_version="V10", strategy="OpenEcg") != first
    content["value"] = "sig-a"
    assert _content_key(signal, graph, agent_version="V10", strategy="dwt") != first
    assignments["diabetes"] = True
    assignments["age"] = 71
    assert _content_key(signal, graph, agent_version="V10", strategy="OpenEcg") == first
    _publish_split_review(
        patient,
        notes,
        scope_id=scope,
        age_comment="clinic unsure",
        diabetes_comment="decided changed",
    )
    assert _content_key(signal, graph, agent_version="V10", strategy="OpenEcg") == first
    _publish_split_review(patient, notes, scope_id=scope, age_comment="clinic changed")
    changed = _content_key(signal, graph, agent_version="V10", strategy="OpenEcg")
    assert changed != first
    monkeypatch.setattr(
        "app.mapping_service.artifact_for_signal",
        lambda *_args, **_kwargs: {"signal_id": signal, "status": "complete"},
    )
    assert _content_key(signal, graph, agent_version="V10", strategy="OpenEcg") != changed
    digest_bundle = {
        "patient_id": patient,
        "scope_id": scope,
        "signal_id": signal,
        "rules_projection": {"values": {"age": 70, "diabetes": False}},
        "notes": notes,
    }
    commented = evaluation_visible_digest(digest_bundle)
    _publish_split_review(patient, notes, scope_id=scope, age_comment="clinic again")
    assert evaluation_visible_digest(digest_bundle) != commented
    bundle = _bundle(notes)
    bundle["patient_id"] = patient
    bundle["scope_id"] = scope
    state = seed_reasoning_run(
        tmp_path / "reviewed",
        graph=_graph(),
        beats=[],
        documents=[],
        signal_id=signal,
        graph_path=graph,
        agent_name="V10",
        mapping_bundle=bundle,
        labels={"patient_values": {"age": 70, "diabetes": False}},
        persist=False,
    )
    try:
        case = state.read().payload(CASE_STORE)
        text = str((case.get("clinician") or {}).get("text") or "")
        assert "clinic again" in text
        assert "decided only" not in text
        assert "unknown" in text
        answers = list((case.get("clinician") or {}).get("answers") or [])
        assert [row.get("node") for row in answers] == ["age"]
        assert answers[0].get("value") is None
        assert answers[0].get("comment") == "clinic again"
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_evaluation_visible_digest_differs_when_review_is_unreadable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed review read must not hash like a readable one with the same notes."""
    _isolate(monkeypatch, tmp_path)
    notes = [_note("note_keep", ITEM_TEXT, ["wide_qrs"])]
    bundle = {
        "patient_id": PATIENT,
        "signal_id": SIGNAL,
        "scope_id": "",
        "rules_projection": {"values": {"age": 70, "diabetes": False}},
        "notes": notes,
    }
    from mapping.merge import MergeResult
    from mapping.review import accept_review, publish_review
    import reasoning.mapped_context as mapped

    publish_review(PATIENT, MergeResult(assignments=[], conflicts=[], notes=notes), [], _bundle(notes)["documents"])
    accept_review(PATIENT, [])
    readable = evaluation_visible_digest(bundle)

    def _boom(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise OSError("review unreadable")

    monkeypatch.setattr(mapped, "_REVIEW_PAYLOAD", _boom)
    unreadable = evaluation_visible_digest(bundle)
    assert unreadable != readable
    from ecgpipeline.content_hash import cache_key_hash
    from reasoning.mapped_context import model_item, notes_for_reasoning

    items = [model_item(row, {"mapped_context_only": True}) for row in notes_for_reasoning(notes, [])]
    expected = cache_key_hash({
        "values_rendered": json.dumps({}, sort_keys=True, ensure_ascii=False, default=str),
        "items_rendered": json.dumps(items, sort_keys=True, ensure_ascii=False, default=str),
        "clinician_block": "review unreadable",
    })
    assert unreadable == expected


def test_ensure_clinician_without_bundle_ignores_decided_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The no-bundle install path must not treat decided picks as conflict answers."""
    _isolate(monkeypatch, tmp_path)
    notes = [_note("note_keep", ITEM_TEXT, ["wide_qrs"])]
    from mapping.merge import MergeResult
    from mapping.review import accept_review, publish_review
    from reasoning.turn_loop import load_package_config

    merged = MergeResult(
        assignments=[],
        conflicts=[],
        notes=notes,
        resolutions=[
            {
                "subject_key": "diabetes",
                "status": "conflict",
                "value": False,
                "candidates": [{"value": False}, {"value": True}],
            },
        ],
    )
    nodes = [{"subject_key": "diabetes", "node_name": "diabetes", "datatype": "bool", "label": "Diabetes"}]
    publish_review(PATIENT, merged, nodes, _bundle(notes)["documents"])
    accept_review(
        PATIENT,
        [{"kind": "node", "node_name": "diabetes", "value": True, "comment": "decided only"}],
    )
    case: dict[str, Any] = {
        "mapped_context_only": True,
        "signal_id": SIGNAL,
        "patient_id": PATIENT,
        "schema_version": 1,
        "candidates": [{"id": "wide_qrs", "label": "Wide QRS"}],
    }
    install_on_case(case, None, config=load_package_config("V10"), graph=_graph(), signal_id=SIGNAL)
    text = str((case.get("clinician") or {}).get("text") or "")
    assert "decided only" not in text
    assert "Conflict answers" in text and "(none)" in text.split("Conflict answers", 1)[1]
    assert (case.get("clinician") or {}).get("answers") == []


def test_tree_and_qualifier_deliveries_redact_identity_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate(monkeypatch, tmp_path)
    bundle = _bundle([_note("note_tree", ITEM_TEXT, ["wide_qrs"])])
    from mapping.merge import MergeResult
    from mapping.review import accept_review, publish_review

    publish_review(PATIENT, MergeResult(assignments=[], conflicts=[], notes=bundle["notes"]), [], bundle["documents"])
    accept_review(PATIENT, [])
    state = _seed(tmp_path, bundle)
    try:
        _open(state, ["wide_qrs"])
        case = state.read().payload(CASE_STORE)
        answer = {
            "node": "age",
            "value": True,
            "comment": "age stands sta412",
            "trees": ["wide_qrs"],
            "qualifiers": ["q_paced"],
        }
        case["clinician"] = {
            "annotations": f"{CLINICIAN_CANARY} sta412",
            "answers": [answer],
            "text": render_clinician_block(f"{CLINICIAN_CANARY} sta412", [answer]),
        }
        with state.write("clinician") as tx:
            tx.replace(CASE_STORE, case)
        graph = _graph()
        tree_msg = worker_own_message(state, "wide_qrs", graph=graph).content
        assert CLINICIAN_CANARY in tree_msg
        assert "sta412" not in tree_msg
        assert "age stands" in tree_msg
        from reasoning.qualifier_judge import qualifier_tail

        qual_msg = qualifier_tail(graph, "q_paced", state.read().payload(CASE_STORE))
        assert "sta412" not in qual_msg
        assert "age stands" in qual_msg
        tree_model = _CallEachTool()
        qual_model = _CallEachTool()
        from reasoning.qualifier_judge import judge_qualifier
        from reasoning.turn_loop import load_package_config

        config = load_package_config("V10")
        run_worker(state, "wide_qrs", llm=tree_model, graph=graph, agent_name="V10", config=config, model_name="fake")
        judge_qualifier(state, "q_paced", llm=qual_model, graph=graph, agent_name="V10")
        tree_text = _messages_text(tree_model)
        qual_text = _messages_text(qual_model)
        assert CLINICIAN_CANARY in tree_text
        assert "sta412" not in tree_text
        assert "sta412" not in qual_text
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_conflict_answers_keep_unknown_comments_and_ignore_decided_overrides() -> None:
    """The probe: no escalated names must not turn every pick into an answer."""
    from reasoning.mapped_context import conflict_answers_from_picks

    picks = [
        {"kind": "node", "node_name": "AF", "unknown": False, "value": True, "comment": ""},
        {
            "kind": "node",
            "node_name": "LBBB",
            "unknown": True,
            "value": None,
            "comment": "pt has old LBBB per GP",
        },
    ]
    assert conflict_answers_from_picks(picks, conflict_nodes=None) == []
    assert conflict_answers_from_picks(picks, conflict_nodes=[]) == []
    got = conflict_answers_from_picks(picks, conflict_nodes=["LBBB"])
    assert got[0].pop("resolution")["confirmed_unknown"] is True
    assert got == [{
        "node": "LBBB",
        "value": None,
        "comment": "pt has old LBBB per GP",
        "unknown": True,
    }]
    rendered = render_clinician_block("", got)
    assert "pt has old LBBB per GP" in rendered
    assert "AF" not in rendered


def test_v3_extraction_key_covers_the_v2_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.evaluation_agents import load_agent_versions
    from mapping.cache import extraction_cache_key, outside_package_digest

    registry = load_agent_versions()
    for agent in ("patient_values", "mapping"):
        files = registry[agent]["V3"]["files"]
        assert "data/mapping_agents/V2/run.py" in files
    digest = outside_package_digest("V3")
    assert digest
    assert outside_package_digest("V2") == ""
    kwargs = dict(
        document_sha256_hex="abc",
        nodes_hash="patients",
        model="fake",
        kb_catalog=[{"id": "wide_qrs"}],
    )
    v3_key = extraction_cache_key(prompt_version="V3", **kwargs)
    assert v3_key != extraction_cache_key(prompt_version="V2", **kwargs)
    monkeypatch.setattr("mapping.cache.outside_package_digest", lambda _version: "sta412-other-runtime")
    assert extraction_cache_key(prompt_version="V3", **kwargs) != v3_key


def test_exclude_fails_closed_when_the_review_cannot_be_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate(monkeypatch, tmp_path)
    notes = [
        _note("note_keep", ITEM_TEXT, ["wide_qrs"]),
        _note("note_excluded", "excluded item", ["wide_qrs"]),
    ]
    bundle = _bundle(notes)
    import reasoning.mapped_context as mapped

    opened = _seed(tmp_path, bundle)
    try:
        ids = [
            row.get("note_id")
            for row in ((opened.read().payload(CASE_STORE).get("reads") or {}).get("mapping") or {}).get("notes") or []
        ]
        assert ids == ["note_keep", "note_excluded"]
    finally:
        discard_reasoning_run_state(opened.run_dir)

    def _ids(folder: Path) -> list[Any]:
        state = _seed(folder, bundle)
        try:
            return [
                row.get("note_id")
                for row in ((state.read().payload(CASE_STORE).get("reads") or {}).get("mapping") or {}).get("notes") or []
            ]
        finally:
            discard_reasoning_run_state(state.run_dir)

    monkeypatch.setattr(mapped, "_REVIEW_PAYLOAD", None)
    assert _ids(tmp_path / "unbound") == ["note_keep", "note_excluded"]

    def _boom(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise OSError("review unreadable")

    monkeypatch.setattr(mapped, "_REVIEW_PAYLOAD", _boom)
    assert _ids(tmp_path / "error") == ["note_keep", "note_excluded"]

    monkeypatch.setattr(mapped, "_REVIEW_PAYLOAD", lambda *_args, **_kwargs: {"state": "missing"})
    assert _ids(tmp_path / "missing") == ["note_keep", "note_excluded"]
