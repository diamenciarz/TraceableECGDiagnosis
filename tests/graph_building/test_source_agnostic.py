"""The builder follows whatever literature it is given and names no source."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from ecgpipeline.paths import AGENTS_DIR
from graph_building.GraphBuilder import GraphBuilder
from graph_building.checkpointing import CheckpointManager
from graph_building.context_offload import ContextOffloadMiddleware
from graph_building.corpus import (
    SourceCatalog,
    scan_corpus,
    snapshot_builder_selection,
)
from graph_building.source_selection import SOURCE_SELECTION_ENV, load_source_selection
from graph_building.ecg_script_tools import make_ecg_script_tools
from graph_building.extraction import EXTRACTOR_SYSTEM
from graph_building.global_rules import STANDARD_TERMS_SENTENCE, get_global_rule_tools
from graph_building.history_wrap import get_history_graph_tools
from graph_building.lead_worker import (
    SCHEMA_REMINDER,
    WORKER_SYSTEM,
    build_briefing,
    lead_dispatch_tools,
    make_worker_tools,
)
from graph_building.node_history import NodeHistoryLog
from graph_building.paths import default_documents_root
from graph_building.quote_spans import make_quote_tool
from graph_building.section_ledger import get_ledger_tools
from graph_building.subagents import _child_system
from graph_building.tasks import get_task_tools
from graph_building.tool_catalog import _spawn_tools
import graph_building.tool_descriptions as tool_descriptions
from graph_building.tools import (
    concept_ledger_tools,
    coverage_report_tool,
    create_checkpoint_tool,
    feedback_tool,
    get_book_tools,
    get_graph_analysis_tools,
    get_graph_building_tools,
    get_memory_tools,
    get_skill_tools,
    get_v7_extraction_tools,
    list_unprocessed_sections_tool,
    locate_quote_lookup_tool,
    preview_quote_tool,
    report_progress_tool,
    save_graph_tool,
    show_subtree_tool,
)

# The sentence the builder is given. Own choice of wording; the behaviour is fixed.
EXPECTED_SENTENCE = (
    "If a source defines a standard list of terms or statements, "
    'record a corpus-scoped global rule (record_global_rule, scope "corpus") '
    "to use those terms for node names, quoting the list entry."
)

BANNED_SOURCES = (
    "aha",
    "acc",
    "hrs",
    "esc",
    "surawicz",
    "wagner",
    "ptb",
    "staff",
    "mimic",
    "dubin",
    "goldberger",
)
_BANNED_RE = re.compile(r"\b(" + "|".join(BANNED_SOURCES) + r")\b", re.IGNORECASE)


def _write_book(root: Path, name: str, version: str, title: str) -> None:
    path = root / name / "generated_documents" / version / "book_documents.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"page_content": title, "metadata": {"index": 0, "title": title}}) + "\n",
        encoding="utf-8",
    )


def _model_texts(tmp_path: Path) -> list[tuple[str, str]]:
    """Strings the builder actually gives the model. No live corpus and no model call."""
    catalog = SourceCatalog(documents_root=tmp_path, files=[])
    graph = GraphBuilder()
    history = NodeHistoryLog(tmp_path, agent_name="source-agnostic")
    checkpoints = CheckpointManager(
        run_path=tmp_path,
        kg_builder=graph,
        memory_file=tmp_path / "memory.json",
        skills_dir=tmp_path / "skills",
        agent_name="source-agnostic",
    )
    def lookup(_section_id: str):
        return None
    tools = (
        get_global_rule_tools(tmp_path, lookup)
        + get_ledger_tools(tmp_path, lookup=lookup)
        + get_task_tools(tmp_path)
        + get_history_graph_tools(graph, history, tmp_path)
        + get_book_tools(catalog=catalog, documents=[], search_full_text_limit=0)
        + get_graph_analysis_tools(graph)
        + get_memory_tools(tmp_path)
        + get_skill_tools(tmp_path)
        + get_graph_building_tools(graph)
        + make_ecg_script_tools(graph, tmp_path, history)
        + concept_ledger_tools(tmp_path, [], write=True)
        + lead_dispatch_tools(tmp_path, lookup, graph=graph)
        + make_worker_tools(lookup=lookup, section_ids=set(), questions=[], holder={})
        + get_v7_extraction_tools(None, graph, history, catalog, [])
        + list(ContextOffloadMiddleware(tmp_path).tools)
        + _spawn_tools()
        + [
            show_subtree_tool(graph),
            save_graph_tool(graph, tmp_path),
            feedback_tool(),
            report_progress_tool(tmp_path),
            create_checkpoint_tool(checkpoints),
            preview_quote_tool(graph),
            locate_quote_lookup_tool(catalog),
            list_unprocessed_sections_tool([], history, None),
            coverage_report_tool([]),
            make_quote_tool(lookup),
        ]
    )
    labeled = [(f"tool:{tool.name}", str(tool.description or "")) for tool in tools]
    for name, value in vars(tool_descriptions).items():
        if isinstance(value, str) and not name.startswith("__"):
            labeled.append((f"tool_descriptions.{name}", value))
    briefing = build_briefing("Cedar_Notes/V1/1", run_path=tmp_path, lookup=lookup, graph=graph)
    labeled.append(("WORKER_SYSTEM", WORKER_SYSTEM))
    labeled.append(("SCHEMA_REMINDER", SCHEMA_REMINDER))
    labeled.append(("briefing", briefing))
    labeled.append(("EXTRACTOR_SYSTEM", EXTRACTOR_SYSTEM))
    labeled.append(("child_system", _child_system("section worker")))
    if AGENTS_DIR.is_dir():
        for path in sorted(AGENTS_DIR.rglob("*")):
            if path.suffix.lower() not in {".md", ".txt", ".yaml"}:
                continue
            labeled.append((path.as_posix(), path.read_text(encoding="utf-8")))
    return labeled


def test_prompts_use_standard_terms_and_name_no_source(tmp_path: Path):
    assert STANDARD_TERMS_SENTENCE == EXPECTED_SENTENCE
    labeled = _model_texts(tmp_path)
    by_label = dict(labeled)
    assert EXPECTED_SENTENCE in by_label["tool:record_global_rule"]
    assert EXPECTED_SENTENCE in by_label["briefing"]
    blob = "\n".join(text for _label, text in labeled)
    assert EXPECTED_SENTENCE in blob
    hits = [
        f"{label}: {match.group(0)}"
        for label, text in labeled
        for match in _BANNED_RE.finditer(text)
    ]
    assert hits == []


def test_graph_building_py_does_not_name_literature_files():
    """Top-level names under the literature root. Nested format files are not sources."""
    root = default_documents_root()
    if not root.is_dir():
        pytest.skip("literature folder is not present")
    names = sorted(
        child.name
        for child in root.iterdir()
        if not child.name.startswith(".") and child.name not in {".git"}
    )
    if not names:
        pytest.skip("literature folder has no entries")
    src = Path(__file__).resolve().parents[2] / "src" / "graph_building"
    offenders: list[str] = []
    for path in sorted(src.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for name in names:
            if name in text:
                offenders.append(f"{path.name}: {name}")
    assert offenders == []


def test_discovery_accepts_an_arbitrary_source_set(tmp_path: Path, monkeypatch):
    root = tmp_path / "literature"
    _write_book(root, "Cedar_Notes", "V1", "first cedar edition")
    _write_book(root, "Cedar_Notes", "V2", "later cedar edition")
    _write_book(root, "Northwind_Manual", "V1", "northwind")
    monkeypatch.setattr("graph_building.corpus.load_preferred_versions", lambda path=None: {"Cedar_Notes": "V1"})
    monkeypatch.setattr("graph_building.corpus.load_builder_enabled_sources", lambda path=None: None)

    catalog = scan_corpus(root, apply_run_filter=False)
    assert {item.name for item in catalog.files} == {"Cedar_Notes", "Northwind_Manual"}
    cedar = catalog.by_name("Cedar_Notes")
    assert cedar is not None
    assert cedar.latest_version == "V1"
    assert cedar.jsonl_path == (
        root / "Cedar_Notes" / "generated_documents" / "V1" / "book_documents.jsonl"
    )
    north = catalog.by_name("Northwind_Manual")
    assert north is not None
    assert north.latest_version == "V1"

    selection = tmp_path / "source_selection.json"
    selection.write_text(
        json.dumps({"files": [{"name": "Northwind_Manual", "version": "V1", "sections": [0]}]}),
        encoding="utf-8",
    )
    loaded = load_source_selection(selection)
    assert loaded.names == {"Northwind_Manual"}
    assert loaded.versions_of("Northwind_Manual") == ["V1"]

    monkeypatch.setenv(SOURCE_SELECTION_ENV, str(selection))
    filtered = scan_corpus(root)
    assert [item.name for item in filtered.files] == ["Northwind_Manual"]
    assert filtered.by_name("Northwind_Manual").latest_version == "V1"

    rows = snapshot_builder_selection(root)
    by_name = {row["name"]: row["version"] for row in rows}
    assert by_name == {"Cedar_Notes": "V1", "Northwind_Manual": "V1"}
