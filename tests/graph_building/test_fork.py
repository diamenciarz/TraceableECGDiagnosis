import json
from pathlib import Path

from langchain_core.documents import Document

from graph_building.GraphBuilder import GraphBuilder
from graph_building.checkpointing import CheckpointManager
from graph_building.corpus import CorpusFile, SourceCatalog, classify_file_status, load_jsonl_sections
from graph_building.runner import apply_fork, fork_instructions, resolve_parent_run

from tests.graph_building.span_factory import quotes
from graph_building.run_state import (
    RunState,
    discard_run_state,
    labelled_manifests,
    persist_run,
    state_dir,
)
from graph_building.tools import (
    get_sections_tool,
    list_files_tool,
    list_unprocessed_sections_tool,
    list_versions_tool,
)


def _write_jsonl(path: Path, sections: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for index, (title, content) in enumerate(sections):
            handle.write(
                json.dumps(
                    {
                        "page_content": content,
                        "metadata": {"index": index, "title": title},
                    }
                )
                + "\n"
            )


def _corpus(tmp_path: Path) -> SourceCatalog:
    """BookA V1+V2 (updated), BookB V1 (new), BookC V1 (existing)."""
    a_v1 = tmp_path / "BookA" / "generated_documents" / "V1" / "book_documents.jsonl"
    a_v2 = tmp_path / "BookA" / "generated_documents" / "V2" / "book_documents.jsonl"
    b_v1 = tmp_path / "BookB" / "generated_documents" / "V1" / "book_documents.jsonl"
    c_v1 = tmp_path / "BookC" / "generated_documents" / "V1" / "book_documents.jsonl"
    _write_jsonl(a_v1, [("Old A", "old claim about STEMI")])
    _write_jsonl(a_v2, [("New A", "corrected claim about STEMI")])
    _write_jsonl(b_v1, [("Paper B", "new paper content")])
    _write_jsonl(c_v1, [("Old C", "already extracted")])
    return SourceCatalog(
        documents_root=tmp_path,
        files=[
            CorpusFile("BookA", "V2", ("V1", "V2"), a_v2),
            CorpusFile("BookB", "V1", ("V1",), b_v1),
            CorpusFile("BookC", "V1", ("V1",), c_v1),
        ],
    )


def _parent_run(tmp_path: Path) -> Path:
    parent = tmp_path / "runs" / "run_parent"
    parent.mkdir(parents=True)
    gb = GraphBuilder()
    gb.define_diagnosis_node("STEMI", "stemi", ["BookC/V1/0"], quote=quotes(gb, {"BookC/V1/0": "stemi"}))
    state = RunState.load(parent)
    state.attach_graph(gb)
    persist_run(parent)
    discard_run_state(parent)
    (parent / "source_catalog.json").write_text(
        json.dumps(
            {
                "files": [
                    {"name": "BookC", "latest_version": "V1"},
                    {"name": "BookA", "latest_version": "V1"},
                ]
            }
        ),
        encoding="utf-8",
    )
    return parent


def _latest_docs(catalog: SourceCatalog) -> list[Document]:
    documents: list[Document] = []
    for item in catalog.files:
        documents.extend(
            load_jsonl_sections(item.jsonl_path, file_name=item.name, version=item.latest_version)
        )
    return documents


def test_fork_loads_parent_node_count(tmp_path: Path):
    parent = _parent_run(tmp_path)
    parent_gb = GraphBuilder()
    parent_state = RunState.load(parent)
    parent_state.attach_graph(parent_gb)
    parent_count = parent_gb.G.number_of_nodes()
    assert parent_gb.G.has_node("STEMI")

    child_run = tmp_path / "runs" / "run_child"
    child_run.mkdir(parents=True)
    child_gb = GraphBuilder()
    ckpt = CheckpointManager(
        run_path=child_run,
        kg_builder=child_gb,
        memory_file=child_run / "memory.json",
        skills_dir=child_run / "skills",

    )
    catalog = _corpus(tmp_path)
    result = apply_fork(
        child_gb,
        ckpt,
        "run_parent",
        child_run,
        catalog=catalog,
        runs_dir=tmp_path / "runs",
    )
    assert child_gb.G.number_of_nodes() == parent_count
    assert child_gb.G.has_node("STEMI")
    assert child_gb.G.nodes["STEMI"]["sources"] == ["BookC/V1/0"]
    assert result["extra"]["parent_run"] == "run_parent"
    assert result["extra"]["parent_node_count"] == parent_count
    assert result["file_status"]["BookA"]["status"] == "updated"
    assert result["file_status"]["BookB"]["status"] == "new"
    assert result["file_status"]["BookC"]["status"] == "existing"
    assert not (child_run / "Graph.graphml").exists()
    assert state_dir(child_run).is_dir()
    labels = [name for _version, name, _payload in labelled_manifests(child_run)]
    assert any("forked_from_run_parent" in name for name in labels)
    discard_run_state(parent)
    discard_run_state(child_run)


def test_resolve_parent_missing_graph(tmp_path: Path):
    (tmp_path / "runs" / "run_empty").mkdir(parents=True)
    try:
        resolve_parent_run("run_empty", runs_dir=tmp_path / "runs")
        assert False, "expected FileNotFoundError"
    except FileNotFoundError as exc:
        assert "manifest" in str(exc)


def test_list_files_marks_new_and_existing(tmp_path: Path):
    catalog = _corpus(tmp_path)
    file_status = classify_file_status(
        catalog,
        {
            "files": [
                {"name": "BookA", "latest_version": "V1"},
                {"name": "BookC", "latest_version": "V1"},
            ]
        },
    )
    payload = json.loads(list_files_tool(catalog, file_status).invoke({}))
    assert "operator-selected" in payload["note"]
    rows = payload["files"]
    by_name = {row["file_name"]: row for row in rows}
    assert by_name["BookA"]["status"] == "updated"
    assert by_name["BookA"]["parent_version"] == "V1"
    assert by_name["BookA"]["current_version"] == "V2"
    assert "version" not in by_name["BookA"]
    assert "note" not in by_name["BookA"]
    assert by_name["BookB"]["status"] == "new"
    assert by_name["BookC"]["status"] == "existing"
    assert "V1" in by_name["BookA"]["available_versions"]
    assert "V2" in by_name["BookA"]["available_versions"]


def test_list_unprocessed_skips_existing(tmp_path: Path):
    catalog = _corpus(tmp_path)
    documents = _latest_docs(catalog)
    file_status = classify_file_status(
        catalog,
        {
            "files": [
                {"name": "BookA", "latest_version": "V1"},
                {"name": "BookC", "latest_version": "V1"},
            ]
        },
    )
    text = list_unprocessed_sections_tool(documents, None, file_status).invoke({})
    assert "BookB/V1/0" in text
    assert "BookA/V2/0" in text
    assert "BookC/" not in text


def test_list_versions_and_open_old_section(tmp_path: Path):
    catalog = _corpus(tmp_path)
    documents = _latest_docs(catalog)
    payload = json.loads(list_versions_tool(catalog).invoke({"file": "data/BookA"}))
    assert payload["current_version"] == "V2"
    assert "preferred_version" not in payload
    versions = {row["version"]: row for row in payload["versions"]}
    assert versions["V2"]["preferred_for_graph"] is True
    assert versions["V1"]["preferred_for_graph"] is False

    tool = get_sections_tool(documents, catalog)
    old = tool.invoke({"file": "BookA", "sections": "0", "version": "V1"})
    new = tool.invoke({"file": "BookA", "sections": 0})
    assert "old claim about STEMI" in old
    assert "corrected claim about STEMI" in new


def test_fork_instructions_mention_alignment():
    text = fork_instructions(
        {
            "fork": {"parent_run": "run_parent"},
            "file_status": {
                "BookB": {
                    "status": "new",
                    "latest_version": "V1",
                    "parent_version": None,
                    "available_versions": ["V1"],
                    "virtual_path": "data/BookB",
                }
            },
        }
    )
    assert "forks `run_parent`" in text
    assert "- updated:" in text
    assert "query_node_names" in text
    assert "list_versions" in text
    assert "BookB" in text
    orch = fork_instructions({"fork": {"parent_run": "run_parent"}}, orchestrator=True)
    assert "Spawn research sub-agents on new and updated files only" in orch
    single = fork_instructions({"fork": {"parent_run": "run_parent"}}, single_agent=True)
    assert "Delete inherited nodes those editions contradict" in single
    assert "you decide what is true" in single
    scratch = fork_instructions({})
    assert "from-scratch" in scratch
    scratch_v5 = fork_instructions({}, get_sections=False)
    assert "from-scratch" in scratch_v5
    assert "get_sections" not in scratch_v5
    assert "list_files and list_sections" in scratch_v5
    assert scratch_v5.count("current_version of each file is the operator-selected edition") == 1
    v5 = fork_instructions(
        {"fork": {"parent_run": "run_parent"}},
        single_agent=True,
        get_sections=False,
    )
    assert "get_sections" not in v5
    assert "list_versions" not in v5
    assert "find_sections_about" not in v5
    assert "Pass a section id to ask_sections." in v5
    assert "list both parent_version and current_version with list_sections" in v5
    assert "find_sections" in v5
