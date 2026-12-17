import json
from pathlib import Path

import pytest

from app.book_service import (
    get_book_payload,
    get_run_selected_book,
    is_internal_graph_write,
    run_directory_for_graph,
)


@pytest.fixture(autouse=True)
def _isolate_preferred_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.literature.load_preferred_versions", lambda path=None: {})


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _span(section_id: str, text: str) -> dict:
    return {
        "text": text,
        "source_id": section_id.split("/")[0],
        "source_version": "1",
        "section_id": section_id,
        "section": "Synthetic",
        "start": 0,
        "end": len(text),
        "span_kind": "verbatim",
    }


def test_book_payload_loads_all_files_and_versions(tmp_path: Path):
    root = tmp_path / "ocr"
    a_v1 = root / "BookA" / "generated_documents" / "V1" / "book_documents.jsonl"
    a_v2 = root / "BookA" / "generated_documents" / "V2" / "book_documents.jsonl"
    b_v1 = root / "BookB" / "generated_documents" / "V1" / "book_documents.jsonl"
    _write_jsonl(
        a_v1,
        [
            {
                "page_content": "old intro",
                "metadata": {
                    "index": 0,
                    "title": "Introduction",
                    "heading_level": 1,
                    "heading_path": "Introduction",
                },
            }
        ],
    )
    _write_jsonl(
        a_v2,
        [
            {
                "page_content": "new intro",
                "metadata": {
                    "index": 0,
                    "title": "Introduction",
                    "heading_level": 1,
                    "heading_path": "Introduction",
                },
            },
            {
                "page_content": "added chapter",
                "metadata": {
                    "index": 1,
                    "title": "New chapter",
                    "heading_level": 1,
                    "heading_path": "New chapter",
                },
            },
        ],
    )
    _write_jsonl(
        b_v1,
        [
            {
                "page_content": "paper",
                "metadata": {
                    "index": 0,
                    "title": "Paper",
                    "heading_level": 1,
                    "heading_path": "Paper",
                },
            }
        ],
    )

    payload = get_book_payload(root, "book_documents.jsonl", tmp_path, None)
    names = [item.file_name for item in payload.documents]
    assert names == ["BookA", "BookB"]
    book_a = payload.documents[0]
    assert book_a.version == "V2"
    assert book_a.versions == ["V1", "V2"]
    assert len(book_a.sections) == 2
    assert book_a.sections[0].metadata.source_id == "BookA/V2/0"
    assert "V1" in book_a.sections_by_version
    assert book_a.sections_by_version["V1"][0].page_content == "old intro"
    assert book_a.sections_by_version["V2"][0].page_content == "new intro"
    book_b = payload.documents[1]
    assert book_b.sections[0].metadata.source_id == "BookB/V1/0"
    assert payload.sections[0].metadata.file_name == "BookA"


def test_book_payload_reports_original_format(tmp_path: Path):
    root = tmp_path / "ocr"
    samples = (
        ("Guide", "original.md", "markdown"),
        ("Scan", "original.pdf", "pdf"),
        ("Notes", "original.txt", "text"),
    )
    for name, original, _fmt in samples:
        _write_jsonl(
            root / name / "generated_documents" / "V1" / "book_documents.jsonl",
            [
                {
                    "page_content": "synthetic section",
                    "metadata": {
                        "index": 0,
                        "title": "Synthetic",
                        "heading_level": 1,
                        "heading_path": "Synthetic",
                    },
                }
            ],
        )
        (root / name / original).write_bytes(b"synthetic\n")

    payload = get_book_payload(root, "book_documents.jsonl", tmp_path, None)
    by_name = {item.file_name: item.original_format for item in payload.documents}
    assert by_name == {"Guide": "markdown", "Notes": "text", "Scan": "pdf"}


def test_internal_graph_write_filter():
    assert is_internal_graph_write("_p24")
    assert is_internal_graph_write("probe_25")
    assert is_internal_graph_write("add_or_update_edge")
    assert is_internal_graph_write("_quote_probe_V2_16")
    assert not is_internal_graph_write("Proximal_LAD_occlusion")


def test_run_directory_for_graph_uses_run_root_for_main_and_checkpoint(tmp_path: Path):
    run_dir = tmp_path / "run_demo"
    checkpoint_graph = run_dir / "checkpoints" / "0013_phase_rules_done" / "Graph.graphml"
    main_graph = run_dir / "Graph.graphml"
    checkpoint_graph.parent.mkdir(parents=True)
    checkpoint_graph.write_text("<graphml/>", encoding="utf-8")
    main_graph.write_text("<graphml/>", encoding="utf-8")

    assert run_directory_for_graph(main_graph, tmp_path) == run_dir.resolve()
    assert run_directory_for_graph(checkpoint_graph, tmp_path) == run_dir.resolve()


def test_book_payload_loads_sibling_node_history_only(tmp_path: Path):
    documents_root = tmp_path / "ocr"
    jsonl = (
        documents_root
        / "ECG_Emergency_Decision_Making"
        / "generated_documents"
        / "V2"
        / "book_documents.jsonl"
    )
    _write_jsonl(
        jsonl,
        [
            {
                "page_content": "proximal LAD text",
                "metadata": {
                    "index": 24,
                    "title": "Occlusion Proximal to the First Septal",
                    "heading_level": 1,
                    "heading_path": "Occlusion Proximal",
                },
            }
        ],
    )

    run_dir = tmp_path / "run_demo"
    checkpoint_dir = run_dir / "checkpoints" / "0013_phase_rules_done"
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / "Graph.graphml").write_text("<graphml/>", encoding="utf-8")
    (run_dir / "Graph.graphml").write_text("<graphml/>", encoding="utf-8")

    source_id = "ECG_Emergency_Decision_Making/V2/24"
    run_history = {
        "schema_version": 2,
        "events": [
            {
                "event_id": "e1",
                "op": "created",
                "node": "Proximal_LAD_occlusion",
                "tool": "apply_findings",
                "at": "2026-09-13T00:00:00+00:00",
                "agent": "V7",
                "thoughts": "Run-root thought should not leak into checkpoint view.",
                "quotes": [_span(source_id, "proximal LAD text")],
                "sources": [source_id],
                "details": {},
            }
        ],
    }
    checkpoint_history = {
        "schema_version": 2,
        "events": [
            {
                "event_id": "e1",
                "op": "created",
                "node": "Proximal_LAD_occlusion",
                "tool": "apply_findings",
                "at": "2026-09-13T00:00:00+00:00",
                "agent": "V7",
                "thoughts": "Basal LV ischemia.",
                "quotes": [_span(source_id, "proximal LAD text")],
                "sources": [source_id],
                "details": {},
            }
        ],
    }
    (run_dir / "node_history.json").write_text(json.dumps(run_history), encoding="utf-8")
    (checkpoint_dir / "node_history.json").write_text(
        json.dumps(checkpoint_history), encoding="utf-8"
    )

    main_payload = get_book_payload(
        documents_root,
        "book_documents.jsonl",
        tmp_path,
        None,
        graph_relative_path="run_demo/Graph.graphml",
    )
    assert main_payload.sections[0].agent_reasoning[0].details["node"] == "Proximal_LAD_occlusion"

    checkpoint_payload = get_book_payload(
        documents_root,
        "book_documents.jsonl",
        tmp_path,
        None,
        graph_relative_path="run_demo/checkpoints/0013_phase_rules_done/Graph.graphml",
    )
    section = checkpoint_payload.sections[0]
    assert section.metadata.source_id == source_id
    assert len(section.agent_reasoning) == 1
    assert section.agent_reasoning[0].content == ""
    assert section.agent_reasoning[0].details["node"] == "Proximal_LAD_occlusion"
    assert section.agent_reasoning[0].details["graph_writes"] == ["Proximal_LAD_occlusion"]


def test_checkpoint_without_sibling_history_does_not_use_run_root(tmp_path: Path):
    documents_root = tmp_path / "ocr"
    jsonl = (
        documents_root
        / "ECG_Emergency_Decision_Making"
        / "generated_documents"
        / "V2"
        / "book_documents.jsonl"
    )
    _write_jsonl(
        jsonl,
        [
            {
                "page_content": "proximal LAD text",
                "metadata": {
                    "index": 24,
                    "title": "Occlusion Proximal",
                    "heading_level": 1,
                    "heading_path": "Occlusion Proximal",
                },
            }
        ],
    )
    run_dir = tmp_path / "run_demo"
    checkpoint_dir = run_dir / "checkpoints" / "0001_phase_symptoms_done"
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / "Graph.graphml").write_text("<graphml/>", encoding="utf-8")
    (run_dir / "Graph.graphml").write_text("<graphml/>", encoding="utf-8")
    (run_dir / "node_history.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "events": [
                    {
                        "event_id": "e1",
                        "op": "created",
                        "node": "STEMI",
                        "thoughts": "Should not appear.",
                        "quotes": [],
                        "sources": ["ECG_Emergency_Decision_Making/V2/24"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    payload = get_book_payload(
        documents_root,
        "book_documents.jsonl",
        tmp_path,
        None,
        graph_relative_path="run_demo/checkpoints/0001_phase_symptoms_done/Graph.graphml",
    )
    assert payload.sections[0].agent_reasoning == []


def test_book_payload_lists_node_history_writes(tmp_path: Path):
    documents_root = tmp_path / "ocr"
    source_id = "ECG_Emergency_Decision_Making/V2/24"
    jsonl = (
        documents_root
        / "ECG_Emergency_Decision_Making"
        / "generated_documents"
        / "V2"
        / "book_documents.jsonl"
    )
    _write_jsonl(
        jsonl,
        [
            {
                "page_content": "proximal LAD text",
                "metadata": {
                    "index": 24,
                    "title": "Occlusion Proximal",
                    "heading_level": 1,
                    "heading_path": "Occlusion Proximal",
                    "source_id": source_id,
                },
            }
        ],
    )
    run_dir = tmp_path / "run_demo"
    run_dir.mkdir()
    (run_dir / "Graph.graphml").write_text("<graphml/>", encoding="utf-8")
    (run_dir / "node_history.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "events": [
                    {
                        "event_id": "e1",
                        "op": "created",
                        "node": "rca_occlusion",
                        "thoughts": "Encode RCA from this section.",
                        "quotes": [_span(source_id, "proximal LAD text")],
                        "sources": [source_id],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    payload = get_book_payload(
        documents_root,
        "book_documents.jsonl",
        tmp_path,
        None,
        graph_relative_path="run_demo/Graph.graphml",
    )
    reasoning = payload.sections[0].agent_reasoning
    assert len(reasoning) == 1
    assert reasoning[0].content == ""
    assert reasoning[0].details["kind"] == "node_history"
    assert reasoning[0].details["node"] == "rca_occlusion"
    assert reasoning[0].details["quote_spans"] == ['"proximal LAD text"']


def _two_version_book(root: Path) -> None:
    _write_jsonl(
        root / "BookA" / "generated_documents" / "V1" / "book_documents.jsonl",
        [
            {
                "page_content": "old intro",
                "metadata": {
                    "index": 0,
                    "title": "Introduction",
                    "heading_level": 1,
                    "heading_path": "Introduction",
                },
            }
        ],
    )
    _write_jsonl(
        root / "BookA" / "generated_documents" / "V2" / "book_documents.jsonl",
        [
            {
                "page_content": "new intro",
                "metadata": {
                    "index": 0,
                    "title": "Introduction",
                    "heading_level": 1,
                    "heading_path": "Introduction",
                },
            }
        ],
    )


def test_book_payload_uses_graph_catalog_version(tmp_path: Path):
    root = tmp_path / "ocr"
    _two_version_book(root)
    run_dir = tmp_path / "run_demo"
    run_dir.mkdir()
    (run_dir / "Graph.graphml").write_text("<graphml/>", encoding="utf-8")
    (run_dir / "source_catalog.json").write_text(
        json.dumps(
            {
                "files": [
                    {"name": "BookA", "latest_version": "V1"},
                ]
            }
        ),
        encoding="utf-8",
    )

    payload = get_book_payload(
        root,
        "book_documents.jsonl",
        tmp_path,
        None,
        graph_relative_path="run_demo/Graph.graphml",
    )
    book_a = payload.documents[0]
    assert book_a.version == "V1"
    assert book_a.sections[0].page_content == "old intro"
    assert book_a.sections[0].metadata.source_id == "BookA/V1/0"
    assert "V2" in book_a.sections_by_version


def test_book_payload_uses_citation_versions_when_catalog_missing(tmp_path: Path):
    root = tmp_path / "ocr"
    _two_version_book(root)
    run_dir = tmp_path / "run_demo"
    run_dir.mkdir()
    (run_dir / "Graph.graphml").write_text("<graphml/>", encoding="utf-8")
    (run_dir / "node_history.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "events": [
                    {
                        "event_id": "e1",
                        "op": "created",
                        "node": "STEMI",
                        "sources": ["BookA/V1/0"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    payload = get_book_payload(
        root,
        "book_documents.jsonl",
        tmp_path,
        None,
        graph_relative_path="run_demo/Graph.graphml",
    )
    assert payload.documents[0].version == "V1"
    assert payload.documents[0].sections[0].page_content == "old intro"


def test_book_payload_uses_preferred_version_without_graph(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    root = tmp_path / "ocr"
    _two_version_book(root)
    monkeypatch.setattr(
        "app.literature.load_preferred_versions",
        lambda path=None: {"BookA": "V1"},
    )
    payload = get_book_payload(root, "book_documents.jsonl", tmp_path, None)
    assert payload.documents[0].version == "V1"
    assert payload.documents[0].sections[0].page_content == "old intro"


def test_run_selected_book_includes_every_selected_section(tmp_path: Path):
    docs = tmp_path / "ocr"
    kept = docs / "KeptBook" / "generated_documents" / "V1" / "book_documents.jsonl"
    skipped = docs / "SkippedBook" / "generated_documents" / "V1" / "book_documents.jsonl"
    _write_jsonl(
        kept,
        [
            {
                "page_content": "first selected section",
                "metadata": {
                    "index": 0,
                    "title": "First",
                    "heading_level": 1,
                    "heading_path": "First",
                    "source_id": "KeptBook/V1/0",
                },
            },
            {
                "page_content": "second selected section",
                "metadata": {
                    "index": 1,
                    "title": "Second",
                    "heading_level": 1,
                    "heading_path": "Second",
                    "source_id": "KeptBook/V1/1",
                },
            },
        ],
    )
    _write_jsonl(
        skipped,
        [
            {
                "page_content": "not selected",
                "metadata": {
                    "index": 0,
                    "title": "Other",
                    "heading_level": 1,
                    "heading_path": "Other",
                    "source_id": "SkippedBook/V1/0",
                },
            }
        ],
    )
    run_dir = tmp_path / "run_selected"
    run_dir.mkdir()
    (run_dir / "source_catalog.json").write_text(
        json.dumps(
            {
                "documents_root": str(docs),
                "files": [
                    {
                        "name": "KeptBook",
                        "latest_version": "V1",
                        "jsonl_path": str(kept),
                    },
                    {
                        "name": "SkippedBook",
                        "latest_version": "V1",
                        "jsonl_path": str(skipped),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "source_selection.json").write_text(
        json.dumps({"files": [{"name": "KeptBook", "version": "V1", "sections": [0, 1]}]}),
        encoding="utf-8",
    )
    payload = get_run_selected_book(run_dir)
    assert payload.scope == "selection"
    assert [item.file_name for item in payload.documents] == ["KeptBook"]
    ids = [section.metadata.source_id for section in payload.documents[0].sections]
    assert ids == ["KeptBook/V1/0", "KeptBook/V1/1"]
    assert len(payload.sections) == 2
