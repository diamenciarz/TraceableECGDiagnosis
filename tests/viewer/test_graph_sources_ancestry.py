"""Fork ancestry, per-version node counts, main edition and per-version section history."""

import json
from pathlib import Path

import networkx as nx
import pytest

from app.book_service import get_book_payload, section_history_for_graph
from app.graph_sources import (
    STATUS_CITED,
    STATUS_CITED_IN_ANCESTOR,
    STATUS_READ_NOT_CITED,
    STATUS_SELECTED_NOT_CITED,
    fork_ancestry,
    resolve_graph_ref,
    sources_for_graph_file,
)


@pytest.fixture(autouse=True)
def _isolate_preferred_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.literature.load_preferred_versions", lambda path=None: {})


def _write_jsonl(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"page_content": f"{text} {i}", "metadata": {"index": i, "title": f"S{i}", "heading_level": 1}}
        for i in range(2)
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _corpus(root: Path) -> Path:
    docs = root / "literature"
    for version in ("V1", "V2", "V3"):
        _write_jsonl(docs / "BookA" / "generated_documents" / version / "book_documents.jsonl", f"A {version}")
    _write_jsonl(docs / "BookB" / "generated_documents" / "V1" / "book_documents.jsonl", "B V1")
    return docs


def _graph(path: Path, node_sources: dict[str, list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    graph = nx.DiGraph()
    for node, sources in node_sources.items():
        graph.add_node(node, type="Rule", sources=str(sources))
    nx.write_graphml(graph, path)


def _json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _selection(folder: Path, files: dict[str, str]) -> None:
    _json(folder / "source_selection.json", {"files": [{"name": n, "version": v} for n, v in files.items()]})


def _history(folder: Path, events: list[dict]) -> None:
    _json(folder / "node_history.json", {"schema_version": 2, "events": events})


@pytest.fixture()
def chain(tmp_path: Path):
    """grand (BookA V1, BookB V1) -> parent checkpoint (BookA V2) -> child (BookA V3)."""
    docs = _corpus(tmp_path)
    runs = tmp_path / "runs"

    grand = runs / "run_20261001_000000_grand"  # renamed after the run
    _graph(grand / "Graph.graphml", {"g1": ["BookA/V1/0"], "g2": ["BookA/V1/1"], "g3": ["BookB/V1/0"]})
    _selection(grand, {"BookA": "V1", "BookB": "V1"})

    parent = runs / "run_parent"
    checkpoint = parent / "checkpoints" / "0002_final"
    _graph(parent / "Graph.graphml", {"p1": ["BookA/V2/0"]})
    _graph(checkpoint / "Graph.graphml", {"g1": ["BookA/V1/0"], "p1": ["BookA/V2/0"]})
    _selection(parent, {"BookA": "V2"})
    # Started fork: manifest written by the runner (Windows path from another machine, old name).
    _json(
        parent / "run_manifest.json",
        {
            "run_path": "D:\\\\Thesis\\\\ECGPipeline\\\\data\\\\graph_building\\\\runs\\\\run_parent",
            "extra": {
                "fork": {
                    "parent_run": "run_20261001_000000",
                    "parent_graph": "D:\\\\Thesis\\\\ECGPipeline\\\\data\\\\graph_building\\\\runs\\\\run_20261001_000000\\\\Graph.graphml",
                }
            },
        },
    )

    child = runs / "run_child"
    _graph(child / "Graph.graphml", {"g1": ["BookA/V1/0"], "p1": ["BookA/V2/0"], "c1": ["BookA/V3/0"], "c2": ["BookA/V3/1"]})
    _selection(child, {"BookA": "V3"})
    # Prepared fork: continuation names the parent; manifest is the parent's copy.
    _json(child / "continuation.json", {"status": "forked", "extra": {"inherited_from": "run_parent/checkpoints/0002_final"}})
    (child / "run_manifest.json").write_text((parent / "run_manifest.json").read_text(), encoding="utf-8")
    _history(
        child,
        [
            {"event_id": "e1", "op": "created", "node": "g1", "sources": ["BookA/V1/0"], "quotes": []},
            {"event_id": "e2", "op": "created", "node": "p1", "sources": ["BookA/V2/0"], "quotes": []},
            {"event_id": "e3", "op": "created", "node": "c1", "sources": ["BookA/V3/0"], "quotes": []},
        ],
    )
    return docs, runs, grand, parent, checkpoint, child


def test_ancestry_walks_continuation_manifest_and_renamed_runs(chain):
    _docs, runs, _grand, _parent, _checkpoint, child = chain
    links = fork_ancestry(child / "Graph.graphml", runs)
    assert [link.graph_path for link in links] == [
        "run_child/Graph.graphml",
        "run_parent/checkpoints/0002_final/Graph.graphml",
        "run_20261001_000000_grand/Graph.graphml",
    ]
    assert [link.found_via for link in links] == [
        "loaded",
        "continuation.inherited_from",
        "run_manifest.fork.parent_graph",
    ]


def test_copied_parent_manifest_is_not_mistaken_for_own(chain):
    """Without continuation, the child's copied manifest must not skip a generation."""
    _docs, runs, _grand, _parent, _checkpoint, child = chain
    (child / "continuation.json").unlink()
    assert [link.graph_path for link in fork_ancestry(child / "Graph.graphml", runs)] == ["run_child/Graph.graphml"]


def test_forked_checkpoint_name_and_cycles(tmp_path: Path):
    runs = tmp_path / "runs"
    _graph(runs / "run_a" / "Graph.graphml", {})
    _graph(runs / "run_b" / "Graph.graphml", {})
    (runs / "run_b" / "checkpoints" / "0000_forked_from_run_a").mkdir(parents=True)
    _json(runs / "run_a" / "continuation.json", {"inherited_from": "run_b"})  # corrupt: a cycle
    links = fork_ancestry(runs / "run_b" / "Graph.graphml", runs)
    assert [link.run for link in links] == ["run_b", "run_a"]
    assert links[1].found_via == "checkpoint.forked_from"


def test_resolve_graph_ref_variants(tmp_path: Path):
    runs = tmp_path / "data" / "graph_building" / "runs"
    _graph(runs / "run_x_renamed" / "checkpoints" / "0001" / "Graph.graphml", {})
    expected = runs / "run_x_renamed" / "checkpoints" / "0001" / "Graph.graphml"
    assert resolve_graph_ref("run_x/checkpoints/0001", runs) == expected
    assert resolve_graph_ref("data/graph_building/runs/run_x/checkpoints/0001/Graph.graphml", runs) == expected
    assert resolve_graph_ref("C:\\\\elsewhere\\\\runs\\\\run_x\\\\checkpoints\\\\0001", runs) == expected
    assert resolve_graph_ref("../etc", runs) is None
    assert resolve_graph_ref("", runs) is None


def test_versions_counts_main_and_origin(chain):
    docs, runs, *_rest, child = chain
    used = sources_for_graph_file(child / "Graph.graphml", runs, docs)
    book_a = used.by_name()["BookA"]
    assert book_a.versions == ("V1", "V2", "V3")
    assert book_a.main_version == "V3"
    details = {d.version: d for d in book_a.version_details}
    assert {v: d.node_count for v, d in details.items()} == {"V1": 1, "V2": 1, "V3": 2}
    assert [d.version for d in book_a.version_details if d.is_main] == ["V3"]
    assert details["V1"].origin_run == "run_20261001_000000_grand"
    assert details["V2"].origin_run == "run_parent/checkpoints/0002_final"
    assert details["V3"].origin_run == "run_child"
    grand_counts = {c.run: c.node_count for c in details["V1"].ancestor_counts}
    assert grand_counts == {"run_parent/checkpoints/0002_final": 1, "run_20261001_000000_grand": 2}
    assert all(d.status == STATUS_CITED for d in details.values())
    # BookB: only the grandparent selected and cited it; nothing in the child cites it.
    book_b = used.by_name()["BookB"].version_details[0]
    assert (book_b.node_count, book_b.status) == (0, STATUS_CITED_IN_ANCESTOR)
    assert "fork_ancestry" in used.basis


def test_selected_not_cited_and_read_hook(chain, monkeypatch: pytest.MonkeyPatch):
    docs, runs, grand, *_rest, child = chain
    _selection(grand, {"BookA": "V1", "BookB": "V1", "BookC": "V1"})
    used = sources_for_graph_file(child / "Graph.graphml", runs, docs)
    book_c = used.by_name()["BookC"].version_details[0]
    assert (book_c.node_count, book_c.status, book_c.status_label) == (0, STATUS_SELECTED_NOT_CITED, "selected, not cited")
    assert book_c.available is False

    monkeypatch.setattr(
        "app.graph_sources.read_versions_of_run",
        lambda folders: {"BookC": {"V1"}, "BookD": {"V2"}} if folders[0].name == "run_child" else {},
    )
    used = sources_for_graph_file(child / "Graph.graphml", runs, docs)
    assert used.by_name()["BookC"].version_details[0].status_label == "read, not cited"
    assert used.by_name()["BookD"].version_details[0].status == STATUS_READ_NOT_CITED


def test_book_payload_defaults_to_main_and_lists_all_versions(chain):
    docs, runs, *_rest, child = chain
    payload = get_book_payload(docs, "book_documents.jsonl", runs, None, graph_relative_path="run_child/Graph.graphml", scope="graph")
    book_a = next(d for d in payload.documents if d.file_name == "BookA")
    assert book_a.version == "V3"
    assert book_a.versions == ["V1", "V2", "V3"]
    assert set(book_a.sections_by_version) == {"V1", "V2", "V3"}
    assert [(o.version, o.node_count, o.is_main) for o in book_a.version_options] == [
        ("V1", 1, False),
        ("V2", 1, False),
        ("V3", 2, True),
    ]
    # Section history is per edition because section ids carry the version.
    by_id = {s.metadata.source_id: s for v in book_a.sections_by_version.values() for s in v}
    assert [m.details["node"] for m in by_id["BookA/V1/0"].agent_reasoning] == ["g1"]
    assert [m.details["node"] for m in by_id["BookA/V3/0"].agent_reasoning] == ["c1"]
    assert by_id["BookA/V3/1"].agent_reasoning == []
    assert [d.file_name for d in payload.documents] == ["BookA", "BookB"]


def test_section_history_filter(chain):
    _docs, runs, *_rest, child = chain
    graph = child / "Graph.graphml"
    assert set(section_history_for_graph(graph, runs)) == {"BookA/V1/0", "BookA/V2/0", "BookA/V3/0"}
    assert set(section_history_for_graph(graph, runs, version="V2")) == {"BookA/V2/0"}
    assert set(section_history_for_graph(graph, runs, source="BookA", version="V3")) == {"BookA/V3/0"}
    assert section_history_for_graph(graph, runs, source="BookB") == {}


def test_section_history_api(chain, monkeypatch: pytest.MonkeyPatch):
    from fastapi.testclient import TestClient

    from app import main

    docs, runs, *_rest, child = chain
    monkeypatch.setattr(type(main.settings), "documents_root_resolved", property(lambda self: docs))
    monkeypatch.setattr(type(main.settings), "graph_root_resolved", property(lambda self: runs))
    client = TestClient(main.app)
    body = client.get(
        "/api/graph/section-history",
        params={"path": "run_child/Graph.graphml", "source": "BookA", "version": "V1"},
    ).json()
    assert list(body["sections"]) == ["BookA/V1/0"]
    assert body["sections"]["BookA/V1/0"][0]["details"]["node"] == "g1"
    sources = client.get("/api/graph/sources", params={"path": "run_child/Graph.graphml"}).json()
    assert len(sources["ancestry"]) == 3
