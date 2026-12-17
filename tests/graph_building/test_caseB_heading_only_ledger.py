"""Case B / B7: a heading-only section is closed by the ledger, with no worker call (D-B7).

The ids are derived from the committed selection_current5.json and the real
ECG_Emergency_Decision_Making book_documents.jsonl, so the test cannot rot.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from graph_building.corpus import load_jsonl_sections
from graph_building.lead_worker import ask_sections
from graph_building.quote_spans import lookup_from_documents
from graph_building.runner import _load_agent_module
from graph_building.section_ledger import HEADING_ONLY, heading_only_folds, load_ledger, open_section_ids
from graph_building.source_selection import load_source_selection
from tests.graph_building.test_lead_worker import _tools

REPO = Path(__file__).resolve().parents[2]
V8 = REPO / "data" / "graph_building" / "agents" / "V8"
ED = "ECG_Emergency_Decision_Making"
JSONL = REPO / "data" / "literature" / ED / "generated_documents" / "V1" / "book_documents.jsonl"
EXPECTED = {6: 7, 11: 12, 61: 62, 76: 77, 82: 83}  # D-B7: heading-only id -> neighbour it folds into


def _allowed_documents() -> tuple[list[Any], set[int]]:
    selection = load_source_selection(V8 / "selection_current5.json")
    row = next(r for r in selection.rows if r.name == ED)
    documents = [
        document
        for document in load_jsonl_sections(JSONL, file_name=ED, version="V1")
        if int(document.metadata["index"]) in set(row.sections)
    ]
    return documents, set(row.sections)


def _empty_ids(documents: list[Any]) -> list[int]:
    return [int(d.metadata["index"]) for d in documents if not str(d.page_content or "").strip()]


def test_the_heading_only_ids_are_derived_from_the_new_selection_and_the_real_book():
    documents, allowed = _allowed_documents()
    assert _empty_ids(documents) == sorted(EXPECTED)  # 6, 11, 61, 76, 82 are in the list, 30/44/89 are cut
    assert set(EXPECTED) <= allowed and not allowed & {30, 44, 89}
    folds = {int(f["section_id"].rsplit("/", 1)[1]): int(f["into"].rsplit("/", 1)[1]) for f in heading_only_folds(documents)}
    assert folds == EXPECTED


def test_ledger_closes_them_without_a_worker_call_and_folds_the_title(tmp_path: Path):
    documents, _allowed = _allowed_documents()
    module = _load_agent_module("V8", V8)
    calls: list[str] = []
    module.prepare_ledger(tmp_path, documents)
    ledger = load_ledger(tmp_path)["sections"]
    ids = module.allowed_section_ids(documents)
    for heading, neighbour in EXPECTED.items():
        sid, into = f"{ED}/V1/{heading}", f"{ED}/V1/{neighbour}"
        entry = ledger[sid]
        assert entry["status"] == "done" and entry["reason"] == HEADING_ONLY and entry["folded_into"] == into
        assert entry["digest"].strip()
        assert sid in ids  # still in the allow-list (D-B7: not dropped)
        titles = [item["title"] for item in ledger[into]["folded_headings"]]
        assert titles and all(titles), titles
        assert ledger[into]["status"] == "pending"
    open_ids = open_section_ids(tmp_path, ids)
    assert not set(open_ids) & {f"{ED}/V1/{h}" for h in EXPECTED}  # nothing left to dispatch for them
    assert len(open_ids) == len(ids) - len(EXPECTED)
    assert calls == []  # seeding never calls a worker

    # The neighbour's worker sees the folded heading in its task; the heading's own section gets no worker.
    messages: dict[str, str] = {}

    def runner(**kwargs: Any) -> None:
        messages[kwargs["section_id"]] = kwargs["message"]
        tools = _tools(kwargs["tools"])
        tools["finalize"].invoke(
            {"digest": "Nothing here.", "answers": {q: "not_found_here" for q in kwargs["questions"]}}
        )

    neighbour = f"{ED}/V1/{EXPECTED[76]}"
    raw = ask_sections(
        tmp_path,
        [{"section_id": neighbour, "questions": ["What does it state?"]}],
        lookup=lookup_from_documents(documents),
        worker_runner=runner,
    )
    assert json.loads(raw)["results"][0]["ok"] is True, raw
    assert list(messages) == [neighbour]
    title = load_ledger(tmp_path)["sections"][neighbour]["folded_headings"][0]["title"]
    assert "Headings without text that belong to this section" in messages[neighbour]
    assert f"- {title}" in messages[neighbour]
