"""STA-194: builder threads, earlier findings, context by id, no cache."""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from ecgpipeline.worker_threads import THREAD_FILENAME, load_worker_thread, workers_root
from graph_building.context_editing import (
    WARNING_ID,
    closed_section_ids,
    open_section_result_tokens,
    priority_clear_candidates,
)
from graph_building.corpus import CorpusFile, SourceCatalog
from graph_building.lead_worker import (
    EARLIER_FINDINGS_HEADING,
    READ_ONLY_CONTEXT_HEADING,
    ask_sections,
    format_worker_id,
    validate_finding,
)
from graph_building.run_state import FINDINGS_STORE, store_payload
from graph_building.tools import list_sections_tool
from graph_building.workers import subagents_payload
from tests.graph_building.test_cache_markers import _ai, _tool
from tests.graph_building.test_context_editing import (
    WINDOW,
    ContextEditingMiddleware,
    _apply,
    _cost,
    _text,
)
from tests.graph_building.test_lead_worker import (
    BODY,
    NODE,
    SID,
    SID_B,
    _accepting_judge,
    _conflict_runner,
    _lookup,
    _not_found_runner,
    _question_request,
    _record,
    _tools,
    _zedq_graph,
)

OWN_BODY = "AAAAOWNQUOTEBBB"
CTX_BODY = "XXXXCTXQUOTEYYYY"
OWN_QUOTE = "OWNQUOTE"
CTX_QUOTE = "CTXQUOTE"
SID_CTX = "book/v9/9"


def test_builder_worker_saves_thread_and_subagents_reads_it(tmp_path: Path):
    lookup = _lookup({SID: _record(SID)})
    raw = ask_sections(
        tmp_path,
        [{"section_id": SID, "questions": ["What criterion does this section state?"]}],
        lookup=lookup,
        worker_runner=_not_found_runner(),
        graph=None,
    )
    payload = json.loads(raw)
    assert payload["results"][0]["ok"] is True
    worker_id = format_worker_id(1)
    thread = load_worker_thread(tmp_path, worker_id)
    assert thread
    assert (workers_root(tmp_path) / worker_id / THREAD_FILENAME).is_file()
    panel = subagents_payload(tmp_path)
    by_id = {row["id"]: row for row in panel["workers"]}
    assert by_id[worker_id]["has_thread"] is True
    assert panel["cache_hits"] == []


def test_repeat_ask_injects_labelled_earlier_findings(tmp_path: Path):
    lookup = _lookup({SID: _record(SID)})
    question = "What criterion does this section state?"
    seen: list[str] = []

    def runner(**kwargs):
        seen.append(str(kwargs.get("message") or ""))
        return _conflict_runner()(**kwargs)

    first = json.loads(
        ask_sections(
            tmp_path,
            [_question_request(SID, question, [NODE])],
            lookup=lookup,
            worker_runner=runner,
            graph=_zedq_graph(),
            finding_judge=_accepting_judge,
        )
    )
    assert first["results"][0]["ok"] is True
    finding_id = first["results"][0]["findings"][0]["id"]
    second = json.loads(
        ask_sections(
            tmp_path,
            [{"section_id": SID, "questions": [question]}],
            lookup=lookup,
            worker_runner=runner,
            graph=_zedq_graph(),
            finding_judge=_accepting_judge,
        )
    )
    assert second["results"][0]["ok"] is True
    assert EARLIER_FINDINGS_HEADING in seen[1]
    assert "not your own tool calls" in seen[1]
    assert finding_id in seen[1]
    assert question in seen[1]


def test_free_text_context_is_rejected(tmp_path: Path):
    lookup = _lookup({SID: _record(SID)})
    raw = json.loads(
        ask_sections(
            tmp_path,
            [
                {
                    "section_id": SID,
                    "questions": [
                        {
                            "question": "What criterion does this section state?",
                            "context": "A free-text briefing.",
                        }
                    ],
                }
            ],
            lookup=lookup,
            worker_runner=_not_found_runner(),
            graph=None,
        )
    )
    assert raw["results"][0]["ok"] is False
    assert "context" in raw["results"][0]["error"]
    assert "context_sections" in raw["results"][0]["error"]


def test_context_by_id_is_labelled_read_only_and_unknown_ids_list_valid(tmp_path: Path):
    lookup = _lookup(
        {
            SID: _record(SID, text=BODY),
            SID_CTX: _record(SID_CTX, text=CTX_BODY),
        }
    )
    question = "What criterion does this section state?"
    first = json.loads(
        ask_sections(
            tmp_path,
            [_question_request(SID, question, [NODE])],
            lookup=lookup,
            worker_runner=_conflict_runner(),
            graph=_zedq_graph(),
            finding_judge=_accepting_judge,
        )
    )
    finding_id = first["results"][0]["findings"][0]["id"]
    captured: dict[str, str] = {}

    def runner(**kwargs):
        captured["message"] = str(kwargs.get("message") or "")
        return _not_found_runner()(**kwargs)

    second = json.loads(
        ask_sections(
            tmp_path,
            [
                {
                    "section_id": SID,
                    "questions": ["What exception does this section state?"],
                    "context_sections": [SID_CTX],
                    "context_findings": [finding_id],
                }
            ],
            lookup=lookup,
            worker_runner=runner,
            graph=None,
        )
    )
    assert second["results"][0]["ok"] is True
    message = captured["message"]
    assert READ_ONLY_CONTEXT_HEADING in message
    assert "not your own messages" in message
    assert SID_CTX in message
    assert finding_id in message
    unknown = json.loads(
        ask_sections(
            tmp_path,
            [
                {
                    "section_id": SID,
                    "questions": ["What else?"],
                    "context_sections": ["missing/id"],
                }
            ],
            lookup=lookup,
            worker_runner=_not_found_runner(),
            graph=None,
        )
    )
    assert unknown["results"][0]["ok"] is False
    assert "missing/id" in unknown["results"][0]["error"]
    assert SID in unknown["results"][0]["error"]
    unknown_fid = json.loads(
        ask_sections(
            tmp_path,
            [
                {
                    "section_id": SID,
                    "questions": ["What else?"],
                    "context_findings": ["worker-999/f9"],
                }
            ],
            lookup=lookup,
            worker_runner=_not_found_runner(),
            graph=None,
        )
    )
    assert unknown_fid["results"][0]["ok"] is False
    assert "worker-999/f9" in unknown_fid["results"][0]["error"]
    assert finding_id in unknown_fid["results"][0]["error"]


def test_stored_finding_records_context_ids_and_quote_sources(tmp_path: Path):
    lookup = _lookup(
        {
            SID: _record(SID, text=OWN_BODY),
            SID_CTX: _record(SID_CTX, text=CTX_BODY),
        }
    )

    def runner(**kwargs):
        tools = _tools(kwargs["tools"])
        finding_id = tools["submit_finding"].invoke(
            {
                "claim": "Own section names a token and the context names another.",
                "quotes": [OWN_QUOTE, CTX_QUOTE],
            }
        )
        assert str(finding_id).startswith("Accepted ")
        tools["finalize"].invoke(
            {
                "digest": "Own plus context.",
                "answers": {kwargs["questions"][0]: [str(finding_id).split()[-1].rstrip(".")]},
            }
        )

    raw = json.loads(
        ask_sections(
            tmp_path,
            [
                {
                    "section_id": SID,
                    "questions": ["What criterion does this section state?"],
                    "context_sections": [SID_CTX],
                }
            ],
            lookup=lookup,
            worker_runner=runner,
            graph=None,
            finding_judge=_accepting_judge,
        )
    )
    assert raw["results"][0]["ok"] is True
    fid = raw["results"][0]["findings"][0]["id"]
    stored = store_payload(tmp_path, FINDINGS_STORE)["findings"][fid]
    assert stored["context_sections"] == [SID_CTX]
    assert stored["section_id"] == SID
    sources = {str(span.get("section_id")) for span in stored["spans"]}
    assert sources == {SID, SID_CTX}


def test_quote_check_accepts_context_section_quotes(tmp_path: Path):
    lookup = _lookup(
        {
            SID: _record(SID, text=OWN_BODY),
            SID_CTX: _record(SID_CTX, text=CTX_BODY),
            SID_B: _record(SID_B, text="ZZZZFOREIGNYYY"),
        }
    )
    own_only = validate_finding(
        "Own token.",
        [OWN_QUOTE],
        section_id=SID,
        lookup=lookup,
        context_section_ids=[SID_CTX],
        known_section_ids=[SID, SID_CTX, SID_B],
    )
    assert isinstance(own_only, dict)
    mixed = validate_finding(
        "Own and context.",
        [OWN_QUOTE, CTX_QUOTE],
        section_id=SID,
        lookup=lookup,
        context_section_ids=[SID_CTX],
        known_section_ids=[SID, SID_CTX, SID_B],
    )
    assert isinstance(mixed, dict)
    sources = [str(span.get("section_id")) for span in mixed["spans"]]
    assert SID in sources and SID_CTX in sources
    context_only = validate_finding(
        "Context only.",
        [CTX_QUOTE],
        section_id=SID,
        lookup=lookup,
        context_section_ids=[SID_CTX],
        known_section_ids=[SID, SID_CTX, SID_B],
    )
    assert isinstance(context_only, dict)
    assert str(context_only["spans"][0].get("section_id")) == SID_CTX
    foreign = validate_finding(
        "Foreign quote.",
        ["FOREIGN"],
        section_id=SID,
        lookup=lookup,
        context_section_ids=[SID_CTX],
        known_section_ids=[SID, SID_CTX, SID_B],
    )
    assert isinstance(foreign, str)
    assert "was not given as context" in foreign


def test_open_section_results_stay_until_close_and_show_size(tmp_path: Path):
    ask_open = json.dumps(
        {
            "results": [
                {
                    "section_id": "book/v9/2",
                    "ok": True,
                    "findings": [{"id": "w2/f1", "statement": "B." * 200}],
                }
            ]
        }
    )
    close = json.dumps(
        {"results": [{"section_id": "book/v9/2", "ok": True, "message": "Finished book/v9/2."}]}
    )
    messages = [
        HumanMessage(content="TASK", id="task"),
        _ai("ask-open", "ask_sections"),
        _tool("ask-open", "ask_sections", ask_open),
    ]
    rows = priority_clear_candidates(messages, keep_pairs=0, stub=True)
    assert "ask-open" not in {call_id for _p, call_id, _k in rows}
    assert open_section_result_tokens(messages) > 0
    closed = [
        *messages,
        _ai("fin", "finish_sections", {"section_ids": ["book/v9/2"]}),
        _tool("fin", "finish_sections", close),
    ]
    assert "book/v9/2" in closed_section_ids(closed)
    after = priority_clear_candidates(closed, keep_pairs=0, stub=True)
    assert any(call_id == "ask-open" for _p, call_id, _k in after)
    assert open_section_result_tokens(closed) == 0

    _cost(tmp_path, 800_000)
    middleware = ContextEditingMiddleware(
        tmp_path,
        stub_cleared=True,
        keep_pairs=0,
        context_length=WINDOW,
    )
    warned = _apply(middleware.before_model({"messages": messages}), messages)
    warning = next(message for message in warned if getattr(message, "id", None) == WARNING_ID)
    assert "Open-section results:" in _text(warning)
    ask = next(
        message
        for message in warned
        if getattr(message, "tool_call_id", "") == "ask-open"
    )
    assert not str(ask.content).startswith("Cleared")


def test_ask_sections_reply_includes_open_section_tokens(tmp_path: Path):
    lookup = _lookup({SID: _record(SID)})
    payload = json.loads(
        ask_sections(
            tmp_path,
            [{"section_id": SID, "questions": ["What criterion does this section state?"]}],
            lookup=lookup,
            worker_runner=_not_found_runner(),
            graph=None,
        )
    )
    assert payload["results"][0]["ok"] is True
    assert payload["open_section_results_tokens"] > 0


def test_list_sections_shows_heading_path_adjacency_and_table(tmp_path: Path):
    documents = [
        Document(
            page_content="one two three",
            metadata={
                "source_id": "Book/V1/0",
                "title": "Intro",
                "heading_path": "Chapter 1 > Intro",
                "index": 0,
                "file_name": "Book",
            },
        ),
        Document(
            page_content="table body",
            metadata={
                "source_id": "Book/V1/1",
                "title": "Table 3 Criteria",
                "heading_path": "Chapter 1 > Table 3",
                "index": 1,
                "file_name": "Book",
            },
        ),
        Document(
            page_content="box body",
            metadata={
                "source_id": "Book/V1/2",
                "title": "BOX note",
                "heading_path": "Chapter 1 > BOX",
                "index": 2,
                "file_name": "Book",
            },
        ),
    ]
    catalog = SourceCatalog(
        documents_root=tmp_path,
        files=[CorpusFile("Book", "V1", ("V1",), tmp_path / "Book.jsonl")],
    )
    listed = list_sections_tool(catalog, documents).invoke({})
    assert "heading_path: Chapter 1 > Intro" in listed
    assert "next: Book/V1/1" in listed
    assert "prev: Book/V1/0" in listed
    assert "table: 3" in listed
    assert "box" in listed
