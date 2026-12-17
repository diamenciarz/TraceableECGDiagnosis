"""STA-322: one paging mapping worker per document, shared harness, immutable cache."""

from __future__ import annotations

import ast
import json
import threading
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agent_harness.context import ContextEditingMiddleware
from agent_harness.context_clear import STATE_MESSAGE_ID, estimate_lead_request_size
from agent_harness.errors import MODEL_UNREACHABLE_FILENAME, WorkerErrorPolicy, load_model_unreachable_notice
from agent_harness.prompt_cache import configure_prompt_cache
from agent_harness.tool_contracts import ToolContract
from agent_harness.worker_pool import WorkerPool
from ecgpipeline.llm_settings import CAUSE_NO_INTERNET, ModelUnreachable
from agent_harness.worker_spec import WorkerSpec as SharedWorkerSpec
from kb.patient_datatypes import ALLOWED_VALUES_ATTR
from mapping.batch import mapping_worker_pool, resolve_mapping_config, run_mapping_batch
from mapping.paths import load_package_config
from mapping.cache import (
    MappingExtractionCache,
    document_sha256,
    extraction_cache_key,
    nodes_hash_for,
)
from mapping.candidates import conflict_subject_keys, lead_conflicts
from mapping.delete import delete_document_extractions, delete_patient_extractions
from mapping.kb import STRING_PATIENT_NODES_MESSAGE, StringPatientNodesError
from mapping.quotes import find_span as mapping_find_span
from mapping.spec import MAPPING_WORKER_SPEC
from mapping.state_panel import MappingCommittedWrites, MappingHandoff, MappingStatePanel
from mapping.store import ExtractionStore
from mapping.tools import make_mapping_tools, mapping_tool_contract
from mapping.types import STATUS_FAILED, STATUS_READ
from mapping.worker import mapping_closed_work, render_node_list, run_document_worker
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call
from reasoning.worker_spec import WorkerSpec as ReasoningWorkerSpec

SRC = Path(__file__).resolve().parents[2] / "src"
TROPONIN_NODE_ID = "stable_or_falling_troponin_after_prior_mi"
TROPONIN_SUBJECT_KEY = "troponin_elevated_stable_or_falling_after_prior_mi"
TROPONIN_QUOTE = "Troponin is stable after the prior infarct."
REQUEST_SIZE_LIMIT = 2_400


def _bool_node(**overrides: Any) -> dict[str, Any]:
    row = {
        "node_name": "has_diabetes",
        "label": "Diabetes",
        "datatype": "bool",
        "subject_key": "has_diabetes",
        "description": "",
        "unit": "",
    }
    row.update(overrides)
    return row


def _troponin_node() -> dict[str, Any]:
    return {
        "node_name": TROPONIN_NODE_ID,
        "label": "Stable or falling troponin after prior MI",
        "datatype": "bool",
        "subject_key": TROPONIN_SUBJECT_KEY,
        "description": "",
        "unit": "",
    }


def _enum_node() -> dict[str, Any]:
    return {
        "node_name": "sex",
        "label": "Sex",
        "datatype": "enum",
        "subject_key": "sex",
        "description": "",
        "unit": "",
        ALLOWED_VALUES_ATTR: ["M", "F"],
    }


def _doc(name: str, text: str, link: str | None = None) -> dict[str, Any]:
    return {"name": name, "link": link or name, "text": text}


def _rd(name: str, page: int = 1) -> Any:
    return ai_tool_call("read_document", {"doc": name, "page": page}, call_id=f"rd-{page}")


def _tools(store: ExtractionStore, page_chars: int = 80) -> dict[str, Any]:
    items = make_mapping_tools(store, page_chars=page_chars)
    ToolContract.apply(items, mapping_tool_contract())
    return {item.name: item for item in items}


def _submit(tool: Any, **kwargs: Any) -> str:
    return str(tool.invoke(kwargs))


def test_submit_value_rejects_wrong_datatype_enum_and_quote() -> None:
    document = _doc("note", f"{TROPONIN_QUOTE} Sex is F.")
    store = ExtractionStore(document, [_bool_node(), _enum_node(), _troponin_node()])
    tools = _tools(store)
    submit = tools["submit_value"]

    wrong_type = _submit(
        submit,
        node="has_diabetes",
        value="not-a-bool",
        polarity="asserted",
        quotes=[TROPONIN_QUOTE],
    )
    assert wrong_type.startswith("Error:")
    assert "bool" in wrong_type

    bad_enum = _submit(
        submit,
        node="sex",
        value="female",
        polarity="asserted",
        quotes=["Sex is F."],
    )
    assert bad_enum.startswith("Error:")
    assert "allowed list" in bad_enum

    missing_quote = _submit(
        submit,
        node="has_diabetes",
        value=True,
        polarity="asserted",
        quotes=["this phrase is not in the note"],
    )
    assert missing_quote.startswith("Error: quote not found in")
    assert "note" in missing_quote
    assert store.candidates == []


def test_false_without_a_quote_is_rejected_unless_not_mentioned() -> None:
    document = _doc("note", "Chest pain is absent.")
    store = ExtractionStore(
        document,
        [_bool_node(node_name="chest_pain", subject_key="chest_pain", label="Chest pain")],
    )
    submit = _tools(store)["submit_value"]
    for polarity in ("explicitly_negative", "asserted"):
        result = _submit(
            submit,
            node="chest_pain",
            value=False,
            polarity=polarity,
            quotes=[],
        )
        assert result.startswith("Error: quote not found")
        assert "Chest pain is absent." not in result
        assert store.candidates == []
    accepted = _submit(
        submit,
        node="chest_pain",
        value=False,
        polarity="not_mentioned",
        quotes=[],
    )
    assert accepted.startswith("Recorded")
    assert len(store.candidates) == 1
    assert store.candidates[0]["value"] is False
    assert store.candidates[0]["quotes"] == []
    assert store.candidates[0]["polarity"] == "not_mentioned"


def test_record_tools_reject_a_non_verbatim_quote_and_keep_stored_values() -> None:
    document = _doc("note", "Serum potassium 3.8 mmol/L.")
    store = ExtractionStore(document, [_bool_node()])
    tools = _tools(store)
    kept = _submit(
        tools["submit_value"],
        node="has_diabetes",
        value=True,
        polarity="asserted",
        quotes=["Serum potassium 3.8 mmol/L."],
    )
    assert kept.startswith("Recorded")
    bad = "potassium was elevated"
    rejected = [
        _submit(
            tools["record_lab"],
            metric="potassium",
            value=3.8,
            quote=bad,
        ),
        _submit(tools["record_med"], drug="aspirin", quote=bad),
        _submit(tools["record_visit"], quote=bad, observation="clinic"),
    ]
    for result in rejected:
        assert result.startswith("Error:")
        assert bad not in result
    assert store.records["labs"] == []
    assert store.records["meds"] == []
    assert store.records["visits"] == []
    assert len(store.candidates) == 1
    assert store.candidates[0]["value"] is True


def test_malformed_tool_argument_returns_to_the_model(tmp_path: Path) -> None:
    document = _doc("note", TROPONIN_QUOTE)
    model = ScriptedChatModel(
        responses=[
            _rd("note"),
            ai_tool_call(
                "submit_value",
                {
                    "node": TROPONIN_NODE_ID,
                    "value": True,
                    "polarity": "asserted",
                    "quotes": [TROPONIN_QUOTE],
                    "not_a_field": "leak-me",
                },
                call_id="bad-args",
            ),
            ai_stop("done"),
        ]
    )
    result = run_document_worker(
        document,
        [_troponin_node()],
        model,
        page_chars=200,
        model="scripted",
        patient_id="p1",
        cache=MappingExtractionCache(tmp_path / "cache"),
        run_root=tmp_path / "runs",
    )
    tool_texts = [
        str(message.content)
        for batch in model.captured_messages
        for message in batch
        if isinstance(message, ToolMessage)
    ]
    assert any(text.startswith("Error:") and "not_a_field" in text for text in tool_texts)
    assert all("leak-me" not in text for text in tool_texts)
    assert result.status == STATUS_READ
    assert result.candidates == []


def test_case_sensitive_quote_miss_is_corrected_on_the_next_turn(tmp_path: Path) -> None:
    document = _doc("note", TROPONIN_QUOTE)
    bad = TROPONIN_QUOTE.lower()
    assert bad != TROPONIN_QUOTE
    model = ScriptedChatModel(
        responses=[
            _rd("note"),
            ai_tool_call(
                "submit_value",
                {
                    "node": TROPONIN_NODE_ID,
                    "value": True,
                    "polarity": "asserted",
                    "quotes": [bad],
                },
                call_id="miss",
            ),
            ai_tool_call(
                "submit_value",
                {
                    "node": TROPONIN_NODE_ID,
                    "value": True,
                    "polarity": "asserted",
                    "quotes": [TROPONIN_QUOTE],
                },
                call_id="hit",
            ),
            ai_stop("done"),
        ]
    )
    result = run_document_worker(
        document,
        [_troponin_node()],
        model,
        page_chars=200,
        model="scripted",
        patient_id="p1",
        cache=MappingExtractionCache(tmp_path / "cache"),
        run_root=tmp_path / "runs",
    )
    tool_texts = [
        str(message.content)
        for batch in model.captured_messages
        for message in batch
        if isinstance(message, ToolMessage)
    ]
    assert any(text.startswith("Error: quote not found in") for text in tool_texts)
    assert all(bad not in text for text in tool_texts)
    assert result.status == STATUS_READ
    assert len(result.candidates) == 1
    assert result.candidates[0]["quotes"] == [TROPONIN_QUOTE]


def test_worker_prompt_and_extract_skill_pin_the_tool_list() -> None:
    from mapping.paths import package_dir

    store = ExtractionStore(_doc("note", "x"), [_bool_node()])
    names = [item.name for item in make_mapping_tools(store, page_chars=80)]
    root = package_dir()
    worker = (root / "prompts" / "worker.txt").read_text(encoding="utf-8")
    extract = (root / "skills" / "extract.md").read_text(encoding="utf-8")
    for name in names:
        assert name in worker
    listed = [
        part.strip()
        for part in extract.split("tools: [", 1)[1].split("]", 1)[0].split(",")
    ]
    assert listed == [
        "read_document",
        "submit_value",
        "record_lab",
        "record_med",
        "record_visit",
        "submit_context_note",
    ]
    assert set(listed) == set(names)


def test_submit_context_note_rejects_unresolved_quote_and_is_first_class() -> None:
    document = _doc("note", TROPONIN_QUOTE)
    store = ExtractionStore(document, [_troponin_node()])
    tools = _tools(store)
    note = tools["submit_context_note"]
    description = str(note.description or "")
    assert "last resort" not in description.lower()
    assert "hedged" in description.lower()
    assert "why_relevant" in description.lower()
    result = note.invoke(
        {
            "text": "family history of sudden death",
            "quotes": ["not in this document"],
            "why_relevant": "could change the diagnosis",
        }
    )
    assert str(result).startswith("Error: quote not found in")


def test_subject_key_storage_keeps_node_id_as_display_only() -> None:
    document = _doc("note", TROPONIN_QUOTE)
    store = ExtractionStore(document, [_troponin_node()])
    tools = _tools(store)
    ok = _submit(
        tools["submit_value"],
        node=TROPONIN_NODE_ID,
        value=True,
        polarity="asserted",
        quotes=[TROPONIN_QUOTE],
    )
    assert ok.startswith("Recorded")
    assert store.candidates_for(TROPONIN_SUBJECT_KEY)
    row = store.candidates_for(TROPONIN_SUBJECT_KEY)[0]
    assert row["subject_key"] == TROPONIN_SUBJECT_KEY
    assert row["node_name"] == TROPONIN_NODE_ID
    pinned = store.pinned_text()
    assert TROPONIN_NODE_ID in pinned
    assert TROPONIN_SUBJECT_KEY not in pinned.split("=", 1)[0]


def test_polarity_keeps_not_mentioned_apart_from_explicitly_negative() -> None:
    document = _doc("note", "Denies diabetes. No mention of smoking.")
    store = ExtractionStore(
        document,
        [_bool_node(), _bool_node(node_name="smokes", subject_key="smokes", label="Smoking")],
    )
    tools = _tools(store)
    _submit(
        tools["submit_value"],
        node="has_diabetes",
        value=True,
        polarity="explicitly_negative",
        quotes=["Denies diabetes."],
    )
    _submit(
        tools["submit_value"],
        node="smokes",
        value=True,
        polarity="not_mentioned",
        quotes=["No mention of smoking."],
    )
    polarities = {row["subject_key"]: row["polarity"] for row in store.candidates}
    assert polarities["has_diabetes"] == "explicitly_negative"
    assert polarities["smokes"] == "not_mentioned"
    assert conflict_subject_keys(store.candidates) == []


def test_same_document_disagreement_reaches_the_lead_as_a_conflict(
    tmp_path: Path,
) -> None:
    document = _doc(
        "note",
        f"{TROPONIN_QUOTE} Later the same note says troponin is rising after the prior infarct.",
    )
    rising = "troponin is rising after the prior infarct."
    model = ScriptedChatModel(
        responses=[
            ai_tool_call(
                "read_document",
                {"doc": "note", "page": 1},
                call_id="read-1",
            ),
            ai_tool_call(
                "submit_value",
                {
                    "node": TROPONIN_NODE_ID,
                    "value": True,
                    "polarity": "asserted",
                    "quotes": [TROPONIN_QUOTE],
                },
                call_id="sub-1",
            ),
            ai_tool_call(
                "submit_value",
                {
                    "node": TROPONIN_NODE_ID,
                    "value": False,
                    "polarity": "asserted",
                    "quotes": [rising],
                },
                call_id="sub-2",
            ),
            ai_stop("done"),
        ]
    )
    result = run_document_worker(
        document,
        [_troponin_node()],
        model,
        page_chars=200,
        model="scripted",
        patient_id="p1",
        cache=MappingExtractionCache(tmp_path / "cache"),
        run_root=tmp_path / "runs",
    )
    assert result.status == STATUS_READ
    keys = {row["subject_key"] for row in result.candidates}
    assert keys == {TROPONIN_SUBJECT_KEY}
    assert len(result.candidates) == 2
    assert TROPONIN_SUBJECT_KEY in conflict_subject_keys(result.candidates)
    conflicts = lead_conflicts([result])
    assert conflicts[0]["subject_key"] == TROPONIN_SUBJECT_KEY
    assert conflicts[0]["node_name"] == TROPONIN_NODE_ID
    assert len(conflicts[0]["candidates"]) == 2


def test_string_kb_is_refused_before_any_model_call() -> None:
    called = []

    def factory(_doc: dict[str, Any]) -> Any:
        called.append(True)
        raise AssertionError("paid call")

    with pytest.raises(StringPatientNodesError, match=STRING_PATIENT_NODES_MESSAGE):
        run_mapping_batch(
            [_doc("note", "text")],
            [_bool_node(datatype="string")],
            llm_factory=factory,
            page_chars=80,
            model="scripted",
        )
    assert called == []


def test_failed_worker_marks_document_failed_and_others_finish(tmp_path: Path) -> None:
    ok_model = ScriptedChatModel(responses=[_rd("good"), ai_stop("ok")])

    class Boom(ScriptedChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise RuntimeError("worker boom")

    def factory(doc: dict[str, Any]) -> Any:
        if doc["name"] == "bad":
            return Boom(responses=[])
        return ok_model

    with WorkerPool(1, 4, error_policy=WorkerErrorPolicy()) as pool:
        results = run_mapping_batch(
            [_doc("bad", "aaa"), _doc("good", "bbb")],
            [_bool_node()],
            llm_factory=factory,
            page_chars=80,
            model="scripted",
            patient_id="p1",
            pool=pool,
            cache=MappingExtractionCache(tmp_path / "cache"),
            run_root=tmp_path / "runs",
        )
    by_name = {item.document_name: item for item in results}
    assert by_name["bad"].status == STATUS_FAILED
    assert by_name["bad"].error == "RuntimeError"
    assert by_name["good"].status == STATUS_READ


def test_cache_hit_on_unchanged_document_and_miss_on_edit(tmp_path: Path) -> None:
    cache = MappingExtractionCache(tmp_path / "cache")
    runs = tmp_path / "runs"
    calls: list[str] = []

    def factory(doc: dict[str, Any]) -> Any:
        calls.append(doc["name"])
        return ScriptedChatModel(responses=[_rd(doc["name"]), ai_stop(doc["name"])])

    docs = [_doc("one", "alpha"), _doc("two", "beta")]
    first = run_mapping_batch(
        docs,
        [_bool_node()],
        llm_factory=factory,
        page_chars=80,
        model="scripted",
        patient_id="p1",
        cache=cache,
        run_root=runs,
    )
    assert [item.cache_hit for item in first] == [False, False]
    calls.clear()
    second = run_mapping_batch(
        docs,
        [_bool_node()],
        llm_factory=factory,
        page_chars=80,
        model="scripted",
        patient_id="p1",
        cache=cache,
        run_root=runs,
    )
    assert all(item.cache_hit for item in second)
    assert calls == []
    edited = [_doc("one", "alpha"), _doc("two", "beta-edited")]
    third = run_mapping_batch(
        edited,
        [_bool_node()],
        llm_factory=factory,
        page_chars=80,
        model="scripted",
        patient_id="p1",
        cache=cache,
        run_root=runs,
    )
    by_name = {item.document_name: item for item in third}
    assert by_name["one"].cache_hit is True
    assert by_name["two"].cache_hit is False
    assert calls == ["two"]


def test_cache_entries_are_never_rewritten(tmp_path: Path) -> None:
    cache = MappingExtractionCache(tmp_path / "cache")
    document = _doc("note", "hello")
    nodes = [_bool_node()]
    key = extraction_cache_key(
        document_sha256_hex=document_sha256("hello"),
        nodes_hash=nodes_hash_for(nodes),
        prompt_version="V1",
        model="scripted",
    )
    first = run_document_worker(
        document,
        nodes,
        ScriptedChatModel(responses=[_rd("note"), ai_stop("first")]),
        page_chars=80,
        model="scripted",
        cache=cache,
        cache_key=key,
        run_root=tmp_path / "runs",
        patient_id="p1",
    )
    path = cache.path_for(key)
    before = path.read_bytes()
    mtime = path.stat().st_mtime_ns
    again = run_document_worker(
        document,
        nodes,
        ScriptedChatModel(responses=[_rd("note"), ai_stop("second")]),
        page_chars=80,
        model="scripted",
        cache=cache,
        cache_key=key,
        run_root=tmp_path / "runs",
        patient_id="p1",
    )
    assert again.cache_hit is True
    assert path.read_bytes() == before
    assert path.stat().st_mtime_ns == mtime
    assert first.status == STATUS_READ


def test_pinned_submissions_survive_offloading(tmp_path: Path) -> None:
    document = _doc("note", TROPONIN_QUOTE)
    store = ExtractionStore(document, [_troponin_node()])
    store.add_candidate(
        {
            "subject_key": TROPONIN_SUBJECT_KEY,
            "node_name": TROPONIN_NODE_ID,
            "value": True,
            "polarity": "asserted",
            "measured_date": "2020-01-01",
            "spans": [{"doc_id": "note", "start": 0, "end": 10}],
        }
    )
    panel = MappingStatePanel(store, context_length=400)
    middleware = ContextEditingMiddleware(
        tmp_path / "run",
        handoff=MappingHandoff(),
        state_panel=panel,
        committed_writes=MappingCommittedWrites(),
        closed_work=mapping_closed_work(),
        context_length=400,
        clear_high_tokens=20,
        clear_low_tokens=8,
        keep_pairs=1,
    )
    pairs: list[Any] = []
    for index in range(6):
        call_id = f"read-{index}"
        pairs.append(
            AIMessage(
                content="",
                id=f"ai-{call_id}",
                tool_calls=[
                    {
                        "name": "read_document",
                        "args": {"doc": "note", "page": index + 1},
                        "id": call_id,
                        "type": "tool_call",
                    }
                ],
            )
        )
        pairs.append(
            ToolMessage(
                content=("x" * 400),
                id=f"tool-{call_id}",
                tool_call_id=call_id,
                name="read_document",
            )
        )
    state = {
        "messages": [
            SystemMessage(content="sys", id="mapping-worker-system"),
            HumanMessage(content="task", id="mapping-worker-task"),
            *pairs,
        ]
    }
    panel.merge_request_size({"total": 400})
    update = middleware.before_model(state)
    outgoing = update["messages"] if update else state["messages"]
    texts = [str(getattr(item, "content", "")) for item in outgoing]
    assert any(TROPONIN_NODE_ID in text and "asserted" in text for text in texts)
    assert any(getattr(item, "id", None) == STATE_MESSAGE_ID for item in outgoing)


def test_long_document_stays_under_request_limit(tmp_path: Path) -> None:
    page_chars = 180
    pages = 8
    body = "".join(f"{TROPONIN_QUOTE} page-{index} " + ("n" * 80) for index in range(pages))
    body = body[: page_chars * pages]
    document = _doc("long-note", body)
    responses: list[AIMessage] = []
    for index in range(1, pages + 1):
        responses.append(
            ai_tool_call(
                "read_document",
                {"doc": "long-note", "page": index},
                call_id=f"read-{index}",
            )
        )
        if index == 1:
            responses.append(
                ai_tool_call(
                    "submit_value",
                    {
                        "node": TROPONIN_NODE_ID,
                        "value": True,
                        "polarity": "asserted",
                        "quotes": [TROPONIN_QUOTE],
                    },
                    call_id="sub-1",
                )
            )
    responses.append(ai_stop("done"))
    model = ScriptedChatModel(responses=responses)
    configure_prompt_cache(model, "mapping-long", isolate=True)
    result = run_document_worker(
        document,
        [_troponin_node()],
        model,
        page_chars=page_chars,
        model="scripted",
        patient_id="p1",
        cache=MappingExtractionCache(tmp_path / "cache"),
        run_root=tmp_path / "runs",
        context_length=2400,
        config={
            "context_editing": {
                "clear_high_tokens": 2000,
                "clear_low_tokens": 1950,
                "keep_pairs": 1,
            }
        },
    )
    assert result.status == STATUS_READ
    sizes = list(result.request_sizes)
    if not sizes:
        sizes = [
            estimate_lead_request_size(batch, tools=None).get("total", 0)
            for batch in model.captured_messages
        ]
    assert sizes
    assert max(sizes) <= REQUEST_SIZE_LIMIT
    pinned_hits = [
        any(
            TROPONIN_NODE_ID in str(getattr(message, "content", ""))
            for message in batch
        )
        for batch in model.captured_messages[1:]
    ]
    assert pinned_hits
    assert all(pinned_hits)


def test_batch_is_one_worker_per_document_event_based(tmp_path: Path) -> None:
    started = [threading.Event(), threading.Event()]
    both = threading.Event()

    def factory(_doc: dict[str, Any]) -> Any:
        return ScriptedChatModel(responses=[_rd(_doc["name"]), ai_stop("done")])

    with WorkerPool(2, 4) as pool:
        original_submit = pool.submit

        def submit(fn, /, *args, **kwargs):
            def job(*inner_args, **inner_kwargs):
                pool.first_request_started()
                document = inner_args[0] if inner_args else args[0]
                index = 0 if document["name"] == "one" else 1
                started[index].set()
                if all(event.is_set() for event in started):
                    both.set()
                both.wait()
                return fn(*inner_args, **inner_kwargs)

            return original_submit(job, *args, **kwargs)

        pool.submit = submit  # type: ignore[method-assign]
        results = run_mapping_batch(
            [_doc("one", "a"), _doc("two", "b")],
            [_bool_node()],
            llm_factory=factory,
            page_chars=80,
            model="scripted",
            patient_id="p1",
            pool=pool,
            cache=MappingExtractionCache(tmp_path / "cache"),
            run_root=tmp_path / "runs",
        )
    assert both.is_set()
    assert all(event.is_set() for event in started)
    assert len(results) == 2
    assert {item.document_name for item in results} == {"one", "two"}
    assert all(item.status == STATUS_READ for item in results)


def test_later_workers_wait_while_first_request_is_in_flight(tmp_path: Path) -> None:
    first_in_flight = threading.Event()
    release_first = threading.Event()
    started: list[str] = []
    lock = threading.Lock()
    outcome: list[Any] = []

    def factory(doc: dict[str, Any]) -> Any:
        name = doc["name"]

        class GatedModel(ScriptedChatModel):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                with lock:
                    started.append(name)
                    hold = len(started) == 1
                if hold:
                    first_in_flight.set()
                    release_first.wait()
                return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

        return GatedModel(responses=[_rd(doc["name"]), ai_stop("done")])

    def run() -> None:
        try:
            outcome.append(
                run_mapping_batch(
                    [_doc("one", "a"), _doc("two", "b"), _doc("three", "c")],
                    [_bool_node()],
                    llm_factory=factory,
                    page_chars=80,
                    model="scripted",
                    patient_id="p1",
                    cache=MappingExtractionCache(tmp_path / "cache"),
                    run_root=tmp_path / "runs",
                )
            )
        except BaseException as exc:
            outcome.append(exc)
        finally:
            first_in_flight.set()
            release_first.set()

    thread = threading.Thread(target=run)
    thread.start()
    first_in_flight.wait()
    with lock:
        assert len(started) == 1
    release_first.set()
    thread.join()
    assert outcome
    results = outcome[0]
    assert not isinstance(results, BaseException), results
    assert {item.document_name for item in results} == {"one", "two", "three"}
    assert all(item.status == STATUS_READ for item in results)


def test_model_unreachable_aborts_batch_with_no_further_requests(tmp_path: Path) -> None:
    started: list[str] = []
    lock = threading.Lock()

    def factory(doc: dict[str, Any]) -> Any:
        name = doc["name"]

        class UnreachableOnOne(ScriptedChatModel):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                with lock:
                    started.append(name)
                    first = len(started) == 1
                if first:
                    raise ModelUnreachable(cause=CAUSE_NO_INTERNET)
                return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

        return UnreachableOnOne(responses=[ai_stop("done")])

    with pytest.raises(ModelUnreachable):
        run_mapping_batch(
            [_doc("one", "a"), _doc("two", "b"), _doc("three", "c")],
            [_bool_node()],
            llm_factory=factory,
            page_chars=80,
            model="scripted",
            patient_id="p1",
            cache=MappingExtractionCache(tmp_path / "cache"),
            run_root=tmp_path / "runs",
        )
    with lock:
        assert len(started) == 1
    notices = [
        load_model_unreachable_notice(path.parent)
        for path in (tmp_path / "runs").rglob(MODEL_UNREACHABLE_FILENAME)
    ]
    assert any(item is not None for item in notices)


def test_default_pool_comes_from_agent_config() -> None:
    cfg = load_package_config("V1")
    assert cfg["worker_pool"]["start_width"] == 4
    assert cfg["worker_pool"]["max_width"] == 16
    merged = resolve_mapping_config(None)
    assert merged["worker_pool"] == cfg["worker_pool"]
    pool = mapping_worker_pool(cfg)
    try:
        assert pool.start_width == 4
        assert pool.max_width == 16
    finally:
        pool.shutdown(wait=True)
    batch_src = (SRC / "mapping" / "batch.py").read_text(encoding="utf-8")
    assert "WorkerPool.from_config" in batch_src
    assert "start_width=1" not in batch_src
    assert "max_width=4" not in batch_src


def test_delete_patient_and_document_leave_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache_root = tmp_path / "cache"
    run_root = tmp_path / "runs"
    monkeypatch.setattr("mapping.paths.CACHE_DIR", cache_root)
    monkeypatch.setattr("mapping.paths.RUNS_DIR", run_root)
    cache = MappingExtractionCache(cache_root)
    document = _doc("note", TROPONIN_QUOTE)
    result = run_document_worker(
        document,
        [_troponin_node()],
        ScriptedChatModel(
            responses=[
                _rd("note"),
                ai_tool_call(
                    "submit_value",
                    {
                        "node": TROPONIN_NODE_ID,
                        "value": True,
                        "polarity": "asserted",
                        "quotes": [TROPONIN_QUOTE],
                    },
                    call_id="sub",
                ),
                ai_tool_call(
                    "submit_context_note",
                    {
                        "text": "synthetic family history",
                        "quotes": [TROPONIN_QUOTE],
                        "why_relevant": "could change the diagnosis",
                    },
                    call_id="note",
                ),
                ai_stop("done"),
            ]
        ),
        page_chars=80,
        model="scripted",
        patient_id="p1",
        cache=cache,
        run_root=run_root,
    )
    assert result.status == STATUS_READ
    assert result.notes
    assert cache.get(result.cache_key) is not None
    assert any(run_root.rglob("*"))
    delete_document_extractions("p1", document, cache=cache, run_root=run_root)
    assert cache.get(result.cache_key) is None
    assert list(cache_root.glob("*.json")) == []
    assert not (run_root / "p1").exists()

    run_document_worker(
        document,
        [_troponin_node()],
        ScriptedChatModel(responses=[_rd("note"), ai_stop("again")]),
        page_chars=80,
        model="scripted",
        patient_id="p1",
        cache=cache,
        run_root=run_root,
    )
    delete_patient_extractions("p1", cache=cache, run_root=run_root)
    assert list(cache_root.glob("*.json")) == []
    assert not (run_root / "p1").exists()


def test_patients_api_deletes_mapping_extractions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.patients import (
        add_patient_documents,
        create_patient,
        delete_patient,
        remove_patient_document,
    )

    cache_root = tmp_path / "cache"
    run_root = tmp_path / "runs"
    monkeypatch.setattr("mapping.paths.CACHE_DIR", cache_root)
    monkeypatch.setattr("mapping.paths.RUNS_DIR", run_root)
    cache = MappingExtractionCache(cache_root)
    builtin = tmp_path / "builtin"
    uploaded = tmp_path / "uploaded"
    created = create_patient(builtin, uploaded, "Ada")
    added = add_patient_documents(
        builtin, uploaded, created["id"], [("note.txt", TROPONIN_QUOTE.encode("utf-8"))]
    )
    link = added["documents"][0]["link"]
    document = _doc("note", TROPONIN_QUOTE, link=link)
    run_document_worker(
        document,
        [_troponin_node()],
        ScriptedChatModel(responses=[ai_stop("x")]),
        page_chars=80,
        model="scripted",
        patient_id=created["id"],
        cache=cache,
        run_root=run_root,
    )
    remove_patient_document(builtin, uploaded, created["id"], link)
    assert list(cache_root.glob("*.json")) == []
    run_document_worker(
        document,
        [_troponin_node()],
        ScriptedChatModel(responses=[ai_stop("y")]),
        page_chars=80,
        model="scripted",
        patient_id=created["id"],
        cache=cache,
        run_root=run_root,
    )
    delete_patient(builtin, uploaded, created["id"])
    assert list(cache_root.glob("*.json")) == []
    assert not (run_root / created["id"]).exists()


def test_mapping_quote_span_matches_assignment_on_short_document() -> None:
    from app.patient_quote_spans import find_span as assignment_find_span

    documents = [_doc("note", TROPONIN_QUOTE)]
    mapped = mapping_find_span(TROPONIN_QUOTE, documents)
    assigned = assignment_find_span(TROPONIN_QUOTE, documents)
    assert mapped is not None and assigned is not None
    assert mapped["start"] == assigned["start"]
    assert mapped["end"] == assigned["end"]


def test_shared_harness_is_not_copied() -> None:
    banned = {
        "WorkerSpec",
        "WorkerPool",
        "ContextEditingMiddleware",
        "WorkerErrorPolicy",
    }
    sources: list[str] = []
    for path in sorted((SRC / "mapping").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        sources.append(text)
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                assert node.name not in banned, path
    blob = "\n".join(sources)
    assert "from agent_harness.worker_spec import" in blob
    assert "from agent_harness.worker_pool import" in blob
    assert "from agent_harness.context import" in blob
    assert "from agent_harness.errors import" in blob
    assert "enable_worker_tail_cache" in blob
    assert "notify_first_request_started" not in blob
    assert "WorkerPool.from_config" in blob
    assert issubclass(ReasoningWorkerSpec, SharedWorkerSpec)
    assert isinstance(MAPPING_WORKER_SPEC, SharedWorkerSpec)
    assert "chunked" not in blob
    assert "ask_sections" not in blob
    assert '@tool("dispatch")' not in blob
    assert "def dispatch" not in blob


def test_no_chunking_status_and_node_list_is_shared_prefix() -> None:
    text = render_node_list([_troponin_node()])
    assert TROPONIN_NODE_ID in text
    assert TROPONIN_SUBJECT_KEY in text
    assert MAPPING_WORKER_SPEC.include_shared_case is False
    assert MAPPING_WORKER_SPEC.name == "document"


def test_worker_measures_system_and_tools_before_the_first_model_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[int] = []
    original = ContextEditingMiddleware.before_model

    def spy(self: Any, state: Any, runtime: Any = None) -> Any:
        seen.append(self._fixed_tokens)
        return original(self, state, runtime)

    monkeypatch.setattr(ContextEditingMiddleware, "before_model", spy)
    model = ScriptedChatModel(responses=[ai_stop("done")])
    configure_prompt_cache(model, "mapping-fixed", isolate=True)
    run_document_worker(
        _doc("note", "Troponin is stable."),
        [_troponin_node()],
        model,
        page_chars=180,
        model="scripted",
        patient_id="p1",
        cache=MappingExtractionCache(tmp_path / "cache"),
        run_root=tmp_path / "runs",
        context_length=100_000,
    )
    assert seen, "before_model never ran"
    assert seen[0] > 0, "system prompt and tools were not counted before the first before_model"
