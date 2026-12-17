"""STA-398: find_sections topic mode records embedding spend on the run ledger."""

from __future__ import annotations

from tests.helpers.step_fixtures import builder_cost_rows

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from langchain_core.documents import Document

from app.evaluation_cost import job_budget, raise_if_spent
from ecgpipeline.llm_cost import provider_usd
from graph_building.corpus import CorpusFile, SourceCatalog
from graph_building.cost import (
    CostLimitReached,
    append_cost_row,
    cost_breakdowns,
    load_cost_series,
)
from graph_building.tools import literature_search_tools
from run_records import bound_agent
from run_records.money import row_cost_usd

MODEL = "openai/text-embedding-3-small"
TOKENS = 10
PRICE = 2e-8


class _UsageEmbedder:
    """No network. Sets last_usage on every send, the way a priced embedder reports tokens."""

    def __init__(self, usage: dict | None) -> None:
        self.model = MODEL
        self.usage = usage
        self.sends = 0
        self.last_usage: dict | None = None

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.sends += 1
        self.last_usage = None if self.usage is None else dict(self.usage)
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        self.sends += 1
        self.last_usage = None if self.usage is None else dict(self.usage)
        return [1.0, 0.0]


def _docs() -> list[Document]:
    rows = [
        ("BookA", "anterior st elevation criteria in contiguous leads", "Anterior elevation"),
        ("BookB", "pericarditis can mimic infarction on the tracing", "Pericarditis mimic"),
        ("BookC", "posterior leads v7 v8 v9 depression note", "Posterior leads"),
    ]
    return [
        Document(
            page_content=body,
            metadata={
                "file_name": file_name,
                "version": "V1",
                "index": 0,
                "title": title,
                "source_id": f"{file_name}/V1/0",
                "virtual_path": f"data/{file_name}",
            },
        )
        for file_name, body, title in rows
    ]


def _catalog(tmp_path: Path) -> SourceCatalog:
    return SourceCatalog(
        documents_root=tmp_path,
        files=[
            CorpusFile(name, "V1", ("V1",), tmp_path / f"{name}.jsonl")
            for name in ("BookA", "BookB", "BookC")
        ],
    )


def _prices() -> dict:
    return {
        "fetched_at": "2026-01-01T00:00:00+00:00",
        MODEL: {
            "p_in": PRICE,
            "p_out": 0.0,
            "max_completion_tokens": None,
            "fetched_at": "2026-01-01T00:00:00+00:00",
        },
    }


def _rows(run: Path) -> list[dict]:
    """The builder run's calls: its ``model_call`` step records (no ``cost.jsonl`` in a run folder)."""
    return builder_cost_rows(run)


def _ledger_rows(job: Path) -> list[dict]:
    """The job ledger ``<job>/cost.jsonl`` the paid gate appends to."""
    path = job / "cost.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _tools(tmp_path: Path, embedder: _UsageEmbedder):
    tools = literature_search_tools(
        _catalog(tmp_path),
        _docs(),
        embedder=embedder,
        cache_dir=tmp_path / "cache",
    )
    return {item.name: item for item in tools}


def test_topic_rows_match_sends_and_term_exact_write_none(tmp_path: Path) -> None:
    embedder = _UsageEmbedder({"prompt_tokens": TOKENS})
    tools = _tools(tmp_path, embedder)
    find = tools["find_sections"]
    run = tmp_path / "run"
    run.mkdir()
    with job_budget(1.0, run_path=run, prices=_prices()):
        with bound_agent(run, agent_id="V7", role="builder"):
            topic = find.invoke({"query": "pericarditis mimic", "match": "topic", "top_k": 1})
            again = find.invoke({"query": "pericarditis mimic", "match": "topic", "top_k": 1})
            sends_after_topic = embedder.sends
            term = find.invoke({"query": "pericarditis", "match": "term", "top_k": 1})
            exact = find.invoke({"query": "mimic infarction", "match": "exact", "top_k": 1})
    assert "Pericarditis" in topic or "Anterior" in topic or "Posterior" in topic
    assert again
    assert "Pericarditis" in term
    assert "mimic" in exact.lower() or "Pericarditis" in exact
    rows = _rows(run)
    assert len(rows) == embedder.sends
    assert embedder.sends == sends_after_topic
    assert embedder.sends >= 2
    expected = round(TOKENS * PRICE, 8)
    for row in rows:
        assert row["role"] == "builder"
        assert row["kind"] == "embedding"
        assert row["category"] == "embedding"
        assert row["agent_id"] == "V7"
        assert row["prompt_tokens"] == TOKENS
        assert row["usd_known"] is True
        assert row["usd_source"] == "table"
        assert row_cost_usd(row) == pytest.approx(expected)
        assert "worker_kind" not in row
        assert provider_usd(row) is None
    breakdown = cost_breakdowns(load_cost_series(run))
    assert breakdown["cost_known"] is False
    assert breakdown["total_usd"] is None


def test_unknown_usage_is_recorded_and_gated_like_chat(tmp_path: Path) -> None:
    embedder = _UsageEmbedder(None)
    tools = _tools(tmp_path, embedder)
    find = tools["find_sections"]
    run = tmp_path / "run"
    run.mkdir()
    with job_budget(1.0, run_path=run, prices=_prices()):
        with bound_agent(run, agent_id="V7", role="builder"):
            with pytest.raises(CostLimitReached):
                find.invoke({"query": "pericarditis mimic", "match": "topic", "top_k": 1})
            sent = embedder.sends
            rows = _rows(run)
            assert rows
            assert len(rows) == sent
            assert rows[0]["role"] == "builder"
            assert rows[0]["kind"] == "embedding"
            assert rows[0]["usd_known"] is False
            assert rows[0]["usd_source"] == "unknown"
            assert "cost_usd" not in rows[0]
            assert "usd" not in rows[0]
            with pytest.raises(CostLimitReached):
                raise_if_spent()
            with pytest.raises(CostLimitReached):
                find.invoke({"query": "pericarditis mimic", "match": "topic", "top_k": 1})
            assert embedder.sends == sent
            assert len(_rows(run)) == sent
            term = find.invoke({"query": "pericarditis", "match": "term", "top_k": 1})
            exact = find.invoke({"query": "mimic infarction", "match": "exact", "top_k": 1})
    assert "Pericarditis" in term
    assert "mimic" in exact.lower() or "Pericarditis" in exact
    assert embedder.sends == sent
    assert len(_rows(run)) == sent


def _httpx():
    import openai

    for name in ("httpx2", "httpx"):
        candidate = __import__(name)
        if issubclass(openai.DefaultHttpxClient, candidate.Client):
            return candidate
    raise RuntimeError("hooked client is not an httpx client")


def test_real_embedder_gate_writes_one_row_per_send(monkeypatch, tmp_path: Path) -> None:
    """One paid send through _LangchainEmbedder leaves one cost.jsonl row.

    The HTTP transport is scripted. The section index is already cached, so
    topic mode embeds only the query. The paid gate appends that row; the
    meter must not append a second one.
    """
    from ecgpipeline.llm_settings import resolve_embedding_model
    from ecgpipeline.paid_attempt import override_transport
    from graph_building.section_index import (
        _LangchainEmbedder,
        _cache_path,
        _fingerprint,
        _write_cache,
        build_default_embedder,
    )

    monkeypatch.setenv("API_KEY", "scripted")
    model = resolve_embedding_model()
    assert model
    document = _docs()[0]
    cache = tmp_path / "cache"
    digest = _fingerprint([document])
    _write_cache(
        _cache_path(cache, model, "BookA", "V1", digest),
        np.ones((1, 2), dtype=np.float64),
        [str(document.metadata.get("source_id") or "")],
        model,
        digest,
    )
    module = _httpx()
    sends = {"n": 0}

    def handler(request):
        url = str(getattr(request, "url", ""))
        if "embedding" not in url:
            raise AssertionError("scripted transport saw a non-embedding request")
        sends["n"] += 1
        payload = json.loads(request.content or b"{}")
        rows_in = payload.get("input") if isinstance(payload, dict) else []
        count = len(rows_in) if isinstance(rows_in, list) else 1
        return module.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {"object": "embedding", "index": index, "embedding": [0.1, 0.2]}
                    for index in range(count)
                ],
                "model": model,
                "usage": {"prompt_tokens": 4, "total_tokens": 4},
            },
        )

    run = tmp_path / "run"
    run.mkdir()
    prices = {
        "fetched_at": "2026-01-01T00:00:00+00:00",
        model: {
            "p_in": PRICE,
            "p_out": 0.0,
            "max_completion_tokens": 1,
            "fetched_at": "2026-01-01T00:00:00+00:00",
        },
    }
    catalog = SourceCatalog(
        documents_root=tmp_path,
        files=[CorpusFile("BookA", "V1", ("V1",), tmp_path / "BookA.jsonl")],
    )
    with job_budget(1.0, run_path=run, prices=prices):
        with override_transport(lambda sync: module.MockTransport(handler)):
            embedder = build_default_embedder()
            assert isinstance(embedder, _LangchainEmbedder)
            tools = literature_search_tools(
                catalog,
                [document],
                embedder=embedder,
                cache_dir=cache,
            )
            find = next(item for item in tools if item.name == "find_sections")
            with bound_agent(run, agent_id="V7", role="builder"):
                topic = find.invoke({"query": "pericarditis mimic", "match": "topic", "top_k": 1})
    assert "Anterior" in topic or "elevation" in topic.lower()
    rows = _ledger_rows(run)
    assert sends["n"] == 1
    assert len(rows) == sends["n"]
    assert rows[0]["category"] == "embedding"
    assert rows[0]["usd_source"] == "none"


class _RawEmbeddings:
    """Fake embeddings resource. create() is the HTTP boundary LangChain calls."""

    def __init__(self) -> None:
        self.sends = 0
        self.inputs: list[list[str]] = []
        self._lock = threading.Lock()

    def create(self, input: list[str] | str, **kwargs: object) -> dict:  # noqa: A002
        rows = [input] if isinstance(input, str) else list(input)
        with self._lock:
            self.sends += 1
            self.inputs.append(rows)
        return self._payload(rows)

    def _payload(self, rows: list[str]) -> dict:
        # Response order is reversed so a sort-by-index path would disagree with LangChain.
        data = [
            {"object": "embedding", "index": index, "embedding": [float(len(text)), float(index)]}
            for index, text in enumerate(rows)
        ]
        data.reverse()
        return {"data": data}


class _VectorClient:
    """Real raw-client shape with no usage, so the paid gate is what writes the row."""

    chunk_size = 1000

    def __init__(self) -> None:
        self.client = _RawEmbeddings()

    @property
    def sends(self) -> int:
        return self.client.sends

    @property
    def _invocation_params(self) -> dict:
        return {"model": MODEL}


class _PricedClient(_VectorClient):
    """Raw create() response carries provider usage, the way /embeddings does."""

    def __init__(self, *, cost: float | None, tokens: int = TOKENS) -> None:
        super().__init__()
        self.cost = cost
        self.tokens = tokens

        outer = self

        def _payload(rows: list[str]) -> dict:
            body = _RawEmbeddings._payload(outer.client, rows)
            usage: dict = {"prompt_tokens": outer.tokens, "total_tokens": outer.tokens}
            if outer.cost is not None:
                usage["cost"] = outer.cost
            body["usage"] = usage
            return body

        self.client._payload = _payload  # type: ignore[method-assign]


def _find(tmp_path: Path, embedder: object):
    tools = literature_search_tools(
        _catalog(tmp_path),
        _docs(),
        embedder=embedder,
        cache_dir=tmp_path / "cache",
    )
    return {item.name: item for item in tools}["find_sections"]


def _chat_row() -> dict:
    return {
        "model": "m",
        "category": "completion",
        "prompt_tokens": 5,
        "completion_tokens": 5,
        "usd": 0.01,
        "cost_usd": 0.01,
        "usd_source": "provider",
        "usd_known": True,
    }


def test_real_embedder_under_gate_one_row_per_send(tmp_path: Path) -> None:
    """P1b: the paid gate's row is the only row. Always-recording would write two."""
    from graph_building.section_index import _LangchainEmbedder

    client = _VectorClient()
    find = _find(tmp_path, _LangchainEmbedder(client, MODEL))
    run = tmp_path / "run"
    run.mkdir()
    with job_budget(1.0, run_path=run, prices=_prices()):
        with bound_agent(run, agent_id="V7", role="builder"):
            find.invoke({"query": "pericarditis mimic", "match": "topic", "top_k": 1})
            find.invoke({"query": "pericarditis mimic", "match": "topic", "top_k": 1})
    rows = _ledger_rows(run)
    assert client.sends >= 2
    assert len(rows) == client.sends
    assert all(row.get("usd_source") == "none" for row in rows)
    assert all(row.get("category") == "embedding" for row in rows)


def test_real_embedder_gate_sink_differs_from_agent_run(tmp_path: Path) -> None:
    """P4b: a budget ledger that is not the agent run still must not be charged twice."""
    from graph_building.section_index import _LangchainEmbedder

    evaluation = tmp_path / "eval"
    reason = tmp_path / "reason"
    evaluation.mkdir()
    reason.mkdir()
    client = _VectorClient()
    find = _find(tmp_path, _LangchainEmbedder(client, MODEL))
    with job_budget(1.0, run_path=evaluation, prices=_prices()):
        with bound_agent(reason, agent_id="V7", role="builder"):
            find.invoke({"query": "pericarditis mimic", "match": "topic", "top_k": 1})
    assert client.sends >= 1
    assert len(_rows(reason)) + len(_ledger_rows(evaluation)) == client.sends


def test_no_budget_builder_prices_provider_usage(tmp_path: Path) -> None:
    """KB builds have no job budget. Provider usage on the response keeps the run total a number."""
    from graph_building.section_index import _LangchainEmbedder

    client = _PricedClient(cost=0.00012)
    find = _find(tmp_path, _LangchainEmbedder(client, MODEL))
    run = tmp_path / "run"
    run.mkdir()
    with bound_agent(run, agent_id="V7", role="builder"):
        append_cost_row(run, _chat_row())
        before = cost_breakdowns(load_cost_series(run))
        find.invoke({"query": "pericarditis mimic", "match": "topic", "top_k": 1})
    rows = _rows(run)
    after = cost_breakdowns(load_cost_series(run))
    embedding = [row for row in rows if row.get("category") == "embedding"]
    assert before["cost_known"] is True
    assert before["total_usd"] == pytest.approx(0.01)
    assert len(embedding) == client.sends
    assert client.sends >= 1
    for row in embedding:
        assert row["role"] == "builder"
        assert row["kind"] == "embedding"
        assert row["usd_source"] == "provider"
        assert row["usd_known"] is True
        assert row["prompt_tokens"] == TOKENS
        assert row_cost_usd(row) == pytest.approx(0.00012)
    assert after["cost_known"] is True
    assert after["total_usd"] == pytest.approx(0.01 + 0.00012 * len(embedding))


def test_no_budget_table_rate_when_response_has_tokens_only(tmp_path: Path) -> None:
    """Tokens without a provider cost use the frozen embedding rate, and that estimate is not a charge."""
    from ecgpipeline.paid_attempt import price_snapshot
    from graph_building.section_index import _LangchainEmbedder

    client = _PricedClient(cost=None, tokens=TOKENS)
    find = _find(tmp_path, _LangchainEmbedder(client, MODEL))
    run = tmp_path / "run"
    run.mkdir()
    with price_snapshot(_prices()):
        with bound_agent(run, agent_id="V7", role="builder"):
            find.invoke({"query": "pericarditis mimic", "match": "topic", "top_k": 1})
    rows = _rows(run)
    assert len(rows) == client.sends
    expected = round(TOKENS * PRICE, 8)
    for row in rows:
        assert row["role"] == "builder"
        assert row["usd_source"] == "table"
        assert row["usd_known"] is True
        assert row["prompt_tokens"] == TOKENS
        assert provider_usd(row) is None
        assert row_cost_usd(row) == pytest.approx(expected)


def test_pooled_sends_keep_one_row_each_when_chat_rows_arrive(tmp_path: Path) -> None:
    """A chat row appended during the send must not swallow the embedding row."""
    from graph_building.run_state import get_run_state
    from graph_building.section_index import _LangchainEmbedder, _metered_embed

    run = tmp_path / "run"
    run.mkdir()
    get_run_state(run)

    class _ChatDuringQuery(_VectorClient):
        def __init__(self) -> None:
            super().__init__()
            resource = self.client
            original = resource.create

            def create(input: list[str] | str, **kwargs: object) -> dict:  # noqa: A002
                body = original(input, **kwargs)
                append_cost_row(run, _chat_row())
                return body

            resource.create = create  # type: ignore[method-assign]

    embedder = _LangchainEmbedder(_ChatDuringQuery(), MODEL)

    def one_send() -> None:
        with bound_agent(run, agent_id="V7", role="builder"):
            _metered_embed(embedder, lambda: embedder.embed_query("pericarditis mimic"))

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(one_send) for _ in range(4)]
        for future in futures:
            future.result()
    rows = _rows(run)
    embedding = [row for row in rows if row.get("category") == "embedding"]
    assert embedder._client.sends == 4
    assert len(embedding) == embedder._client.sends


def test_raw_path_batches_like_langchain_and_records_each_create(tmp_path: Path) -> None:
    """1001 texts are two create() calls. Each call has its own cost row, in LangChain's order."""
    from langchain_openai import OpenAIEmbeddings

    from graph_building.section_index import _LangchainEmbedder, _metered_embed

    class _BatchResource(_RawEmbeddings):
        def _payload(self, rows: list[str]) -> dict:
            body = super()._payload(rows)
            # The short tail batch is priced differently so a last-batch-only row cannot pass.
            tokens = len(rows) * 5 + (9 if len(rows) == 1 else 0)
            body["usage"] = {
                "prompt_tokens": tokens,
                "total_tokens": tokens,
                "cost": len(rows) * 0.0001 + (0.02 if len(rows) == 1 else 0.0),
            }
            return body

    texts = [f"section {index}" for index in range(1001)]

    def host(resource: _RawEmbeddings) -> OpenAIEmbeddings:
        client = OpenAIEmbeddings(
            model=MODEL,
            api_key="scripted",
            tiktoken_enabled=False,
            check_embedding_ctx_length=False,
            max_retries=0,
            chunk_size=1000,
        )
        client.client = resource  # type: ignore[assignment]
        return client

    oracle_resource = _BatchResource()
    expected = host(oracle_resource).embed_documents(texts)
    ours_resource = _BatchResource()
    embedder = _LangchainEmbedder(host(ours_resource), MODEL)
    run = tmp_path / "run"
    run.mkdir()
    with bound_agent(run, agent_id="V7", role="builder"):
        got = _metered_embed(embedder, lambda: embedder.embed_documents(texts))

    assert len(ours_resource.inputs) == 2
    assert [len(batch) for batch in ours_resource.inputs] == [1000, 1]
    assert ours_resource.inputs == oracle_resource.inputs
    assert got == [[float(value) for value in row] for row in expected]

    rows = [row for row in _rows(run) if row.get("category") == "embedding"]
    assert len(rows) == len(ours_resource.inputs)
    expected_tokens = [1000 * 5, 5 + 9]
    expected_cost = [1000 * 0.0001, 0.0001 + 0.02]
    for row, tokens, cost in zip(rows, expected_tokens, expected_cost):
        assert row["role"] == "builder"
        assert row["kind"] == "embedding"
        assert row["usd_source"] == "provider"
        assert row["prompt_tokens"] == tokens
        assert row_cost_usd(row) == pytest.approx(cost)
    breakdown = cost_breakdowns(load_cost_series(run))
    assert breakdown["cost_known"] is True
    assert breakdown["total_usd"] == pytest.approx(sum(expected_cost))
