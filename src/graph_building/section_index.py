"""Builder-only search indexes over section title and body.

The embedding index and the BM25 keyword index are a search aid for the
literature tool. They are not written to the knowledge base, the graph, or
the reasoning agent.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import os
import re
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

import bm25s
import numpy as np
from langchain_core.documents import Document

from graph_building.book_data import SearchHit
from ecgpipeline.content_hash import key_filename
from ecgpipeline.atomic_io import write_path_atomic

# OpenRouter fallback when the operator leaves embedding_model empty.
# Local connections with an empty field do not use this name.
EMBEDDING_MODEL = "openai/text-embedding-3-small"

# Reciprocal Rank Fusion constant from Cormack, Clarke, and Buettcher, SIGIR 2009.
# score += 1 / (k + rank), with rank starting at 1.
RRF_K = 60

# Lucene BM25 via bm25s. k1=1.2 and b=0.75 are Apache Lucene's
# BM25Similarity defaults, inside the ranges (1.2-2 for k1, 0.5-0.8 for b)
# given by Robertson and Zaragoza, "The Probabilistic Relevance Framework:
# BM25 and Beyond", 2009, https://doi.org/10.1561/1500000019. Tokens are
# lowercased, English stopwords shipped with bm25s are removed, there is no
# stemmer, and the token pattern keeps words of two or more characters.
_BM25_K1 = 1.2
_BM25_B = 0.75
_BM25_METHOD = "lucene"
_BM25_DIR_NAME = "bm25"
_BM25_META_NAME = "sections.json"
_BM25_TOKENIZER = (
    "bm25s.tokenize lower=True stopwords=english stemmer=none pattern=(?u)\\b\\w\\w+\\b"
)

_EMBEDDING_USE_CASE = "kb_building"
_CACHE_DIR_NAME = "section_embedding_index"


class Embedder(Protocol):
    """Injected embedding backend. One vector per text, same order.

    A call may set ``last_usage`` to a dict before it returns
    (``prompt_tokens``, and ``cost`` when the provider priced the call).
    Missing usage is recorded as an unknown charge.
    """

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed section texts."""

    def embed_query(self, text: str) -> list[float]:
        """Embed one search query."""


_CALL_USAGE: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "embedding_call_usage", default=None
)
_GATE_LEDGER: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "embedding_gate_ledger", default=None
)
# Raw embeddings create() is batched. Each batch writes its own cost row, so the
# meter must not add another row for the whole embed_documents call.
_BATCH_ROWS: contextvars.ContextVar[int] = contextvars.ContextVar("embedding_batch_rows", default=0)


def _usage_dict(payload: Any) -> dict[str, Any] | None:
    """Prompt tokens and provider cost from an embeddings response, if it has them."""
    usage: Any = None
    if isinstance(payload, Mapping):
        usage = payload.get("usage")
    elif payload is not None:
        usage = getattr(payload, "usage", None)
    if usage is None:
        return None
    if hasattr(usage, "model_dump"):
        dumped = usage.model_dump()
        extra = getattr(usage, "model_extra", None) or getattr(usage, "__pydantic_extra__", None) or {}
        if isinstance(dumped, dict):
            usage = {**dumped, **(extra if isinstance(extra, Mapping) else {})}
    if not isinstance(usage, Mapping):
        pulled: dict[str, Any] = {}
        for key in ("prompt_tokens", "total_tokens", "cost"):
            if hasattr(usage, key):
                pulled[key] = getattr(usage, key)
        usage = pulled
    out: dict[str, Any] = {}
    prompt = usage.get("prompt_tokens")
    if prompt is None:
        prompt = usage.get("total_tokens")
    try:
        if prompt is not None and not isinstance(prompt, bool):
            out["prompt_tokens"] = int(prompt)
    except (TypeError, ValueError):
        pass
    cost = usage.get("cost")
    if cost is not None and not isinstance(cost, bool):
        try:
            out["cost"] = float(cost)
        except (TypeError, ValueError):
            pass
    return out or None


def _embedding_rows(payload: Any) -> Any:
    """Vectors from a raw embeddings response, or the payload when it is already vectors."""
    if isinstance(payload, (str, bytes, list)):
        return payload
    data = payload.get("data") if isinstance(payload, Mapping) else getattr(payload, "data", None)
    if not isinstance(data, list):
        return payload
    indexed: list[tuple[int, Any]] = []
    for position, item in enumerate(data):
        if isinstance(item, Mapping):
            index = item.get("index", position)
            vector = item.get("embedding")
        else:
            index = getattr(item, "index", position)
            vector = getattr(item, "embedding", None)
        try:
            order = int(index)
        except (TypeError, ValueError):
            order = position
        indexed.append((order, vector))
    indexed.sort(key=lambda pair: pair[0])
    return [vector for _, vector in indexed]


def _raw_embeddings_create(client: object) -> tuple[Callable[..., Any], dict[str, Any]] | None:
    """OpenAIEmbeddings.client.create, which still has the response LangChain drops."""
    inner = getattr(client, "client", None)
    create = getattr(inner, "create", None)
    params = getattr(client, "_invocation_params", None)
    if callable(create) and isinstance(params, dict):
        return create, params
    return None


def _chunk_size(client: object) -> int:
    """LangChain's batch size. OpenAIEmbeddings defaults to 1000."""
    raw = getattr(client, "chunk_size", None)
    try:
        size = 1000 if raw is None else int(raw)
    except (TypeError, ValueError):
        size = 1000
    if isinstance(raw, bool) or size < 1:
        return 1000
    return size


def _response_vectors(payload: Any) -> list[Any]:
    """Embedding vectors in the order OpenAIEmbeddings.embed_documents keeps.

    A dict response is read as-is. Any other response is ``model_dump()``ed
    first. Rows stay in response order; they are not re-sorted by index.
    """
    body = payload
    if not isinstance(body, dict) and hasattr(body, "model_dump"):
        dumped = body.model_dump()
        if isinstance(dumped, dict):
            body = dumped
    data = body.get("data") if isinstance(body, Mapping) else getattr(body, "data", None)
    if not isinstance(data, list):
        return []
    vectors: list[Any] = []
    for item in data:
        if isinstance(item, Mapping):
            vectors.append(item.get("embedding"))
        else:
            vectors.append(getattr(item, "embedding", None))
    return vectors


def _keep_chunk_usage(index: int, count: int) -> bool:
    """Every batch keeps its own usage. An earlier create() is not replaced by a later one."""
    return 0 <= index < count or count == 0


def _embedding_chunks(client: object, texts: list[str], *, query: bool) -> list[list[str]]:
    """Same slices embed_documents sends when check_embedding_ctx_length is off."""
    if query:
        return [list(texts)]
    size = _chunk_size(client)
    return [list(texts[start : start + size]) for start in range(0, len(texts), size)]


def _invoke_embedding_client(client: object, texts: list[str], *, query: bool) -> tuple[Any, dict[str, Any] | None]:
    """Fallback for a client that has no raw embeddings ``create``."""
    if query:
        payload = client.embed_query(texts[0])  # type: ignore[attr-defined]
    else:
        payload = client.embed_documents(list(texts))  # type: ignore[attr-defined]
    rows = _embedding_rows(payload)
    if query and isinstance(rows, list) and rows and isinstance(rows[0], list):
        rows = rows[0]
    return rows, _usage_dict(payload)


class _LangchainEmbedder:
    """OpenAIEmbeddings adapter. Holds the pinned model name for the cache key."""

    def __init__(self, client: object, model: str) -> None:
        self._client = client
        self.model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._embed(list(texts), query=False)
        return [[float(value) for value in row] for row in vectors]

    def embed_query(self, text: str) -> list[float]:
        vector = self._embed([text], query=True)
        return [float(value) for value in vector]

    def _embed(self, texts: list[str], *, query: bool) -> Any:
        import time
        from contextlib import nullcontext

        from ecgpipeline.llm_resilience import transport_retry_delay
        from ecgpipeline.paid_attempt import (
            begin_attempt,
            finish_error,
            finish_result,
            gate_installed,
            invoke_open,
            invoke_scope,
            metered_ledger,
            new_attempt,
            text_byte_length,
        )

        def _retry(send: Callable[[], Any]) -> Any:
            taken = 0
            while True:
                try:
                    return send()
                except Exception as exc:
                    delay = transport_retry_delay(exc, taken, 2)
                    if delay is None:
                        raise
                    time.sleep(delay)
                    taken += 1

        def _finish_attempt(info: Any, vectors: Any, usage: dict[str, Any] | None) -> bool:
            self.last_usage = usage
            if usage is not None:
                _CALL_USAGE.set(dict(usage))
            reported = None if usage is None else usage.get("cost")
            finish_result(vectors, {} if reported is None else {"cost": reported})
            ledger = metered_ledger(info.attempt_id)
            if ledger:
                _GATE_LEDGER.set(ledger)
            return _gate_covers(ledger)

        def _once_fallback() -> Any:
            payload = {"model": self.model, "input": list(texts)}
            info = new_attempt(
                use_case="kb_building",
                model=self.model,
                payload=payload,
                payload_bytes=text_byte_length(list(texts)),
                max_tokens=0,
                kind="embedding",
            )
            begin_attempt(info)
            try:
                vectors, usage = _invoke_embedding_client(self._client, list(texts), query=query)
            except Exception as exc:
                self.last_usage = None
                finish_error(exc)
                raise
            _finish_attempt(info, vectors, usage)
            return vectors

        def _one_chunk(chunk: list[str]) -> tuple[list[Any], dict[str, Any] | None, bool]:
            """One create() call. Retries this chunk only, so an accepted prefix is not resent."""
            create, params = raw

            def send() -> tuple[list[Any], dict[str, Any] | None, bool]:
                payload_info = {"model": self.model, "input": list(chunk)}
                info = new_attempt(
                    use_case="kb_building",
                    model=self.model,
                    payload=payload_info,
                    payload_bytes=text_byte_length(list(chunk)),
                    max_tokens=0,
                    kind="embedding",
                )
                begin_attempt(info)
                try:
                    payload = create(input=list(chunk), **params)
                    vectors = _response_vectors(payload)
                    usage = _usage_dict(payload)
                except Exception as exc:
                    self.last_usage = None
                    finish_error(exc)
                    raise
                gated = _finish_attempt(info, vectors, usage)
                return vectors, usage, gated

            return _retry(send)

        raw = _raw_embeddings_create(self._client)
        scope = invoke_scope() if gate_installed() and not invoke_open() else nullcontext()
        with scope:
            if raw is None:
                return _retry(_once_fallback)
            from graph_building.cost import record_embedding_cost

            chunks = _embedding_chunks(self._client, list(texts), query=query)
            vectors: list[Any] = []
            for index, chunk in enumerate(chunks):
                part, usage, gated = _one_chunk(chunk)
                vectors.extend(part)
                if not gated and _keep_chunk_usage(index, len(chunks)):
                    record_embedding_cost(self, usage=usage)
            _BATCH_ROWS.set(len(chunks))
            if query:
                return vectors[0] if vectors else []
            return vectors


def build_default_embedder() -> Embedder | None:
    """OpenAI-compatible embeddings on the kb-builder connection, or None.

    The connection supplies the base URL and API key. The model name comes
    from ``embedding_model`` in LLM settings (OpenRouter empty falls back to
    ``EMBEDDING_MODEL``; local empty returns None so keyword search can run).
    """
    try:
        from langchain_openai import OpenAIEmbeddings

        from ecgpipeline.llm_settings import connection_for, resolve_embedding_model
    except Exception:
        return None
    try:
        connection = connection_for(_EMBEDDING_USE_CASE)
        model = resolve_embedding_model()
    except Exception:
        return None
    api_key = str(connection.api_key or "").strip()
    base_url = str(connection.base_url or "").strip()
    model_name = str(model or "").strip()
    if not api_key or not base_url or not model_name:
        return None
    from ecgpipeline.llm_settings import EMBEDDING_CALL_DEADLINE_S
    from ecgpipeline.paid_attempt import gate_installed, hooked_http_clients

    try:
        http_client, http_async_client = hooked_http_clients(
            base_url=base_url, timeout=None, deadline=EMBEDDING_CALL_DEADLINE_S
        )
        client = OpenAIEmbeddings(
            model=model_name,
            api_key=api_key,
            base_url=base_url,
            # OpenRouter ids are not tiktoken encodings.
            tiktoken_enabled=False,
            check_embedding_ctx_length=False,
            max_retries=0,
            http_client=http_client,
            http_async_client=http_async_client,
        )
    except Exception:
        if gate_installed():
            raise
        return None
    return _LangchainEmbedder(client, model=model_name)


def default_cache_dir() -> Path:
    """Machine-generated index cache. Tests pass their own directory."""
    from ecgpipeline.paths import GENERATED_ROOT

    return GENERATED_ROOT / _CACHE_DIR_NAME


def section_search_text(document: Document) -> str:
    """Title and body, the text that is embedded."""
    title = str(document.metadata.get("title") or "")
    body = str(document.page_content or "")
    return f"{title}\n{body}"


def _refuse_closed_budget() -> None:
    """Refuse when the shared budget is already closed. Does not open a second one."""
    from run_records.spend_gate import raise_if_spend_gate

    raise_if_spend_gate()


def _accounted_ledgers() -> set[str]:
    """Job ledger paths (``runs/<job>/cost.jsonl``) a row written here would already be counted against."""
    paths: set[str] = set()
    try:
        from graph_building.paths import COST_FILENAME
        from run_records.spend_gate import cost_run_dirs

        for run in cost_run_dirs():
            paths.add(str((Path(run) / COST_FILENAME).resolve()))
    except Exception:
        pass
    return paths


def _gate_covers(ledger: str | None) -> bool:
    """True when the paid gate wrote this attempt into a ledger we already count."""
    if not ledger:
        return False
    return ledger in _accounted_ledgers()


def _metered_embed(embedder: Embedder, call: Callable[[], Any]) -> Any:
    """Run one embedding send and record it when nothing else wrote the row.

    The raw client writes one cost row per create() batch. The paid gate writes
    one row per attempt and names that ledger. A chat row landing in the same
    file during the send is neither of those, so this still records the embedding.
    """
    _refuse_closed_budget()
    usage_token = _CALL_USAGE.set(None)
    gate_token = _GATE_LEDGER.set(None)
    batch_token = _BATCH_ROWS.set(0)
    try:
        result = call()
        usage = _CALL_USAGE.get()
        ledger = _GATE_LEDGER.get()
        batches = _BATCH_ROWS.get()
    finally:
        _CALL_USAGE.reset(usage_token)
        _GATE_LEDGER.reset(gate_token)
        _BATCH_ROWS.reset(batch_token)
    if batches:
        return result
    if not _gate_covers(ledger):
        from graph_building.cost import record_embedding_cost

        record_embedding_cost(embedder, usage=usage)
    return result


def _embedding_search(
    query: str,
    documents: Sequence[Document],
    embedder: Embedder,
    *,
    top_k: int,
    cache_dir: Path,
    model_name: str | None = None,
) -> list[SearchHit]:
    """Rank sections by cosine similarity to ``query``.

    Document vectors are cached under ``cache_dir``. The query is embedded on
    every call.
    """
    needle = query.strip()
    if not needle or top_k < 1:
        return []
    chosen_model = _model_name(embedder, model_name)
    indexed, matrix = _load_section_matrix(
        documents,
        embedder,
        model_name=chosen_model,
        cache_dir=Path(cache_dir),
    )
    if not indexed:
        return []
    query_vector = np.asarray(
        _metered_embed(embedder, lambda: embedder.embed_query(needle)),
        dtype=np.float64,
    )
    scores = _cosine_similarity(matrix, query_vector)
    hits = [
        SearchHit(document=document, score=float(score), occurrences=0)
        for document, score in zip(indexed, scores)
    ]
    hits.sort(key=lambda hit: (-hit.score, hit.file_name, hit.source_id))
    return hits[:top_k]


def _bm25_search(
    query: str,
    documents: Sequence[Document],
    *,
    top_k: int,
    cache_dir: Path,
) -> list[SearchHit]:
    """Rank sections with BM25 over title and body.

    Uses ``bm25s`` 0.3.14, Lucene variant, k1=1.2, b=0.75. Tokenisation is
    lowercase, the library's English stopwords, and no stemmer. Sections with
    score 0 are omitted. Within one source version, ties break by file name,
    then section id.

    One index is cached per source version under ``cache_dir / "bm25"``,
    keyed by the same text fingerprint as the embedding index and with no
    model name. It is rebuilt when those section texts change. Hits from a
    single source version keep that index's raw BM25 score. Hits from several
    source versions are ranked inside each version, then fused with
    reciprocal rank fusion (``k=RRF_K``). Those hits carry the fused score,
    and ``top_k`` is applied after fusion.
    """
    needle = query.strip()
    if not needle or top_k < 1:
        return []
    query_tokens = _bm25_query_tokens(needle)
    if not query_tokens:
        return []
    rankings: list[list[SearchHit]] = []
    for group in _load_bm25_groups(documents, Path(cache_dir)):
        retriever = group.retriever
        if not isinstance(retriever, bm25s.BM25):
            continue
        scores = _bm25_scores(retriever, query_tokens)
        hits: list[SearchHit] = []
        for document, score in zip(group.documents, scores):
            value = float(score)
            # A section that contains none of the query tokens scores 0.
            if value <= 0.0:
                continue
            hits.append(SearchHit(document=document, score=value, occurrences=0))
        if not hits:
            continue
        hits.sort(key=lambda hit: (-hit.score, hit.file_name, hit.source_id))
        rankings.append(hits)
    if len(rankings) <= 1:
        return rankings[0][:top_k] if rankings else []
    # Each version has its own IDF and length norm, so raw scores do not merge.
    return reciprocal_rank_fusion(rankings, k=RRF_K)[:top_k]


def keyword_search(
    query: str,
    documents: Sequence[Document],
    *,
    top_k: int,
    cache_dir: Path,
) -> list[SearchHit]:
    """BM25-only ranking when embeddings are unavailable."""
    return _bm25_search(query, documents, top_k=top_k, cache_dir=cache_dir)


def _hybrid_search(
    query: str,
    documents: Sequence[Document],
    embedder: Embedder,
    *,
    top_k: int,
    cache_dir: Path,
    model_name: str | None = None,
    rrf_k: int = RRF_K,
) -> list[SearchHit]:
    """Reciprocal rank fusion of the BM25 ranking and the embedding ranking.

    Both lists are fused in full. ``top_k`` is applied after fusion.
    """
    needle = query.strip()
    if not needle or top_k < 1:
        return []
    width = max(len(documents), 1)
    keyword_hits = _bm25_search(needle, documents, top_k=width, cache_dir=cache_dir)
    embedding_hits = _embedding_search(
        needle,
        documents,
        embedder,
        top_k=width,
        cache_dir=cache_dir,
        model_name=model_name,
    )
    fused = reciprocal_rank_fusion([keyword_hits, embedding_hits], k=rrf_k)
    return fused[:top_k]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[SearchHit]],
    *,
    k: int = RRF_K,
) -> list[SearchHit]:
    """Fuse rankings with Reciprocal Rank Fusion.

    Cormack, Clarke, and Buettcher, "Reciprocal Rank Fusion Outperforms
    Condorcet and Individual Rank Learning Methods", SIGIR 2009:
    ``score(d) = Σ 1 / (k + rank)``, rank starting at 1. A section that appears
    in only one list keeps that list's contribution. Ties break by file name,
    then section id.
    """
    if k < 0:
        raise ValueError("RRF k must be >= 0")
    scores: dict[str, float] = {}
    documents: dict[str, Document] = {}
    for ranking in rankings:
        seen: set[str] = set()
        rank = 0
        for hit in ranking:
            section_id = hit.source_id
            if not section_id or section_id in seen:
                continue
            seen.add(section_id)
            rank += 1
            documents.setdefault(section_id, hit.document)
            scores[section_id] = scores.get(section_id, 0.0) + 1.0 / (k + rank)
    ordered = sorted(
        scores,
        key=lambda section_id: (
            -scores[section_id],
            str(documents[section_id].metadata.get("file_name") or ""),
            section_id,
        ),
    )
    return [
        SearchHit(document=documents[section_id], score=scores[section_id], occurrences=0)
        for section_id in ordered
    ]


def _model_name(embedder: Embedder, model_name: str | None) -> str:
    if model_name and str(model_name).strip():
        return str(model_name).strip()
    named = getattr(embedder, "model", None)
    text = str(named or "").strip()
    return text or EMBEDDING_MODEL


def _index_value(document: Document) -> int:
    raw = document.metadata.get("index", 0)
    try:
        return int(raw)
    except (TypeError, ValueError):
        return 0


def _indexable(document: Document) -> bool:
    title = str(document.metadata.get("title") or "").strip()
    body = str(document.page_content or "").strip()
    return bool(title or body)


def _source_version(document: Document) -> tuple[str, str]:
    file_name = str(document.metadata.get("file_name") or "")
    version = str(document.metadata.get("version") or "")
    return file_name, version


def _fingerprint(documents: Sequence[Document]) -> str:
    """Hash of the section texts in index order. Length prefixes keep boundaries."""
    hasher = hashlib.sha256()
    for document in documents:
        raw = section_search_text(document).encode("utf-8")
        hasher.update(len(raw).to_bytes(8, "big"))
        hasher.update(raw)
    return hasher.hexdigest()


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    cleaned = cleaned.strip("._")
    return (cleaned[:120] or "none")


def _cache_path(
    cache_dir: Path,
    model_name: str,
    file_name: str,
    version: str,
    digest: str,
) -> Path:
    return (
        Path(cache_dir)
        / _slug(model_name)
        / _slug(file_name)
        / _slug(version)
        / key_filename(digest, ".npz")
    )


def _bm25_cache_path(cache_dir: Path, file_name: str, version: str, digest: str) -> Path:
    """Sibling of the model folders. The fingerprint is the directory name."""
    return Path(cache_dir) / _BM25_DIR_NAME / _slug(file_name) / _slug(version) / digest


@dataclass
class _Group:
    file_name: str
    version: str
    documents: list[Document]
    digest: str
    path: Path
    matrix: np.ndarray | None = None


def _load_section_matrix(
    documents: Sequence[Document],
    embedder: Embedder,
    *,
    model_name: str,
    cache_dir: Path,
) -> tuple[list[Document], np.ndarray]:
    grouped: dict[tuple[str, str], list[Document]] = {}
    for document in documents:
        if not _indexable(document):
            continue
        grouped.setdefault(_source_version(document), []).append(document)

    groups: list[_Group] = []
    for file_name, version in sorted(grouped):
        ordered = sorted(
            grouped[(file_name, version)],
            key=lambda document: (_index_value(document), str(document.metadata.get("source_id") or "")),
        )
        digest = _fingerprint(ordered)
        groups.append(
            _Group(
                file_name=file_name,
                version=version,
                documents=ordered,
                digest=digest,
                path=_cache_path(cache_dir, model_name, file_name, version, digest),
            )
        )

    pending: list[_Group] = []
    for group in groups:
        source_ids = [str(document.metadata.get("source_id") or "") for document in group.documents]
        group.matrix = _read_cache(group.path, source_ids, model_name, group.digest)
        if group.matrix is None:
            pending.append(group)

    if pending:
        texts = [section_search_text(document) for group in pending for document in group.documents]
        vectors = _metered_embed(embedder, lambda: embedder.embed_documents(texts))
        if len(vectors) != len(texts):
            raise ValueError("embedder returned a different number of vectors than texts")
        cursor = 0
        for group in pending:
            count = len(group.documents)
            # float32 is the on-disk form, so a later cache hit scores the same values.
            block = np.asarray(vectors[cursor : cursor + count], dtype=np.float32).astype(np.float64)
            cursor += count
            if block.ndim != 2 or block.shape[0] != count or block.shape[1] == 0:
                raise ValueError("embedder returned malformed vectors")
            source_ids = [str(document.metadata.get("source_id") or "") for document in group.documents]
            _write_cache(group.path, block, source_ids, model_name, group.digest)
            group.matrix = block

    indexed: list[Document] = []
    blocks: list[np.ndarray] = []
    for group in groups:
        if group.matrix is None:
            continue
        indexed.extend(group.documents)
        blocks.append(group.matrix)
    if not blocks:
        return [], np.zeros((0, 0), dtype=np.float64)
    return indexed, np.vstack(blocks)


def _read_cache(
    path: Path,
    source_ids: list[str],
    model_name: str,
    digest: str,
) -> np.ndarray | None:
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as payload:
            saved_ids = json.loads(str(payload["source_ids"]))
            saved_model = str(payload["model"])
            saved_digest = str(payload["fingerprint"])
            matrix = np.asarray(payload["embeddings"], dtype=np.float64).copy()
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None
    if saved_ids != source_ids or saved_model != model_name or saved_digest != digest:
        return None
    if matrix.ndim != 2 or matrix.shape[0] != len(source_ids):
        return None
    return matrix


def _write_cache(
    path: Path,
    matrix: np.ndarray,
    source_ids: list[str],
    model_name: str,
    digest: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_path_atomic(
        path,
        lambda temporary: np.savez_compressed(
            temporary,
            embeddings=np.asarray(matrix, dtype=np.float32),
            source_ids=np.asarray(json.dumps(source_ids)),
            model=np.asarray(model_name),
            fingerprint=np.asarray(digest),
        ),
        suffix=".npz",
    )
    for sibling in path.parent.glob("*.npz"):
        if sibling.name.startswith("."):
            continue
        if sibling != path:
            sibling.unlink()


class _NoTokens:
    """A source version whose sections produced no indexable tokens."""


_NO_TOKENS = _NoTokens()


@dataclass
class _Bm25Group:
    file_name: str
    version: str
    documents: list[Document]
    digest: str
    path: Path
    retriever: bm25s.BM25 | _NoTokens | None = None


def _bm25_tokenize(texts: list[str], *, return_ids: bool):
    return bm25s.tokenize(
        texts,
        lower=True,
        stopwords="english",
        stemmer=None,
        return_ids=return_ids,
        show_progress=False,
        leave=False,
    )


def _bm25_query_tokens(query: str) -> list[str]:
    tokenized = _bm25_tokenize([query], return_ids=False)
    if not tokenized:
        return []
    return [str(token) for token in tokenized[0] if str(token)]


def _new_bm25() -> bm25s.BM25:
    return bm25s.BM25(
        k1=_BM25_K1,
        b=_BM25_B,
        method=_BM25_METHOD,
        backend="numpy",
        csc_backend="numpy",
    )


def _bm25_scores(retriever: bm25s.BM25, query_tokens: list[str]) -> np.ndarray:
    vocab = retriever.vocab_dict or {}
    known = [token for token in query_tokens if token in vocab]
    count = int(retriever.scores["num_docs"])
    if not known:
        return np.zeros(count, dtype=np.float64)
    return np.asarray(retriever.get_scores(known), dtype=np.float64)


def _load_bm25_groups(documents: Sequence[Document], cache_dir: Path) -> list[_Bm25Group]:
    """One index per source version, same order and fingerprint as embeddings.

    Inverse document frequency is computed inside that source version. Rankings
    from different versions are not comparable as raw scores; ``_bm25_search``
    fuses them with reciprocal rank fusion, and a single version keeps the raw
    BM25 score.
    """
    grouped: dict[tuple[str, str], list[Document]] = {}
    for document in documents:
        if not _indexable(document):
            continue
        grouped.setdefault(_source_version(document), []).append(document)

    groups: list[_Bm25Group] = []
    for file_name, version in sorted(grouped):
        ordered = sorted(
            grouped[(file_name, version)],
            key=lambda document: (_index_value(document), str(document.metadata.get("source_id") or "")),
        )
        digest = _fingerprint(ordered)
        groups.append(
            _Bm25Group(
                file_name=file_name,
                version=version,
                documents=ordered,
                digest=digest,
                path=_bm25_cache_path(cache_dir, file_name, version, digest),
            )
        )

    for group in groups:
        source_ids = [str(document.metadata.get("source_id") or "") for document in group.documents]
        cached = _read_bm25_cache(group.path, source_ids, group.digest)
        if cached is not None:
            group.retriever = cached
            continue
        texts = [section_search_text(document) for document in group.documents]
        tokenized = _bm25_tokenize(texts, return_ids=True)
        # bm25s cannot build an index when every section tokenises to nothing.
        # Those sections score 0 for every query, so the cache records that.
        if not getattr(tokenized, "vocab", None):
            _write_bm25_cache(group.path, None, source_ids, group.digest)
            group.retriever = _NO_TOKENS
            continue
        retriever = _new_bm25()
        retriever.index(tokenized, show_progress=False, leave_progress=False)
        _write_bm25_cache(group.path, retriever, source_ids, group.digest)
        group.retriever = retriever
    return groups


def _bm25_meta(source_ids: list[str], digest: str, *, empty: bool = False) -> dict:
    meta = {
        "fingerprint": digest,
        "source_ids": source_ids,
        "k1": _BM25_K1,
        "b": _BM25_B,
        "method": _BM25_METHOD,
        "tokenizer": _BM25_TOKENIZER,
        "bm25s": bm25s.__version__,
    }
    if empty:
        meta["empty"] = True
    return meta


def _read_bm25_cache(
    path: Path,
    source_ids: list[str],
    digest: str,
) -> bm25s.BM25 | _NoTokens | None:
    meta_path = path / _BM25_META_NAME
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(meta, dict):
        return None
    empty = meta.get("empty") is True
    expected = _bm25_meta(source_ids, digest, empty=empty)
    if any(meta.get(key) != value for key, value in expected.items()):
        return None
    if empty:
        return _NO_TOKENS
    try:
        retriever = bm25s.BM25.load(
            path,
            load_corpus=False,
            mmap=False,
            allow_pickle=False,
            show_progress=False,
            leave_progress=False,
            verbosity=0,
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None
    num_docs = retriever.scores.get("num_docs") if isinstance(retriever.scores, dict) else None
    if num_docs != len(source_ids):
        return None
    return retriever


def _write_bm25_cache(
    path: Path,
    retriever: bm25s.BM25 | None,
    source_ids: list[str],
    digest: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{os.getpid()}.tmp"
    if temporary.exists():
        shutil.rmtree(temporary)
    try:
        temporary.mkdir()
        if retriever is not None:
            # The section text itself is not stored. The index keeps tokens only.
            retriever.save(temporary, corpus=None, show_progress=False, leave_progress=False)
        (temporary / _BM25_META_NAME).write_text(
            json.dumps(_bm25_meta(source_ids, digest, empty=retriever is None), ensure_ascii=False),
            encoding="utf-8",
        )
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()
        temporary.rename(path)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    for sibling in path.parent.iterdir():
        if sibling.name.startswith("."):
            continue
        if sibling == path:
            continue
        if sibling.is_dir():
            shutil.rmtree(sibling)
        else:
            sibling.unlink()


def _cosine_similarity(matrix: np.ndarray, query: np.ndarray) -> np.ndarray:
    query = np.asarray(query, dtype=np.float64).reshape(-1)
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2 or query.ndim != 1 or matrix.shape[1] != query.shape[0]:
        raise ValueError(
            f"embedding dimension mismatch: documents {getattr(matrix, 'shape', None)} "
            f"vs query {getattr(query, 'shape', None)}"
        )
    query_norm = float(np.linalg.norm(query))
    row_norms = np.linalg.norm(matrix, axis=1)
    denominators = row_norms * query_norm
    dots = matrix @ query
    scores = np.zeros(matrix.shape[0], dtype=np.float64)
    np.divide(dots, denominators, out=scores, where=denominators > 0)
    return scores
