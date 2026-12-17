from pathlib import Path

import pytest
from langchain_core.documents import Document

from graph_building.book_data import (
    SEARCH_FULL_TEXT_LIMIT,
    SearchHit,
    format_search_results,
    hits_by_file,
)
from graph_building.corpus import CorpusFile, SourceCatalog
from graph_building.search import closest_match, exact_match, meaning_match
from graph_building.section_index import (
    RRF_K,
    _fingerprint,
    _bm25_search,
    _embedding_search,
    _hybrid_search,
    reciprocal_rank_fusion,
    section_search_text,
)
from graph_building.tools import get_book_tools, literature_search_tools
from run_records import bound_agent, read_run_log, read_search_log


def _doc(file_name: str, index: int, content: str, title: str = "", version: str = "V1") -> Document:
    return Document(
        page_content=content,
        metadata={
            "file_name": file_name,
            "version": version,
            "index": index,
            "title": title or f"{file_name} {index}",
            "source_id": f"{file_name}/{version}/{index}",
            "virtual_path": f"data/{file_name}",
        },
    )


def _corpus() -> list[Document]:
    docs = []
    for index in range(12):
        docs.append(_doc("BookA", index, f"STEMI localization paragraph {index}"))
    for index in range(13):
        docs.append(_doc("BookB", index, f"STEMI treatment paragraph {index}"))
    docs.append(_doc("BookC", 0, "Pericarditis can mimic infarction."))
    return docs


def _ordered(docs: list[Document]) -> list[Document]:
    def key(document: Document) -> tuple:
        raw = document.metadata.get("index", 0)
        try:
            index = int(raw)
        except (TypeError, ValueError):
            index = 0
        return (
            str(document.metadata.get("file_name") or ""),
            str(document.metadata.get("version") or ""),
            index,
            str(document.metadata.get("source_id") or ""),
        )

    return sorted(docs, key=key)


def _exact_hits(query: str, docs: list[Document], top_k: int = 100) -> list[SearchHit]:
    ordered = _ordered(docs)
    matches = exact_match(query, [section_search_text(document) for document in ordered], top_k=top_k)
    return [
        SearchHit(document=ordered[match.index], score=match.score, occurrences=int(match.score))
        for match in matches
    ]


def _closest_hits(query: str, docs: list[Document], top_k: int = 3) -> list[SearchHit]:
    ordered = _ordered(docs)
    matches = closest_match(query, [section_search_text(document) for document in ordered], top_k=top_k)
    return [
        SearchHit(document=ordered[match.index], score=match.score, occurrences=1)
        for match in matches
    ]


def _search_tools(catalog: SourceCatalog, docs: list[Document], **kwargs):
    return {item.name: item for item in literature_search_tools(catalog, docs, **kwargs)}


def test_exact_match_is_case_insensitive_and_counts_occurrences():
    hits = _exact_hits("stemi", _corpus())
    assert len(hits) == 25
    by_file = {row["file_name"]: row["hit_count"] for row in hits_by_file(hits)}
    assert by_file == {"BookB": 13, "BookA": 12}
    assert all(hit.score == 1.0 for hit in hits)
    assert _exact_hits("pericarditis", _corpus())[0].file_name == "BookC"
    assert len(exact_match("STEMI", [section_search_text(document) for document in _corpus()])) == 3


def test_exact_match_misses_when_phrase_absent():
    assert exact_match("tako-tsubo", [section_search_text(document) for document in _corpus()]) == []


def test_closest_match_returns_n_ordered_matches_without_a_cutoff():
    hits = _closest_hits("pericarditis mimic", _corpus(), top_k=3)
    assert len(hits) == 3
    assert hits[0].file_name == "BookC"
    scores = [hit.score for hit in hits]
    assert scores == sorted(scores, reverse=True)
    weak = closest_match("zzzz-not-a-term", ["alpha", "beta"])
    assert len(weak) == 2


def test_full_text_below_20_hits():
    docs = [_doc("BookA", i, f"unique phrase {i}") for i in range(19)]
    hits = _exact_hits("unique phrase", docs)
    assert len(hits) == 19
    message, shown = format_search_results(
        hits,
        tool="find_exact_text",
        query="unique phrase",
        format_docs=lambda items: "\n".join(d.page_content for d in items),
    )
    assert "showing section text" in message
    assert "unique phrase 0" in message
    assert len(shown) == 19


def test_overflow_at_20_returns_counts_not_bodies():
    docs = [_doc("BookA", i, "STEMI") for i in range(10)] + [
        _doc("BookB", i, "STEMI") for i in range(10)
    ]
    hits = _exact_hits("STEMI", docs)
    assert len(hits) == SEARCH_FULL_TEXT_LIMIT
    message, shown = format_search_results(
        hits,
        tool="find_exact_text",
        query="STEMI",
        format_docs=lambda items: "SHOULD_NOT_APPEAR",
    )
    assert shown == []
    assert "SHOULD_NOT_APPEAR" not in message
    assert "section text omitted" in message
    assert '"hit_count": 10' in message
    assert "BookA" in message and "BookB" in message


def test_full_text_limit_zero_omits_bodies():
    docs = [_doc("BookA", i, f"unique phrase {i}") for i in range(3)]
    hits = _exact_hits("unique phrase", docs)
    message, shown = format_search_results(
        hits,
        tool="find_exact_text",
        query="unique phrase",
        format_docs=lambda items: "SHOULD_NOT_APPEAR",
        full_text_limit=0,
    )
    assert shown == []
    assert "SHOULD_NOT_APPEAR" not in message


def _catalog(tmp_path: Path) -> SourceCatalog:
    return SourceCatalog(
        documents_root=tmp_path,
        files=[
            CorpusFile("BookA", "V1", ("V1",), tmp_path / "BookA.jsonl"),
            CorpusFile("BookB", "V1", ("V1",), tmp_path / "BookB.jsonl"),
            CorpusFile("BookC", "V1", ("V1",), tmp_path / "BookC.jsonl"),
        ],
    )


def test_exact_tool_caps_top_k_and_filters_file(tmp_path: Path):
    docs = _corpus()
    tools = _search_tools(_catalog(tmp_path), docs)
    exact = tools["find_exact_text"]
    default = exact.invoke({"query": "STEMI"})
    assert "tool=find_exact_text" in default
    assert "showing section text" in default
    assert default.count("source=") == 3
    assert "STEMI treatment paragraph" not in default

    capped = exact.invoke({"query": "STEMI", "top_k": 10})
    assert capped.count("source=") == 10
    assert exact.invoke({"query": "STEMI", "top_k": 11}).startswith("Error:")
    assert exact.invoke({"query": "STEMI", "top_k": 0}).startswith("Error:")
    assert exact.invoke({"query": " "}).startswith("Error:")

    narrowed = exact.invoke({"query": "STEMI", "file": "BookA", "top_k": 3})
    assert "STEMI localization paragraph 0" in narrowed
    assert "STEMI treatment paragraph" not in narrowed

    quiet = _search_tools(_catalog(tmp_path), docs, search_full_text_limit=0)["find_exact_text"]
    omitted = quiet.invoke({"query": "STEMI", "top_k": 3})
    assert "section text omitted" in omitted
    assert "STEMI localization paragraph 0" not in omitted


def test_mentioning_tool_returns_a_close_phrase(tmp_path: Path):
    tool = _search_tools(_catalog(tmp_path), _corpus())["find_sections_mentioning"]
    result = tool.invoke({"query": "pericarditis mimic", "top_k": 3})
    assert "tool=find_sections_mentioning" in result
    assert "showing section text" in result
    assert "Pericarditis can mimic infarction." in result
    assert result.count("source=") == 3


class _MapEmbedder:
    """Deterministic vectors keyed by the exact string the index embeds."""

    def __init__(self, vectors: dict[str, list[float]], model: str = "map-embedder") -> None:
        self.vectors = vectors
        self.model = model
        self.document_batches: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_batches.append(list(texts))
        return [self._one(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._one(text)

    def _one(self, text: str) -> list[float]:
        if text not in self.vectors:
            raise KeyError(text)
        return list(self.vectors[text])


class _RecordingEmbedder:
    def __init__(self, model: str) -> None:
        self.model = model
        self.document_batches: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        batch = list(texts)
        self.document_batches.append(batch)
        return [[float(index + 1), 0.0] for index, _text in enumerate(batch)]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


def _ranked_docs() -> list[Document]:
    return [
        _doc("BookA", 0, "anterior st elevation criteria in contiguous leads", "Anterior elevation"),
        _doc("BookB", 0, "pericarditis can mimic infarction on the tracing", "Pericarditis mimic"),
        _doc("BookC", 0, "posterior leads v7 v8 v9 depression note", "Posterior leads"),
    ]


def _ranked_embedder() -> _MapEmbedder:
    docs = _ranked_docs()
    vectors = {
        section_search_text(docs[0]): [1.0, 0.0, 0.0],
        section_search_text(docs[1]): [0.0, 1.0, 0.0],
        section_search_text(docs[2]): [0.0, 0.0, 1.0],
        "pericarditis mimic": [1.0, 0.0, 0.0],
        "mimic infarction": [1.0, 0.0, 0.0],
    }
    return _MapEmbedder(vectors, model="rank-test")


def test_embedding_search_ranks_by_cosine(tmp_path: Path):
    docs = _ranked_docs()
    embedder = _ranked_embedder()
    hits = _embedding_search(
        "pericarditis mimic",
        list(reversed(docs)),
        embedder,
        top_k=2,
        cache_dir=tmp_path / "cache",
    )
    assert [hit.source_id for hit in hits] == ["BookA/V1/0", "BookB/V1/0"]
    assert hits[0].score == pytest.approx(1.0)
    assert hits[1].score == pytest.approx(0.0)
    assert len(hits) == 2


def test_reciprocal_rank_fusion_order():
    docs = _ranked_docs()
    keyword = [
        SearchHit(docs[0], score=100),
        SearchHit(docs[1], score=50),
        SearchHit(docs[2], score=10),
    ]
    embedding = [
        SearchHit(docs[1], score=0.9),
        SearchHit(docs[2], score=0.8),
        SearchHit(docs[0], score=0.1),
    ]
    fused = reciprocal_rank_fusion([keyword, embedding], k=RRF_K)
    assert RRF_K == 60
    # BookB is keyword rank 2 and embedding rank 1: 1/62 + 1/61.
    # BookA is keyword rank 1 and embedding rank 3: 1/61 + 1/63.
    assert [hit.source_id for hit in fused] == ["BookB/V1/0", "BookA/V1/0", "BookC/V1/0"]
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 62)
    only_keyword = SearchHit(docs[0], score=3)
    only_embedding = SearchHit(docs[2], score=0.2)
    either = reciprocal_rank_fusion([[only_keyword], [only_embedding]], k=RRF_K)
    assert [hit.source_id for hit in either] == ["BookA/V1/0", "BookC/V1/0"]
    assert either[0].score == pytest.approx(1 / 61)


def test_bm25_search_ranks_query_terms_above_a_miss(tmp_path: Path):
    docs = [
        _doc("BookB", 0, "posterior leads only", "Posterior"),
        _doc("BookA", 0, "pericarditis can mimic infarction", "Mimic"),
        _doc("BookD", 0, "the", "A"),
    ]
    hits = _bm25_search("pericarditis mimic", docs, top_k=10, cache_dir=tmp_path / "rank")
    assert [hit.source_id for hit in hits] == ["BookA/V1/0"]
    assert hits[0].score > 0


def test_bm25_search_breaks_ties_by_file_name_then_section_id(tmp_path: Path):
    body = "pericarditis can mimic infarction"
    same_file = [
        _doc("BookA", 2, body, "Later"),
        _doc("BookA", 1, body, "Earlier"),
    ]
    same_file_hits = _bm25_search(
        "pericarditis mimic",
        same_file,
        top_k=10,
        cache_dir=tmp_path / "same-file",
    )
    assert [hit.source_id for hit in same_file_hits] == ["BookA/V1/1", "BookA/V1/2"]
    assert same_file_hits[0].score == pytest.approx(same_file_hits[1].score)

    across_files = [
        _doc("BookC", 0, body, "Mimic"),
        _doc("BookA", 0, body, "Mimic"),
    ]
    across_hits = _bm25_search(
        "pericarditis mimic",
        across_files,
        top_k=10,
        cache_dir=tmp_path / "across-files",
    )
    assert [hit.source_id for hit in across_hits] == ["BookA/V1/0", "BookC/V1/0"]
    assert across_hits[0].score == pytest.approx(across_hits[1].score)
    assert [hit.source_id for hit in across_hits[:1]] == [
        hit.source_id
        for hit in _bm25_search(
            "pericarditis mimic",
            across_files,
            top_k=1,
            cache_dir=tmp_path / "across-files",
        )
    ]


def test_bm25_search_fuses_source_versions_by_reciprocal_rank(tmp_path: Path):
    # The small index gives "pericarditis" a higher raw BM25 score (rarer term,
    # higher tf). Both versions' best sections are rank 1, so fusion ties them
    # and file name puts Alpha ahead of Zebra.
    small = [
        _doc("Zebra", 0, "pericarditis pericarditis pericarditis pericarditis", "Rare", version="V2"),
        _doc("Zebra", 1, "unrelated vessels only", "Other", version="V2"),
    ]
    large = [
        _doc("Alpha", index, "pericarditis is discussed here with extra words", "Common", version="V1")
        for index in range(12)
    ]
    cache = tmp_path / "fusion"
    small_hits = _bm25_search("pericarditis", small, top_k=10, cache_dir=cache)
    large_hits = _bm25_search("pericarditis", large, top_k=20, cache_dir=cache)
    assert [hit.source_id for hit in small_hits] == ["Zebra/V2/0"]
    assert small_hits[0].score > large_hits[0].score
    raw_order = sorted(
        [*small_hits, *large_hits],
        key=lambda hit: (-hit.score, hit.file_name, hit.source_id),
    )
    assert raw_order[0].source_id == "Zebra/V2/0"

    fused = _bm25_search("pericarditis", [*small, *large], top_k=20, cache_dir=cache)
    expected = reciprocal_rank_fusion([large_hits, small_hits], k=RRF_K)
    assert [hit.source_id for hit in fused] == [hit.source_id for hit in expected]
    assert [hit.score for hit in fused] == pytest.approx([hit.score for hit in expected])
    assert [hit.source_id for hit in fused[:2]] == ["Alpha/V1/0", "Zebra/V2/0"]
    assert fused[0].score == pytest.approx(1 / (RRF_K + 1))
    assert fused[1].score == pytest.approx(1 / (RRF_K + 1))
    assert fused[1].score != pytest.approx(small_hits[0].score)
    assert fused[2].score == pytest.approx(1 / (RRF_K + 2))

    top = _bm25_search("pericarditis", [*small, *large], top_k=1, cache_dir=cache)
    assert [hit.source_id for hit in top] == ["Alpha/V1/0"]


def test_bm25_search_keeps_raw_scores_for_a_single_source_version(tmp_path: Path):
    body = "pericarditis can mimic infarction"
    docs = [
        _doc("BookA", 2, body, "Later"),
        _doc("BookA", 0, "posterior leads only", "Miss"),
        _doc("BookA", 1, body, "Earlier"),
    ]
    silent = [
        _doc("BookA", 0, "aortic dissection pathway", "Other", version="V2"),
        _doc("BookB", 3, "bundle branch morphology", "Other", version="V1"),
    ]
    cache = tmp_path / "single"
    alone = _bm25_search("pericarditis mimic", docs, top_k=10, cache_dir=cache)
    with_silent = _bm25_search("pericarditis mimic", [*docs, *silent], top_k=10, cache_dir=cache)
    assert [hit.source_id for hit in alone] == ["BookA/V1/1", "BookA/V1/2"]
    assert [hit.source_id for hit in with_silent] == [hit.source_id for hit in alone]
    assert [hit.score for hit in with_silent] == pytest.approx([hit.score for hit in alone])
    assert alone[0].score == pytest.approx(alone[1].score)
    assert alone[0].score > 0
    assert alone[0].score != pytest.approx(1 / (RRF_K + 1))


def test_bm25_cache_reuses_until_text_changes(tmp_path: Path):
    cache = tmp_path / "cache"
    docs = [
        _doc("BookA", 0, "SYNTHETIC-SECTION-BODY-alpha", title="Alpha"),
        _doc("BookB", 1, "SYNTHETIC-SECTION-BODY-beta", title="Beta"),
        _doc("BookC", 0, "   ", title="  "),
    ]
    first = _bm25_search("alpha", docs, top_k=5, cache_dir=cache)
    assert [hit.source_id for hit in first] == ["BookA/V1/0"]
    book_a = cache / "bm25" / "BookA" / "V1" / _fingerprint([docs[0]])
    book_b = cache / "bm25" / "BookB" / "V1" / _fingerprint([docs[1]])
    assert book_a.is_dir()
    assert book_b.is_dir()
    assert not (cache / "bm25" / "BookC").exists()
    stored = [path for path in cache.rglob("*") if path.is_file()]
    assert stored
    assert all(path.is_relative_to(cache) for path in stored)
    assert all(path.relative_to(cache).parts[0] == "bm25" for path in stored)
    mtimes = {path: path.stat().st_mtime_ns for path in stored}
    for path in stored:
        blob = path.read_bytes()
        assert b"SYNTHETIC-SECTION-BODY-alpha" not in blob
        assert b"SYNTHETIC-SECTION-BODY-beta" not in blob

    second = _bm25_search("alpha", docs, top_k=5, cache_dir=cache)
    assert [hit.source_id for hit in second] == [hit.source_id for hit in first]
    assert second[0].score == pytest.approx(first[0].score)
    assert {path: path.stat().st_mtime_ns for path in cache.rglob("*") if path.is_file()} == mtimes

    revised = [
        _doc("BookA", 0, "SYNTHETIC-SECTION-BODY-other", title="Other"),
        docs[1],
        docs[2],
    ]
    third = _bm25_search("alpha", revised, top_k=5, cache_dir=cache)
    assert third == []
    assert (cache / "bm25" / "BookA" / "V1" / _fingerprint([revised[0]])).is_dir()
    assert not book_a.exists()
    assert book_b.is_dir()
    assert {path: path.stat().st_mtime_ns for path in book_b.rglob("*") if path.is_file()} == {
        path: mtimes[path] for path in book_b.rglob("*") if path.is_file()
    }


def test_hybrid_search_fuses_bm25_and_embedding_order(tmp_path: Path):
    docs = _ranked_docs()
    embedder = _ranked_embedder()
    cache = tmp_path / "cache"
    query = "pericarditis mimic"
    keyword = _bm25_search(query, docs, top_k=len(docs), cache_dir=cache)
    embedding = _embedding_search(query, docs, embedder, top_k=len(docs), cache_dir=cache)
    hybrid = _hybrid_search(query, docs, embedder, top_k=len(docs), cache_dir=cache)
    meaning = meaning_match(query, docs, embedder, top_k=len(docs), cache_dir=cache)
    expected = reciprocal_rank_fusion([keyword, embedding], k=RRF_K)
    assert [hit.source_id for hit in keyword] == ["BookB/V1/0"]
    assert [hit.source_id for hit in embedding] == ["BookA/V1/0", "BookB/V1/0", "BookC/V1/0"]
    assert [hit.source_id for hit in hybrid] == [hit.source_id for hit in expected]
    assert [hit.source_id for hit in hybrid] == ["BookB/V1/0", "BookA/V1/0", "BookC/V1/0"]
    assert [hit.score for hit in hybrid] == pytest.approx([hit.score for hit in expected])
    assert [hit.source_id for hit in meaning] == [hit.source_id for hit in hybrid]
    assert [hit.score for hit in meaning] == pytest.approx([hit.score for hit in hybrid])
    assert embedder.document_batches and len(embedder.document_batches) == 1


def test_embedding_cache_reuses_until_text_or_model_changes(tmp_path: Path):
    cache = tmp_path / "cache"
    embedder = _RecordingEmbedder("fake-embed-v1")
    docs = [
        _doc("BookA", 0, "SYNTHETIC-SECTION-BODY-alpha", title="Alpha"),
        _doc("BookB", 1, "SYNTHETIC-SECTION-BODY-beta", title="Beta"),
        _doc("BookC", 0, "   ", title="  "),
    ]
    _embedding_search("alpha", docs, embedder, top_k=3, cache_dir=cache)
    assert embedder.document_batches == [
        ["Alpha\nSYNTHETIC-SECTION-BODY-alpha", "Beta\nSYNTHETIC-SECTION-BODY-beta"]
    ]
    stored = list(cache.rglob("*.npz"))
    assert stored
    assert all(path.is_relative_to(cache) for path in stored)
    for path in stored:
        blob = path.read_bytes()
        assert b"SYNTHETIC-SECTION-BODY-alpha" not in blob
        assert b"SYNTHETIC-SECTION-BODY-beta" not in blob

    embedder.document_batches.clear()
    _embedding_search("alpha", docs, embedder, top_k=3, cache_dir=cache)
    assert embedder.document_batches == []

    revised = [
        _doc("BookA", 0, "SYNTHETIC-SECTION-BODY-alpha-revised", title="Alpha"),
        docs[1],
        docs[2],
    ]
    _embedding_search("alpha", revised, embedder, top_k=3, cache_dir=cache)
    assert embedder.document_batches == [["Alpha\nSYNTHETIC-SECTION-BODY-alpha-revised"]]

    embedder.model = "fake-embed-v2"
    embedder.document_batches.clear()
    _embedding_search("alpha", revised, embedder, top_k=3, cache_dir=cache)
    assert embedder.document_batches == [
        [
            "Alpha\nSYNTHETIC-SECTION-BODY-alpha-revised",
            "Beta\nSYNTHETIC-SECTION-BODY-beta",
        ]
    ]


def test_search_tools_log_tool_method_and_scores(tmp_path: Path):
    docs = _ranked_docs()
    embedder = _ranked_embedder()
    cache = tmp_path / "cache"
    tools = _search_tools(_catalog(tmp_path), docs, embedder=embedder, cache_dir=cache)
    run = tmp_path / "run"
    run.mkdir()
    query = "mimic infarction"
    with bound_agent(run, agent_id="builder-1", parent_id="parent-1", role="builder"):
        exact_message = tools["find_exact_text"].invoke({"query": query})
        tools["find_sections_mentioning"].invoke({"query": query, "top_k": 3})
        about_message = tools["find_sections_about"].invoke({"query": query, "top_k": 3})
    assert "Pericarditis mimic" in exact_message
    assert "tool=find_sections_about" in about_message
    rows = read_search_log(run)
    assert [row["tool"] for row in rows] == [
        "find_exact_text",
        "find_sections_mentioning",
        "find_sections_about",
    ]
    assert [row["method"] for row in rows] == ["exact_match", "closest_match", "meaning_match"]
    assert [row["query"] for row in rows] == [query, query, query]
    assert "mode" not in rows[0]
    assert rows[0]["section_ids"] == ["BookB/V1/0"]
    assert rows[0]["scores"] == [1.0]
    assert rows[0]["agent_id"] == "builder-1"
    assert rows[0]["parent_id"] == "parent-1"
    assert rows[0]["role"] == "builder"
    closest_hits = _closest_hits(query, docs, top_k=3)
    meaning_hits = meaning_match(query, docs, embedder, top_k=3, cache_dir=cache)
    assert rows[1]["section_ids"] == [hit.source_id for hit in closest_hits]
    assert rows[1]["scores"] == pytest.approx([hit.score for hit in closest_hits])
    assert rows[2]["section_ids"] == [hit.source_id for hit in meaning_hits]
    assert rows[2]["scores"] == pytest.approx([hit.score for hit in meaning_hits])
    assert [row["event"] for row in read_run_log(run)] == ["search", "search", "search"]


def test_meaning_tool_without_embedder_keeps_the_other_searches(tmp_path: Path):
    calls = {"n": 0}

    def factory() -> None:
        calls["n"] += 1
        return None

    tools = _search_tools(
        _catalog(tmp_path),
        _corpus(),
        embedder_factory=factory,
        cache_dir=tmp_path / "cache",
    )
    exact = tools["find_exact_text"].invoke({"query": "pericarditis"})
    assert calls["n"] == 0
    assert "Pericarditis can mimic infarction." in exact
    mentioning = tools["find_sections_mentioning"].invoke({"query": "pericarditis", "top_k": 1})
    assert calls["n"] == 0
    assert "Pericarditis" in mentioning
    run = tmp_path / "run"
    run.mkdir()
    with bound_agent(run, agent_id="builder-1", role="builder"):
        about = tools["find_sections_about"].invoke({"query": "pericarditis"})
    assert not about.startswith("Error:")
    assert "Pericarditis" in about
    assert calls["n"] == 1
    rows = read_search_log(run)
    assert rows
    assert rows[-1]["method"] == "keyword_only"
    again = tools["find_sections_about"].invoke({"query": "pericarditis"})
    assert "Pericarditis" in again
    assert calls["n"] == 1

    def boom() -> None:
        raise RuntimeError("api_key=sk-super-secret-key")

    failing = _search_tools(
        _catalog(tmp_path),
        _corpus(),
        embedder_factory=boom,
        cache_dir=tmp_path / "cache",
    )
    failed = failing["find_sections_about"].invoke({"query": "pericarditis"})
    assert not failed.startswith("Error:")
    assert "Pericarditis" in failed
    assert "sk-super-secret-key" not in failed
    assert "api_key" not in failed
    assert "Pericarditis" in failing["find_sections_mentioning"].invoke({"query": "pericarditis", "top_k": 1})


def test_embedding_backend_errors_hide_secrets(tmp_path: Path):
    class Boom:
        model = "fake-embed"

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            raise RuntimeError("api_key=sk-super-secret-key")

        def embed_query(self, text: str) -> list[float]:
            raise RuntimeError("api_key=sk-super-secret-key")

    tools = _search_tools(
        _catalog(tmp_path),
        _ranked_docs(),
        embedder=Boom(),
        cache_dir=tmp_path / "cache",
    )
    run = tmp_path / "run-secret"
    run.mkdir()
    with bound_agent(run, agent_id="builder-1", role="builder"):
        result = tools["find_sections_about"].invoke({"query": "pericarditis mimic", "top_k": 2})
    assert not result.startswith("Error:")
    assert "Pericarditis mimic" in result
    assert "sk-super-secret-key" not in result
    assert "api_key" not in result
    rows = read_search_log(run)
    assert rows
    assert rows[-1]["method"] == "keyword_only"


def test_book_tools_search_uses_injected_embedder(tmp_path: Path):
    docs = _ranked_docs()
    embedder = _ranked_embedder()
    tools = get_book_tools(
        _catalog(tmp_path),
        docs,
        embedder=embedder,
        cache_dir=tmp_path / "cache",
    )
    names = [item.name for item in tools]
    assert "search_documents" not in names
    assert "find_sections_about" in names
    assert "find_sections_mentioning" in names
    assert "find_exact_text" in names
    about = next(item for item in tools if item.name == "find_sections_about")
    result = about.invoke({"query": "pericarditis mimic", "top_k": 1})
    assert "Pericarditis mimic" in result
    assert "Posterior leads" not in result
    assert embedder.document_batches
    assert "find_sections" in names


def test_find_sections_three_match_modes(tmp_path: Path):
    docs = _ranked_docs()
    embedder = _ranked_embedder()
    cache = tmp_path / "cache"
    tools = _search_tools(_catalog(tmp_path), docs, embedder=embedder, cache_dir=cache)
    find = tools["find_sections"]
    exact = find.invoke({"query": "mimic infarction", "match": "exact", "top_k": 3})
    via_exact = tools["find_exact_text"].invoke({"query": "mimic infarction", "top_k": 3})
    assert "Pericarditis mimic" in exact
    assert "tool=find_sections" in exact
    assert "Pericarditis mimic" in via_exact
    term = find.invoke({"query": "pericarditis", "match": "term", "top_k": 1})
    via_term = tools["find_sections_mentioning"].invoke({"query": "pericarditis", "top_k": 1})
    assert "Pericarditis" in term
    assert "Pericarditis" in via_term
    topic = find.invoke({"query": "pericarditis mimic", "match": "topic", "top_k": 1})
    via_topic = tools["find_sections_about"].invoke({"query": "pericarditis mimic", "top_k": 1})
    assert "Pericarditis mimic" in topic or "Anterior elevation" in topic
    assert ("Pericarditis mimic" in via_topic) == ("Pericarditis mimic" in topic)
    assert ("Anterior elevation" in via_topic) == ("Anterior elevation" in topic)
    bad = find.invoke({"query": "pericarditis", "match": "fuzzy"})
    assert bad.startswith("Error")
    assert "topic, term, or exact" in bad

    run = tmp_path / "run"
    run.mkdir()
    with bound_agent(run, agent_id="builder-1", role="builder"):
        find.invoke({"query": "mimic infarction", "match": "exact", "top_k": 1})
        find.invoke({"query": "pericarditis", "match": "term", "top_k": 1})
        find.invoke({"query": "pericarditis mimic", "match": "topic", "top_k": 1})
    rows = read_search_log(run)
    assert [row["tool"] for row in rows] == ["find_sections", "find_sections", "find_sections"]
    assert [row["method"] for row in rows] == ["exact_match", "closest_match", "meaning_match"]
