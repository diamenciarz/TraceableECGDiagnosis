"""Three literature and name searches. No shared interface.

``exact_match`` and ``closest_match`` score strings. ``meaning_match`` scores
sections. Embeddings stay inside ``meaning_match`` and are not written to the
knowledge base, the graph, or the reasoning agent.

``top_k`` defaults to 3. There is no score cutoff. A shorter candidate list
returns fewer hits. BM25 alone and embeddings alone are not a public search.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

from langchain_core.documents import Document
from rapidfuzz import fuzz

from ecgpipeline.tool_args import TOOL_MAX_TOP_K
from graph_building.book_data import SearchHit

if TYPE_CHECKING:
    from graph_building.section_index import Embedder

# Default list length for every search. Tools also cap a request at TOOL_MAX_TOP_K.
DEFAULT_TOP_K = 3


@dataclass(frozen=True)
class StringMatch:
    """One ranked string. ``index`` is its place in the candidate list."""

    index: int
    score: float


def exact_match(
    query: str,
    candidates: Sequence[str],
    *,
    top_k: int = DEFAULT_TOP_K,
) -> list[StringMatch]:
    """Case-insensitive substring matches.

    The score is the number of non-overlapping occurrences (``str.lower``).
    A candidate that does not contain the phrase is left out. The highest
    score comes first. Equal scores keep the earlier candidate. Blank
    candidates are left out.
    """
    limit = _limit(top_k)
    needle = str(query or "").strip().lower()
    if limit is None or not needle:
        return []
    found: list[StringMatch] = []
    for index, candidate in enumerate(candidates):
        haystack = _candidate(candidate)
        if haystack is None:
            continue
        count = _occurrences(haystack.lower(), needle)
        if count <= 0:
            continue
        found.append(StringMatch(index=index, score=float(count)))
    found.sort(key=lambda match: (-match.score, match.index))
    return found[:limit]


def closest_match(
    query: str,
    candidates: Sequence[str],
    *,
    top_k: int = DEFAULT_TOP_K,
) -> list[StringMatch]:
    """RapidFuzz ``WRatio`` at its default settings.

    There is no score cutoff, so a low score is still returned. The highest
    score comes first. Equal scores keep the earlier candidate. Blank
    candidates are left out.
    """
    limit = _limit(top_k)
    needle = str(query or "").strip()
    if limit is None or not needle:
        return []
    found: list[StringMatch] = []
    for index, candidate in enumerate(candidates):
        haystack = _candidate(candidate)
        if haystack is None:
            continue
        found.append(StringMatch(index=index, score=float(fuzz.WRatio(needle, haystack))))
    found.sort(key=lambda match: (-match.score, match.index))
    return found[:limit]


def meaning_match(
    query: str,
    documents: Sequence[Document],
    embedder: Embedder,
    *,
    top_k: int = DEFAULT_TOP_K,
    cache_dir: Path,
) -> list[SearchHit]:
    """BM25 plus embeddings, fused by reciprocal rank fusion with k=60.

    Per-version BM25 fusion and the embedding index stay in ``section_index``.
    ``top_k`` is applied after that fusion. The caller passes the embedder
    and the cache directory. This function does not run without an embedder.
    """
    from graph_building.section_index import _hybrid_search

    limit = _limit(top_k)
    if limit is None:
        return []
    return _hybrid_search(
        query,
        documents,
        embedder,
        top_k=limit,
        cache_dir=Path(cache_dir),
    )


def _limit(top_k: int) -> int | None:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        return None
    return top_k


def _candidate(candidate: object) -> str | None:
    """Blank strings are not candidates. The original text is what gets scored."""
    if not isinstance(candidate, str) or not candidate.strip():
        return None
    return candidate


def _occurrences(haystack: str, needle: str) -> int:
    count = 0
    start = 0
    step = len(needle)
    while True:
        found = haystack.find(needle, start)
        if found < 0:
            return count
        count += 1
        start = found + step
