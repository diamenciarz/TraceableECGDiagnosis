from __future__ import annotations

# Bult-in libraries
from runpy import run_path
from typing import Any, Mapping, Sequence
from typing_extensions import Literal
from pathlib import Path
import json
import re

# Third-party libraries
from langchain_core.documents import Document

from langchain.tools import tool
from datetime import datetime, timezone

# Local libraries
from ecgpipeline.atomic_io import replace_text
from ecgpipeline.file_queue import file_access
from graph_building.continuation import write_continuation, write_progress
from graph_building.control import is_cooperative_stop, raise_if_stopped, stop_mode
from graph_building.paths import (
    MEMORY_FILENAME,
    SKILLS_DIR,
    RUN_DIR,
    GRAPH_NAME,
)
from graph_building.skill_index import (
    load_skill_catalog,
    parse_skill_document,
    skill_slug,
    unlock_skill,
)
from graph_building.GraphBuilder import GraphBuilder
from graph_building.section_structure import (
    format_list_sections_structure_suffix,
    section_structure_from_document,
)
from graph_building.run_state import MEMORY_STORE, get_run_state, mutate_store, store_payload, thaw
from graph_building.book_data import (
    SEARCH_FULL_TEXT_LIMIT,
    SearchHit,
    format_search_results,
)
from ecgpipeline.tool_args import top_k_limit as _top_k_limit
from graph_building.search import (
    DEFAULT_TOP_K,
    closest_match,
    exact_match,
    meaning_match,
)
from graph_building.section_index import (
    Embedder,
    build_default_embedder,
    default_cache_dir,
    keyword_search,
    section_search_text,
)
from graph_building.batch_args import (
    coerce_item_list,
    coerce_name_list,
    err_line,
    failed_message,
    format_batch,
    item_label,
    ok_line,
)
from kb.quote_spans import LEGACY_MAP_ERROR
from graph_building.quote_spans import (
    lookup_from_documents,
    make_quote_tool,
    prepare_write_quotes,
)
from graph_building.tool_descriptions import (
    ADD_EDGE,
    DEFINE_DIAGNOSIS,
    define_ecg_description,
    DEFINE_QUALIFIER,
    DEFINE_RULE,
    LINK_QUALIFIER,
    MODIFY_DIAGNOSIS,
    MODIFY_ECG,
    MODIFY_QUALIFIER,
    MODIFY_RULE,
    TRIGGER_QUALIFIER,
    define_patient_description,
    modify_patient_description,
)
from graph_building.source_selection import operator_note
from graph_building.corpus import (
    SourceCatalog,
    content_word_count,
    edition_word_stats,
    extract_file_names,
    format_section_header,
    load_jsonl_sections,
    load_latest_sections,
    load_section_by_source_id,
    scan_corpus,
)
from graph_building.section_selector import parse_section_selector
from graph_building.sources import coerce_sources, is_builtin_source

# Checkpoint and audit callbacks get injected by the runner, but we declare
# forward references as Any so the helper signatures stay flexible.
from typing import Callable

from graph_building.checkpointing import CheckpointManager


def _resolve_file_filter(
    catalog: SourceCatalog,
    documents: Sequence[Document],
    file: str,
) -> list[Document]:
    key = (file or "").strip().removeprefix("data/").strip("/")
    if not key:
        return list(documents)
    item = catalog.by_name(key)
    name = item.name if item else key
    return [doc for doc in documents if doc.metadata.get("file_name") == name]


def _format_docs(documents: Sequence[Document]) -> str:
    parts = []
    for document in documents:
        body = document.page_content or "This section is only a title, see the next section for content."
        parts.append(f"{format_section_header(document)}\n{body}")
    return "\n\n".join(parts)


def _resolve_search_sections(
    catalog: SourceCatalog,
    documents: Sequence[Document],
    file: str,
    version: str,
) -> tuple[list[Document] | None, str | None]:
    version = (version or "").strip()
    key = (file or "").strip().removeprefix("data/").strip("/")
    if version:
        if not key:
            return None, "Error: pass file=<file_name> when requesting a specific version."
        item = catalog.by_name(key)
        if item is None:
            return None, f"Error: unknown file {file!r}. Use list_files."
        loaded = load_jsonl_sections(
            item.jsonl_for_version(version),
            file_name=item.name,
            version=version,
        )
        return loaded, None
    return _resolve_file_filter(catalog, documents, file), None


#region Book query
def _stats_for_documents(documents: Sequence[Document], file_name: str) -> tuple[int, int]:
    subset = [doc for doc in documents if doc.metadata.get("file_name") == file_name]
    return edition_word_stats(subset)


def _stats_for_jsonl(path: Path, file_name: str, version: str) -> tuple[int, int]:
    try:
        loaded = load_jsonl_sections(path, file_name=file_name, version=version)
    except (OSError, json.JSONDecodeError):
        return 0, 0
    return edition_word_stats(loaded)


def list_files_tool(
    catalog: SourceCatalog,
    file_status: dict[str, dict[str, Any]] | None = None,
    documents: Sequence[Document] | None = None,
):
    @tool
    def list_files() -> str:
        """List enabled literature files.

        current_version is the operator-selected edition for this run.
        words is the whitespace token count of that edition's section bodies.
        content_sections counts sections that have body text.
        operator_note is the operator's comment for that edition (file-wide).
        Other available_versions can be opened with list_versions / get_sections
        (comparison, or when an operator prompt asks). On a forked run, status is
        new | updated | existing.
        """
        rows = []
        for item in catalog.files:
            info = (file_status or {}).get(item.name) or {}
            if documents is not None:
                content_sections, words = _stats_for_documents(documents, item.name)
            else:
                content_sections, words = _stats_for_jsonl(
                    item.jsonl_path, item.name, item.latest_version
                )
            row = {
                "file_name": item.name,
                "current_version": item.latest_version,
                "available_versions": list(item.versions),
                "citation_prefix": f"{item.name}/{item.latest_version}",
                "words": words,
                "content_sections": content_sections,
                "status": info.get("status", "new"),
                "parent_version": info.get("parent_version"),
            }
            note = operator_note(item.name, item.latest_version)
            if note:
                row["operator_note"] = note
            rows.append(row)
        return json.dumps(
            {
                "note": (
                    "current_version is the operator-selected edition for this run. "
                    "Other available_versions are open for comparison."
                ),
                "files": rows,
            },
            ensure_ascii=False,
            indent=2,
        )

    return list_files


def list_versions_tool(catalog: SourceCatalog):
    @tool
    def list_versions(file: str) -> str:
        """List all stored editions of a literature file.

        current_version is the operator-selected edition for this run.
        Other editions are available so you can compare corrections
        (especially on status=updated). words is that edition's body token count.
        Open an edition with get_sections(file=..., sections='2', version='V1').
        """
        key = (file or "").strip().removeprefix("data/").strip("/")
        item = catalog.by_name(key)
        if item is None:
            return f"Error: unknown file {file!r}. Use list_files."
        rows = []
        for version in item.versions:
            _content_sections, words = _stats_for_jsonl(
                item.jsonl_for_version(version), item.name, version
            )
            row = {
                "file_name": item.name,
                "version": version,
                "is_latest": version == item.versions[-1] if item.versions else False,
                "citation_prefix": f"{item.name}/{version}",
                "preferred_for_graph": version == item.latest_version,
                "words": words,
            }
            note = operator_note(item.name, version)
            if note:
                row["operator_note"] = note
            rows.append(row)
        return json.dumps(
            {
                "current_version": item.latest_version,
                "versions": rows,
                "note": (
                    "current_version is the operator-selected edition for this run. "
                    "Open other editions to see what changed and apply corrections."
                ),
            },
            ensure_ascii=False,
            indent=2,
        )

    return list_versions


def list_sections_tool(catalog: SourceCatalog, documents: Sequence[Document]):
    @tool
    def list_sections(file: str = "", version: str = "") -> str:
        """List section titles, citation ids, heading path, and neighbours.

        Default version is the current (operator-selected) edition.
        Pass version to open another stored edition. Structure only: no section text.
        """
        key = (file or "").strip().removeprefix("data/").strip("/")
        if version.strip():
            item = catalog.by_name(key) if key else None
            if item is None:
                return "Error: pass file=<file_name> when requesting a specific version."
            subset = load_jsonl_sections(
                item.jsonl_for_version(version.strip()),
                file_name=item.name,
                version=version.strip(),
            )
        else:
            subset = _resolve_file_filter(catalog, documents, file)
        ordered = list(subset)
        lines = []
        for position, document in enumerate(ordered):
            meta = document.metadata
            if document.page_content.strip():
                suffix = f" ({content_word_count(document.page_content)} words)"
            else:
                suffix = " (title only)"
            structure = section_structure_from_document(document, ordered, position)
            extra = format_list_sections_structure_suffix(structure) if structure else ""
            lines.append(f"{meta.get('source_id')}: {meta.get('title', '')}{suffix}{extra}")
        return "\n".join(lines) if lines else "No sections found."

    return list_sections


def _section_index(document: Document) -> int | None:
    try:
        return int(document.metadata.get("index"))
    except (TypeError, ValueError):
        return None


def _select_sections(
    documents: Sequence[Document],
    selector: Any,
) -> tuple[list[Document], list[int]] | str:
    by_index: dict[int, Document] = {}
    for document in documents:
        index = _section_index(document)
        if index is None:
            continue
        by_index.setdefault(index, document)
    if selector is True:
        chosen = [by_index[index] for index in sorted(by_index)]
        if not chosen:
            return "Error: no sections matched. Use list_sections."
        return chosen, []
    if isinstance(selector, int):
        wanted = [selector]
    elif isinstance(selector, tuple):
        start, end = selector
        wanted = list(range(start, end + 1))
    else:
        wanted = sorted(set(selector))
    chosen: list[Document] = []
    missing: list[int] = []
    for index in wanted:
        document = by_index.get(index)
        if document is None:
            missing.append(index)
        else:
            chosen.append(document)
    if not chosen:
        listed = ", ".join(str(index) for index in missing)
        return f"Error: no sections matched ({listed}). Use list_sections."
    return chosen, missing


def get_sections_tool(
    documents: Sequence[Document],
    catalog: SourceCatalog,
    progress_logger: Any | None = None,
):
    del progress_logger

    @tool
    def get_sections(file: str, sections: Any, version: str = "") -> str:
        """Read sections of one literature file.

        sections is one of: 2, [2, 4, 6], "(2, 19)", True.
        True reads the whole file. A JSON array is only those indexes.
        A span is the string "(2, 19)", both ends included, because a two-number
        array is two sections. version defaults to the operator-selected edition.
        You choose True, a range string, or a list from the context line
        (tokens used and the window), the word counts, and the sources still unread.
        Any stored edition can be opened.
        """
        key = (file or "").strip().removeprefix("data/").strip("/")
        if not key:
            return "Error: pass file=<file_name>."
        item = catalog.by_name(key)
        if item is None:
            return f"Error: unknown file {file!r}. Use list_files."
        edition = (version or "").strip() or item.latest_version
        if edition not in item.versions:
            return f"Error: unknown version {edition!r} for {item.name}. Use list_versions."
        selector = parse_section_selector(sections)
        if isinstance(selector, str):
            return selector
        if edition == item.latest_version:
            subset = _resolve_file_filter(catalog, documents, item.name)
            if not subset:
                subset = load_jsonl_sections(
                    item.jsonl_for_version(edition),
                    file_name=item.name,
                    version=edition,
                )
        else:
            try:
                subset = load_jsonl_sections(
                    item.jsonl_for_version(edition),
                    file_name=item.name,
                    version=edition,
                )
            except (OSError, json.JSONDecodeError) as exc:
                return f"Error: could not read {item.name}/{edition}: {exc}"
        selected = _select_sections(subset, selector)
        if isinstance(selected, str):
            return selected
        chosen, missing = selected
        words = sum(content_word_count(document.page_content or "") for document in chosen)
        header = f"{item.name}/{edition} — {len(chosen)} sections, {words} words"
        body = _format_docs(chosen)
        text = f"{header}\n\n{body}" if body else header
        if missing:
            text += "\n\nMissing indexes: " + ", ".join(str(index) for index in missing)
        return text

    return get_sections


_TOPIC_FAILED = (
    "Error: topic search failed. "
    "find_exact_text and find_sections_mentioning still work."
)
_TOPIC_FAILED_FIND_SECTIONS = (
    "Error: find_sections match=topic failed. "
    "match=term and match=exact still work."
)
_MATCH_ERROR = "Error: match must be topic, term, or exact."
_SEARCH_METHOD = {
    "find_exact_text": "exact_match",
    "find_sections_mentioning": "closest_match",
    "find_sections_about": "meaning_match",
    "topic": "meaning_match",
    "term": "closest_match",
    "exact": "exact_match",
}


def _topic_hits(
    needle: str,
    subset: Sequence[Document],
    backend: Embedder | None,
    index_dir: Path,
    limit: int,
) -> tuple[list[SearchHit] | None, str]:
    """Embeddings plus BM25 when an embedder is present; keyword-only otherwise."""
    if backend is not None:
        try:
            hits = meaning_match(needle, subset, backend, top_k=limit, cache_dir=index_dir)
            return hits, "meaning_match"
        except Exception as exc:
            from graph_building.cost import CostLimitReached

            if isinstance(exc, CostLimitReached):
                raise
    try:
        hits = keyword_search(needle, subset, top_k=limit, cache_dir=index_dir)
    except Exception:
        return None, "keyword_only"
    return hits, "keyword_only"


def _record_search(query: str, hits: Sequence[Any], *, tool: str, method: str) -> None:
    """Log a search when a run is bound. Failures stay out of the tool result."""
    try:
        from run_records import current_agent, log_search

        agent = current_agent()
        if agent is None or not agent.run_dir:
            return
        pairs = [
            (str(hit.source_id).strip(), float(hit.score))
            for hit in hits
            if str(getattr(hit, "source_id", "") or "").strip()
        ]
        log_search(
            agent.run_dir,
            query=query,
            tool=tool,
            method=method,
            section_ids=[section_id for section_id, _score in pairs],
            scores=[score for _section_id, score in pairs],
            agent_id=agent.agent_id or "builder",
            parent_id=agent.parent_id,
            role=agent.role,
        )
    except Exception:
        return


def _section_order_key(document: Document) -> tuple[str, str, int, str]:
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


def _ordered_sections(documents: Sequence[Document]) -> list[Document]:
    return sorted(documents, key=_section_order_key)


def _string_hits(
    documents: Sequence[Document],
    matches: Sequence[Any],
    *,
    occurrences_from_score: bool,
) -> list[SearchHit]:
    hits: list[SearchHit] = []
    for match in matches:
        document = documents[match.index]
        score = float(match.score)
        occurrences = int(score) if occurrences_from_score else 1
        hits.append(SearchHit(document=document, score=score, occurrences=occurrences))
    return hits


def literature_search_tools(
    catalog: SourceCatalog,
    documents: Sequence[Document],
    search_full_text_limit: int = SEARCH_FULL_TEXT_LIMIT,
    *,
    embedder: Embedder | None = None,
    embedder_factory: Callable[[], Embedder | None] | None = None,
    cache_dir: Path | None = None,
) -> list[Any]:
    """Three literature searches. ``embedder`` wins; otherwise the factory is tried once.

    Only find_sections_about uses an embedder. Pass ``cache_dir`` in tests so
    the embedding index is not written under ``data/``.
    """
    holder: dict[str, Any] = {"ready": embedder is not None, "embedder": embedder}

    def _resolve_embedder() -> Embedder | None:
        if holder["ready"]:
            return holder["embedder"]
        holder["ready"] = True
        factory = embedder_factory
        if factory is None:
            holder["embedder"] = None
            return None
        try:
            holder["embedder"] = factory()
        except Exception:
            holder["embedder"] = None
        return holder["embedder"]

    def _prepare(query: str, top_k: Any, file: str, version: str):
        needle = (query or "").strip()
        if not needle:
            return None, "Error: query must be a non-empty phrase."
        limit = _top_k_limit(top_k)
        if isinstance(limit, str):
            return None, limit
        subset, error = _resolve_search_sections(catalog, documents, file, version)
        if error:
            return None, error
        assert subset is not None
        return (needle, limit, _ordered_sections(subset)), None

    def _finish(
        tool_name: str,
        needle: str,
        hits: Sequence[SearchHit],
        *,
        method: str | None = None,
    ) -> str:
        _record_search(
            needle,
            hits,
            tool=tool_name,
            method=method or _SEARCH_METHOD[tool_name],
        )
        message, _shown = format_search_results(
            hits,
            tool=tool_name,
            query=needle,
            format_docs=_format_docs,
            full_text_limit=search_full_text_limit,
        )
        return message

    @tool
    def find_exact_text(query: str, top_k: int = DEFAULT_TOP_K, file: str = "", version: str = "") -> str:
        """Find sections that contain a verbatim phrase.

        Use this when you already have the words as written. Returns section ids
        and titles. Call get_sections for the body and quote to cite.
        query: the phrase. Required.
        top_k: how many sections to return. Defaults to 3. Maximum 10.
        file: optional file name. Empty searches the current edition of every file.
        version: optional stored edition. Requires file.
        """
        prepared, error = _prepare(query, top_k, file, version)
        if error:
            return error
        assert prepared is not None
        needle, limit, subset = prepared
        texts = [section_search_text(document) for document in subset]
        hits = _string_hits(subset, exact_match(needle, texts, top_k=limit), occurrences_from_score=True)
        return _finish("find_exact_text", needle, hits)

    @tool
    def find_sections_mentioning(query: str, top_k: int = DEFAULT_TOP_K, file: str = "", version: str = "") -> str:
        """Find sections that mention a name or term, including a different spelling.

        Use this when you have a name or term the source may spell differently.
        Returns section ids and titles. Call get_sections for the body and quote to cite.
        query: the name or term. Required.
        top_k: how many sections to return. Defaults to 3. Maximum 10.
        file: optional file name. Empty searches the current edition of every file.
        version: optional stored edition. Requires file.
        """
        prepared, error = _prepare(query, top_k, file, version)
        if error:
            return error
        assert prepared is not None
        needle, limit, subset = prepared
        texts = [section_search_text(document) for document in subset]
        hits = _string_hits(
            subset,
            closest_match(needle, texts, top_k=limit),
            occurrences_from_score=False,
        )
        return _finish("find_sections_mentioning", needle, hits)

    @tool
    def find_sections_about(query: str, top_k: int = DEFAULT_TOP_K, file: str = "", version: str = "") -> str:
        """Find sections about a topic or idea.

        Use this when you know what the section is about but not the wording
        or a name to look up. Returns section ids and titles. Call get_sections
        for the body and quote to cite.
        Embeddings are used when the builder connection has an embedding model.
        Otherwise this is keyword-only BM25. find_exact_text and
        find_sections_mentioning do not need embeddings.
        query: the topic or idea. Required.
        top_k: how many sections to return. Defaults to 3. Maximum 10.
        file: optional file name. Empty searches the current edition of every file.
        version: optional stored edition. Requires file.
        """
        prepared, error = _prepare(query, top_k, file, version)
        if error:
            return error
        assert prepared is not None
        needle, limit, subset = prepared
        index_dir = cache_dir if cache_dir is not None else default_cache_dir()
        hits, method = _topic_hits(needle, subset, _resolve_embedder(), index_dir, limit)
        if hits is None:
            return _TOPIC_FAILED
        return _finish("find_sections_about", needle, hits, method=method)

    @tool
    def find_sections(
        query: str,
        match: str,
        top_k: int = DEFAULT_TOP_K,
        file: str = "",
        version: str = "",
    ) -> str:
        """Search literature. match is topic, term, or exact.

        topic: a topic or idea (BM25 plus embeddings). term: a name that may be
        spelled differently. exact: a verbatim phrase. Returns section ids.
        """
        chosen = str(match or "").strip().lower()
        if chosen not in {"topic", "term", "exact"}:
            return _MATCH_ERROR
        prepared, error = _prepare(query, top_k, file, version)
        if error:
            return error
        assert prepared is not None
        needle, limit, subset = prepared
        if chosen == "exact":
            texts = [section_search_text(document) for document in subset]
            hits = _string_hits(
                subset, exact_match(needle, texts, top_k=limit), occurrences_from_score=True
            )
        elif chosen == "term":
            texts = [section_search_text(document) for document in subset]
            hits = _string_hits(
                subset,
                closest_match(needle, texts, top_k=limit),
                occurrences_from_score=False,
            )
        else:
            index_dir = cache_dir if cache_dir is not None else default_cache_dir()
            hits, method = _topic_hits(needle, subset, _resolve_embedder(), index_dir, limit)
            if hits is None:
                return _TOPIC_FAILED_FIND_SECTIONS
            return _finish("find_sections", needle, hits, method=method)
        return _finish("find_sections", needle, hits, method=_SEARCH_METHOD[chosen])

    return [find_sections_about, find_sections_mentioning, find_exact_text, find_sections]


def get_document_overview_tool(
    catalog: SourceCatalog,
    documents: Sequence[Document],
    file_status: dict[str, dict[str, Any]] | None = None,
):
    @tool
    def get_document_overview() -> str:
        """Overview of files and sections. On a fork, status is new | updated | existing."""
        files = []
        for item in catalog.files:
            info = (file_status or {}).get(item.name) or {}
            sections = [
                {
                    "source_id": doc.metadata.get("source_id"),
                    "index": doc.metadata.get("index"),
                    "title": doc.metadata.get("title"),
                    "has_content": bool(doc.page_content.strip()),
                }
                for doc in documents
                if doc.metadata.get("file_name") == item.name
            ]
            files.append(
                {
                    "virtual_path": item.virtual_path,
                    "file_name": item.name,
                    "version": item.latest_version,
                    "citation_prefix": f"{item.name}/{item.latest_version}",
                    "status": info.get("status", "new"),
                    "parent_version": info.get("parent_version"),
                    "available_versions": list(item.versions),
                    "sections": sections,
                }
            )
        return json.dumps(files, ensure_ascii=False, indent=2)

    return get_document_overview
#endregion

#region Memory
def _extract_entries(payload: Any) -> list[dict[str, Any]]:
    """Normalize the memory JSON object into a flat list of entry dicts."""
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]

    if isinstance(payload, dict) and "memory" in payload:
        return _extract_entries(payload.get("memory"))

    return []


def _memory_run_dir(memory_file: Path) -> Path:
    path = Path(memory_file)
    if path.name == str(MEMORY_FILENAME):
        return path.parent
    return path


def load_memory_entries(memory_file: Path) -> list[dict[str, Any]]:
    """Load memory entries from the RunState memory store."""
    payload = store_payload(_memory_run_dir(memory_file), MEMORY_STORE)
    return _extract_entries(payload)


def _load_memory_entries(memory_file: Path) -> list[dict[str, Any]]:
    return load_memory_entries(memory_file)


def render_memory_text(entries: Sequence[dict[str, Any]]) -> str:
    """Prompt block for every stored note. Empty when there is nothing to show."""
    groups: list[tuple[str, list[str]]] = []
    index: dict[str, int] = {}
    for row in entries:
        if not isinstance(row, dict):
            continue
        category = str(row.get("category") or "general").strip() or "general"
        note = str(row.get("note") or "").strip()
        if not note:
            continue
        slot = index.get(category)
        if slot is None:
            index[category] = len(groups)
            groups.append((category, [note]))
        else:
            groups[slot][1].append(note)
    if not groups:
        return ""
    lines = ["## Memory", ""]
    for category, notes in groups:
        lines.append(f"[{category}]")
        lines.extend(notes)
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def _category_notes(entries: Sequence[dict[str, Any]], category: str) -> str:
    notes = [
        str(row.get("note") or "").strip()
        for row in entries
        if isinstance(row, dict) and str(row.get("category") or "") == category
    ]
    return "\n\n".join(note for note in notes if note)


def _store_review_notes(graph: Any, text: str) -> None:
    """Copy the review category onto the graph. A later GraphML save keeps it."""
    if graph is None:
        return
    cleaned = text.strip()
    state = getattr(graph, "_run_state", None)
    if state is None:
        _write_review_notes(graph, cleaned)
        return
    from graph_building.run_state import run_transaction

    with run_transaction(state.run_dir, "review_notes"):
        _write_review_notes(graph, cleaned)


def _write_review_notes(graph: Any, cleaned: str) -> None:
    prepare = getattr(graph, "_prepare_write", None)
    if callable(prepare):
        prepare()
    target = getattr(graph, "G", None)
    if target is None or not hasattr(target, "graph"):
        return
    if cleaned:
        target.graph["review_notes"] = cleaned
    else:
        target.graph.pop("review_notes", None)


def _update_memory_entries(memory_file: Path, fn) -> list[dict[str, Any]]:
    """Apply ``fn(rows) -> rows`` to the committed notes inside one transaction."""
    box: dict[str, list[dict[str, Any]]] = {}

    def apply(current: dict[str, Any]) -> dict[str, Any]:
        rows = fn(list(_extract_entries(current)))
        box["rows"] = rows
        return {"memory": list(rows)}

    mutate_store(_memory_run_dir(memory_file), MEMORY_STORE, apply, label="memory")
    return box["rows"]


def _edit_memory(memory_file: Path, graph: Any, review: bool, edit):
    """Edit memory through RunState. A review edit takes the graph lock first."""
    lock = getattr(graph, "_lock", None) if review and graph is not None else None
    if lock is not None:
        with lock:
            return edit()
    return edit()


def write_memory_tool(memory_file: Path, graph: Any = None):
    @tool
    def write_memory(note: str, category: str = "general", mode: Literal["add", "set"] = "add") -> str:
        """Write a note the next prompt already includes.

        category groups the note. mode "add" appends. mode "set" replaces that category with this note.
        category "review" is also stored on the graph and shown to the reasoning agent with the case. That call is optional.
        """
        label = str(category or "general").strip() or "general"

        def edit() -> str:
            entry = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "category": label,
                "note": note,
            }
            def apply(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
                if mode == "set":
                    rows = [row for row in rows if row.get("category") != label]
                if mode in {"add", "set"}:
                    rows.append(entry)
                return rows

            rows = _update_memory_entries(memory_file, apply)
            if label == "review":
                _store_review_notes(graph, _category_notes(rows, "review"))
            count = sum(1 for row in rows if row.get("category") == label)
            noun = "note" if count == 1 else "notes"
            return f"Saved in '{label}' ({count} {noun})."

        return _edit_memory(memory_file, graph, label == "review", edit)

    return write_memory


def delete_memory_tool(memory_file: Path, graph: Any = None):
    @tool
    def delete_memory(category: str) -> str:
        """Delete the notes in one category. category is required.

        Deleting "review" also clears that note on the graph.
        """
        label = str(category or "").strip()
        if not label:
            return "Error: category is required."

        def edit() -> str:
            seen: dict[str, bool] = {}

            def apply(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
                seen["any"] = bool(rows)
                seen["hit"] = any(row.get("category") == label for row in rows)
                return [row for row in rows if row.get("category") != label]

            rows = _update_memory_entries(memory_file, apply)
            if not seen["hit"]:
                if label == "review":
                    _store_review_notes(graph, "")
                if not seen["any"]:
                    return "No memory file exists yet."
                return f"No notes in '{label}'."
            if label == "review":
                _store_review_notes(graph, "")
            return f"Deleted '{label}'."

        return _edit_memory(memory_file, graph, label == "review", edit)

    return delete_memory


def get_memory_categories_tool(memory_file: Path):
    @tool
    def get_memory_categories() -> str:
        """Get a summary of the categories of persisted memory notes and their counts."""
        rows = _load_memory_entries(memory_file)
        if not rows:
            return "No memory file exists yet."

        category_counts = {category: sum(1 for row in rows if row.get("category") == category) for category in sorted(set(row.get("category") for row in rows))} # type: ignore
        return json.dumps(category_counts, ensure_ascii=False, indent=2)

    return get_memory_categories


def read_memory_tool(memory_file: Path):
    @tool
    def read_memory(category: str = "") -> str:
        """Read persisted memory notes. Optionally filter by category."""
        rows = _load_memory_entries(memory_file)
        if not rows:
            return "No memory file exists yet."

        if category:
            rows = [row for row in rows if row.get("category") == category]

        if not rows:
            return "No matching memory notes found."

        preview = rows[-12:]
        return json.dumps(preview, ensure_ascii=False, indent=2)

    return read_memory
#endregion

#region Skills
def _slug(name: str) -> str:
    return skill_slug(name)

def create_skill_tool(skills_dir: Path):
    @tool
    def create_skill(skill_name: str, instructions: str) -> str:
        """Create a reusable skill file that future tasks can load and apply."""
        skills_dir.mkdir(parents=True, exist_ok=True)
        path = skills_dir / f"{_slug(skill_name)}.md"
        content = f"# {skill_name}\n\n{instructions.strip()}\n"
        with file_access(path):
            replace_text(path, content)
        return f"Skill saved at {path}"

    return create_skill


def _log_skill_loaded(run_path: Path, skill: str) -> None:
    from graph_building.progress import current_lead_turn, current_tool_call_id
    from run_records.log import append_event

    payload: dict[str, Any] = {"event": "skill_loaded", "skill": skill}
    current = current_lead_turn()
    if current is not None and current[1] >= 0:
        payload["turn"] = int(current[1])
    call_id = current_tool_call_id()
    if call_id:
        payload["call_id"] = call_id
    append_event(Path(run_path), payload)


def read_skill_tool(
    skills_dir: Path,
    package_skills_dir: Path | None = None,
    prefix_skills: Sequence[str] | None = None,
    run_path: Path | None = None,
):
    prefix = {_slug(name) for name in (prefix_skills or []) if str(name).strip()}
    unlock_root = Path(run_path) if run_path is not None else Path(skills_dir).parent

    @tool
    def read_skill(skill_name: str) -> str:
        """Read an on-demand skill. Prefix skills are already in the system prompt."""
        slug = _slug(skill_name)
        if slug in prefix:
            return "Already in the system prompt."
        if slug == "ecg_scripts":
            from symptom_detection.ecg_script_sandbox import scripts_enabled

            if not scripts_enabled():
                return "Skill not found: ecg_scripts"
        candidates = []
        if package_skills_dir is not None:
            candidates.append(Path(package_skills_dir) / f"{slug}.md")
        candidates.append(skills_dir / f"{slug}.md")
        for path in candidates:
            with file_access(path):
                if path.is_file():
                    text = path.read_text(encoding="utf-8")
                    break
        else:
            return f"Skill not found: {slug}"
        _meta, body = parse_skill_document(text)
        catalog = load_skill_catalog(package_skills_dir, skills_dir)
        unlock_skill(unlock_root, slug, catalog)
        _log_skill_loaded(unlock_root, slug)
        return body

    return read_skill


def list_skills_tool(
    skills_dir: Path,
    package_skills_dir: Path | None = None,
    prefix_skills: Sequence[str] | None = None,
):
    prefix = {_slug(name) for name in (prefix_skills or []) if str(name).strip()}

    @tool
    def list_skills() -> str:
        """List package skills and run-local skills."""
        from symptom_detection.ecg_script_sandbox import scripts_enabled

        hide_scripts = not scripts_enabled()
        names: list[str] = []
        seen: set[str] = set()
        for folder, tag in ((package_skills_dir, "package"), (skills_dir, "run")):
            if folder is None or not Path(folder).is_dir():
                continue
            with file_access(folder):
                found = sorted(Path(folder).glob("*.md"))
            for path in found:
                if hide_scripts and path.stem == "ecg_scripts":
                    continue
                if path.stem in seen:
                    continue
                seen.add(path.stem)
                extra = ", already in the system prompt" if path.stem in prefix else ""
                names.append(f"{path.stem} ({tag}{extra})")
        return "\n".join(names) if names else "No skills."

    return list_skills
#endregion

#region Graph
_TYPE_MAP = {"float": float, "int": int, "str": str, "bool": bool}


def _apply_batch(kg: GraphBuilder, items: list[dict[str, Any]], one, *, verb: str) -> str:
    def _run() -> str:
        rows: list[tuple[bool, str]] = []
        for item in items:
            name = item_label(item, "node_id", "from", "to", "node_name", "qualifier", "from_node", "source")
            message = one(item)
            rows.append(err_line(name, message) if failed_message(message) else ok_line(name))
        return format_batch(rows, verb=verb)

    state = getattr(kg, "_run_state", None)
    if state is not None:
        from graph_building.run_state import run_transaction

        with run_transaction(state.run_dir, verb):
            return _run()
    return _run()


def _verified_define_quote(
    kg: GraphBuilder,
    item: dict[str, Any],
    *,
    node: str,
) -> tuple[list[str], list[dict[str, Any]], str | None]:
    raw = item.get("quote")
    if not isinstance(raw, (dict, list, str)):
        raw = {}
    return prepare_write_quotes(
        kg.section_record,
        raw,
        item.get("sources"),
        node=node,
        require_any=True,
    )


def _verified_modify_quote(
    kg: GraphBuilder,
    item: dict[str, Any],
    *,
    node: str,
) -> tuple[list[str] | None, Any, str | None]:
    raw = item.get("quote")
    if "quote" not in item or raw in (None, "", {}, []):
        return _optional_sources(item), None, None
    if not isinstance(raw, (dict, list, str)):
        return None, None, LEGACY_MAP_ERROR
    _sources, spans, error = prepare_write_quotes(
        kg.section_record,
        raw,
        item.get("sources"),
        node=node,
        require_any=False,
    )
    if error:
        return None, None, error
    return _optional_sources(item), spans, None


def _sources_of(item: dict[str, Any]) -> list[str]:
    if "sources" not in item or item.get("sources") is None:
        return []
    return coerce_sources(item.get("sources"))


def define_ecg_node_tool(KG_builder: GraphBuilder):
    @tool(description=define_ecg_description())
    def define_ecg_node(nodes: list | dict):
        """Define derived ECG nodes."""
        items = coerce_item_list(nodes, empty_error="Error: pass at least one ECG node.")
        if isinstance(items, str):
            return items

        def one(item: dict[str, Any]) -> str:
            node_name = str(item.get("node_name") or "")
            sources, spans, error = _verified_define_quote(KG_builder, item, node=node_name)
            if error:
                return error
            return KG_builder.define_ecg_node(
                node_name,
                _TYPE_MAP.get(str(item.get("datatype") or ""), float),
                str(item.get("formula") or ""),
                str(item.get("description") or ""),
                sources,
                quote=spans,
                Name=str(item.get("Name") or ""),
            )

        return _apply_batch(KG_builder, items, one, verb="defined")

    return define_ecg_node


def define_patient_node_tool(KG_builder: GraphBuilder):
    @tool(description=define_patient_description(KG_builder.patient_datatypes))
    def define_patient_node(nodes: list | dict):
        """Define Patient nodes."""
        items = coerce_item_list(nodes, empty_error="Error: pass at least one Patient node.")
        if isinstance(items, str):
            return items

        def one(item: dict[str, Any]) -> str:
            node_name = str(item.get("node_name") or "")
            sources, spans, error = _verified_define_quote(KG_builder, item, node=node_name)
            if error:
                return error
            return KG_builder.define_patient_node(
                node_name,
                str(item.get("datatype") or ""),
                str(item.get("description") or ""),
                sources,
                quote=spans,
                subject_key=str(item.get("subject_key") or ""),
                Name=str(item.get("Name") or ""),
                formula=str(item.get("formula") or ""),
                allowed_values=item.get("allowed_values"),
            )

        return _apply_batch(KG_builder, items, one, verb="defined")

    return define_patient_node


def define_diagnosis_node_tool(KG_builder: GraphBuilder):
    @tool(description=DEFINE_DIAGNOSIS)
    def define_diagnosis_node(nodes: list | dict):
        """Define Diagnosis nodes."""
        items = coerce_item_list(nodes, empty_error="Error: pass at least one Diagnosis node.")
        if isinstance(items, str):
            return items

        def one(item: dict[str, Any]) -> str:
            node_name = str(item.get("node_name") or "")
            sources, spans, error = _verified_define_quote(KG_builder, item, node=node_name)
            if error:
                return error
            return KG_builder.define_diagnosis_node(
                node_name,
                str(item.get("description") or ""),
                sources,
                quote=spans,
                Name=str(item.get("Name") or ""),
            )

        return _apply_batch(KG_builder, items, one, verb="defined")

    return define_diagnosis_node


def define_rule_node_tool(KG_builder: GraphBuilder):
    @tool(description=DEFINE_RULE)
    def define_rule_node(nodes: list | dict):
        """Define Rules. A formula may use a Diagnosis as a boolean input. A loop is rejected."""
        items = coerce_item_list(nodes, empty_error="Error: pass at least one Rule node.")
        if isinstance(items, str):
            return items

        def one(item: dict[str, Any]) -> str:
            node_name = str(item.get("node_name") or "")
            sources, spans, error = _verified_define_quote(KG_builder, item, node=node_name)
            if error:
                return error
            return KG_builder.define_rule_node(
                node_name,
                str(item.get("formula") or ""),
                str(item.get("description") or ""),
                sources,
                quote=spans,
                diagnosis=str(item.get("diagnosis") or ""),
                Name=str(item.get("Name") or ""),
            )

        return _apply_batch(KG_builder, items, one, verb="defined")

    return define_rule_node


def define_qualifier_node_tool(KG_builder: GraphBuilder):
    @tool(description=DEFINE_QUALIFIER)
    def define_qualifier_node(nodes: list | dict):
        """Define Qualifiers."""
        items = coerce_item_list(nodes, empty_error="Error: pass at least one Qualifier node.")
        if isinstance(items, str):
            return items

        def one(item: dict[str, Any]) -> str:
            node_name = str(item.get("node_name") or "")
            sources, spans, error = _verified_define_quote(KG_builder, item, node=node_name)
            if error:
                return error
            return KG_builder.define_qualifier_node(
                node_name,
                str(item.get("text") or ""),
                sources,
                str(item.get("activation") or ""),
                quote=spans,
                description=str(item.get("description") or ""),
                Name=str(item.get("Name") or ""),
                effect=item.get("effect"),
                condition=item.get("condition"),
                targets=item.get("targets"),
            )

        return _apply_batch(KG_builder, items, one, verb="defined")

    return define_qualifier_node


def link_qualifier_tool(KG_builder: GraphBuilder):
    @tool(description=LINK_QUALIFIER)
    def link_qualifier(links: list | dict):
        """Attach Qualifiers."""
        items = coerce_item_list(links, empty_error="Error: pass at least one link.")
        if isinstance(items, str):
            return items

        def one(item: dict[str, Any]) -> str:
            return KG_builder.link_qualifier(
                str(item.get("from") or ""),
                str(item.get("to") or ""),
                _sources_of(item),
            )

        return _apply_batch(KG_builder, items, one, verb="linked")

    return link_qualifier


def trigger_qualifier_tool(KG_builder: GraphBuilder):
    @tool(description=TRIGGER_QUALIFIER)
    def trigger_qualifier(links: list | dict):
        """Trigger Qualifiers."""
        items = coerce_item_list(links, empty_error="Error: pass at least one trigger.")
        if isinstance(items, str):
            return items

        def one(item: dict[str, Any]) -> str:
            return KG_builder.trigger_qualifier(
                str(item.get("from") or ""),
                str(item.get("to") or ""),
                _sources_of(item),
            )

        return _apply_batch(KG_builder, items, one, verb="triggered")

    return trigger_qualifier


def add_or_update_edge_tool(KG_builder: GraphBuilder):
    @tool(description=ADD_EDGE)
    def add_or_update_edge(edges: list | dict):
        """Add or update edges. A dependency loop is rejected."""
        items = coerce_item_list(edges, empty_error="Error: pass at least one edge.")
        if isinstance(items, str):
            return items

        def one(item: dict[str, Any]) -> str:
            return KG_builder.add_or_update_edge(
                str(item.get("from") or ""),
                str(item.get("to") or ""),
                str(item.get("relationship") or ""),
                _sources_of(item),
            )

        return _apply_batch(KG_builder, items, one, verb="updated")

    return add_or_update_edge


def delete_node_tool(KG_builder: GraphBuilder):
    @tool
    def delete_node(node_ids: list | str):
        """Delete literature nodes. Pass a list of ids, or one id.

        node_ids: one snake_case id, or a list. A builtin id is an error line; other ids in the call still delete.
        """
        names = coerce_name_list(node_ids)
        if isinstance(names, str):
            return names
        def _run() -> str:
            rows: list[tuple[bool, str]] = []
            for name in names:
                message = KG_builder.delete_node(name)
                rows.append(err_line(name, message) if failed_message(message) else ok_line(name))
            return format_batch(rows, verb="deleted")

        state = getattr(KG_builder, "_run_state", None)
        if state is not None:
            from graph_building.run_state import run_transaction

            with run_transaction(state.run_dir, "deleted"):
                return _run()
        return _run()

    return delete_node


def get_all_ecg_nodes_tool(KG_builder: GraphBuilder):
    @tool
    def get_all_ecg_nodes() -> list[str]:
        """List every ECG node id, builtin and derived."""
        return KG_builder.get_all_ecg_nodes()

    return get_all_ecg_nodes


def get_all_symptoms_tool(KG_builder: GraphBuilder):
    return get_all_ecg_nodes_tool(KG_builder)


def get_edge_details_tool(KG_builder: GraphBuilder):
    @tool
    def get_edge_details(**kwargs) -> dict[str, str]:
        """Return one edge's relationship and sources.

        from: start node id. Required.
        to: end node id. Required.
        Missing pairs return an error object. One pair per call.
        """
        src = str(kwargs.get("from") or "").strip()
        dst = str(kwargs.get("to") or "").strip()
        return KG_builder.get_edge_details(src, dst)

    return get_edge_details


def show_subtree_tool(KG_builder: GraphBuilder):
    from graph_building.tool_descriptions import SHOW_SUBTREE
    from graph_building.tree_write import show_subtree as render_subtree

    @tool(description=SHOW_SUBTREE)
    def show_subtree(node_id: str) -> str:
        """Print one node and its children."""
        return render_subtree(KG_builder, node_id)

    return show_subtree


def get_node_details_tool(KG_builder: GraphBuilder):
    @tool
    def get_node_details(node_ids: list | str) -> str:
        """Return one or more nodes as JSON. Pass a list of ids, or one id.

        node_ids: one snake_case id, or a list. A missing id is an error entry.
        Each row is the stored node (type, Name, formula, text, activation, targets, effect, condition, description, sources, datatype) plus predecessors and successors. Each neighbour is {id, relationship, sources} for that edge.
        """
        names = coerce_name_list(node_ids)
        if isinstance(names, str):
            return names
        rows = []
        for name in names:
            details = KG_builder.get_node_details(name)
            if details.get("error") and not details.get("type"):
                rows.append({"node_name": name, "error": details["error"]})
            else:
                rows.append({"node_name": name, **details})
        return json.dumps(rows, ensure_ascii=False, default=str)

    return get_node_details


def merge_nodes_tool(KG_builder: GraphBuilder):
    @tool
    def merge_nodes(
        node_ids: list,
        new_node_id: str,
        new_description: str,
        Name: str = "",
    ):
        """Merge two same-type nodes. node_ids is [a, b]. new_node_id is the snake_case id.

        Name: canvas title. Empty keeps or derives a title.
        new_description: human comment for the merged node. Required.
        Builtins cannot be merged. This path does not record thoughts; the history-wrapped tool does.
        A merge that would make a diagnosis depend on itself is rejected.
        """
        names = coerce_name_list(node_ids)
        if isinstance(names, str):
            return names
        if len(names) != 2:
            return "Error: node_ids must be two node ids."
        return KG_builder.merge_nodes(names[0], names[1], new_node_id, new_description, Name=Name)

    return merge_nodes


def _keep_modify(value: str) -> str | None:
    text = str(value or "").strip()
    return text or None


def _modify_typed(
    kg: GraphBuilder,
    expected_type: str,
    node_name: str,
    *,
    description: str = "",
    sources: list[str] | None = None,
    quote: Any = None,
    Name: str = "",
    text: str = "",
    formula: str = "",
    datatype: str = "",
    activation: str = "",
    subject_key: str = "",
    diagnosis: str = "",
    effect: Any = None,
    condition: Any = None,
    targets: Any = None,
    allowed_values: Any = None,
) -> str:
    if not kg.G.has_node(node_name):
        return f"Error: Node '{node_name}' does not exist in the graph."
    actual = str(kg.G.nodes[node_name].get("type") or "")
    if actual != expected_type:
        return f"Error: '{node_name}' is {actual!r}. Use modify_{actual.lower()}_node."
    return kg.modify_node(
        node_name,
        new_description=_keep_modify(description),
        new_sources=coerce_sources(sources) if sources is not None else None,
        new_quote=quote,
        new_text=_keep_modify(text),
        new_name=_keep_modify(Name),
        new_formula=_keep_modify(formula),
        new_datatype=_keep_modify(datatype),
        new_activation=_keep_modify(activation),
        new_subject_key=_keep_modify(subject_key),
        new_diagnosis=_keep_modify(diagnosis),
        new_effect=effect,
        new_condition=condition,
        new_targets=targets,
        new_allowed_values=allowed_values,
    )


def _optional_sources(item: dict[str, Any]) -> list[str] | None:
    if "sources" not in item or item.get("sources") is None:
        return None
    return coerce_sources(item.get("sources"))


def modify_ecg_node_tool(KG_builder: GraphBuilder):
    @tool(description=MODIFY_ECG)
    def modify_ecg_node(nodes: list | dict):
        """Edit derived ECG nodes."""
        items = coerce_item_list(nodes, empty_error="Error: pass at least one ECG node.")
        if isinstance(items, str):
            return items

        def one(item: dict[str, Any]) -> str:
            node_name = str(item.get("node_name") or "")
            sources, quote, error = _verified_modify_quote(KG_builder, item, node=node_name)
            if error:
                return error
            return _modify_typed(
                KG_builder,
                "ECG",
                node_name,
                formula=str(item.get("formula") or ""),
                description=str(item.get("description") or ""),
                Name=str(item.get("Name") or ""),
                datatype=str(item.get("datatype") or ""),
                sources=sources,
                quote=quote,
            )

        return _apply_batch(KG_builder, items, one, verb="modified")

    return modify_ecg_node


def modify_patient_node_tool(KG_builder: GraphBuilder):
    @tool(description=modify_patient_description(KG_builder.patient_datatypes))
    def modify_patient_node(nodes: list | dict):
        """Edit Patient nodes."""
        items = coerce_item_list(nodes, empty_error="Error: pass at least one Patient node.")
        if isinstance(items, str):
            return items

        def one(item: dict[str, Any]) -> str:
            node_name = str(item.get("node_name") or "")
            sources, quote, error = _verified_modify_quote(KG_builder, item, node=node_name)
            if error:
                return error
            return _modify_typed(
                KG_builder,
                "Patient",
                node_name,
                formula=str(item.get("formula") or ""),
                description=str(item.get("description") or ""),
                Name=str(item.get("Name") or ""),
                datatype=str(item.get("datatype") or ""),
                subject_key=str(item.get("subject_key") or ""),
                sources=sources,
                quote=quote,
                allowed_values=item.get("allowed_values") if "allowed_values" in item else None,
            )

        return _apply_batch(KG_builder, items, one, verb="modified")

    return modify_patient_node


def modify_rule_node_tool(KG_builder: GraphBuilder):
    @tool(description=MODIFY_RULE)
    def modify_rule_node(nodes: list | dict):
        """Edit Rules. A formula may use a Diagnosis as a boolean input. A loop is rejected."""
        items = coerce_item_list(nodes, empty_error="Error: pass at least one Rule node.")
        if isinstance(items, str):
            return items

        def one(item: dict[str, Any]) -> str:
            node_name = str(item.get("node_name") or "")
            sources, quote, error = _verified_modify_quote(KG_builder, item, node=node_name)
            if error:
                return error
            return _modify_typed(
                KG_builder,
                "Rule",
                node_name,
                formula=str(item.get("formula") or ""),
                description=str(item.get("description") or ""),
                Name=str(item.get("Name") or ""),
                diagnosis=str(item.get("diagnosis") or ""),
                sources=sources,
                quote=quote,
            )

        return _apply_batch(KG_builder, items, one, verb="modified")

    return modify_rule_node


def modify_diagnosis_node_tool(KG_builder: GraphBuilder):
    @tool(description=MODIFY_DIAGNOSIS)
    def modify_diagnosis_node(nodes: list | dict):
        """Edit Diagnoses."""
        items = coerce_item_list(nodes, empty_error="Error: pass at least one Diagnosis node.")
        if isinstance(items, str):
            return items

        def one(item: dict[str, Any]) -> str:
            node_name = str(item.get("node_name") or "")
            sources, quote, error = _verified_modify_quote(KG_builder, item, node=node_name)
            if error:
                return error
            return _modify_typed(
                KG_builder,
                "Diagnosis",
                node_name,
                description=str(item.get("description") or ""),
                Name=str(item.get("Name") or ""),
                sources=sources,
                quote=quote,
            )

        return _apply_batch(KG_builder, items, one, verb="modified")

    return modify_diagnosis_node


def modify_qualifier_node_tool(KG_builder: GraphBuilder):
    @tool(description=MODIFY_QUALIFIER)
    def modify_qualifier_node(nodes: list | dict):
        """Edit Qualifiers."""
        items = coerce_item_list(nodes, empty_error="Error: pass at least one Qualifier node.")
        if isinstance(items, str):
            return items

        def one(item: dict[str, Any]) -> str:
            node_name = str(item.get("node_name") or "")
            sources, quote, error = _verified_modify_quote(KG_builder, item, node=node_name)
            if error:
                return error
            return _modify_typed(
                KG_builder,
                "Qualifier",
                node_name,
                text=str(item.get("text") or ""),
                description=str(item.get("description") or ""),
                Name=str(item.get("Name") or ""),
                activation=str(item.get("activation") or ""),
                sources=sources,
                quote=quote,
                effect=item.get("effect"),
                condition=item.get("condition"),
                targets=item.get("targets"),
            )

        return _apply_batch(KG_builder, items, one, verb="modified")

    return modify_qualifier_node


def query_node_names_tool(KG_builder: GraphBuilder):
    @tool
    def query_node_names(query: str, top_k: int = 3) -> list[str]:
        """Closest node ids and canvas Names.

        query: the search text. Required.
        top_k: how many ids to return. Defaults to 3.
        """
        return KG_builder.query_node_names(query, top_k=top_k)

    return query_node_names


def replace_run_graph(KG_builder: GraphBuilder, run_path: Path) -> Path:
    """Write ``Graph.graphml`` for this run. An existing file is an in-place overwrite."""
    final_graph_path = Path(run_path) / GRAPH_NAME
    if final_graph_path.is_file():
        from app.cache_resolve import kb_hash_for
        from app.kb_identity import mark_kb_deleted
        from symptom_detection.cache_input_versions import bind_app_layer, invalidate_kb

        bind_app_layer(
            kb_hash_for=lambda *args, **kwargs: kb_hash_for(*args, **kwargs),
            mark_kb_deleted=lambda *args, **kwargs: mark_kb_deleted(*args, **kwargs),
        )
        invalidate_kb(f"{Path(run_path).name}/{GRAPH_NAME.as_posix()}")
    KG_builder.save_graph(final_graph_path)
    return final_graph_path


def save_graph_tool(KG_builder: GraphBuilder, run_path: Path):
    @tool
    def save_graph() -> str:
        """Save the current knowledge graph as the final graph for this run. Use this when the task is complete."""
        final_graph_path = replace_run_graph(KG_builder, run_path)
        return f"Final graph saved to {final_graph_path}"

    return save_graph


def _missing_fields(names: list[str]) -> str:
    if len(names) == 1:
        joined = names[0]
    elif len(names) == 2:
        joined = f"{names[0]} and {names[1]}"
    else:
        joined = ", ".join(names[:-1]) + ", and " + names[-1]
    return f"Error: {joined} must be non-empty."


def feedback_tool():
    @tool
    def feedback(capabilities: str, repeatability: str, context: str) -> str:
        """Record three notes after this run. All three are required. Call once, with save_graph when you can.

        capabilities: a tool or behaviour that would have made this run easier.
        Name what you needed, what you would have passed it, and what you did
        instead. If nothing was missing, say so.

        repeatability: how a later run on these same sources could build a more
        similar graph. Propose tools or skills. Do not propose taking away the
        freedom to follow the text. Base it on choices you actually made.

        context: problems that came from information we should have given you
        before the run (what a field means, when to use a tool, how the app
        uses the graph, what a source assumed you already knew). Name the gap
        and what you had to guess. If nothing was missing, say so.
        """
        missing = []
        if not str(capabilities or "").strip():
            missing.append("capabilities")
        if not str(repeatability or "").strip():
            missing.append("repeatability")
        if not str(context or "").strip():
            missing.append("context")
        if missing:
            return _missing_fields(missing)
        return "Feedback recorded."

    return feedback


def load_graph_tool(KG_builder: GraphBuilder):
    @tool
    def load_graph(graph_path: str) -> str:
        """Load a GraphML file into the current knowledge graph, replacing the in-memory graph."""
        KG_builder.load_graph(Path(graph_path))
        return f"Graph loaded from {graph_path}"

    return load_graph


def report_progress_tool(run_path: Path, progress_logger: Any | None = None):
    @tool
    def report_progress(percent: float, note: str = "") -> str:
        """Tell the Knowledge Base Builder UI how far this extraction has come (0-100).

        percent is YOUR estimate of whole-run completion, not a section count.
        Ping often: after reading a useful stretch, after a research spawn returns,
        after encoding a diagnosis tree, before/after audit — not only at checkpoints.
        """
        raise_if_stopped(run_path)
        payload = write_progress(run_path, percent, note)
        if progress_logger is not None:
            progress_logger.on_progress(payload["percent"], payload.get("note") or "")
        return f"Progress {payload['percent']:.0f}% recorded."

    return report_progress


def create_checkpoint_tool(checkpoint_manager: CheckpointManager):
    @tool
    def create_checkpoint(label: str, note: str = "") -> str:
        """Save a full resume snapshot after a coherent set of diagnoses. You decide when the set is coherent.

        One label covers that set (dx_<label>, or final after audit). Skills are not copied; they come from the agent package. A further call before the next model turn writes nothing and returns an error.
        """
        path, error = checkpoint_manager.create_checkpoint_for_turn(label=label, note=note)
        if error:
            return error
        if is_cooperative_stop(stop_mode(checkpoint_manager.run_path)):
            write_continuation(
                checkpoint_manager.run_path,
                status="stopped",
                agent_name=getattr(checkpoint_manager, "agent_name", "") or "",
                note=f"Stopped at checkpoint {label}",
                extra={
                    "last_checkpoint": getattr(checkpoint_manager, "_last_checkpoint_name", None)
                    or path.name
                },
            )
            return (
                f"Checkpoint '{label}' saved to {path}. "
                "Operator requested stop at checkpoint; the run will end."
            )
        return f"Checkpoint '{label}' saved to {path}"

    return create_checkpoint
#endregion

#region Tool Collections
def get_book_tools(
    catalog: SourceCatalog | None = None,
    documents: Sequence[Document] | None = None,
    file_status: dict[str, dict[str, Any]] | None = None,
    search_full_text_limit: int = SEARCH_FULL_TEXT_LIMIT,
    *,
    embedder: Embedder | None = None,
    cache_dir: Path | None = None,
) -> list[Any]:
    """Instantiate literature tools over the current (selected) edition of each file."""
    catalog = catalog if catalog is not None else scan_corpus()
    documents = list(documents) if documents is not None else load_latest_sections(catalog)
    return [
        list_files_tool(catalog, file_status, documents),
        list_versions_tool(catalog),
        list_sections_tool(catalog, documents),
        get_sections_tool(documents, catalog),
        *literature_search_tools(
            catalog,
            documents,
            search_full_text_limit=search_full_text_limit,
            embedder=embedder,
            embedder_factory=None if embedder is not None else build_default_embedder,
            cache_dir=cache_dir,
        ),
        make_quote_tool(lookup_from_documents(documents)),
    ]


def coverage_report_tool(
    book_documents: Sequence[Document],
    file_status: dict[str, dict[str, Any]] | None = None,
    history: Any | None = None,
):
    @tool
    def coverage_report() -> str:
        """Content-bearing sections vs graph writes, grouped by file.

        Use this instead of dumping the full catalog. Do not start the next
        extraction phase until the current file's pending list is empty.
        """
        covered = history.used_source_ids() if history is not None else set()
        extract = extract_file_names(file_status)
        by_file: dict[str, dict[str, list[str]]] = {}
        for document in book_documents:
            source_id = str(document.metadata.get("source_id") or "")
            file_name = str(document.metadata.get("file_name") or "")
            if not source_id or not str(document.page_content or "").strip():
                continue
            if extract is not None and file_name not in extract:
                continue
            bucket = by_file.setdefault(file_name, {"content": [], "writes": [], "pending": []})
            bucket["content"].append(source_id)
            if source_id in covered:
                bucket["writes"].append(source_id)
            else:
                bucket["pending"].append(f"{source_id}: {document.metadata.get('title', '')}")
        lines = []
        for file_name, bucket in sorted(by_file.items()):
            lines.append(
                f"{file_name}: content={len(bucket['content'])} "
                f"graph_writes={len(bucket['writes'])}"
            )
            if bucket["pending"]:
                lines.append("  pending writes:")
                lines.extend(f"    {row}" for row in bucket["pending"][:40])
                extra = len(bucket["pending"]) - 40
                if extra > 0:
                    lines.append(f"    ... {extra} more")
        return "\n".join(lines) if lines else "No content-bearing sections."

    return coverage_report


def concept_ledger_tools(
    run_path: Path,
    book_documents: Sequence[Document],
    file_status: dict[str, dict[str, Any]] | None = None,
    *,
    write: bool = False,
) -> list[Any]:
    """Ledger tools. write=False is the read view for the orchestrator and audit."""
    from graph_building.diagnosis_concepts import (
        format_concept_list,
        format_coverage,
        load_ledger,
        mark_sections_reviewed,
        record_concepts,
        revise_concept,
    )

    @tool
    def concept_list() -> str:
        """The shared list of conditions found in the selected literature.

        Each row is label, name, source ids, and a one-line claim. Reuse a row's
        name when you encode that condition. The list is notes, not a required spelling.
        """
        try:
            return format_concept_list(load_ledger(run_path))
        except ValueError as exc:
            return f"Error: {exc}"

    @tool
    def literature_coverage(file: str = "") -> str:
        """Uncovered content sections of the selected editions.

        With no file, one line per edition, uncovered/content, such as
        `Book: 40/150`. The first number falls when
        a concept cites that section or you mark it reviewed. Zero means
        every content section is accounted for, and further records or marks
        leave it at zero.

        With a file name, that edition's uncovered titles only, as
        `V1/4: Limitations`, without the file name. `0 uncovered.` when none remain.
        """
        try:
            payload = load_ledger(run_path)
        except ValueError as exc:
            return f"Error: {exc}"
        return format_coverage(payload, list(book_documents), file_status, file=file)

    tools: list[Any] = [concept_list, literature_coverage]
    if not write:
        return tools

    @tool("record_concepts")
    def record_concepts_tool(concepts: list[dict]) -> str:
        """Append conditions to the shared ledger.

        Each concept has name (book-title capitals), label (snake_case), source_ids,
        and claim (one sentence). One section may contribute several. The name is
        stored as you write it. An existing label keeps its name and gains sources.
        """
        return record_concepts(run_path, concepts)

    @tool("revise_concept")
    def revise_concept_tool(
        label: str,
        name: str = "",
        claim: str = "",
        source_ids: list[str] | None = None,
    ) -> str:
        """Change the stored name or claim of a ledger row, or add source ids."""
        return revise_concept(run_path, label, name=name, claim=claim, source_ids=source_ids)

    @tool("mark_sections_reviewed")
    def mark_sections_reviewed_tool(source_ids: list[str], note: str = "") -> str:
        """Record a span you read that teaches no condition, so coverage can move on."""
        return mark_sections_reviewed(run_path, source_ids, note=note)

    return tools + [record_concepts_tool, revise_concept_tool, mark_sections_reviewed_tool]


def locate_quote_lookup_tool(catalog: SourceCatalog):
    from graph_building.extraction import locate_quote

    @tool
    def locate_quote_tool(requests: list | dict) -> str:
        """Find exact substrings for one {source_id, claim} or a list of them. No LLM."""
        items = coerce_item_list(
            requests, empty_error="Error: pass at least one {source_id, claim}."
        )
        if isinstance(items, str):
            return items
        rows = []
        for item in items:
            source_id = str(item.get("source_id") or "").strip()
            claim = str(item.get("claim") or "").strip()
            if not source_id or not claim:
                rows.append({"source_id": source_id, "error": "source_id and claim are required."})
                continue
            document = load_section_by_source_id(source_id, catalog)
            if document is None:
                rows.append({"source_id": source_id, "error": f"unknown {source_id}"})
                continue
            spans = locate_quote(document.page_content or "", claim)
            rows.append({"source_id": source_id, "quotes": spans})
        return json.dumps(rows, ensure_ascii=False)

    return locate_quote_tool


def preview_quote_tool(kg_builder: GraphBuilder):
    @tool
    def preview_quote(requests: list | dict) -> str:
        """Check excerpts. Pass one {source_id, excerpt} or a list of them."""
        items = coerce_item_list(
            requests, empty_error="Error: pass at least one {source_id, excerpt}."
        )
        if isinstance(items, str):
            return items
        blocks = []
        for item in items:
            source_id = str(item.get("source_id") or "").strip()
            excerpt = str(item.get("excerpt") or "").strip()
            label = source_id or "?"
            if not source_id or not excerpt:
                blocks.append(f"Error {label}: source_id and excerpt are required.")
                continue
            text = kg_builder._section_text(source_id)
            if text is None:
                blocks.append(f"Error {label}: unknown source_id {source_id!r}.")
                continue
            if excerpt in text:
                blocks.append(f"OK {label}: exact substring, {len(excerpt)} chars.")
                continue
            preview = text[:180].replace("\n", " ")
            blocks.append(
                f"FAIL {label}: not a substring of {source_id}. "
                f"Section starts with: {preview!r}"
            )
        return "\n".join(blocks)

    return preview_quote


def validate_graph_tool(kg_builder: GraphBuilder):
    @tool
    def validate_graph() -> str:
        """Deterministic hygiene: illegal edges, missing formulas, disconnected nodes, and Diagnoses with no Rule results_in.

        A Diagnosis with no activating Rule is reported so you can attach one when the cited sections support it. Leaving it without a Rule is allowed.
        """
        flags = kg_builder.validate_graph()
        if not flags:
            return "OK: no hygiene flags."
        return json.dumps({"flag_count": len(flags), "flags": flags}, ensure_ascii=False, indent=2)

    return validate_graph


def get_graph_summary_tool(kg_builder: GraphBuilder):
    @tool
    def get_graph_summary() -> str:
        """Node and edge counts by type. No literature text. No LLM."""
        return json.dumps(kg_builder.get_graph_summary(), ensure_ascii=False)

    return get_graph_summary


def list_nodes_tool(kg_builder: GraphBuilder):
    @tool
    def list_nodes(node_type: str = "", with_formula: bool = False) -> str:
        """List node ids. No literature text.

        node_type: ECG, Patient, Diagnosis, Rule, or Qualifier. Empty lists every type.
        with_formula: if true, only nodes that have a formula, each with label, type, and formula.
        """
        wanted = (node_type or "").strip()
        rows = []
        for name, data in kg_builder.G.nodes(data=True):
            kind = str(data.get("type") or "")
            if wanted and kind != wanted:
                continue
            formula = str(data.get("formula") or "").strip()
            if with_formula:
                if not formula:
                    continue
                rows.append({"label": name, "type": kind, "formula": formula})
            else:
                rows.append({"label": name, "type": kind})
        return json.dumps(rows, ensure_ascii=False, indent=2)

    return list_nodes


def list_formulas_tool(kg_builder: GraphBuilder):
    @tool
    def list_formulas() -> str:
        """List ECG, Patient, and Rule nodes that have a formula. No literature text."""
        rows = []
        for name, data in kg_builder.G.nodes(data=True):
            formula = str(data.get("formula") or "").strip()
            if not formula:
                continue
            rows.append(
                {
                    "label": name,
                    "type": str(data.get("type") or ""),
                    "formula": formula,
                }
            )
        return json.dumps(rows, ensure_ascii=False, indent=2)

    return list_formulas


def list_disconnected_nodes_tool(kg_builder: GraphBuilder):
    @tool
    def list_disconnected_nodes() -> str:
        """Literature nodes with no edges. Delete or connect those.

        Builtin ECG features are omitted. The evaluation engine needs the full feature set, including unused leads.
        """
        rows = []
        for name, data in kg_builder.G.nodes(data=True):
            sources = coerce_sources(data.get("sources"))
            if not any(not is_builtin_source(sid) for sid in sources):
                continue
            if kg_builder.G.degree(name) == 0:
                rows.append(
                    {
                        "label": name,
                        "type": data.get("type"),
                    }
                )
        return json.dumps(rows, ensure_ascii=False, indent=2) if rows else "No disconnected literature nodes."

    return list_disconnected_nodes


_FEATURE_LEAD_ORDER = ["V1", "V2", "V3", "V4", "V5", "V6", "I", "II", "III", "aVR", "aVL", "aVF"]
_FEATURE_GLOBAL_FAMILIES = [
    "heart_rate",
    "hr_min",
    "hr_max",
    "PR_interval",
    "RR_interval",
    "QRS_duration",
    "QT_interval",
    "JT_interval",
    "QTc_Bazett",
    "QTc_Fridericia",
]
_FEATURE_LEAD_FAMILIES = [
    "ST_deviation_J_point",
    "ST_deviation_60ms",
    "ST_deviation_80ms",
    "P_amplitude",
    "R_amplitude",
    "S_amplitude",
    "T_amplitude",
]
_FEATURE_FAMILY_ORDER = [*_FEATURE_GLOBAL_FAMILIES, *_FEATURE_LEAD_FAMILIES]


def _describe_ecg_features_text() -> str:
    """Model-facing description. Families come from the lists above."""
    example_lead = "V4" if "V4" in _FEATURE_LEAD_ORDER else _FEATURE_LEAD_ORDER[0]
    example = _FEATURE_LEAD_FAMILIES[0] + "_lead_" + example_lead
    return (
        "List builtin ECG features a formula may name. These families are the whole set.\n"
        "\n"
        "Global families. Each family is one node, and that node's id is the family name: "
        + ", ".join(_FEATURE_GLOBAL_FAMILIES)
        + ".\n"
        "\n"
        "Lead families. Each family is one node per lead. "
        "The node id is {family}_lead_{lead}. "
        "family is one of: "
        + ", ".join(_FEATURE_LEAD_FAMILIES)
        + ". lead is one of: "
        + ", ".join(_FEATURE_LEAD_ORDER)
        + ". Example: "
        + example
        + ".\n"
        "\n"
        "family: omit it for one line per family (unit, datatype, lead scope, the leads that exist, one example id). "
        "A family name, or one node id, lists that family's node ids. "
        "V3R, V4R, V7, V8, V9, and posterior leads are not families. Those criteria are Qualifiers. "
        "The reply ends with which leads are computed."
    )


def _feature_payload(data: dict[str, Any]) -> dict[str, Any]:
    feature = data.get("ecg_feature")
    if isinstance(feature, dict):
        return feature
    if isinstance(feature, str) and feature.strip().startswith("{"):
        import ast

        try:
            parsed = ast.literal_eval(feature)
        except (ValueError, SyntaxError):
            return {}
        if isinstance(parsed, dict):
            return parsed
    return {}


def _datatype_name(data: dict[str, Any]) -> str:
    datatype = data.get("datatype")
    return getattr(datatype, "__name__", str(datatype or "float"))


def describe_ecg_features_tool(kg_builder: GraphBuilder):
    from graph_building.GraphBuilder import MISSING_LEAD_SENTENCE

    @tool(description=_describe_ecg_features_text())
    def describe_ecg_features(family: str = "") -> str:
        """List builtin ECG node ids. The family list and id pattern are the tool description."""
        families: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        for name, data in kg_builder.G.nodes(data=True):
            if str(data.get("type") or "") != "ECG" or not kg_builder.is_builtin_node(name):
                continue
            feature = _feature_payload(data)
            family_name = str(feature.get("name") or name)
            families.setdefault(family_name, []).append((str(name), data))

        def ordered_names() -> list[str]:
            known = [name for name in _FEATURE_FAMILY_ORDER if name in families]
            rest = sorted(name for name in families if name not in known)
            return known + rest

        def lead_sort(nodes: list[tuple[str, dict[str, Any]]]):
            def key(pair: tuple[str, dict[str, Any]]) -> int:
                lead = str(_feature_payload(pair[1]).get("lead") or "")
                try:
                    return _FEATURE_LEAD_ORDER.index(lead)
                except ValueError:
                    return len(_FEATURE_LEAD_ORDER)

            return sorted(nodes, key=key)

        wanted = (family or "").strip()
        if wanted:
            match_name = ""
            if wanted in families:
                match_name = wanted
            else:
                folded = wanted.casefold()
                for name in families:
                    if name.casefold() == folded:
                        match_name = name
                        break
            if not match_name:
                for name, nodes in families.items():
                    if any(node_id == wanted or node_id.casefold() == wanted.casefold() for node_id, _data in nodes):
                        match_name = name
                        break
            if not match_name:
                allowed = ", ".join(_FEATURE_FAMILY_ORDER)
                return (
                    f"Error: unknown family {wanted!r}. "
                    f"Allowed: {allowed}."
                )
            lines = []
            for node_id, data in lead_sort(families[match_name]):
                lines.append(
                    f"{node_id} — {_datatype_name(data)}. {str(data.get('description') or '').strip()}"
                )
            lines.append("")
            lines.append(MISSING_LEAD_SENTENCE)
            return "\n".join(lines)

        lines = []
        for family_name in ordered_names():
            nodes = lead_sort(families[family_name])
            sample = nodes[0][1]
            leads: list[str] = []
            for _node_id, data in nodes:
                lead = str(_feature_payload(data).get("lead") or "")
                if lead and lead not in leads:
                    leads.append(lead)
            description = str(sample.get("description") or "").strip()
            description = re.sub(r"\s+in lead\s+\S+", "", description).strip()
            example = nodes[0][0]
            if len(leads) <= 1:
                lines.append(
                    f"{family_name} — {description} {_datatype_name(sample)}, "
                    f"{sample.get('lead_scope') or 'single_lead'}. Node: {example}"
                )
            else:
                lines.append(
                    f"{family_name} — {description} {_datatype_name(sample)}, "
                    f"{sample.get('lead_scope') or 'single_lead'}. "
                    f"Leads: {', '.join(leads)}. Example: {example}"
                )
        lines.append("")
        lines.append(MISSING_LEAD_SENTENCE)
        return "\n".join(lines)

    return describe_ecg_features


def get_graph_analysis_tools(kg_builder: GraphBuilder, *, include_lookups: bool = True) -> list[Any]:
    """Read-only graph inspection for orchestrator, research, and audit."""
    tools: list[Any] = [
        get_graph_summary_tool(kg_builder),
        list_nodes_tool(kg_builder),
        list_formulas_tool(kg_builder),
        list_disconnected_nodes_tool(kg_builder),
        describe_ecg_features_tool(kg_builder),
        validate_graph_tool(kg_builder),
    ]
    if include_lookups:
        tools.extend(
            [
                show_subtree_tool(kg_builder),
                get_node_details_tool(kg_builder),
                get_edge_details_tool(kg_builder),
                query_node_names_tool(kg_builder),
            ]
        )
    return tools


def list_unprocessed_sections_tool(
    book_documents: Sequence[Document],
    history: Any | None = None,
    file_status: dict[str, dict[str, Any]] | None = None,
):
    @tool
    def list_unprocessed_sections() -> str:
        """List content-bearing citation ids still without a graph write.

        On a fork, only new and updated files are listed. Existing files stay
        browseable via get_sections, find_sections_about, find_sections_mentioning,
        or find_exact_text.
        """
        covered = history.used_source_ids() if history is not None else set()
        extract = extract_file_names(file_status)
        if extract is not None and not extract:
            return "No new or updated files to extract. Existing files remain browseable."
        pending = []
        for document in book_documents:
            source_id = str(document.metadata.get("source_id") or "")
            file_name = str(document.metadata.get("file_name") or "")
            if not source_id or not document.page_content.strip():
                continue
            if extract is not None and file_name not in extract:
                continue
            if source_id not in covered:
                pending.append(f"{source_id}: {document.metadata.get('title', '')}")
        return "\n".join(pending) if pending else "All targeted content-bearing sections have graph writes."

    return list_unprocessed_sections


def get_memory_tools(run_name: Path, *, include_read: bool = True, graph: Any = None) -> list[Any]:
    """Instantiate the memory tools. include_read adds read_memory and get_memory_categories."""
    run_path = RUN_DIR / run_name
    memory_path = run_path / MEMORY_FILENAME
    tools: list[Any] = [write_memory_tool(memory_path, graph)]
    if include_read:
        tools.append(read_memory_tool(memory_path))
    tools.append(delete_memory_tool(memory_path, graph))
    if include_read:
        tools.append(get_memory_categories_tool(memory_path))
    return tools


def get_skill_tools(
    run_name: Path,
    package_skills_dir: Path | None = None,
    prefix_skills: Sequence[str] | None = None,
) -> list[Any]:
    """Instantiate the skill tools."""
    run_path = RUN_DIR / run_name
    skills_path = run_path / SKILLS_DIR
    return [
        create_skill_tool(skills_path),
        read_skill_tool(
            skills_path,
            package_skills_dir=package_skills_dir,
            prefix_skills=prefix_skills,
            run_path=run_path,
        ),
        list_skills_tool(
            skills_path,
            package_skills_dir=package_skills_dir,
            prefix_skills=prefix_skills,
        ),
    ]


def get_graph_building_tools(KG_builder: GraphBuilder) -> list[Any]:
    """Instantiate the graph tools."""
    return [
        define_ecg_node_tool(KG_builder),
        define_patient_node_tool(KG_builder),
        define_diagnosis_node_tool(KG_builder),
        define_rule_node_tool(KG_builder),
        define_qualifier_node_tool(KG_builder),
        link_qualifier_tool(KG_builder),
        trigger_qualifier_tool(KG_builder),
        add_or_update_edge_tool(KG_builder),
        delete_node_tool(KG_builder),
        get_all_ecg_nodes_tool(KG_builder),
        get_edge_details_tool(KG_builder),
        get_node_details_tool(KG_builder),
        merge_nodes_tool(KG_builder),
        modify_ecg_node_tool(KG_builder),
        modify_patient_node_tool(KG_builder),
        modify_rule_node_tool(KG_builder),
        modify_diagnosis_node_tool(KG_builder),
        modify_qualifier_node_tool(KG_builder),
        query_node_names_tool(KG_builder),
    ]


def get_v7_extraction_tools(
    llm: Any,
    kg_builder: GraphBuilder,
    history: Any,
    catalog: SourceCatalog,
    documents: Sequence[Document],
    file_status: dict[str, dict[str, Any]] | None = None,
    progress_logger: Any | None = None,
):
    from graph_building.extraction import apply_findings, extract_file, extract_section, locate_quote

    @tool
    def extract_section_tool(source_id: str, phase: str) -> str:
        """One-shot LLM read of a section. Writes matching nodes via apply_findings.

        phase is symptoms | diagnoses_rules | qualifiers. Returns a compact
        summary (names, errors). The orchestrator does not see the body.
        """
        document = load_section_by_source_id(source_id, catalog)
        result = extract_section(
            llm,
            source_id,
            phase,
            document=document,
            history=history,
            kg=kg_builder,
            progress_logger=progress_logger,
        )
        return json.dumps(result, ensure_ascii=False)

    @tool
    def extract_file_tool(file: str, phase: str) -> str:
        """Extract one literature file for the current phase (one LLM call per content section).

        Locates quotes and writes the graph inside the tool. Returns counts and
        failed_findings only — not section bodies or successful finding payloads.
        """
        result = extract_file(
            llm,
            documents,
            file,
            phase,
            history=history,
            kg=kg_builder,
            progress_logger=progress_logger,
        )
        return json.dumps(result, ensure_ascii=False)

    @tool
    def locate_quote_tool(source_id: str, claim: str) -> str:
        """Find exact substrings in a section that support claim. No LLM. No length cap."""
        document = load_section_by_source_id(source_id, catalog)
        if document is None:
            return json.dumps({"error": f"unknown {source_id}"})
        spans = locate_quote(document.page_content or "", claim)
        return json.dumps({"source_id": source_id, "quotes": spans}, ensure_ascii=False)

    @tool
    def apply_findings_tool(findings: list[dict]) -> str:
        """Retry graph writes for failed_findings from extract_file / extract_section.

        Each finding needs thoughts. Quotes go to node_history.json, not GraphML.
        """
        rows = apply_findings(kg_builder, findings or [], history)
        return json.dumps(rows, ensure_ascii=False)

    return [
        extract_section_tool,
        extract_file_tool,
        locate_quote_tool,
        apply_findings_tool,
    ]
#endregion