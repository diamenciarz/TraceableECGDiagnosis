"""Parse \\cite{} / \\article{} markers and cache a per-book hop dictionary."""

from __future__ import annotations

import re
from typing import Any, Iterable

from app.book_cache import read_json_cache, references_cache_path, source_mtime, write_json_cache
from app.models import BookCitationLocation, BookReferenceIndex, BookSection

CITE_RE = re.compile(r"\\cite\{([^}]*)\}")
ARTICLE_RE = re.compile(r"\\article\{(\d+)\}")


def parse_cite_ids(body: str) -> list[str]:
    ids: list[str] = []
    for part in str(body).split(","):
        token = part.strip()
        if token:
            ids.append(token)
    return ids


def citation_ids_in_text(text: str) -> list[str]:
    ids: list[str] = []
    for match in CITE_RE.finditer(text or ""):
        ids.extend(parse_cite_ids(match.group(1)))
    return ids


def article_ids_in_text(text: str) -> list[str]:
    return [match.group(1) for match in ARTICLE_RE.finditer(text or "")]


def _location(section: BookSection) -> BookCitationLocation:
    metadata = section.metadata
    section_id = (metadata.source_id or "").strip() or f"{metadata.file_name}/{metadata.version}/{metadata.index}"
    return BookCitationLocation(
        section_id=section_id,
        title=metadata.title,
        heading_path=metadata.heading_path,
        index=int(metadata.index),
        file_name=metadata.file_name,
        version=metadata.version,
    )


def build_reference_index(sections: Iterable[BookSection]) -> BookReferenceIndex:
    articles: dict[str, BookCitationLocation] = {}
    cited_from: dict[str, list[BookCitationLocation]] = {}
    seen_cite_sections: dict[str, set[str]] = {}

    for section in sections:
        location = _location(section)
        content = section.page_content or ""
        for article_id in article_ids_in_text(content):
            articles.setdefault(article_id, location)
        for cite_id in citation_ids_in_text(content):
            seen = seen_cite_sections.setdefault(cite_id, set())
            if location.section_id in seen:
                continue
            seen.add(location.section_id)
            cited_from.setdefault(cite_id, []).append(location)

    return BookReferenceIndex(articles=articles, cited_from=cited_from)


def load_or_build_reference_index(
    file_name: str,
    version: str,
    sections: list[BookSection],
    source_path: Any | None = None,
) -> BookReferenceIndex:
    path = references_cache_path(file_name, version)
    mtime = source_mtime(source_path) if source_path is not None else 0.0
    cached = read_json_cache(path)
    if (
        cached
        and float(cached.get("source_mtime") or 0) == mtime
        and cached.get("file_name") == file_name
        and cached.get("version") == version
    ):
        return BookReferenceIndex.model_validate(
            {
                "articles": cached.get("articles") or {},
                "cited_from": cached.get("cited_from") or {},
            }
        )

    index = build_reference_index(sections)
    write_json_cache(
        path,
        {
            "file_name": file_name,
            "version": version,
            "source_mtime": mtime,
            "articles": {key: value.model_dump() for key, value in index.articles.items()},
            "cited_from": {
                key: [item.model_dump() for item in values]
                for key, values in index.cited_from.items()
            },
        },
    )
    return index
