"""Version-to-version book diffs, computed off the request thread and cached to disk."""

from __future__ import annotations

import re
from typing import Any

from app.book_cache import (
    document_diff_cache_path,
    read_json_cache,
    source_mtime,
    write_json_cache,
)
from app.literature import load_jsonl, scan_corpus

_TOKEN_RE = re.compile(r"(\s+)")


def tokenize(text: str) -> list[str]:
    return [part for part in _TOKEN_RE.split(text) if part]


def _lcs_backtrack(left: list[str], right: list[str]) -> list[tuple[int, int]]:
    n = len(left)
    m = len(right)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            if left[i] == right[j]:
                dp[i][j] = dp[i + 1][j + 1] + 1
            else:
                dp[i][j] = max(dp[i + 1][j], dp[i][j + 1])
    pairs: list[tuple[int, int]] = []
    i = 0
    j = 0
    while i < n and j < m:
        if left[i] == right[j]:
            pairs.append((i, j))
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return pairs


def _push_chunk(chunks: list[dict[str, Any]], value: str, kind: str) -> None:
    if not value:
        return
    added = kind == "added"
    removed = kind == "removed"
    if chunks:
        last = chunks[-1]
        if bool(last.get("added")) == added and bool(last.get("removed")) == removed:
            last["value"] += value
            return
    chunk: dict[str, Any] = {"value": value}
    if added:
        chunk["added"] = True
    if removed:
        chunk["removed"] = True
    chunks.append(chunk)


def split_diff_sides(left_text: str, right_text: str) -> dict[str, list[dict[str, Any]]]:
    left_tokens = tokenize(left_text)
    right_tokens = tokenize(right_text)
    matches = _lcs_backtrack(left_tokens, right_tokens)
    left: list[dict[str, Any]] = []
    right: list[dict[str, Any]] = []
    li = 0
    ri = 0
    for match_left, match_right in matches:
        while li < match_left:
            _push_chunk(left, left_tokens[li], "removed")
            li += 1
        while ri < match_right:
            _push_chunk(right, right_tokens[ri], "added")
            ri += 1
        _push_chunk(left, left_tokens[li], "equal")
        _push_chunk(right, right_tokens[ri], "equal")
        li += 1
        ri += 1
    while li < len(left_tokens):
        _push_chunk(left, left_tokens[li], "removed")
        li += 1
    while ri < len(right_tokens):
        _push_chunk(right, right_tokens[ri], "added")
        ri += 1
    return {"left": left, "right": right}


def _count_chunks(left: list[dict[str, Any]], right: list[dict[str, Any]]) -> tuple[int, int]:
    removed = sum(len(chunk["value"]) for chunk in left if chunk.get("removed"))
    added = sum(len(chunk["value"]) for chunk in right if chunk.get("added"))
    return added, removed


def _align_key(metadata: dict[str, Any], index: int) -> str:
    path = str(metadata.get("heading_path") or "").strip()
    return path if path else f"#{index}"


def _normalize(text: str) -> str:
    return str(text or "").replace("\r\n", "\n").replace("\r", "\n").replace("\\n", "\n")


def compute_section_diffs(
    left_rows: list[dict[str, Any]],
    right_rows: list[dict[str, Any]],
    section_keys: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    left_by_key: dict[str, dict[str, Any]] = {}
    right_by_key: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    def remember(store: dict[str, dict[str, Any]], row: dict[str, Any]) -> None:
        metadata = row.get("metadata") or {}
        key = _align_key(metadata, int(metadata.get("index", 0)))
        if key not in store and key not in order:
            order.append(key)
        store[key] = row

    for row in left_rows:
        remember(left_by_key, row)
    for row in right_rows:
        remember(right_by_key, row)

    keys = list(dict.fromkeys(section_keys)) if section_keys is not None else order
    sections: dict[str, dict[str, Any]] = {}
    for key in keys:
        left_text = _normalize((left_by_key.get(key) or {}).get("page_content", ""))
        right_text = _normalize((right_by_key.get(key) or {}).get("page_content", ""))
        sides = split_diff_sides(left_text, right_text)
        added, removed = _count_chunks(sides["left"], sides["right"])
        sections[key] = {
            "added": added,
            "removed": removed,
            "left_chunks": sides["left"],
            "right_chunks": sides["right"],
        }
    return sections


def compute_book_diff_cached(
    documents_root: Any,
    file_name: str,
    left_version: str,
    right_version: str,
    section_keys: list[str] | None = None,
) -> dict[str, Any]:
    from pathlib import Path

    root = Path(documents_root)
    corpus = {item.name: item for item in scan_corpus(root)}
    item = corpus.get(file_name)
    if item is None:
        raise FileNotFoundError(f"Unknown book {file_name!r}")
    if left_version not in item.versions or right_version not in item.versions:
        raise FileNotFoundError(
            f"Book {file_name!r} is missing version {left_version!r} or {right_version!r}"
        )

    left_path = item.jsonl_for_version(left_version)
    right_path = item.jsonl_for_version(right_version)
    left_mtime = source_mtime(left_path)
    right_mtime = source_mtime(right_path)
    cache_path = document_diff_cache_path(file_name, left_version, right_version)
    cached = read_json_cache(cache_path)
    cache_valid = bool(
        cached
        and cached.get("file_name") == file_name
        and cached.get("left_version") == left_version
        and cached.get("right_version") == right_version
        and float(cached.get("left_mtime") or 0) == left_mtime
        and float(cached.get("right_mtime") or 0) == right_mtime
        and isinstance(cached.get("sections"), dict)
    )
    cached_sections = dict(cached.get("sections") or {}) if cache_valid else {}
    requested = [str(key).strip() for key in (section_keys or []) if str(key).strip()]
    if not requested:
        if cache_valid and cached is not None:
            return cached
        return {
            "file_name": file_name,
            "left_version": left_version,
            "right_version": right_version,
            "left_mtime": left_mtime,
            "right_mtime": right_mtime,
            "sections": {},
        }

    missing = [key for key in requested if key not in cached_sections]
    if not missing:
        payload = {
            "file_name": file_name,
            "left_version": left_version,
            "right_version": right_version,
            "left_mtime": left_mtime,
            "right_mtime": right_mtime,
            "sections": cached_sections,
        }
        return payload

    left_rows = load_jsonl(left_path, file_name, left_version)
    right_rows = load_jsonl(right_path, file_name, right_version)
    cached_sections.update(compute_section_diffs(left_rows, right_rows, missing))
    payload = {
        "file_name": file_name,
        "left_version": left_version,
        "right_version": right_version,
        "left_mtime": left_mtime,
        "right_mtime": right_mtime,
        "sections": cached_sections,
    }
    write_json_cache(cache_path, payload)
    return payload
