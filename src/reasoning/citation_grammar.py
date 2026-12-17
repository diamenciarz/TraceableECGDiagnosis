"""One report/wiki citation grammar: schemes, beats, and wiki-type map.

A citation is ``(scheme, id, beats, leads)``. Report hrefs serialize it as
``scheme:id?beats=2-8`` (ECG is ``ecg:lead=V3&beats=2-8``). Empty beats mean
the whole window (``all``); the href omits the beats query when the token is
``all``. Tables come from ``fixtures/citation_grammar.json``.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping
from urllib.parse import unquote

from reasoning.shared_fixtures import load_shared_fixture

_FIXTURE = load_shared_fixture("citation_grammar.json")

ALLOWED_SCHEMES = frozenset(_FIXTURE["allowed_schemes"])
EMPTY_BEATS = str(_FIXTURE["empty_beats"])
SIGNAL_SCHEMES = frozenset(_FIXTURE["signal_schemes"])
IDENTITY_REF_SCHEMES = frozenset(_FIXTURE["identity_ref_schemes"])
SCHEME_TO_WIKI_TYPE = {str(key): str(value) for key, value in _FIXTURE["scheme_to_wiki_type"].items()}
WIKI_TYPE_TO_SCHEME = {str(key): str(value) for key, value in _FIXTURE["wiki_type_to_scheme"].items()}

_INT_TOKEN = re.compile(r"^[+-]?\d+$")


def parse_query(raw: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in str(raw or "").split("&"):
        if not part:
            continue
        if "=" in part:
            key, value = part.split("=", 1)
        else:
            key, value = part, ""
        out[unquote(key)] = unquote(value)
    return out


def parse_href(href: str) -> dict[str, Any]:
    raw = str(href or "").strip()
    if ":" not in raw:
        return {"scheme": "", "id": raw, "href": raw, "query": {}}
    scheme, rest = raw.split(":", 1)
    scheme = scheme.strip()
    ident = rest
    query: dict[str, str] = {}
    if scheme == "ecg" and "=" in rest and "?" not in rest:
        ident = ""
        query = parse_query(rest)
    elif "?" in rest:
        ident, query_s = rest.split("?", 1)
        query = parse_query(query_s)
    return {"scheme": scheme, "id": ident, "href": raw, "query": query}


def parse_beats_spec(spec: str) -> tuple[set[int] | None, str | None]:
    """Parse an explicit ordinal list. Empty input is an error, not ``all``."""
    text = str(spec or "").strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1].strip()
    if not text:
        return None, "Empty beats specification"
    ordinals: set[int] = set()
    for chunk in text.split(","):
        part = chunk.strip()
        if not part:
            continue
        if "-" in part:
            bits = [bit.strip() for bit in part.split("-") if bit.strip() != ""]
            if len(bits) != 2:
                return None, f"Invalid beats range {part!r}"
            if not _INT_TOKEN.fullmatch(bits[0]) or not _INT_TOKEN.fullmatch(bits[1]):
                return None, f"Invalid beats range {part!r}"
            start, end = int(bits[0]), int(bits[1])
            if end < start:
                start, end = end, start
            ordinals.update(range(start, end + 1))
            continue
        if not _INT_TOKEN.fullmatch(part):
            return None, f"Invalid beat ordinal {part!r}"
        ordinals.add(int(part))
    return ordinals, None


def compact_ordinals(ordinals: Iterable[int]) -> str:
    """Turn ordinals into ``0-7,9``. Empty input is ``all`` (the whole window)."""
    nums = sorted({int(item) for item in ordinals})
    if not nums:
        return EMPTY_BEATS
    runs: list[tuple[int, int]] = []
    start = prev = nums[0]
    for value in nums[1:]:
        if value == prev + 1:
            prev = value
            continue
        runs.append((start, prev))
        start = prev = value
    runs.append((start, prev))
    parts = [str(lo) if lo == hi else f"{lo}-{hi}" for lo, hi in runs]
    return ",".join(parts)


def parse_beat_spec(spec: Any) -> tuple[str | None, str | None]:
    """Return a canonical beat token, or ``(None, why)``.

    Missing, blank, and ``all`` mean the whole window.
    """
    if spec is None:
        return EMPTY_BEATS, None
    text = str(spec).strip()
    if not text or text.lower() == EMPTY_BEATS:
        return EMPTY_BEATS, None
    ordinals, err = parse_beats_spec(text)
    if err or ordinals is None:
        return None, err or "invalid beat range"
    return compact_ordinals(ordinals), None


def _beats_from_query(query: Mapping[str, str]) -> list[int] | str:
    if "beats" not in query:
        return EMPTY_BEATS
    canonical, err = parse_beat_spec(query.get("beats"))
    if err or canonical is None:
        return EMPTY_BEATS
    if canonical == EMPTY_BEATS:
        return EMPTY_BEATS
    ordinals, parse_err = parse_beats_spec(canonical)
    if parse_err or ordinals is None:
        return EMPTY_BEATS
    return sorted(ordinals)


def _leads_from_query(query: Mapping[str, str]) -> list[str]:
    lead = str(query.get("lead") or "").strip()
    return [lead] if lead else []


def parse_citation(href: str) -> dict[str, Any]:
    """Parse a report href into ``(scheme, id, beats, leads)``."""
    parsed = parse_href(href)
    query = parsed.get("query") or {}
    if not isinstance(query, dict):
        query = {}
    return {
        "scheme": str(parsed.get("scheme") or ""),
        "id": str(parsed.get("id") or ""),
        "beats": _beats_from_query(query),
        "leads": _leads_from_query(query),
    }


def _query_pairs(
    *,
    scheme: str,
    beats_token: str | None,
    leads: list[str],
    extra: Mapping[str, str],
) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    if scheme == "ecg":
        if leads:
            pairs.append(("lead", leads[0]))
        if beats_token:
            pairs.append(("beats", beats_token))
    else:
        if beats_token:
            pairs.append(("beats", beats_token))
        if leads:
            pairs.append(("lead", leads[0]))
    for key in sorted(extra):
        if key in {"beats", "lead"}:
            continue
        value = str(extra[key] or "").strip()
        if value:
            pairs.append((key, value))
    return pairs


def format_citation(
    scheme: str,
    ident: str,
    *,
    beats: str | Iterable[int] = EMPTY_BEATS,
    leads: Iterable[str] | None = None,
    query: Mapping[str, str] | None = None,
) -> str:
    """Serialize a citation the way the agent writes report hrefs."""
    kind = str(scheme or "").strip()
    name = str(ident or "")
    extra = {str(key): str(value) for key, value in (query or {}).items()}
    lead_list = [str(item).strip() for item in (leads or []) if str(item or "").strip()]
    if not lead_list:
        lead_list = _leads_from_query(extra)
    if isinstance(beats, str) or beats is None:
        canonical, err = parse_beat_spec(beats)
        beat_token = None if err or canonical is None or canonical == EMPTY_BEATS else canonical
    else:
        compacted = compact_ordinals(beats)
        beat_token = None if compacted == EMPTY_BEATS else compacted
    pairs = _query_pairs(scheme=kind, beats_token=beat_token, leads=lead_list, extra=extra)
    if kind == "ecg":
        encoded = "&".join(f"{key}={value}" for key, value in pairs)
        return f"ecg:{encoded}" if encoded else "ecg:"
    if not pairs:
        return f"{kind}:{name}"
    encoded = "&".join(f"{key}={value}" for key, value in pairs)
    return f"{kind}:{name}?{encoded}"


def format_href(href_or_parts: str | Mapping[str, Any]) -> str:
    """Re-format a href or a parsed citation through the grammar."""
    if isinstance(href_or_parts, str):
        parsed = parse_href(href_or_parts)
        citation = parse_citation(href_or_parts)
        return format_citation(
            citation["scheme"],
            citation["id"],
            beats=citation["beats"],
            leads=citation["leads"],
            query=parsed.get("query") or {},
        )
    return format_citation(
        str(href_or_parts.get("scheme") or ""),
        str(href_or_parts.get("id") or ""),
        beats=href_or_parts.get("beats", EMPTY_BEATS),
        leads=href_or_parts.get("leads") or (),
        query=href_or_parts.get("query") or {},
    )


def wiki_type_for_scheme(scheme: str) -> str | None:
    key = str(scheme or "").strip().lower()
    if key in SIGNAL_SCHEMES:
        return None
    return SCHEME_TO_WIKI_TYPE.get(key)


def scheme_for_wiki_type(wiki_type: str) -> str | None:
    key = str(wiki_type or "").strip().lower()
    return WIKI_TYPE_TO_SCHEME.get(key)


def wiki_target_for_scheme(scheme: str, ident: str) -> dict[str, str] | None:
    wiki_type = wiki_type_for_scheme(scheme)
    node_id = str(ident or "").strip()
    if not wiki_type or not node_id:
        return None
    return {"type": wiki_type, "id": node_id}


def wiki_target_from_href(href: str) -> dict[str, str] | None:
    parsed = parse_href(href)
    return wiki_target_for_scheme(str(parsed.get("scheme") or ""), str(parsed.get("id") or ""))


def wiki_target_from_ref(target: Mapping[str, Any]) -> dict[str, str]:
    """Normalize a wiki/ref target: report schemes become wiki types."""
    raw_type = str(target.get("type") or "").strip()
    node_id = str(target.get("id") or "").strip()
    mapped = wiki_type_for_scheme(raw_type)
    kind = mapped or raw_type
    out = {"type": kind, "id": node_id}
    label = str(target.get("label") or "").strip()
    if label:
        out["label"] = label
    return out
