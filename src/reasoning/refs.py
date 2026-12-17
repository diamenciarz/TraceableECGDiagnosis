"""Evidence reference strings for ``decide``, ``write_report``, and widget embeds.

Every read tool returns ids in this form. One vocabulary; 039c failed when
``inspect_missing`` handed back bare field names the write path rejected.

Canonical form::

    rule:<id>@<beats>
    feature:<name>@<beats>:<leads>
    quote:<quote_id>
    patient:<field>
    doc:<name>
    note:<note_id>
    node:<diagnosis_id>

``beats`` is ``all``, a single ordinal (``3``), a closed range (``2-8``), or a
comma list of those (``0,2-4``). ``leads`` is a comma list of lead names
(``V1,V2``). Feature refs omit ``:<leads>`` when the measurement has no lead.

Diagnosis ids used by ``decide`` are the graph node id. Report hrefs use
``node:<id>``; ``write_report`` markdown also links them as ``[[Id]]``
(see ``diagnosis_link``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from reasoning.report_model import STANDARD_LEADS
from reasoning.citation_grammar import (
    EMPTY_BEATS,
    IDENTITY_REF_SCHEMES,
    compact_ordinals,
    parse_beat_spec,
    parse_beats_spec,
)

SCHEME_RULE = "rule"
SCHEME_FEATURE = "feature"
SCHEME_QUOTE = "quote"
SCHEME_PATIENT = "patient"
SCHEME_DOC = "doc"
SCHEME_NOTE = "note"
SCHEME_NODE = "node"

REF_SCHEMES = (
    SCHEME_RULE,
    SCHEME_FEATURE,
    SCHEME_QUOTE,
    SCHEME_PATIENT,
    SCHEME_DOC,
    SCHEME_NOTE,
    SCHEME_NODE,
)

BEATS_ALL = EMPTY_BEATS

_LEAD_BY_LOWER = {item.lower(): item for item in STANDARD_LEADS}


@dataclass(frozen=True)
class Ref:
    """One parsed evidence ref. ``str(ref)`` is the canonical form."""

    scheme: str
    id: str
    beats: str | None = None
    leads: tuple[str, ...] = ()

    def __str__(self) -> str:
        return format_ref(self.scheme, self.id, beats=self.beats, leads=self.leads)


def diagnosis_link(diagnosis_id: str) -> str:
    """``[[Right_Bundle_Branch_Block]]`` — the write_report / embed diagnosis form."""
    return f"[[{str(diagnosis_id).strip()}]]"


def canonicalize_lead(lead: str) -> str:
    text = str(lead or "").strip()
    return _LEAD_BY_LOWER.get(text.lower(), text)


def expand_beat_spec(
    spec: Any,
    window: Iterable[int],
) -> tuple[list[int] | None, str | None]:
    """Resolve a beat spec against a window of ordinals."""
    window_list = [int(item) for item in window]
    window_set = set(window_list)
    canonical, err = parse_beat_spec(spec)
    if err or canonical is None:
        return None, err
    if canonical == BEATS_ALL:
        return list(window_list), None
    ordinals, parse_err = parse_beats_spec(canonical)
    if parse_err or ordinals is None:
        return None, parse_err
    ordered = sorted(ordinals)
    bad = [item for item in ordered if item not in window_set]
    if bad:
        allowed = compact_ordinals(window_list) if window_list else "(none)"
        return None, f"beat {bad[0]} is outside the window"
    return ordered, None


def format_ref(
    scheme: str,
    identifier: str,
    *,
    beats: str | Iterable[int] | None = None,
    leads: Iterable[str] | None = None,
) -> str:
    """Build one canonical ref. Unknown schemes still format; parsing rejects them."""
    kind = str(scheme or "").strip()
    name = str(identifier or "").strip()
    if kind in IDENTITY_REF_SCHEMES:
        return f"{kind}:{name}"
    beat_text: str
    if beats is None or beats == BEATS_ALL:
        beat_text = BEATS_ALL
    elif isinstance(beats, str):
        canonical, err = parse_beat_spec(beats)
        beat_text = canonical if canonical and not err else str(beats).strip() or BEATS_ALL
    else:
        beat_text = compact_ordinals(beats)
    if kind == SCHEME_RULE:
        return f"{kind}:{name}@{beat_text}"
    lead_list = tuple(
        canonicalize_lead(item)
        for item in (leads or ())
        if str(item or "").strip()
    )
    if lead_list:
        return f"{kind}:{name}@{beat_text}:{','.join(lead_list)}"
    return f"{kind}:{name}@{beat_text}"


def parse_ref(text: Any) -> Ref | None:
    """Parse a canonical ref. Returns ``None`` when the grammar does not match."""
    raw = str(text or "").strip()
    if ":" not in raw:
        return None
    kind, rest = raw.split(":", 1)
    kind = kind.strip()
    rest = rest.strip()
    if kind not in REF_SCHEMES or not rest:
        return None
    if kind in IDENTITY_REF_SCHEMES:
        if any(sep in rest for sep in ("@",)) and kind != SCHEME_QUOTE:
            # identity ids are the rest of the string; @ is not a beat separator.
            pass
        return Ref(scheme=kind, id=rest)
    name = rest
    beat_text = BEATS_ALL
    lead_list: tuple[str, ...] = ()
    if "@" in rest:
        name, after = rest.split("@", 1)
        name = name.strip()
        if ":" in after:
            beat_part, lead_part = after.split(":", 1)
            beat_text = beat_part.strip() or BEATS_ALL
            lead_list = tuple(
                canonicalize_lead(item)
                for item in lead_part.split(",")
                if item.strip()
            )
        else:
            beat_text = after.strip() or BEATS_ALL
    if not name:
        return None
    canonical, err = parse_beat_spec(beat_text)
    if err or canonical is None:
        return None
    if kind == SCHEME_RULE:
        return Ref(scheme=kind, id=name, beats=canonical)
    return Ref(scheme=kind, id=name, beats=canonical, leads=lead_list)


def is_well_formed_ref(text: Any) -> bool:
    """True when ``text`` matches the grammar ``decide`` / embeds accept."""
    return parse_ref(text) is not None
