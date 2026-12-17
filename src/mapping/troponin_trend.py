"""Deterministic, negation-safe troponin rise/fall post-pass (STA-495).

Runs inside ``build_mapping_artifact``. It sets ``troponin_rising_or_falling``
to ``true`` only for an asserted rise or fall, or a later sample stated as
higher or lower than an earlier one. It never submits ``false``: pending,
negated, flat, stable, not-measured text, a single value above the 99th
percentile, and a document with no troponin text all leave the field unknown.
The value is written through the same checks as ``submit_value``: the quote
must be verbatim in a document and the value must coerce for the node.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from kb.procedure_findings import procedure_finding_rejection
from mapping.merge import STATUS_CLEAR
from mapping.quotes import resolve_quotes
from symptom_detection.patient_values import UNAVAILABLE, coerce_patient_value

NODE = "troponin_rising_or_falling"
SOURCE = "deterministic_troponin_trend"

_TROPONIN = re.compile(r"\b(?:hs-?\s?c?tn[it]?|c?tn[it]|trop(?:onin)?s?)\b", re.I)
_SEGMENT_SPLIT = re.compile(r"(?<=[.;!?])\s+|\n+")
# A negated, pending, flat or unmeasured sentence is skipped whole.
_BLOCK = re.compile(
    r"\b(?:pending|awaited|awaiting|negative|flat|stable|unchanged|"
    r"not\s+(?:yet\s+)?(?:measured|done|drawn|taken|available|checked|sent|performed|repeated)|"
    r"no\s+(?:\w+\s+){0,2}?(?:rise|rising|fall|falling|change|increase|decrease|delta|dynamic\w*|trend)|"
    r"without\s+(?:\w+\s+){0,2}?(?:rise|rising|fall|falling|change|increase|decrease|delta)|"
    r"neither|never|denies|ruled\s+out|not\s+(?:rising|falling|increasing|decreasing))\b",
    re.I,
)
# "rise above the 99th percentile" states a level, not a pattern.
_LEVEL_ONLY = re.compile(
    r"\b(?:rise|rising|rose|risen|elevat\w+|increase[ds]?)\s+(?:to\s+)?(?:above|over|beyond|exceeding)\s+"
    r"(?:the\s+)?(?:99th|upper|url|reference|normal)\b[^.;\n]*",
    re.I,
)
_TREND = re.compile(
    r"\b(?:rising|rise|rose|risen|falling|fall|fell|fallen|dynamic|"
    r"(?:increas|decreas)(?:ing|ed))\b",
    re.I,
)
_LATER_HIGHER = re.compile(
    r"\b(?:later|subsequent|repeat|follow-?\s?up|second|serial|next|then)\b[^.;\n]{0,80}?"
    r"\b(?:higher|lower|greater|increased|decreased)\b",
    re.I,
)
_HIGHER_THAN_EARLIER = re.compile(
    r"\b(?:higher|lower|greater)\s+than\s+(?:the\s+)?(?:earlier|first|initial|previous|prior|baseline|admission)\b",
    re.I,
)


def asserts_trend(segment: str) -> bool:
    """True for one sentence that asserts a troponin rise/fall and is not negated."""
    if not _TROPONIN.search(segment):
        return False
    if _BLOCK.search(segment):
        return False
    cleaned = _LEVEL_ONLY.sub(" ", segment)
    return bool(
        _TREND.search(cleaned) or _LATER_HIGHER.search(cleaned) or _HIGHER_THAN_EARLIER.search(cleaned)
    )


def _segments(text: str) -> list[str]:
    return [part.strip() for part in _SEGMENT_SPLIT.split(text or "") if part and part.strip()]


def apply_troponin_trend(
    assignments: Sequence[dict[str, Any]],
    *,
    documents: Sequence[Mapping[str, Any]],
    nodes: Sequence[Mapping[str, Any]],
) -> bool:
    """Set the rise/fall assignment in place when a document asserts it. Never sets false."""
    node = next(
        (n for n in nodes if str(n.get("subject_key") or n.get("node_name") or "") == NODE),
        None,
    )
    row = next(
        (r for r in assignments if isinstance(r, dict) and str(r.get("subject_key") or r.get("node_name") or "") == NODE),
        None,
    )
    if node is None or row is None or row.get("value") is not None or row.get("status") == "conflict":
        return False
    if row.get("candidates"):
        return False
    docs = [dict(d) for d in documents]
    for doc in docs:
        for segment in _segments(str(doc.get("text") or "")):
            if not asserts_trend(segment):
                continue
            coerced = coerce_patient_value(True, node.get("datatype"), node_id=NODE)
            if coerced is UNAVAILABLE:
                return False
            quotes, spans, error = resolve_quotes([segment], docs)
            if error or not quotes:
                continue
            if procedure_finding_rejection(node, quotes):
                continue
            row.update(
                {
                    "value": coerced,
                    "status": STATUS_CLEAR,
                    "polarity": "asserted",
                    "quotes": quotes,
                    "spans": spans,
                    "source": SOURCE,
                }
            )
            return True
    return False
