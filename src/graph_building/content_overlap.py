"""Show the lead existing nodes that already say the same thing.

Information only: tool replies list exact cut-off matches, then the nearest
nodes by wording. No gate. The list is short, ranked and deterministic: each
reason is capped, wording needs a minimum ``token_set_ratio`` score, and ties
break on ``node_id``. Cut-off matching does not call a model.

Section neighbours reuse ``unused_nodes.build_section_index`` and
``section_structure.related_section_ids`` (STA-194 / STA-204).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from rapidfuzz import fuzz

from graph_building.GraphBuilder import formula_variable_names
from graph_building.formula_cutoffs import expression_cutoffs
from graph_building.section_structure import related_section_ids
from graph_building.sources import coerce_sources, section_identity
from graph_building.unused_nodes import build_section_index

# Standard 12-lead names. Longer tokens first so III wins over II and I.
_LEAD_NAMES = ("aVR", "aVL", "aVF", "III", "II", "V1", "V2", "V3", "V4", "V5", "V6")
_PRECORDIAL = ("V1", "V2", "V3", "V4", "V5", "V6")
_MM_TO_MV = 0.1

_UNIT_RE = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?)\s*(mV|mm|millivolts?|millimet(?:er|re)s?)\b",
    re.IGNORECASE,
)
_BARE_NUMBER_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.])")
_LEAD_IN_ID_RE = re.compile(
    r"(?:^|_)lead_(aVR|aVL|aVF|III|II|V[1-6]|I)(?=$|_)",
    re.IGNORECASE,
)
_LEAD_TOKEN_RE = re.compile(
    r"\b(?:lead\s+)?(aVR|aVL|aVF|III|II|V[1-6])\b",
    re.IGNORECASE,
)
_LEAD_I_RE = re.compile(
    r"(?:leads?\s+I\b|_lead_I\b|(?<![A-Za-z])I(?=\s*(?:,|/|and\b|or\b|-|–|—)))",
    re.IGNORECASE,
)
_RANGE_RE = re.compile(
    r"\b(V[1-6])\s*(?:-|–|—|to)\s*(V[1-6])\b",
    re.IGNORECASE,
)
_SEX_FEMALE_RE = re.compile(r"\b(women|woman|female|females)\b", re.IGNORECASE)
_SEX_F_CODE_RE = re.compile(r"sex\s*==\s*['\"]F['\"]", re.IGNORECASE)
_SEX_M_CODE_RE = re.compile(r"sex\s*==\s*['\"]M['\"]", re.IGNORECASE)
_AGE_RE = re.compile(
    r"(?:(?:age\s*)?(>=|<=|>|<|≥|≤)\s*(\d+(?:\.\d+)?)"
    r"|(?:over|older than|at least)\s+(\d+(?:\.\d+)?)"
    r"|(?:under|younger than|below)\s+(\d+(?:\.\d+)?)"
    r"|(\d+(?:\.\d+)?)\s*(?:years?\s+)?(?:or older|and older|and over))",
    re.IGNORECASE,
)
_AGE_IN_ID_RE = re.compile(r"(?:under|below)_?(\d+)|(\d+)_?(?:or_older|and_older|_plus)", re.IGNORECASE)

REASON_EXACT = "exact_cutoff"
REASON_INPUTS = "same_inputs"
REASON_SECTION = "related_section"
REASON_WORDING = "wording"

MERGE_FIRST_PREFIX = "add these sources to node "

# Replay of run_20261130_235430 (Graph.v000293, 172 nodes, 56 findings):
# token_set_ratio ranks the merged-into node first for all six recorded
# merges, with scores 60.1 to 84.8. The best non-duplicate for those six
# scores at most 56.3, and the 50 turn-69 findings (no merges recorded) have
# no node at 60 or above. 58 sits between the two groups.
WORDING_MIN_SCORE = 58.0
# Per-reason cap, measured uncapped on the replay (56 findings): same_inputs
# reaches 65 nodes and exceeds 5 for 14 findings, exact_cutoff reaches 7 and
# exceeds 5 for 3, wording reaches 1, related_section never occurs. The cap
# keeps each reason short; MAX_CANDIDATES bounds the sum.
MAX_PER_REASON = 5
# Hard ceiling on the list the lead sees per finding or written node.
MAX_CANDIDATES = 10


@dataclass(frozen=True)
class ExtractedCutoffs:
    millivolts: frozenset[float]
    raw_numbers: frozenset[float]
    leads: frozenset[str]
    sexes: frozenset[str]
    ages: frozenset[tuple[str, float]]


@dataclass(frozen=True)
class OverlapCandidate:
    node_id: str
    node_type: str
    formula: str
    text: str
    sources: tuple[str, ...]
    reason: str
    wording_score: float = 0.0


@dataclass(frozen=True)
class OverlapReport:
    candidates: tuple[OverlapCandidate, ...]
    merge_first: str
    exact: tuple[OverlapCandidate, ...]
    wording: tuple[OverlapCandidate, ...]


def extract_cutoffs(text: str) -> ExtractedCutoffs:
    """Numbers with units, leads, and sex or age groups. No model call."""
    body = str(text or "")
    millivolts: set[float] = set()
    raw_numbers: set[float] = set()
    unit_spans: list[tuple[int, int]] = []
    for match in _UNIT_RE.finditer(body):
        value = _canon(float(match.group(1)))
        unit = match.group(2).lower()
        raw_numbers.add(value)
        millivolts.add(_to_millivolts(value, unit))
        unit_spans.append(match.span())
    ages = _ages_from_text(body)
    age_values = {value for _op, value in ages}
    used = _covered_spans(unit_spans)
    used.extend(_age_number_spans(body))
    for match in _BARE_NUMBER_RE.finditer(body):
        if _span_used(match.start(), match.end(), used):
            continue
        value = _canon(float(match.group(1)))
        if value in age_values:
            continue
        raw_numbers.add(value)
        millivolts.add(_to_millivolts(value, "mm"))
    return ExtractedCutoffs(
        millivolts=frozenset(millivolts),
        raw_numbers=frozenset(raw_numbers),
        leads=frozenset(extract_leads(body)),
        sexes=frozenset(_sexes_from_text(body)),
        ages=frozenset(ages),
    )


def extract_leads(text: str) -> set[str]:
    body = str(text or "")
    found: set[str] = set()
    for start, end in _RANGE_RE.findall(body):
        found.update(_precordial_span(start, end))
    for match in _LEAD_IN_ID_RE.finditer(body):
        found.add(_norm_lead(match.group(1)))
    for match in _LEAD_TOKEN_RE.finditer(body):
        found.add(_norm_lead(match.group(1)))
    if _LEAD_I_RE.search(body):
        found.add("I")
    found.discard("")
    return found


def cutoffs_from_node(node_id: str, data: dict[str, Any] | None) -> ExtractedCutoffs:
    data = data if isinstance(data, dict) else {}
    blob = _node_blob(node_id, data)
    extracted = extract_cutoffs(blob)
    formula = str(data.get("formula") or "")
    millivolts = set(extracted.millivolts)
    raw_numbers = set(extracted.raw_numbers)
    ages = set(extracted.ages)
    for feature, op, value in expression_cutoffs(formula):
        number = _canon(value)
        raw_numbers.add(number)
        millivolts.add(_to_millivolts(number, "mm"))
        if "age" in str(feature).lower():
            ages.add((_norm_age_op(op), number))
    return ExtractedCutoffs(
        millivolts=frozenset(millivolts),
        raw_numbers=frozenset(raw_numbers),
        leads=frozenset(extract_leads(blob)),
        sexes=frozenset(_sexes_from_text(blob)),
        ages=frozenset(ages),
    )


def exact_cutoff_match(finding: ExtractedCutoffs, node: ExtractedCutoffs) -> bool:
    """Same numbers with units and same leads. Finding values must be covered."""
    if not finding.raw_numbers and not finding.millivolts:
        return False
    if not _numbers_covered(finding, node):
        return False
    if finding.leads and not finding.leads <= node.leads:
        return False
    return True


def overlap_for_text(
    graph: Any,
    text: str,
    *,
    section_id: str = "",
    lookup: Any = None,
    exclude: Iterable[str] = (),
    section_index: dict | None = None,
) -> OverlapReport:
    """Exact cut-off matches first, then nearest nodes by wording.

    Also includes nodes that read the same inputs or leads, and nodes from a
    structurally related section. Every reason is capped at ``MAX_PER_REASON``,
    wording needs ``WORDING_MIN_SCORE``, and the whole list holds at most
    ``MAX_CANDIDATES``. Order is score descending, then ``node_id``.
    """
    g = _nx_graph(graph)
    query = str(text or "").strip()
    if g is None or not query:
        return OverlapReport(candidates=(), merge_first="", exact=(), wording=())
    finding = extract_cutoffs(query)
    skip = {str(name) for name in exclude if str(name).strip()}
    index = section_index
    if index is None and (lookup is not None or section_id):
        index = build_section_index(lookup)
    related = related_section_ids(section_id, index) if section_id and index else set()
    by_reason: dict[str, list[OverlapCandidate]] = {
        REASON_EXACT: [],
        REASON_INPUTS: [],
        REASON_SECTION: [],
        REASON_WORDING: [],
    }
    for node_id, data in g.nodes(data=True):
        name = str(node_id)
        if name in skip or not isinstance(data, dict):
            continue
        node_cut = cutoffs_from_node(name, data)
        content = _node_blob(name, data)
        score = wording_score(query, content)
        reason = ""
        if exact_cutoff_match(finding, node_cut):
            reason = REASON_EXACT
        elif _same_inputs(query, finding, name, data, node_cut):
            reason = REASON_INPUTS
        elif related and _node_in_sections(data, related):
            reason = REASON_SECTION
        elif score >= WORDING_MIN_SCORE:
            reason = REASON_WORDING
        if reason:
            by_reason[reason].append(_candidate(name, data, reason, score))
    wording = _ranked(by_reason[REASON_WORDING])[:MAX_PER_REASON]
    # The top wording match is what ranks a true duplicate first, so it keeps
    # a slot even when the other reasons already fill the list.
    room = MAX_CANDIDATES - min(len(wording), 1)
    chosen: list[OverlapCandidate] = []
    for reason in (REASON_EXACT, REASON_INPUTS, REASON_SECTION):
        chosen.extend(_ranked(by_reason[reason])[:MAX_PER_REASON])
    chosen = chosen[:room]
    chosen.extend(wording)
    ordered = tuple(chosen[:MAX_CANDIDATES])
    exact_sorted = tuple(row for row in ordered if row.reason == REASON_EXACT)
    rest_sorted = tuple(row for row in ordered if row.reason != REASON_EXACT)
    merge_first = ""
    covering = exact_sorted or tuple(
        row for row in rest_sorted if row.reason in {REASON_INPUTS, REASON_SECTION}
    )
    if covering:
        merge_first = merge_first_line(covering[0].node_id)
    return OverlapReport(
        candidates=ordered,
        merge_first=merge_first,
        exact=exact_sorted,
        wording=rest_sorted,
    )


def wording_score(query: str, content: str) -> float:
    """``token_set_ratio``: ranks a true duplicate first; WRatio ties at 85.5."""
    return float(fuzz.token_set_ratio(query, content)) if content else 0.0


def _ranked(rows: Iterable[OverlapCandidate]) -> list[OverlapCandidate]:
    return sorted(rows, key=lambda row: (-row.wording_score, row.node_id))


def merge_first_line(node_id: str) -> str:
    return f"{MERGE_FIRST_PREFIX}{node_id}"


def format_overlap_block(report: OverlapReport) -> str:
    if not report.candidates:
        return ""
    lines: list[str] = []
    if report.merge_first:
        lines.append(report.merge_first)
    if report.exact:
        lines.append("Exact cut-off matches:")
        lines.extend(format_candidate_line(row) for row in report.exact)
    if report.wording:
        lines.append("Nearest by wording:")
        lines.extend(format_candidate_line(row) for row in report.wording)
    return "\n".join(lines)


def format_candidate_line(row: OverlapCandidate) -> str:
    """Id, type and reason. ``get_node_details`` serves the rest."""
    return f"{row.node_id} ({row.node_type or 'node'}) | {row.reason}"


def candidate_payload(row: OverlapCandidate) -> dict[str, Any]:
    return {"node_id": row.node_id, "type": row.node_type, "reason": row.reason}


def judge_payload(row: OverlapCandidate) -> dict[str, Any]:
    """The judge cannot call tools, so it also gets the node's own content."""
    return {
        **candidate_payload(row),
        "formula": row.formula,
        "text": row.text,
        "sources": list(row.sources),
    }


def overlap_payload(
    graph: Any,
    text: str,
    *,
    section_id: str = "",
    lookup: Any = None,
    exclude: Iterable[str] = (),
) -> dict[str, Any]:
    report = overlap_for_text(
        graph,
        text,
        section_id=section_id,
        lookup=lookup,
        exclude=exclude,
    )
    payload: dict[str, Any] = {}
    if not report.candidates:
        return payload
    payload["existing_nodes"] = [candidate_payload(row) for row in report.candidates]
    payload["judge_nodes"] = [judge_payload(row) for row in report.candidates]
    if report.merge_first:
        payload["merge_first"] = report.merge_first
    return payload


def is_clinician_entered_input(item: dict[str, Any] | None) -> bool:
    raw = item.get("raw") if isinstance(item, dict) and isinstance(item.get("raw"), dict) else item
    if not isinstance(raw, dict):
        return False
    if str(raw.get("type") or "").strip() != "Patient":
        return False
    if str(raw.get("action") or "add").strip() != "add":
        return False
    return not str(raw.get("formula") or "").strip()


def computed_candidates_for_input(
    graph: Any,
    item: dict[str, Any],
    *,
    exclude: Iterable[str] = (),
) -> list[OverlapCandidate]:
    """Computed ECG/Patient/Rule nodes that might already supply a clinician leaf."""
    g = _nx_graph(graph)
    if g is None:
        return []
    raw = item.get("raw") if isinstance(item.get("raw"), dict) else item
    node_id = str(item.get("node_name") or raw.get("node_id") or "").strip()
    query = " ".join(
        part
        for part in (
            node_id,
            str(raw.get("Name") or ""),
            str(raw.get("subject_key") or ""),
            str(raw.get("description") or ""),
        )
        if str(part or "").strip()
    )
    if not query:
        return []
    skip = {str(name) for name in exclude if str(name).strip()}
    if node_id:
        skip.add(node_id)
    finding = extract_cutoffs(query)
    rows: list[OverlapCandidate] = []
    nearest: list[OverlapCandidate] = []
    best = -1.0
    for name, data in g.nodes(data=True):
        if str(name) in skip or not isinstance(data, dict):
            continue
        formula = str(data.get("formula") or "").strip()
        if not formula:
            continue
        kind = str(data.get("type") or "")
        if kind not in {"ECG", "Patient", "Rule"}:
            continue
        content = _node_blob(str(name), data)
        score = float(fuzz.WRatio(query, content)) if content else 0.0
        node_cut = cutoffs_from_node(str(name), data)
        shared = _same_inputs(query, finding, str(name), data, node_cut)
        display = str(data.get("Name") or "").strip()
        mentioned = str(name) in query or (display and display in query)
        candidate = _candidate(str(name), data, REASON_INPUTS if shared else REASON_WORDING, score)
        if shared or mentioned:
            rows.append(candidate)
        nearest.append(candidate)
        if score > best:
            best = score
    if best >= 0:
        for row in nearest:
            if row.wording_score != best:
                continue
            if any(existing.node_id == row.node_id for existing in rows):
                continue
            rows.append(
                OverlapCandidate(
                    node_id=row.node_id,
                    node_type=row.node_type,
                    formula=row.formula,
                    text=row.text,
                    sources=row.sources,
                    reason=REASON_WORDING,
                    wording_score=row.wording_score,
                )
            )
    rows.sort(key=lambda row: (0 if row.reason == REASON_INPUTS else 1, -row.wording_score, row.node_id))
    return rows


def format_clinician_input_block(item: dict[str, Any], rows: Sequence[OverlapCandidate]) -> str:
    if not rows:
        return ""
    raw = item.get("raw") if isinstance(item.get("raw"), dict) else item
    key = str(raw.get("subject_key") or item.get("node_name") or raw.get("node_id") or "this input")
    lines = [f"Computed nodes that may already supply {key}:"]
    lines.extend(format_candidate_line(row) for row in rows)
    return "\n".join(lines)


def overlap_lines_for_written(graph: Any, written: Sequence[dict[str, Any]]) -> list[str]:
    """Merge-first and clinician-input lines after a successful write. Not a gate."""
    g = _nx_graph(graph)
    if g is None:
        return []
    lines: list[str] = []
    seen: set[str] = set()
    lookup = getattr(graph, "_section_record_lookup", None)
    for item in written:
        if str(item.get("action") or "") != "add":
            continue
        name = str(item.get("node_name") or "").strip()
        raw = item.get("raw") if isinstance(item.get("raw"), dict) else {}
        query = " ".join(
            part
            for part in (
                str(raw.get("formula") or ""),
                str(raw.get("text") or ""),
                str(raw.get("description") or ""),
                str(raw.get("Name") or ""),
                name,
            )
            if str(part or "").strip()
        )
        section_id = ""
        for source in coerce_sources(raw.get("sources") or item.get("sources")):
            section_id = section_identity(source) or str(source).strip()
            if section_id:
                break
        report = overlap_for_text(
            g,
            query,
            section_id=section_id,
            lookup=lookup,
            exclude={name},
        )
        block = format_overlap_block(report)
        if block and block not in seen:
            seen.add(block)
            lines.append(block)
        if is_clinician_entered_input(item):
            computed = computed_candidates_for_input(g, item, exclude={name})
            extra = format_clinician_input_block(item, computed)
            if extra and extra not in seen:
                seen.add(extra)
                lines.append(extra)
    return lines


def _nx_graph(graph: Any) -> Any | None:
    if graph is None:
        return None
    g = getattr(graph, "G", graph)
    if g is None or not hasattr(g, "nodes"):
        return None
    return g


def _canon(value: float) -> float:
    return round(float(value), 8)


def _to_millivolts(value: float, unit: str) -> float:
    token = str(unit or "").strip().lower()
    if token in {"mm", "millimeter", "millimeters", "millimetre", "millimetres"}:
        return _canon(value * _MM_TO_MV)
    return _canon(value)


def _norm_lead(token: str) -> str:
    text = str(token or "").strip()
    if not text:
        return ""
    folded = text.casefold()
    mapping = {
        "avr": "aVR",
        "avl": "aVL",
        "avf": "aVF",
        "iii": "III",
        "ii": "II",
        "i": "I",
    }
    if folded in mapping:
        return mapping[folded]
    if re.fullmatch(r"v[1-6]", folded):
        return folded.upper()
    return text


def _precordial_span(start: str, end: str) -> set[str]:
    left = _norm_lead(start)
    right = _norm_lead(end)
    if left not in _PRECORDIAL or right not in _PRECORDIAL:
        return {item for item in (left, right) if item}
    lo = _PRECORDIAL.index(left)
    hi = _PRECORDIAL.index(right)
    if lo > hi:
        lo, hi = hi, lo
    return set(_PRECORDIAL[lo : hi + 1])


def _sexes_from_text(text: str) -> set[str]:
    body = str(text or "")
    found: set[str] = set()
    lowered = body.lower()
    if _SEX_FEMALE_RE.search(body) or _SEX_F_CODE_RE.search(body) or "female" in lowered:
        found.add("F")
    if _SEX_M_CODE_RE.search(body) or re.search(r"(?<!fe)\bmales?\b|\bmen\b|\bman\b", lowered):
        found.add("M")
    return found


def _norm_age_op(op: str) -> str:
    token = str(op or "").strip()
    return {"≥": ">=", "≤": "<="}.get(token, token)


def _ages_from_text(text: str) -> set[tuple[str, float]]:
    found: set[tuple[str, float]] = set()
    for match in _AGE_RE.finditer(str(text or "")):
        if match.group(1) and match.group(2):
            found.add((_norm_age_op(match.group(1)), _canon(float(match.group(2)))))
        elif match.group(3):
            found.add((">", _canon(float(match.group(3)))))
        elif match.group(4):
            found.add(("<", _canon(float(match.group(4)))))
        elif match.group(5):
            found.add((">=", _canon(float(match.group(5)))))
    for match in _AGE_IN_ID_RE.finditer(str(text or "")):
        if match.group(1):
            found.add(("<", _canon(float(match.group(1)))))
        elif match.group(2):
            found.add((">=", _canon(float(match.group(2)))))
    return found


def _age_number_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for match in _AGE_RE.finditer(str(text or "")):
        spans.append(match.span())
    return spans


def _covered_spans(spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    return [tuple(span) for span in spans]


def _span_used(start: int, end: int, used: Sequence[tuple[int, int]]) -> bool:
    for lo, hi in used:
        if start >= lo and end <= hi:
            return True
    return False


def _numbers_covered(finding: ExtractedCutoffs, node: ExtractedCutoffs) -> bool:
    if finding.millivolts and finding.millivolts <= node.millivolts:
        return True
    if finding.raw_numbers and finding.raw_numbers <= node.raw_numbers:
        return True
    return False


def _node_blob(node_id: str, data: dict[str, Any]) -> str:
    parts = [
        str(node_id),
        str(data.get("Name") or ""),
        str(data.get("type") or ""),
        str(data.get("formula") or ""),
        str(data.get("text") or ""),
        str(data.get("description") or ""),
    ]
    return " ".join(part.strip() for part in parts if part and str(part).strip())


def _candidate(node_id: str, data: dict[str, Any], reason: str, score: float) -> OverlapCandidate:
    return OverlapCandidate(
        node_id=str(node_id),
        node_type=str(data.get("type") or ""),
        formula=str(data.get("formula") or "").strip(),
        text=str(data.get("text") or "").strip(),
        sources=tuple(coerce_sources(data.get("sources"))),
        reason=reason,
        wording_score=float(score),
    )


def _same_inputs(
    query: str,
    finding: ExtractedCutoffs,
    node_id: str,
    data: dict[str, Any],
    node_cut: ExtractedCutoffs,
) -> bool:
    if finding.leads and finding.leads & node_cut.leads:
        return True
    formula = str(data.get("formula") or "").strip()
    names: set[str] = set()
    if formula:
        try:
            names.update(str(var) for var in formula_variable_names(formula))
        except ValueError:
            pass
    if node_id and node_id in query:
        return True
    for name in names:
        if len(str(name)) >= 3 and str(name) in query:
            return True
    return False


def _node_in_sections(data: dict[str, Any], related: set[str]) -> bool:
    for source in coerce_sources(data.get("sources")):
        ident = section_identity(source) or str(source).strip()
        if ident in related or str(source).strip() in related:
            return True
    return False
