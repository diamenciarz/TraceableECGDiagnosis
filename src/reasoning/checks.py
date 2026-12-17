"""Code-only report checks (STA-119 / R8, STA-134).

Embeds, refs, links, and literal numbers left in model-owned sentences: a
typed number must match a stored measurement or rule value, otherwise the
error names the ``{{value}}`` embed to use.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import networkx as nx

from reasoning.report_model import STANDARD_LEADS, parse_href
from reasoning.citation_grammar import (
    ALLOWED_SCHEMES,
    SIGNAL_SCHEMES,
    compact_ordinals,
    wiki_target_for_scheme,
)
from graph_building.run_state import thaw
from reasoning.case_reads import candidate_ids, case_reads, feature_ids, split_feature_id
from reasoning.embed_grammar import (
    VALUE_EMBED,
    VALUE_EXAMPLE,
    feature_stems,
    find_embeds,
    scan_markdown_refs,
    unparsed_embed_spans,
    validate_embed,
    value_embed_token,
)
from reasoning.errors import tool_error
from reasoning.value_tokens import is_number, render_value_attrs
from reasoning.preclose import STATUS_ABSENT, STATUS_OPEN, STATUS_PRESENT
from reasoning.refs import canonicalize_lead, diagnosis_link
from reasoning.report_measurements import feature_display_value
from reasoning.report_wiki import wiki_target_resolvable
from reasoning.resolve import resolve_ref
from reasoning.freeze import report_case_ledger
from reasoning.run_state import (
    CHECKS_STORE,
    EVIDENCE_ITEMS_KEY,
    EVIDENCE_STORE,
    LEDGER_ROWS_KEY,
    REPORT_STORE,
    ReasoningRunState,
)

IDENTICAL_FAILURE_LIMIT = 3
WRITE_CHECKS_TOOL = "write_report"
SUBMIT_CHECKS_TOOL = "submit_report"
INTERPRETATION_CHECKS_TOOL = "write_interpretation"

CHECK_REFS = "refs"
CHECK_EMBEDS = "embeds"
CHECK_LINKS = "links"
CHECK_PRESENT_NAMED = "present_named"
CHECK_OPEN_ROWS = "open_rows"
CHECK_CONCLUSION_PRESENT = "conclusion_present"
CHECK_EVIDENCE = "evidence"
CHECK_VALUES = "value"
CHECK_STANDARD_STATEMENT = "standard_statement"
CHECK_VALUE_UNIT = "value_unit"

# Closed classification of every CHECK_* constant (STA-474). Structural checks are
# never downgraded to a warning; a repeated structural submit ends in the fallback
# report. Stylistic checks keep the 3-identical-failures downgrade. CHECK_VALUES is
# stylistic only because STA-475 removes its false positives. R5 adds the
# unit-after-token error (D11) to the structural set.
STRUCTURAL_CHECKS = frozenset(
    {
        CHECK_REFS,
        CHECK_EMBEDS,
        CHECK_LINKS,
        CHECK_OPEN_ROWS,
        CHECK_EVIDENCE,
        CHECK_PRESENT_NAMED,
        CHECK_CONCLUSION_PRESENT,
        CHECK_VALUE_UNIT,
    }
)
STYLISTIC_CHECKS = frozenset({CHECK_VALUES, CHECK_STANDARD_STATEMENT})

_NUMBER_RE = re.compile(r"(?<![A-Za-z_])[-+]?\d+(?:\.\d+)?")
# D7a: ordinals joined by ",", "-", an en or em dash, "to", "through" or "and".
_BEAT_JOIN = r"\s*(?:,|-|\u2013|\u2014|&|\bto\b|\bthrough\b|\band\b)\s*"
_BEAT_PHRASE_RE = re.compile(
    rf"(?:\bon\s+)?\bbeats?\b\s*[=:]?\s*\d+(?:{_BEAT_JOIN}\d+)*",
    re.I,
)
_BEAT_RANGE_RE = re.compile(rf"(\d+)\s*(?:-|\u2013|\u2014|\bto\b|\bthrough\b)\s*(\d+)", re.I)
_WORD_OR_NUMBER_RE = re.compile(r"[A-Za-z]+|\d+(?:\.\d+)?")
_MARKDOWN_LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)]+)\)")
_DOCUMENT_ID_RE = re.compile(r"\bdoc-[0-9a-f]{20}(?:-\d+)?\b")
_ALLOWED_LINK_SCHEMES = ALLOWED_SCHEMES
_GENERIC_STEM_WORDS = frozenset({"interval", "duration", "lead", "value", "rate"})


@dataclass(frozen=True)
class CheckIssue:
    """One structural problem. ``error`` is the recoverable ``Error: ...`` string."""

    check: str
    error: str
    field: str = ""
    hint: bool = False
    subject: str = ""

    @property
    def structural(self) -> bool:
        return self.check in STRUCTURAL_CHECKS


WRITE_NOT_SAVED = (
    "The report is not saved until write_report passes. "
    "Fix these errors next and call write_report again."
)


@dataclass
class CheckOutcome:
    """Blocking errors after 3-strike downgrade, plus Progress warnings."""

    errors: list[CheckIssue] = field(default_factory=list)
    warnings: list[dict[str, Any]] = field(default_factory=list)
    fallback: bool = False

    @property
    def blocking(self) -> str | None:
        if not self.errors:
            return None
        return self.errors[0].error

    def unsaved_write_error(self) -> str | None:
        """All blocking write_report errors, plus that the draft was not stored."""
        if not self.errors:
            return None
        return "\n".join(
            [WRITE_NOT_SAVED, *(issue.error for issue in self.errors)]
        )


def _ledger_rows(ledger: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    payload = ledger if isinstance(ledger, Mapping) else {}
    rows = payload.get(LEDGER_ROWS_KEY) if isinstance(payload.get(LEDGER_ROWS_KEY), dict) else {}
    if not rows and isinstance(payload.get("rows"), dict):
        rows = payload.get("rows") or {}
    return {str(key): dict(value) for key, value in rows.items() if isinstance(value, dict)}


def _evidence_items(evidence: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    payload = evidence if isinstance(evidence, Mapping) else {}
    items = payload.get(EVIDENCE_ITEMS_KEY) if isinstance(payload.get(EVIDENCE_ITEMS_KEY), dict) else {}
    if not items and isinstance(payload.get("items"), dict):
        items = payload.get("items") or {}
    return {str(key): dict(value) for key, value in items.items() if isinstance(value, dict)}


def _live_evidence_ids(row: Mapping[str, Any], items: Mapping[str, Mapping[str, Any]]) -> list[str]:
    found: list[str] = []
    for eid in row.get("evidence_ids") or []:
        key = str(eid)
        item = items.get(key)
        if isinstance(item, Mapping) and not item.get("retired"):
            found.append(key)
    return found


def present_named_in_text(text: str) -> list[str]:
    """Diagnoses named as present: ``[[Id]]`` links and impression embeds. Not prose."""
    _refs, links = scan_markdown_refs(text)
    named: list[str] = []
    for dx_id in links:
        if dx_id and dx_id not in named:
            named.append(dx_id)
    for token in find_embeds(text):
        if token.name != "impression":
            continue
        dx_id = str(token.attrs.get("diagnosis") or "").strip()
        if dx_id and dx_id not in named:
            named.append(dx_id)
    return named


@dataclass(frozen=True)
class RowAllowance:
    """What one present row may state in its slot (STA-475 D8). Data only.

    ``numbers`` holds the numbers the row's own scaffold already states or can
    speak about: fired, evaluable and recording beat counts, the size of the
    speakable ordinal set, digits (and digit forms of number words) in the row's
    formulas and node ids. ``speakable`` is the set of ordinals a beat phrase
    must stay inside. ``tokens`` are the row's own value tokens, named in errors.
    """

    diagnosis: str
    numbers: tuple[float, ...] = ()
    speakable: tuple[int, ...] = ()
    beats_text: str = ""
    tokens: tuple[str, ...] = ()
    labels: tuple[str, ...] = ()
    own_evidence: tuple[str, ...] = ()

    def allows(self, typed: float, raw: str = "") -> bool:
        """Exact for counts and digits; at the typed precision for a rendered token value."""
        for number in self.numbers:
            if abs(typed - number) <= 1e-9:
                return True
            if raw and number != int(number) and _floats_equal_at_written_precision(raw, typed, number):
                return True
        return False


def beat_phrase_ordinals(phrase: str) -> list[int]:
    """Ordinals named by one matched beat phrase (``beats 5-6 and 8-10`` -> 5, 6, 8, 9, 10)."""
    text = str(phrase or "")
    found: list[int] = []
    for match in _BEAT_RANGE_RE.finditer(text):
        low, high = int(match.group(1)), int(match.group(2))
        if low <= high and high - low <= 512:
            found.extend(range(low, high + 1))
    rest = _BEAT_RANGE_RE.sub(" ", text)
    found.extend(int(item) for item in re.findall(r"\d+", rest))
    return sorted(set(found))


def beat_subset_issues(markdown: str, allowance: RowAllowance) -> list[CheckIssue]:
    """A beat phrase must stay inside the ordinals the row can speak about (D8)."""
    speakable = set(allowance.speakable)
    issues: list[CheckIssue] = []
    for match in _BEAT_PHRASE_RE.finditer(str(markdown or "")):
        named = beat_phrase_ordinals(match.group(0))
        outside = [item for item in named if item not in speakable]
        if not outside or not speakable:
            continue
        shown = allowance.beats_text or compact_ordinals(speakable)
        issues.append(
            CheckIssue(
                CHECK_VALUES,
                tool_error(
                    "beats",
                    f"{match.group(0).strip()} names beat {outside[0]}, which {allowance.diagnosis} "
                    f"cannot speak about; this row's beats are {shown}",
                    f"beats {shown}",
                ),
                field="beats",
            )
        )
    return issues


def literal_number_issues(
    markdown: str,
    *,
    case: Mapping[str, Any],
    allowance: RowAllowance | None = None,
) -> list[CheckIssue]:
    """Each remaining literal number must match a stored value for what it refers to.

    With ``allowance`` the text is one row's slot: beat phrases must stay inside
    the row's ordinals and the row's own counts and formula digits are allowed.
    """
    issues: list[CheckIssue] = []
    if allowance is not None:
        issues.extend(beat_subset_issues(markdown, allowance))
    label_runs = _label_word_runs(case, allowance)
    for sentence in _report_sentences(str(markdown or "")):
        if _sentence_cited_node_ids(sentence):
            continue
        prose = _prose_for_number_scan(sentence, label_runs)
        mentioned = _mentioned_features(sentence, case)
        mentioned_leads = _mentioned_leads(sentence)
        for match in _NUMBER_RE.finditer(prose):
            raw = match.group(0)
            try:
                typed = float(raw)
            except (TypeError, ValueError):
                continue
            feature, lead, stored = _stored_values_for_referent(
                case,
                mentioned,
                mentioned_leads,
            )
            if _number_in_stored(typed, stored):
                continue
            if _number_in_rule_outputs(raw, typed, case, sentence, named_only=bool(feature)):
                continue
            if allowance is not None and allowance.allows(typed, raw):
                continue
            issues.append(_value_issue(raw, feature, lead, allowance))
    return issues


def _value_issue(
    raw: str,
    feature: str,
    lead: str,
    allowance: RowAllowance | None,
) -> CheckIssue:
    if allowance is not None:
        if feature:
            embed = value_embed_token(feature=feature, lead=lead, beats=allowance.beats_text)
            why = f"{raw} does not match the stored {feature}"
            if lead:
                why += f" in {lead}"
            why += f"; use {embed}"
            return CheckIssue(CHECK_VALUES, tool_error("value", why, embed), field="value")
        if allowance.tokens:
            embed = allowance.tokens[0]
            why = f"{raw} is not a number {allowance.diagnosis} can state; use {embed}"
            return CheckIssue(CHECK_VALUES, tool_error("value", why, embed), field="value")
        why = f"{raw} is not a number {allowance.diagnosis} can state; say it in words"
        return CheckIssue(CHECK_VALUES, tool_error("value", why, "words, no digits"), field="value")
    embed = value_embed_token(feature=feature, lead=lead) if feature else VALUE_EXAMPLE
    if feature:
        why = f"{raw} does not match the stored {feature}"
        if lead:
            why += f" in {lead}"
        why += f"; use {embed}"
    else:
        why = f"{raw} does not match a stored measurement; use {embed}"
    return CheckIssue(CHECK_VALUES, tool_error("value", why, embed), field="value")


def _label_word_runs(case: Mapping[str, Any], allowance: RowAllowance | None = None) -> list[list[str]]:
    """Word lists of KB node ids and labels that contain a number (D7b)."""
    names: list[str] = []
    plain = case if isinstance(case, dict) else None
    for item in (plain or {}).get("candidates") or []:
        if isinstance(item, dict):
            names.extend(str(item.get(key) or "") for key in ("id", "label", "name"))
    reads = case_reads(plain)
    for group in ("rules", "features", "qualifiers", "diagnoses"):
        rows = reads.get(group) if isinstance(reads.get(group), dict) else {}
        for key, row in rows.items():
            names.append(str(key))
            if isinstance(row, dict):
                names.extend(str(row.get(field) or "") for field in ("id", "label", "stem"))
    labels = reads.get("labels") if isinstance(reads.get("labels"), dict) else {}
    for key, value in labels.items():
        names.append(str(key))
        if isinstance(value, str):
            names.append(value)
    if allowance is not None:
        names.extend(allowance.labels)
    runs: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()
    for name in names:
        words = [item.lower() for item in _WORD_OR_NUMBER_RE.findall(name.replace("_", " "))]
        key = tuple(words)
        if len(words) < 2 or key in seen or not any(item[0].isdigit() for item in words):
            continue
        seen.add(key)
        runs.append(words)
    return runs


def _mask_label_numbers(text: str, label_runs: list[list[str]]) -> str:
    """Blank a number that, with a neighbouring word, is a word-run of a KB id or label."""
    if not label_runs:
        return text
    tokens = [(m.group(0).lower(), m.start(), m.end()) for m in _WORD_OR_NUMBER_RE.finditer(text)]
    blank: list[tuple[int, int]] = []
    for index, (word, start, end) in enumerate(tokens):
        if not word[0].isdigit():
            continue
        before = tokens[index - 1][0] if index > 0 else None
        after = tokens[index + 1][0] if index + 1 < len(tokens) else None
        for words in label_runs:
            hit = False
            for pos, item in enumerate(words):
                if item != word:
                    continue
                if before is not None and pos > 0 and words[pos - 1] == before:
                    hit = True
                if after is not None and pos + 1 < len(words) and words[pos + 1] == after:
                    hit = True
                if hit:
                    break
            if hit:
                blank.append((start, end))
                break
    for start, end in sorted(blank, reverse=True):
        text = text[:start] + " " * (end - start) + text[end:]
    return text


def _rule_output_numbers(case: Mapping[str, Any], sentence: str | None = None) -> list[float]:
    """Numeric ``recording_output`` and ``scalars`` of rules (D7c); named rules only when asked."""
    reads = case_reads(case if isinstance(case, dict) else None)
    lowered = f" {str(sentence or '').lower()} "
    found: list[float] = []
    for rule_id, row in (reads.get("rules") or {}).items():
        if not isinstance(row, dict):
            continue
        if sentence is not None and not _feature_mentioned(lowered, str(rule_id)):
            continue
        if is_number(row.get("recording_output")):
            found.append(float(row["recording_output"]))
        scalars = row.get("scalars") if isinstance(row.get("scalars"), dict) else {}
        found.extend(float(value) for value in scalars.values() if is_number(value))
    return found


def _number_in_rule_outputs(
    raw: str,
    typed: float,
    case: Mapping[str, Any],
    sentence: str,
    *,
    named_only: bool,
) -> bool:
    """Rule outputs match at the precision the lead typed (``6.59`` for 6.590070600182577)."""
    pool = _rule_output_numbers(case, sentence if named_only else None)
    return any(_floats_equal_at_written_precision(raw, typed, value) for value in pool)


def _report_sentences(text: str) -> list[str]:
    chunks = re.split(r"(?<=[.!?])\s+|\n+", str(text or ""))
    return [item.strip() for item in chunks if item.strip()]


def _prose_for_number_scan(text: str, label_runs: list[list[str]] | None = None) -> str:
    # A link target is an address, never prose; the label stays scanned.
    masked = _MARKDOWN_LINK_RE.sub(lambda match: match.group(1), str(text or ""))
    masked = _DOCUMENT_ID_RE.sub(" ", masked)
    for token in find_embeds(masked):
        masked = masked.replace(token.raw, " ")
    masked = re.sub(r"\[E\d+[^\]]*\]", " ", masked)
    masked = re.sub(r"\[\[[^\]]+\]\]", " ", masked)
    masked = _BEAT_PHRASE_RE.sub(" ", masked)
    return _mask_label_numbers(masked, label_runs or [])


def _mentioned_features(text: str, case: Mapping[str, Any]) -> list[str]:
    lowered = f" {str(text or '').lower()} "
    found: list[str] = []
    stems = feature_stems(case if isinstance(case, dict) else None) or []
    if not stems:
        stems = [split_feature_id(item)[0] for item in feature_ids(case if isinstance(case, dict) else None)]
    for stem in stems:
        name = str(stem or "").strip()
        if not name or name in found:
            continue
        if _feature_mentioned(lowered, name):
            found.append(name)
    return found


def _feature_mentioned(lowered: str, stem: str) -> bool:
    spaced = stem.lower().replace("_", " ")
    compact = stem.lower()
    if spaced in lowered or compact in lowered.replace(" ", "_"):
        return True
    head = spaced.split()[0] if spaced else ""
    if not head or head in _GENERIC_STEM_WORDS:
        return False
    return bool(re.search(rf"\b{re.escape(head)}\b", lowered))


def _mentioned_leads(text: str) -> list[str]:
    lowered = f" {str(text or '')} "
    found: list[str] = []
    for lead in STANDARD_LEADS:
        if re.search(rf"\b{re.escape(lead)}\b", lowered, re.I):
            found.append(canonicalize_lead(lead))
    return found


def _stored_values_for_referent(
    case: Mapping[str, Any],
    features: list[str],
    leads: list[str],
) -> tuple[str, str, list[float]]:
    if features:
        feature = features[0]
        lead = leads[0] if leads else _sole_lead_for_feature(case, feature)
        stored = _stored_numbers(case, feature=feature, lead=lead if lead else None)
        if not stored and lead:
            stored = _stored_numbers(case, feature=feature, lead=None)
            lead = ""
        return feature, lead, stored
    return "", "", _all_stored_numbers(case)


def _sole_lead_for_feature(case: Mapping[str, Any], feature: str) -> str:
    reads = case_reads(case if isinstance(case, dict) else None)
    found: list[str] = []
    for row in (reads.get("features") or {}).values():
        if not isinstance(row, dict):
            continue
        stem = str(row.get("stem") or split_feature_id(str(row.get("id") or ""))[0] or "")
        if stem != feature and str(row.get("id") or "") != feature:
            continue
        lead = str(row.get("lead") or "").strip()
        if lead:
            canonical = canonicalize_lead(lead)
            if canonical not in found:
                found.append(canonical)
    return found[0] if len(found) == 1 else ""


def _all_stored_numbers(case: Mapping[str, Any]) -> list[float]:
    found: list[float] = []
    for stem in feature_stems(case if isinstance(case, dict) else None):
        found.extend(_stored_numbers(case, feature=stem, lead=None))
    reads = case_reads(case if isinstance(case, dict) else None)
    for row in (reads.get("rules") or {}).values():
        if not isinstance(row, dict):
            continue
        payload, err = resolve_ref(dict(case), f"rule:{row.get('id')}@all") if row.get("id") else (None, "skip")
        if err or not isinstance(payload, dict):
            continue
        cutoff = payload.get("cutoff")
        if cutoff is not None:
            try:
                found.append(float(cutoff))
            except (TypeError, ValueError):
                continue
    return found


def _stored_numbers(
    case: Mapping[str, Any],
    *,
    feature: str,
    lead: str | None,
) -> list[float]:
    ref = f"feature:{feature}@all"
    if lead:
        ref = f"{ref}:{lead}"
    payload, err = resolve_ref(dict(case), ref)
    if err or not isinstance(payload, dict):
        if lead:
            payload, err = resolve_ref(dict(case), f"feature:{feature}@all")
        if err or not isinstance(payload, dict):
            return []
    found: list[float] = []
    display = feature_display_value(payload)
    if display is not None:
        found.append(display)
    for key in ("mean", "median", "min", "max", "cutoff"):
        value = payload.get(key)
        if value is None:
            continue
        try:
            found.append(float(value))
        except (TypeError, ValueError):
            continue
    by_lead = payload.get("by_lead") if isinstance(payload.get("by_lead"), dict) else {}
    for row in by_lead.values():
        if not isinstance(row, dict):
            continue
        for key in ("mean", "median", "min", "max"):
            value = row.get(key)
            if value is None:
                continue
            try:
                found.append(float(value))
            except (TypeError, ValueError):
                continue
    for item in payload.get("cutoffs") or []:
        if not isinstance(item, dict) or item.get("cutoff") is None:
            continue
        try:
            found.append(float(item["cutoff"]))
        except (TypeError, ValueError):
            continue
    reads = case_reads(case if isinstance(case, dict) else None)
    for row in (reads.get("features") or {}).values():
        if not isinstance(row, dict):
            continue
        stem = str(row.get("stem") or split_feature_id(str(row.get("id") or ""))[0] or "")
        if stem != feature and str(row.get("id") or "") != feature:
            continue
        row_lead = str(row.get("lead") or "").strip()
        if lead and row_lead and canonicalize_lead(row_lead) != canonicalize_lead(lead):
            continue
        values = row.get("values") if isinstance(row.get("values"), dict) else {}
        for value in values.values():
            try:
                found.append(float(value))
            except (TypeError, ValueError):
                continue
    return found


def _number_in_stored(typed: float, stored: list[float]) -> bool:
    for value in stored:
        if abs(typed - value) <= 1e-6:
            return True
    return False


def _floats_equal_at_written_precision(raw: str, typed: float, stored: float) -> bool:
    text = str(raw or "").strip()
    if "." in text:
        places = len(text.split(".", 1)[1])
        return round(stored, places) == round(typed, places)
    return int(round(stored)) == int(round(typed))


def _format_stored_for_message(value: float, raw: str) -> str:
    text = str(raw or "").strip()
    if "." in text:
        places = len(text.split(".", 1)[1])
        return f"{round(value, places):.{places}f}"
    return str(int(round(value)))


def _markdown_link_targets(text: str) -> list[tuple[str, str, str]]:
    found: list[tuple[str, str, str]] = []
    for match in _MARKDOWN_LINK_RE.finditer(str(text or "")):
        parsed = parse_href(match.group(2))
        scheme = str(parsed.get("scheme") or "").strip().lower()
        node_id = str(parsed.get("id") or "").strip()
        if not scheme and not node_id:
            continue
        if scheme and scheme not in _ALLOWED_LINK_SCHEMES:
            continue
        found.append((scheme or "node", node_id, match.group(0)))
    return found


def _wiki_target_for_markdown_link(
    scheme: str,
    node_id: str,
    *,
    case: Mapping[str, Any],
    graph: nx.DiGraph | None,
) -> dict[str, str] | None:
    from reasoning.report_wiki import _wiki_target_for_diff_node, diagnosis_wiki_target

    name = str(node_id or "").strip()
    if not name:
        return None
    kind = str(scheme or "node").strip().lower()
    if kind in {"node", ""}:
        target = _wiki_target_for_diff_node(name, None, case=case, graph=graph)
        return target or diagnosis_wiki_target(name)
    return wiki_target_for_scheme(kind, name)


def _sentence_cited_node_ids(sentence: str) -> list[str]:
    cited: list[str] = []
    for dx_id in present_named_in_text(sentence):
        if dx_id and dx_id not in cited:
            cited.append(dx_id)
    for scheme, node_id, _raw in _markdown_link_targets(sentence):
        target_id = str(node_id or "").strip()
        if not target_id:
            continue
        if target_id not in cited:
            cited.append(target_id)
    return cited


def _patient_field_numbers(case: Mapping[str, Any], node_id: str) -> list[float]:
    reads = case_reads(case if isinstance(case, dict) else None)
    row = (reads.get("patient") or {}).get(node_id) if isinstance(reads.get("patient"), dict) else None
    if not isinstance(row, dict):
        return []
    found: list[float] = []
    extra = row.get("values")
    if isinstance(extra, list):
        for item in extra:
            try:
                found.append(float(item))
            except (TypeError, ValueError):
                continue
    if row.get("value") is not None:
        try:
            number = float(row["value"])
        except (TypeError, ValueError):
            number = None
        if number is not None and number not in found:
            found.append(number)
    return found


def _stored_numbers_for_node_id(
    case: Mapping[str, Any],
    node_id: str,
    *,
    graph: nx.DiGraph | None = None,
) -> list[float]:
    name = str(node_id or "").strip()
    if not name:
        return []
    patient_numbers = _patient_field_numbers(case, name)
    if patient_numbers:
        return patient_numbers
    target = _wiki_target_for_markdown_link("node", name, case=case, graph=graph)
    kind = str((target or {}).get("type") or "").strip()
    if kind == "patient":
        return patient_numbers
    if kind == "feature":
        stem, lead = split_feature_id(name)
        feature = stem or name
        stored = _stored_numbers(case, feature=feature, lead=lead if lead else None)
        if not stored and lead:
            stored = _stored_numbers(case, feature=feature, lead=None)
        return stored
    if kind == "rule":
        payload, err = resolve_ref(dict(case), f"rule:{name}@all")
        if err or not isinstance(payload, dict):
            return []
        found: list[float] = []
        cutoff = payload.get("cutoff")
        if cutoff is not None:
            try:
                found.append(float(cutoff))
            except (TypeError, ValueError):
                pass
        display = feature_display_value(payload)
        if display is not None:
            found.append(display)
        return found
    if kind == "diagnosis":
        found: list[float] = []
        for stem in feature_stems(case if isinstance(case, dict) else None):
            found.extend(_stored_numbers(case, feature=stem, lead=None))
        return found
    return _stored_numbers(case, feature=name, lead=None)


def markdown_link_issues(
    markdown: str,
    *,
    case: Mapping[str, Any],
    evidence: Mapping[str, Any],
    graph: nx.DiGraph | None,
) -> list[CheckIssue]:
    if graph is None:
        return []
    issues: list[CheckIssue] = []
    for scheme, node_id, raw in _markdown_link_targets(markdown):
        if scheme in SIGNAL_SCHEMES:
            continue
        target = _wiki_target_for_markdown_link(scheme, node_id, case=case, graph=graph)
        if target is None:
            issues.append(
                CheckIssue(
                    CHECK_LINKS,
                    tool_error("links", f"{raw} is not a valid wiki link", "[QRS](feature:qrs_duration_lead_V1)"),
                    field="links",
                )
            )
            continue
        if not wiki_target_resolvable(target, case=case, evidence=evidence, graph=graph):
            issues.append(
                CheckIssue(
                    CHECK_LINKS,
                    tool_error("links", f"{scheme}:{node_id} does not resolve", "[QRS](feature:qrs_duration_lead_V1)"),
                    field="links",
                )
            )
    return issues


def cited_number_issues(
    markdown: str,
    *,
    case: Mapping[str, Any],
    graph: nx.DiGraph | None,
    strict_cited_numbers: bool = False,
    allowance: RowAllowance | None = None,
) -> list[CheckIssue]:
    issues: list[CheckIssue] = []
    label_runs = _label_word_runs(case, allowance)
    for sentence in _report_sentences(str(markdown or "")):
        prose = _prose_for_number_scan(sentence, label_runs)
        cited = _sentence_cited_node_ids(sentence)
        stored_union: list[float] = []
        for node_id in cited:
            stored_union.extend(_stored_numbers_for_node_id(case, node_id, graph=graph))
        for match in _NUMBER_RE.finditer(prose):
            raw = match.group(0)
            try:
                typed = float(raw)
            except (TypeError, ValueError):
                continue
            if cited:
                matched = any(
                    _floats_equal_at_written_precision(raw, typed, stored) for stored in stored_union
                )
                if matched or (allowance is not None and allowance.allows(typed, raw)):
                    continue
                if _number_in_rule_outputs(raw, typed, case, sentence, named_only=True):
                    continue
                stored_show = stored_union[0] if stored_union else None
                stem, lead = split_feature_id(cited[0])
                embed = value_embed_token(feature=stem or cited[0], lead=lead)
                if stored_show is not None:
                    why = (
                        f"{raw} does not match the stored value "
                        f"{_format_stored_for_message(stored_show, raw)} for {cited[0]}"
                        f"; use {embed}"
                    )
                else:
                    why = f"{raw} does not match a stored value for {cited[0]}; use {embed}"
                issues.append(
                    CheckIssue(
                        CHECK_VALUES,
                        tool_error(
                            "value",
                            why,
                            embed,
                        ),
                        field="value",
                    )
                )
                continue
            if strict_cited_numbers:
                example_id = "qrs_duration_lead_V1"
                issues.append(
                    CheckIssue(
                        CHECK_VALUES,
                        tool_error(
                            "value",
                            f"{raw} needs a cited node id in this sentence; cite {example_id}",
                            f"[QRS](feature:{example_id}) {raw}",
                        ),
                        field="value",
                    )
                )
    return issues


def value_unit_issues(markdown: str, *, case: Mapping[str, Any]) -> list[CheckIssue]:
    """A unit typed right after a ``{{value}}`` token that already renders it (D11).

    The unit is the one the token renders (the stored unit on the resolved payload),
    never a fixed list. A token that renders no unit, or an unresolved one, never
    errors. A different unit is not an error. Matching is case-insensitive and the
    typed unit must end at a character that is not a letter or digit.
    """
    text = str(markdown or "")
    issues: list[CheckIssue] = []
    for token in find_embeds(text):
        if token.name != VALUE_EMBED:
            continue
        unit = render_value_attrs(token.attrs, case).unit
        if not unit:
            continue
        tail = re.match(rf"\s*{re.escape(unit)}(?![A-Za-z0-9])", text[token.end :], re.I)
        if not tail:
            continue
        typed = tail.group(0).strip()
        issues.append(
            CheckIssue(
                CHECK_VALUE_UNIT,
                tool_error(
                    "value",
                    f"{token.raw} already includes its unit ({unit}); remove the typed {typed}",
                    token.raw,
                ),
                field="value",
            )
        )
    return issues


def write_check_issues(
    markdown: str,
    *,
    case: Mapping[str, Any],
    evidence: Mapping[str, Any],
    ledger: Mapping[str, Any],
    graph: nx.DiGraph | None = None,
    strict_cited_numbers: bool = False,
    config: Mapping[str, Any] | None = None,
    allowance: RowAllowance | None = None,
    value_checks: bool = True,
) -> tuple[list[CheckIssue], dict[str, Any], dict[str, Any]]:
    """Refs exist, embeds parse and resolve, ``[[Id]]`` are candidates, named present match the ledger.

    ``allowance`` makes this one row's slot (D8). ``value_checks=False`` skips the
    typed-number scans only: the derived Findings at submit is code-built text
    whose slots were already checked row by row. The unit check always runs.
    """
    text = str(markdown or "")
    items = _evidence_items(evidence)
    rows = _ledger_rows(ledger)
    cand = candidate_ids(case)
    cand_set = set(cand)
    issues: list[CheckIssue] = []
    by_evidence: dict[str, Any] = {}
    by_embed: dict[str, Any] = {}

    refs, _links = scan_markdown_refs(text)
    for eid in refs:
        item = items.get(eid)
        if not item or item.get("retired"):
            issues.append(
                CheckIssue(
                    CHECK_REFS,
                    tool_error(
                        "refs",
                        f"{eid} is not in the evidence store",
                        sorted(items) or ["(none)"],
                    ),
                    field="refs",
                    subject=eid,
                )
            )
            by_evidence[eid] = {"resolved": False}
        else:
            by_evidence[eid] = {"resolved": True}

    for raw in unparsed_embed_spans(text):
        issues.append(
            CheckIssue(
                CHECK_EMBEDS,
                tool_error(
                    "embed",
                    f"{raw} is not a closed embed",
                    "{{gauge feature=qrs_duration lead=V1}}",
                ),
                field="embed",
            )
        )
        by_embed[raw] = {"valid": False}

    for token in find_embeds(text):
        err = validate_embed(token, case=case, candidates=cand, config=config)
        if err:
            issues.append(CheckIssue(CHECK_EMBEDS, err, field="embed"))
            by_embed[token.raw] = {"valid": False, "name": token.name}
        else:
            by_embed[token.raw] = {"valid": True, "name": token.name}

    if value_checks:
        issues.extend(literal_number_issues(text, case=case, allowance=allowance))
    issues.extend(value_unit_issues(text, case=case))
    issues.extend(markdown_link_issues(text, case=case, evidence=evidence, graph=graph))
    if value_checks:
        issues.extend(
            cited_number_issues(
                text,
                case=case,
                graph=graph,
                strict_cited_numbers=strict_cited_numbers,
                allowance=allowance,
            )
        )

    for dx_id in present_named_in_text(text):
        if dx_id not in cand_set:
            issues.append(
                CheckIssue(
                    CHECK_LINKS,
                    tool_error("links", f"{dx_id} is not a candidate", cand or ["(none)"]),
                    field="links",
                    subject=dx_id,
                )
            )
            continue
        row = rows.get(dx_id) or {}
        if str(row.get("status") or "") != STATUS_PRESENT:
            issues.append(
                CheckIssue(
                    CHECK_PRESENT_NAMED,
                    tool_error(
                        "links",
                        f"{dx_id} is named in text but is not present in the ledger",
                        "name only present diagnoses as [[Id]], or change the ledger row first",
                    ),
                    field="links",
                    subject=dx_id,
                )
            )

    return issues, by_evidence, by_embed


def submit_check_issues(
    *,
    case: Mapping[str, Any],
    evidence: Mapping[str, Any],
    ledger: Mapping[str, Any],
    report: Mapping[str, Any],
    config: Mapping[str, Any] | None = None,
) -> tuple[list[CheckIssue], dict[str, Any], dict[str, Any]]:
    """No open rows; present diagnoses in Conclusion; evidence on present/absent; refs/embeds resolve."""
    rows = _ledger_rows(ledger)
    items = _evidence_items(evidence)
    sections = report.get("sections") if isinstance(report.get("sections"), dict) else {}
    issues: list[CheckIssue] = []
    by_evidence: dict[str, Any] = {}
    by_embed: dict[str, Any] = {}

    open_ids = [
        dx_id
        for dx_id, row in rows.items()
        if str(row.get("status") or STATUS_OPEN) == STATUS_OPEN
    ]
    if open_ids:
        issues.append(
            CheckIssue(
                CHECK_OPEN_ROWS,
                tool_error(
                    "ledger",
                    f"{open_ids[0]} is still open",
                    "present, absent, or undetermined with a reason",
                ),
                field="ledger",
                subject=open_ids[0],
            )
        )

    conclusion = _section_markdown(sections.get("conclusion"))
    present_ids = [
        dx_id for dx_id, row in rows.items() if str(row.get("status") or "") == STATUS_PRESENT
    ]
    named_in_conclusion = set(present_named_in_text(conclusion))
    for dx_id in present_ids:
        if dx_id in named_in_conclusion:
            continue
        issues.append(
            CheckIssue(
                CHECK_CONCLUSION_PRESENT,
                tool_error(
                    "conclusion",
                    f"{dx_id} is present in the ledger but missing from the Conclusion",
                    diagnosis_link(dx_id),
                ),
                field="conclusion",
                subject=dx_id,
            )
        )

    for dx_id, row in rows.items():
        status = str(row.get("status") or "")
        if status not in {STATUS_PRESENT, STATUS_ABSENT}:
            continue
        live = _live_evidence_ids(row, items)
        if live:
            continue
        issues.append(
            CheckIssue(
                CHECK_EVIDENCE,
                tool_error(
                    "evidence",
                    f"{dx_id} is {status} but has no evidence items",
                    "at least one evidence item with refs, via decide",
                ),
                field="evidence",
                subject=dx_id,
            )
        )

    for section_id in ("findings", "conclusion"):
        markdown = _section_markdown(sections.get(section_id))
        if not markdown.strip():
            continue
        section_issues, ev_map, embed_map = write_check_issues(
            markdown,
            case=case,
            evidence=evidence,
            ledger=ledger,
            config=config,
            value_checks=section_id != "findings",
        )
        issues.extend(section_issues)
        by_evidence.update(ev_map)
        by_embed.update(embed_map)

    issues.extend(
        unused_standard_statement_issues(
            report=report,
            ledger=ledger,
            config=config,
        )
    )

    return issues, by_evidence, by_embed


def unused_standard_statement_issues(
    *,
    report: Mapping[str, Any],
    ledger: Mapping[str, Any],
    config: Mapping[str, Any] | None = None,
) -> list[CheckIssue]:
    """Resubmit hint: a present diagnosis has a catalogue match unused in Findings."""
    from reasoning.standard_statements import (
        load_statements_file,
        lookup_statements,
        resolve_statements_path,
    )

    path = resolve_statements_path(config)
    catalog = load_statements_file(path)
    if not catalog.get("available"):
        return []
    sections = report.get("sections") if isinstance(report.get("sections"), dict) else {}
    findings = _section_markdown(sections.get("findings")).lower()
    if not findings.strip():
        return []
    issues: list[CheckIssue] = []
    for dx_id, row in _ledger_rows(ledger).items():
        if str(row.get("status") or "") != STATUS_PRESENT:
            continue
        matches = lookup_statements(catalog, dx_id)
        if not matches:
            continue
        used = False
        for match in matches:
            text = str(match.get("statement_text") or "").strip()
            if text and text.lower() in findings:
                used = True
                break
        if used:
            continue
        issues.append(
            CheckIssue(
                CHECK_STANDARD_STATEMENT,
                tool_error(
                    "findings",
                    f"{dx_id} has a standard_statement match that was not used",
                    "look up standard_statement for this diagnosis and use the returned wording",
                ),
                field="findings",
                hint=True,
            )
        )
    return issues


def _section_markdown(payload: Any) -> str:
    if isinstance(payload, dict):
        return str(payload.get("markdown") or "")
    if isinstance(payload, str):
        return payload
    return ""


def _fingerprint(tool: str, issue: CheckIssue) -> str:
    return f"{tool}|{issue.check}|{issue.error}"


def _blank_checks_body() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "by_evidence_id": {},
        "by_embed": {},
        "failures": [],
        "warnings": [],
        "last": None,
    }


def structural_error_rows(issues: Sequence[CheckIssue]) -> list[dict[str, str]]:
    """Check, diagnosis or ref, and text of every structural issue."""
    return [
        {"check": issue.check, "subject": issue.subject, "error": issue.error}
        for issue in issues
        if issue.structural
    ]


def structural_errors_from_store(checks: Mapping[str, Any] | None) -> list[dict[str, str]]:
    """Structural errors of the latest failing call of each tool, for the fallback report."""
    raw = checks.get("structural_errors") if isinstance(checks, Mapping) else None
    if not isinstance(raw, Mapping):
        return []
    rows: list[dict[str, str]] = []
    for tool_rows in raw.values():
        for row in tool_rows if isinstance(tool_rows, list) else []:
            if isinstance(row, Mapping):
                rows.append({key: str(row.get(key) or "") for key in ("check", "subject", "error")})
    return rows


def downgraded_checks_from_store(checks: Mapping[str, Any] | None) -> list[str]:
    """Names of the checks that were downgraded to a warning in this run (empty when none)."""
    found = {
        str(row.get("check") or "")
        for row in check_warnings_from_store(checks)
        if row.get("downgraded") and str(row.get("check") or "")
    }
    return sorted(found)


def record_check_attempt(
    state: ReasoningRunState,
    *,
    tool: str,
    issues: list[CheckIssue],
    by_evidence_id: Mapping[str, Any] | None = None,
    by_embed: Mapping[str, Any] | None = None,
    downgrade: bool = True,
) -> CheckOutcome:
    """Persist results.

    Structural issues are never downgraded. A ``submit_report`` call with at least one
    structural issue is counted in ``structural_submit_failures``; the
    ``IDENTICAL_FAILURE_LIMIT``-th such call sets ``outcome.fallback``. Stylistic issues
    still become a Progress warning on their own 3rd identical failure.
    ``downgrade=False`` (the ``write_interpretation`` rule, D10) records every failure
    and blocks every time. Per-tool ``calls`` and ``rejected`` counts are kept for the
    step record.
    """
    outcome = CheckOutcome()
    with state.write("checks") as tx:
        checks = thaw(tx.current(CHECKS_STORE))
        if not isinstance(checks, dict):
            checks = _blank_checks_body()
        failures = checks.get("failures")
        if not isinstance(failures, list):
            failures = []
        warnings = checks.get("warnings")
        if not isinstance(warnings, list):
            warnings = []
        counts: dict[str, dict[str, Any]] = {}
        for row in failures:
            if isinstance(row, dict) and row.get("key"):
                counts[str(row["key"])] = dict(row)
        warning_keys = {str(row.get("key") or "") for row in warnings if isinstance(row, dict)}

        blocking: list[CheckIssue] = []
        new_warnings: list[dict[str, Any]] = []
        for issue in issues:
            key = _fingerprint(tool, issue)
            current = counts.get(key) or {
                "key": key,
                "tool": tool,
                "check": issue.check,
                "error": issue.error,
                "count": 0,
            }
            current["count"] = int(current.get("count") or 0) + 1
            current["error"] = issue.error
            current["check"] = issue.check
            current["tool"] = tool
            counts[key] = current
            can_downgrade = downgrade and not issue.structural
            if can_downgrade and (
                issue.hint or current["count"] >= IDENTICAL_FAILURE_LIMIT or key in warning_keys
            ):
                warning_row = {
                    "key": key,
                    "tool": tool,
                    "check": issue.check,
                    "error": issue.error,
                    "count": current["count"],
                    "downgraded": True,
                }
                new_warnings.append(warning_row)
                if key not in warning_keys:
                    warnings.append(warning_row)
                    warning_keys.add(key)
                else:
                    for row in warnings:
                        if isinstance(row, dict) and str(row.get("key") or "") == key:
                            row["count"] = current["count"]
                            row["error"] = issue.error
            else:
                blocking.append(issue)

        structural = structural_error_rows(issues)
        by_tool = checks.get("structural_errors")
        by_tool = dict(by_tool) if isinstance(by_tool, dict) else {}
        by_tool[tool] = structural
        checks["structural_errors"] = by_tool
        if tool == SUBMIT_CHECKS_TOOL and structural:
            checks["structural_submit_failures"] = int(checks.get("structural_submit_failures") or 0) + 1
            outcome.fallback = checks["structural_submit_failures"] >= IDENTICAL_FAILURE_LIMIT

        checks["failures"] = list(counts.values())
        checks["warnings"] = warnings
        evidence_map = checks.get("by_evidence_id")
        if not isinstance(evidence_map, dict):
            evidence_map = {}
        embed_map = checks.get("by_embed")
        if not isinstance(embed_map, dict):
            embed_map = {}
        if by_evidence_id:
            evidence_map.update(dict(by_evidence_id))
        if by_embed:
            embed_map.update(dict(by_embed))
        checks["by_evidence_id"] = evidence_map
        checks["by_embed"] = embed_map
        tool_calls = checks.get("tool_calls")
        if not isinstance(tool_calls, dict):
            tool_calls = {}
        counts_for_tool = dict(tool_calls.get(tool) or {})
        counts_for_tool["calls"] = int(counts_for_tool.get("calls") or 0) + 1
        counts_for_tool["rejected"] = int(counts_for_tool.get("rejected") or 0) + (1 if blocking else 0)
        tool_calls[tool] = counts_for_tool
        checks["tool_calls"] = tool_calls
        checks["last"] = {
            "tool": tool,
            "ok": not blocking,
            "error_count": len(blocking),
            "warning_count": len(new_warnings),
        }
        tx.replace(CHECKS_STORE, checks)
        outcome.errors = blocking
        outcome.warnings = list(warnings)

    return outcome


def check_warnings_from_store(checks: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    raw = checks.get("warnings") if isinstance(checks, Mapping) else None
    if not isinstance(raw, list):
        return []
    return [dict(item) for item in raw if isinstance(item, dict)]


def snapshot_stores(state: ReasoningRunState) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    snapshot = state.read()
    case, ledger = report_case_ledger(state)
    evidence = snapshot.payload(EVIDENCE_STORE)
    report = snapshot.payload(REPORT_STORE)
    return (
        case if isinstance(case, dict) else {},
        ledger if isinstance(ledger, dict) else {},
        evidence if isinstance(evidence, dict) else {},
        report if isinstance(report, dict) else {},
    )
