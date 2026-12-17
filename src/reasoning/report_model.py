"""Parse and validate a Diagnosis Viewer report as a list of typed JSON blocks."""

from __future__ import annotations

import re
from typing import Annotated, Any, Iterable, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ecgpipeline.beat_values import beat_values
from reasoning.citation_grammar import (
    ALLOWED_SCHEMES,
    EMPTY_BEATS,
    parse_beats_spec,
    parse_href,
)

_BRACE_TOKEN = re.compile(r"\{([^{}]+)\}")
STANDARD_LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")

_LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)]+)\)")
_LEAD_IN_ID = re.compile(r"(?:^|_)lead_([A-Za-z][A-Za-z0-9]*)(?:_|$)", re.I)
_EVIDENCE_QUOTE_FIELDS = frozenset({"quote", "text", "sentence", "level", "confidence"})
_CONFIDENCE_FIELDS = frozenset({"type", "node", "source", "value", "stated_figures"})
_CONTAINER_TYPES = frozenset({"fold", "choice"})
_BLOCK_TYPES = frozenset({
    "text",
    "figure",
    "quote",
    "table",
    "evidence",
    "trend",
    "impression",
    "strip",
    "leads",
    "gauge",
    "changed",
    "confidence",
    "missing",
    "fold",
    "choice",
})

_MAX_MISSING_BLOCKS = 3
_MAX_MISSING_FIELDS = 4


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TextBlock(_Strict):
    type: Literal["text"]
    markdown: str = ""


class FigureBlock(_Strict):
    type: Literal["figure"]
    lead: str = ""
    beats: list[int] = Field(default_factory=list)
    overlays: str = ""


class QuoteBlock(_Strict):
    type: Literal["quote"]
    source: str = ""
    id: str = ""
    node: str = ""


class TableBlock(_Strict):
    type: Literal["table"]
    features: list[str] = Field(default_factory=list)
    beats: list[int] = Field(default_factory=list)


class EvidenceBlock(_Strict):
    type: Literal["evidence"]
    diagnosis: str = ""
    rule: str = ""
    node: str = ""
    beats: list[int] = Field(default_factory=list)
    features: list[str] = Field(default_factory=list)
    patient: list[str] = Field(default_factory=list)


class TrendEvent(_Strict):
    at: str = ""
    label: str = ""


class TrendBlock(_Strict):
    type: Literal["trend"]
    feature: str = ""
    range: str = ""
    events: list[TrendEvent] = Field(default_factory=list)
    comment: str = ""


class ImpressionBlock(_Strict):
    type: Literal["impression"]
    diagnosis: str = ""
    text: str = ""


class StripBlock(_Strict):
    type: Literal["strip"]
    lead: str = ""
    beats: list[int] = Field(default_factory=list)
    markers: list[str] = Field(default_factory=list)
    features: list[str] = Field(default_factory=list)
    rule: str = ""


class LeadGroup(_Strict):
    name: str = ""
    leads: list[str] = Field(default_factory=list)


class LeadsBlock(_Strict):
    type: Literal["leads"]
    groups: list[LeadGroup] = Field(default_factory=list)
    met: list[str] = Field(default_factory=list)
    rule: str = ""


class GaugeBlock(_Strict):
    type: Literal["gauge"]
    feature: str = ""
    patient: list[str] = Field(default_factory=list)
    rule: str = ""
    unit: str = ""
    group: str = ""


class ChangeItem(_Strict):
    scheme: str = ""
    id: str = ""
    change: str = ""


class ChangedBlock(_Strict):
    type: Literal["changed"]
    items: list[ChangeItem] = Field(default_factory=list)
    comment: str = ""


class StatedFigure(_Strict):
    label: str
    value: str


class ConfidenceBlock(_Strict):
    type: Literal["confidence"]
    node: str = ""
    source: str | None = None
    value: str | int | float | None = None
    stated_figures: list[StatedFigure] = Field(default_factory=list)


class MissingField(_Strict):
    id: str
    label: str = ""
    datatype: str = ""
    unit: str = ""
    subject_key: str = ""
    description: str = ""


class MissingEntry(_Strict):
    fields: list[MissingField] = Field(default_factory=list)


class MissingBlock(_Strict):
    type: Literal["missing"]
    entries: list[MissingEntry] = Field(default_factory=list)


class FoldBlock(_Strict):
    type: Literal["fold"]
    id: str = ""
    title: str = ""
    blocks: list["ReportBlock"] = Field(default_factory=list)


class ChoiceBlock(_Strict):
    type: Literal["choice"]
    id: str = ""
    title: str = ""
    blocks: list["ReportBlock"] = Field(default_factory=list)


ReportBlock = Annotated[
    Union[
        TextBlock,
        FigureBlock,
        QuoteBlock,
        TableBlock,
        EvidenceBlock,
        TrendBlock,
        ImpressionBlock,
        StripBlock,
        LeadsBlock,
        GaugeBlock,
        ChangedBlock,
        ConfidenceBlock,
        MissingBlock,
        FoldBlock,
        ChoiceBlock,
    ],
    Field(discriminator="type"),
]


class ReportDocument(_Strict):
    blocks: list[ReportBlock]


FoldBlock.model_rebuild()
ChoiceBlock.model_rebuild()
ReportDocument.model_rebuild()


def parse_report_blocks(data: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """Validate ``data`` as a report block list.

    Returns ``(blocks, errors)``. ``blocks`` is a list of plain JSON-serialisable
    dicts when the document matches the schema, otherwise empty. Schema errors
    use a JSON path such as ``blocks[3].blocks[1].lead``.
    """
    if not isinstance(data, list):
        return [], ["Report must be a list of blocks"]
    errors: list[str] = []
    prepared = _prepare_blocks(data, "blocks", errors)
    try:
        document = ReportDocument.model_validate({"blocks": prepared})
    except ValidationError as exc:
        errors.extend(_format_validation_errors(exc))
        return [], errors
    return [item.model_dump(exclude_none=True) for item in document.blocks], errors


def validate_report(
    blocks: Any,
    allowed_links: list[dict[str, Any]] | None,
    *,
    window_ordinals: Iterable[int],
    leads: Iterable[str] | None = None,
    window_start_s: float | None = None,
    window_end_s: float | None = None,
    node_quotes: dict[str, list[dict[str, Any]]] | None = None,
    missing_probe: Any = None,
    n_windows: int | None = None,
) -> list[str]:
    parsed, errors = parse_report_blocks(blocks)
    if not parsed:
        return errors
    allowed = [item for item in (allowed_links or []) if isinstance(item, dict)]
    allowed_keys = {
        (str(item.get("scheme") or ""), str(item.get("id") or ""))
        for item in allowed
    }
    window = {int(o) for o in window_ordinals}
    lead_set = _lead_set(leads, allowed)
    errors.extend(
        _validate_text_fields(
            parsed,
            allowed=allowed,
            allowed_keys=allowed_keys,
            window=window,
            leads=lead_set,
            window_start_s=window_start_s,
            window_end_s=window_end_s,
        )
    )
    _walk_blocks(
        parsed,
        "blocks",
        allowed_keys=allowed_keys,
        window=window,
        leads=lead_set,
        node_quotes=node_quotes or {},
        errors=errors,
        n_windows=n_windows,
    )
    _validate_missing_blocks(
        blocks if isinstance(blocks, list) else [],
        parsed,
        "blocks",
        missing_probe=missing_probe,
        errors=errors,
    )
    return errors


def leads_from_allowed_links(allowed_links: Iterable[dict[str, Any]] | None) -> set[str]:
    leads = {item.lower() for item in STANDARD_LEADS}
    for link in allowed_links or []:
        if not isinstance(link, dict):
            continue
        ident = str(link.get("id") or "")
        match = _LEAD_IN_ID.search(ident)
        if match:
            leads.add(match.group(1).lower())
    return leads


def _prepare_blocks(value: Any, path: str, errors: list[str]) -> Any:
    if isinstance(value, list):
        return [_prepare_blocks(item, f"{path}[{index}]", errors) for index, item in enumerate(value)]
    if not isinstance(value, dict):
        return value
    node = dict(value)
    kind = node.get("type")
    if kind == "evidence" and _EVIDENCE_QUOTE_FIELDS.intersection(node):
        errors.append(f"{path}: evidence shows the quote stored on the KB node")
        for key in _EVIDENCE_QUOTE_FIELDS:
            node.pop(key, None)
    elif kind == "confidence":
        extra = [key for key in node if key not in _CONFIDENCE_FIELDS]
        if extra:
            errors.append(f"{path}: confidence cannot state a confidence of its own")
            for key in extra:
                node.pop(key, None)
    if kind in _CONTAINER_TYPES and isinstance(node.get("blocks"), list):
        node["blocks"] = _prepare_blocks(node["blocks"], f"{path}.blocks", errors)
    return node


def _json_path(loc: tuple[Any, ...]) -> str:
    parts: list[str] = []
    previous_was_index = False
    for item in loc:
        if isinstance(item, int):
            if parts:
                parts[-1] = f"{parts[-1]}[{item}]"
            else:
                parts.append(f"[{item}]")
            previous_was_index = True
            continue
        name = str(item)
        # Pydantic inserts the discriminated-union variant between the index and the field.
        if previous_was_index and name in _BLOCK_TYPES:
            previous_was_index = False
            continue
        parts.append(name)
        previous_was_index = False
    return ".".join(parts)


def _format_validation_errors(exc: ValidationError) -> list[str]:
    messages: list[str] = []
    for err in exc.errors():
        loc = tuple(err.get("loc") or ())
        path = _json_path(loc)
        tag = _unknown_block_tag(err)
        if tag is not None:
            text = (
                f"unknown report block {tag!r}. "
                f"Valid block types: {', '.join(sorted(_BLOCK_TYPES))}."
            )
        elif str(err.get("type") or "") == "extra_forbidden":
            text = f"Extra field is not allowed. {_BLOCK_FIELD_HELP}"
        else:
            text = str(err.get("msg") or "invalid")
        messages.append(f"{path}: {text}" if path else text)
    return messages


def _unknown_block_tag(err: dict[str, Any]) -> str | None:
    kind = str(err.get("type") or "")
    mismatched = "does not match any of the expected tags" in str(err.get("msg") or "")
    if kind not in {"union_tag_invalid", "union_tag_not_found", "literal_error"} and not mismatched:
        return None
    ctx = err.get("ctx") or {}
    if isinstance(ctx, dict) and ctx.get("tag") not in (None, ""):
        return str(ctx.get("tag"))
    raw = err.get("input")
    if isinstance(raw, dict) and raw.get("type") not in (None, ""):
        return str(raw.get("type"))
    if kind == "literal_error" and isinstance(raw, str):
        return raw
    return ""


def _lead_set(leads: Iterable[str] | None, allowed_links: list[dict[str, Any]]) -> set[str]:
    names = {item.lower() for item in STANDARD_LEADS}
    for item in leads or []:
        text = str(item).strip()
        if text:
            names.add(text.lower())
    names.update(leads_from_allowed_links(allowed_links))
    return names


def _iter_strings(value: Any, path: str) -> Iterable[tuple[str, str]]:
    if isinstance(value, str):
        if path.rsplit(".", 1)[-1] != "type":
            yield path, value
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "type":
                continue
            child = f"{path}.{key}" if path else str(key)
            yield from _iter_strings(item, child)
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            yield from _iter_strings(item, f"{path}[{index}]")


def _validate_text_fields(
    blocks: list[dict[str, Any]],
    *,
    allowed: list[dict[str, Any]],
    allowed_keys: set[tuple[str, str]],
    window: set[int],
    leads: set[str],
    window_start_s: float | None,
    window_end_s: float | None,
) -> list[str]:
    errors: list[str] = []
    for path, text in _iter_strings(blocks, "blocks"):
        for match in _LINK_RE.finditer(text):
            link = parse_href(match.group(2))
            scheme = str(link.get("scheme") or "")
            ident = str(link.get("id") or "")
            if scheme not in ALLOWED_SCHEMES:
                errors.append(
                    f"{path}: Unknown report link scheme: {scheme or '(empty)'}. "
                    f"Valid schemes: {_id_list(sorted(ALLOWED_SCHEMES))}."
                )
                continue
            if scheme != "ecg" and (scheme, ident) not in allowed_keys:
                errors.append(f"{path}: Unknown report link {scheme}:{ident}")
            for message in _validate_query(
                link.get("query") or {},
                window=window,
                leads=leads,
                window_start_s=window_start_s,
                window_end_s=window_end_s,
                scheme=scheme,
                ident=ident,
            ):
                errors.append(f"{path}: {message}")
        for token in _BRACE_TOKEN.findall(text):
            if not _brace_allowed(token, allowed):
                errors.append(f"{path}: Unknown brace token {{{token}}}")
    return errors


def _brace_allowed(token: str, allowed_links: list[dict[str, Any]]) -> bool:
    needle = str(token).strip()
    if not needle:
        return False
    for link in allowed_links:
        if needle in {
            str(link.get("id") or ""),
            str(link.get("label") or ""),
            str(link.get("href") or ""),
        }:
            return True
        href = str(link.get("href") or "")
        if ":" in href:
            ident = href.split(":", 1)[1].split("?", 1)[0]
            if needle == ident:
                return True
    return False


def _validate_query(
    query: dict[str, Any],
    *,
    window: set[int],
    leads: set[str],
    window_start_s: float | None,
    window_end_s: float | None,
    scheme: str,
    ident: str,
) -> list[str]:
    errors: list[str] = []
    if not isinstance(query, dict):
        return ["Invalid report link query"]
    if "beats" in query:
        beats_text = str(query.get("beats") or "").strip()
        if beats_text.lower() == EMPTY_BEATS:
            ordinals, err = set(), None
        else:
            ordinals, err = parse_beats_spec(beats_text)
        if err:
            errors.append(err)
        elif ordinals is not None:
            bad = sorted(o for o in ordinals if o not in window)
            if bad:
                beats, _windows = _bounds_text(window, None)
                errors.append(
                    f"Out-of-window beats {bad[0]} in {scheme}:{ident or query.get('lead') or ''}. "
                    f"Valid beats: {beats}."
                )
    if "lead" in query or (scheme == "ecg" and ident):
        lead = str(query.get("lead") or ident or "")
        if lead and lead.lower() not in leads:
            errors.append(f"Unknown lead {lead}. Valid leads: {_id_list(sorted(leads))}.")
    if "t" in query:
        errors.extend(_validate_t(str(query.get("t") or ""), window_start_s, window_end_s))
    return errors


def _has_id(allowed_keys: set[tuple[str, str]], ident: str, schemes: tuple[str, ...]) -> bool:
    return any((scheme, ident) in allowed_keys for scheme in schemes)


_VALID_LABEL = {
    "feature": "features",
    "rule": "rules",
    "node": "nodes",
    "diagnosis": "diagnoses",
    "patient": "patient fields",
    "source": "sources",
    "lead": "leads",
    "changed id": "ids",
}

_BLOCK_FIELD_HELP = (
    "A trend block accepts type, feature, range, and an optional comment. "
    "Leave events empty; code fills them from stored sessions. "
    "A changed block accepts type and an optional comment. "
    "Leave items empty; code fills them from stored sessions. "
    "A gauge block accepts type, feature, patient, rule, unit, and group. "
    "Valid block types: " + ", ".join(sorted(_BLOCK_TYPES)) + "."
)


def _id_list(ids: Iterable[str]) -> str:
    shown: list[str] = []
    for item in ids:
        text = str(item).strip()
        if text and text not in shown:
            shown.append(text)
    return ", ".join(shown) if shown else "(none)"


def _ids_for(
    allowed_keys: set[tuple[str, str]],
    schemes: tuple[str, ...],
) -> list[str]:
    found: list[str] = []
    for scheme, link_id in sorted(allowed_keys):
        if scheme in schemes and link_id and link_id not in found:
            found.append(link_id)
    return found


def trend_range_help(*, beats: str, windows: str) -> str:
    """The three range forms and the beat and window bounds an agent can use."""
    return (
        "Valid ranges: a beat span such as 2-8 "
        f"(beats {beats}), windows:0-1 (windows {windows}), "
        "or all for the whole recording."
    )


def _bounds_text(window: set[int], n_windows: int | None) -> tuple[str, str]:
    if window:
        lo, hi = min(window), max(window)
        beats = f"{lo}-{hi}" if lo != hi else str(lo)
    else:
        beats = "(none)"
    if n_windows is None:
        windows = "indexes start at 0"
    elif n_windows <= 0:
        windows = "(none)"
    elif n_windows == 1:
        windows = "0"
    else:
        windows = f"0-{n_windows - 1}"
    return beats, windows


def _unknown_id(
    allowed_keys: set[tuple[str, str]],
    ident: str,
    schemes: tuple[str, ...],
    label: str,
) -> str | None:
    if _has_id(allowed_keys, ident, schemes):
        return None
    plural = _VALID_LABEL.get(label, f"{label}s")
    return f"Unknown {label} {ident}. Valid {plural}: {_id_list(_ids_for(allowed_keys, schemes))}."


def _quotes_for(
    node_quotes: dict[str, list[dict[str, Any]]],
    node_id: str,
    source_id: str | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in node_quotes.get(node_id) or []:
        if not isinstance(row, dict):
            continue
        if source_id is not None and str(row.get("source_id") or "") != source_id:
            continue
        rows.append(row)
    return rows


def _require_linked(
    errors: list[str],
    path: str,
    allowed_keys: set[tuple[str, str]],
    ident: str,
    schemes: tuple[str, ...],
    *,
    missing: str,
    label: str,
) -> None:
    text = str(ident or "").strip()
    if not text:
        errors.append(f"{path}: {missing}")
        return
    message = _unknown_id(allowed_keys, text, schemes, label)
    if message:
        errors.append(f"{path}: {message}")


def _check_scheme_id(
    errors: list[str],
    path: str,
    allowed_keys: set[tuple[str, str]],
    scheme: str,
    ident: str,
    *,
    bare_label: str,
) -> None:
    if scheme:
        if scheme not in ALLOWED_SCHEMES:
            errors.append(
                f"{path}: Unknown report link scheme: {scheme}. "
                f"Valid schemes: {_id_list(sorted(ALLOWED_SCHEMES))}."
            )
            return
        if (scheme, ident) not in allowed_keys:
            errors.append(
                f"{path}: Unknown report link {scheme}:{ident}. "
                f"Valid {scheme}s: {_id_list(_ids_for(allowed_keys, (scheme,)))}."
            )
        return
    if not any(link_id == ident for _, link_id in allowed_keys):
        plural = _VALID_LABEL.get(bare_label, f"{bare_label}s")
        errors.append(
            f"{path}: Unknown {bare_label} {ident}. "
            f"Valid {plural}: {_id_list(link_id for _scheme, link_id in sorted(allowed_keys))}."
        )


def _validate_trend_range(
    spec: str,
    window: set[int],
    *,
    n_windows: int | None = None,
) -> list[str]:
    beats, windows = _bounds_text(window, n_windows)
    help_text = trend_range_help(beats=beats, windows=windows)
    text = str(spec or "").strip()
    if not text or text.lower() == "all":
        return []
    lower = text.lower()
    if lower.startswith("samples:"):
        return [f"Unknown range form {text!r}. {help_text}"]
    if lower.startswith("windows:"):
        ordinals, err = parse_beats_spec(text.split(":", 1)[1])
        if err or ordinals is None:
            return [f"{err or 'Invalid windows range'}. {help_text}"]
        if n_windows is not None and n_windows > 0 and ordinals is not None:
            bad = sorted(item for item in ordinals if item < 0 or item >= n_windows)
            if bad:
                return [f"Out-of-range windows {bad[0]}. {help_text}"]
        return []
    ordinals, err = parse_beats_spec(text)
    if err or ordinals is None:
        return [f"{err or 'Invalid range'}. {help_text}"]
    bad = sorted(item for item in ordinals if item not in window)
    if bad:
        return [f"Out-of-window beats {bad[0]}. {help_text}"]
    return []


def _validate_optional_rule(
    block: dict[str, Any],
    path: str,
    allowed_keys: set[tuple[str, str]],
    errors: list[str],
) -> None:
    rule_id = str(block.get("rule") or "").strip()
    if not rule_id:
        return
    message = _unknown_id(allowed_keys, rule_id, ("rule", "node"), "rule")
    if message:
        errors.append(f"{path}.rule: {message}")


def _validate_evidence(
    block: dict[str, Any],
    path: str,
    allowed_keys: set[tuple[str, str]],
    node_quotes: dict[str, list[dict[str, Any]]],
    errors: list[str],
) -> None:
    diagnosis = str(block.get("diagnosis") or "").strip()
    _require_linked(
        errors,
        f"{path}.diagnosis",
        allowed_keys,
        diagnosis,
        ("node",),
        missing="evidence requires diagnosis",
        label="diagnosis",
    )
    _validate_optional_rule(block, path, allowed_keys, errors)
    node_id = str(block.get("node") or "").strip()
    if node_id:
        message = _unknown_id(allowed_keys, node_id, ("node",), "node")
        if message:
            errors.append(f"{path}.node: {message}")
    for index, feature_id in enumerate(_str_list(block.get("features"))):
        message = _unknown_id(allowed_keys, feature_id, ("feature", "node"), "feature")
        if message:
            errors.append(f"{path}.features[{index}]: {message}")
    for index, field in enumerate(_str_list(block.get("patient"))):
        message = _unknown_id(allowed_keys, field, ("patient", "node"), "patient")
        if message:
            errors.append(f"{path}.patient[{index}]: {message}")
    quote_node = node_id or diagnosis
    if quote_node and _has_id(allowed_keys, quote_node, ("node",)):
        if not _quotes_for(node_quotes, quote_node):
            errors.append(f"{path}: Evidence node {quote_node} has no stored quote")


def _validate_confidence(
    block: dict[str, Any],
    path: str,
    allowed_keys: set[tuple[str, str]],
    node_quotes: dict[str, list[dict[str, Any]]],
    errors: list[str],
) -> None:
    node_id = str(block.get("node") or "").strip()
    source_id = block.get("source")
    source_text = str(source_id or "").strip() if source_id is not None else ""
    _require_linked(
        errors,
        f"{path}.node",
        allowed_keys,
        node_id,
        ("node",),
        missing="confidence requires node",
        label="node",
    )
    if not node_id:
        return
    if source_id is None or not source_text:
        return
    _require_linked(
        errors,
        f"{path}.source",
        allowed_keys,
        source_text,
        ("source", "quote"),
        missing="confidence requires source",
        label="source",
    )
    if not _has_id(allowed_keys, node_id, ("node",)):
        return
    if not _has_id(allowed_keys, source_text, ("source", "quote")):
        return
    stored = _quotes_for(node_quotes, node_id, source_text)
    if not stored:
        errors.append(f"{path}: Confidence quote {source_text} is not stored on node {node_id}")
        return
    if not any(row.get("states_certainty") is True for row in stored if isinstance(row, dict)):
        errors.append(
            f"{path}: Confidence quote {source_text} is not marked states_certainty on node {node_id}"
        )


def _validate_widget(
    block: dict[str, Any],
    path: str,
    *,
    allowed_keys: set[tuple[str, str]],
    window: set[int],
    leads: set[str],
    node_quotes: dict[str, list[dict[str, Any]]],
    errors: list[str],
    n_windows: int | None = None,
) -> None:
    kind = str(block.get("type") or "")
    if kind == "evidence":
        _validate_evidence(block, path, allowed_keys, node_quotes, errors)
        return
    if kind == "trend":
        _require_linked(
            errors,
            f"{path}.feature",
            allowed_keys,
            str(block.get("feature") or ""),
            ("feature", "node"),
            missing="trend requires feature",
            label="feature",
        )
        for message in _validate_trend_range(str(block.get("range") or ""), window, n_windows=n_windows):
            errors.append(f"{path}.range: {message}")
        events = block.get("events") if isinstance(block.get("events"), list) else []
        if events:
            errors.append(
                f"{path}.events: trend events are computed from stored sessions. "
                "Leave events empty. You may set comment."
            )
        return
    if kind == "impression":
        _require_linked(
            errors,
            f"{path}.diagnosis",
            allowed_keys,
            str(block.get("diagnosis") or ""),
            ("node",),
            missing="impression requires diagnosis",
            label="diagnosis",
        )
        if not str(block.get("text") or "").strip():
            errors.append(f"{path}.text: impression requires text")
        return
    if kind == "strip":
        if not str(block.get("lead") or "").strip():
            errors.append(f"{path}.lead: strip requires lead")
        if not _int_list(block.get("beats")):
            errors.append(f"{path}.beats: strip requires beats")
        _validate_optional_rule(block, path, allowed_keys, errors)
        return
    if kind == "leads":
        _validate_leads(block, path, allowed_keys, leads, errors)
        return
    if kind == "gauge":
        _validate_gauge(block, path, allowed_keys, errors)
        return
    if kind == "changed":
        _validate_changed(block, path, allowed_keys, errors)
        return
    if kind == "confidence":
        _validate_confidence(block, path, allowed_keys, node_quotes, errors)


def _validate_leads(
    block: dict[str, Any],
    path: str,
    allowed_keys: set[tuple[str, str]],
    leads: set[str],
    errors: list[str],
) -> None:
    groups = block.get("groups") if isinstance(block.get("groups"), list) else []
    if not groups:
        errors.append(f"{path}.groups: leads requires groups")
        return
    names: set[str] = set()
    valid = True
    for index, group in enumerate(groups):
        if not isinstance(group, dict):
            errors.append(f"{path}.groups[{index}]: Invalid lead group")
            valid = False
            continue
        name = str(group.get("name") or "").strip()
        lead_names = _str_list(group.get("leads"))
        if not name or not lead_names:
            errors.append(f"{path}.groups[{index}]: Invalid lead group {name or group!r}")
            valid = False
            continue
        names.add(name)
        for lead in lead_names:
            if lead.lower() not in leads:
                errors.append(
                    f"{path}.groups[{index}].leads: Unknown lead {lead}. "
                    f"Valid leads: {_id_list(sorted(leads))}."
                )
    if not valid and not names:
        return
    for name in _str_list(block.get("met")):
        if name not in names:
            errors.append(
                f"{path}.met: Unknown lead group {name}. Valid groups: {_id_list(sorted(names))}."
            )
    _validate_optional_rule(block, path, allowed_keys, errors)


def _validate_gauge(
    block: dict[str, Any],
    path: str,
    allowed_keys: set[tuple[str, str]],
    errors: list[str],
) -> None:
    _require_linked(
        errors,
        f"{path}.feature",
        allowed_keys,
        str(block.get("feature") or ""),
        ("feature", "node"),
        missing="gauge requires feature",
        label="feature",
    )
    for index, field in enumerate(_str_list(block.get("patient"))):
        message = _unknown_id(allowed_keys, field, ("patient", "node"), "patient")
        if message:
            errors.append(f"{path}.patient[{index}]: {message}")
    _validate_optional_rule(block, path, allowed_keys, errors)


def _validate_changed(
    block: dict[str, Any],
    path: str,
    allowed_keys: set[tuple[str, str]],
    errors: list[str],
) -> None:
    _ = allowed_keys
    items = block.get("items") if isinstance(block.get("items"), list) else []
    if items:
        errors.append(
            f"{path}.items: changed items are computed from stored sessions. "
            "Leave items empty. You may set comment."
        )


def _count_block_type(blocks: list[Any], kind: str) -> int:
    total = 0
    for block in blocks:
        if not isinstance(block, dict):
            continue
        if block.get("type") == kind:
            total += 1
        children = block.get("blocks")
        if isinstance(children, list):
            total += _count_block_type(children, kind)
    return total


def _missing_field_meta(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for row in payload.get("fields") or []:
        if not isinstance(row, dict):
            continue
        for key in ("id", "subject_key"):
            name = str(row.get(key) or "").strip()
            if name:
                found[name] = row
    return found


def _apply_missing_meta(raw_fields: Any, meta: dict[str, dict[str, Any]]) -> None:
    if not isinstance(raw_fields, list):
        return
    for field in raw_fields:
        if not isinstance(field, dict):
            continue
        row = meta.get(str(field.get("id") or "").strip())
        if row is None:
            continue
        canonical = str(row.get("id") or "").strip()
        if canonical:
            field["id"] = canonical
        for key in ("label", "datatype", "unit", "subject_key", "description"):
            field[key] = str(row.get(key) or "")


def _validate_one_missing(
    raw: dict[str, Any],
    parsed: dict[str, Any],
    path: str,
    *,
    missing_probe: Any,
    errors: list[str],
) -> None:
    entries = parsed.get("entries") if isinstance(parsed.get("entries"), list) else []
    raw_entries = raw.get("entries") if isinstance(raw.get("entries"), list) else []
    if not entries:
        errors.append(
            f"{path}: A missing block needs at least one entry. "
            "Each entry is one field id or a combination of field ids from inspect_missing."
        )
        return
    for index, entry in enumerate(entries):
        entry_path = f"{path}.entries[{index}]"
        fields = entry.get("fields") if isinstance(entry, dict) and isinstance(entry.get("fields"), list) else []
        if not fields:
            errors.append(
                f"{entry_path}: An entry needs at least one field. "
                "Call inspect_missing and copy a field id, or a combination of ids, into fields."
            )
            continue
        ids: list[str] = []
        blank = False
        for field_index, field in enumerate(fields):
            ident = str(field.get("id") or "").strip() if isinstance(field, dict) else ""
            if not ident:
                errors.append(
                    f"{entry_path}.fields[{field_index}]: Each field needs an id from inspect_missing."
                )
                blank = True
                continue
            ids.append(ident)
        if blank:
            continue
        if len(ids) > _MAX_MISSING_FIELDS:
            errors.append(
                f"{entry_path}: An entry can name at most {_MAX_MISSING_FIELDS} patient fields "
                f"(found {len(ids)}). Split this combination into smaller entries."
            )
            continue
        if len(ids) != len(set(ids)):
            errors.append(f"{entry_path}: This entry repeats a field. Name each field once.")
            continue
        if missing_probe is None:
            continue
        try:
            payload = missing_probe(ids)
        except Exception as exc:
            errors.append(f"{entry_path}: Could not probe these fields ({exc}). Call inspect_missing and fix the entry.")
            continue
        if not isinstance(payload, dict):
            errors.append(f"{entry_path}: Could not probe these fields. Call inspect_missing and fix the entry.")
            continue
        if payload.get("ok") is False:
            errors.append(f"{entry_path}: {payload.get('error') or 'These fields cannot be requested.'}")
            continue
        if not payload.get("changed"):
            shown = ", ".join(ids)
            errors.append(
                f"{entry_path}: Patient fields [{shown}] would not change any rule or diagnosis. "
                "Call inspect_missing with a different field or a combination, then replace this entry or remove it."
            )
            continue
        meta = _missing_field_meta(payload)
        raw_entry = raw_entries[index] if index < len(raw_entries) and isinstance(raw_entries[index], dict) else None
        if raw_entry is not None:
            _apply_missing_meta(raw_entry.get("fields"), meta)


def _validate_missing_blocks(
    raw_blocks: list[Any],
    parsed_blocks: list[Any],
    path: str,
    *,
    missing_probe: Any,
    errors: list[str],
    count_limit: bool = True,
) -> None:
    if count_limit:
        count = _count_block_type(parsed_blocks, "missing")
        if count > _MAX_MISSING_BLOCKS:
            errors.append(
                f"blocks: At most {_MAX_MISSING_BLOCKS} missing blocks are allowed (found {count}). "
                "Remove the extra missing blocks."
            )
    for index, parsed in enumerate(parsed_blocks):
        if not isinstance(parsed, dict):
            continue
        here = f"{path}[{index}]"
        raw = raw_blocks[index] if index < len(raw_blocks) and isinstance(raw_blocks[index], dict) else {}
        if parsed.get("type") == "missing":
            _validate_one_missing(raw, parsed, here, missing_probe=missing_probe, errors=errors)
        children = parsed.get("blocks")
        raw_children = raw.get("blocks") if isinstance(raw.get("blocks"), list) else []
        if isinstance(children, list):
            _validate_missing_blocks(
                raw_children,
                children,
                f"{here}.blocks",
                missing_probe=missing_probe,
                errors=errors,
                count_limit=False,
            )


def _walk_blocks(
    blocks: list[dict[str, Any]],
    path: str,
    *,
    allowed_keys: set[tuple[str, str]],
    window: set[int],
    leads: set[str],
    node_quotes: dict[str, list[dict[str, Any]]],
    errors: list[str],
    n_windows: int | None = None,
) -> None:
    beat_lo, _window_text = _bounds_text(window, None)
    for index, block in enumerate(blocks):
        if not isinstance(block, dict):
            continue
        here = f"{path}[{index}]"
        beats = _int_list(block.get("beats"))
        if beats:
            bad = sorted(item for item in beats if item not in window)
            if bad:
                errors.append(f"{here}.beats: Out-of-window beats {bad[0]}. Valid beats: {beat_lo}.")
        lead = str(block.get("lead") or "").strip()
        if lead and lead.lower() not in leads:
            errors.append(f"{here}.lead: Unknown lead {lead}. Valid leads: {_id_list(sorted(leads))}.")
        if block.get("type") == "quote":
            source_id = str(block.get("source") or block.get("id") or "").strip()
            if not source_id:
                errors.append(
                    f"{here}.source: quote requires source. "
                    f"Valid sources: {_id_list(_ids_for(allowed_keys, ('source', 'quote')))}."
                )
            elif ("source", source_id) not in allowed_keys and ("quote", source_id) not in allowed_keys:
                errors.append(
                    f"{here}.source: Unknown report quote source {source_id}. "
                    f"Valid sources: {_id_list(_ids_for(allowed_keys, ('source', 'quote')))}."
                )
        _validate_widget(
            block,
            here,
            allowed_keys=allowed_keys,
            window=window,
            leads=leads,
            node_quotes=node_quotes,
            errors=errors,
            n_windows=n_windows,
        )
        children = block.get("blocks")
        if isinstance(children, list):
            _walk_blocks(
                children,
                f"{here}.blocks",
                allowed_keys=allowed_keys,
                window=window,
                leads=leads,
                node_quotes=node_quotes,
                errors=errors,
                n_windows=n_windows,
            )


def _str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _int_list(value: Any) -> list[int]:
    if not isinstance(value, list):
        return []
    ordinals: list[int] = []
    for item in value:
        try:
            ordinals.append(int(item))
        except (TypeError, ValueError):
            continue
    return ordinals


def _validate_t(spec: str, window_start_s: float | None, window_end_s: float | None) -> list[str]:
    text = spec.strip()
    if not text:
        return ["Invalid t query"]
    if window_start_s is None or window_end_s is None:
        return []
    try:
        if "-" in text:
            left, right = [bit.strip() for bit in text.split("-", 1)]
            start, end = float(left), float(right)
            if end < start:
                start, end = end, start
        else:
            start = end = float(text)
    except ValueError:
        return [f"Invalid t query {spec!r}"]
    win_start, win_end = float(window_start_s), float(window_end_s)
    if end < win_start or start > win_end:
        return [f"t query {spec} is outside the analysis window"]
    return []


def diagnosis_snapshot(ranking: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Math ranking reduced to the fields later runs compare."""
    rows: list[dict[str, Any]] = []
    for item in ranking or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        peaks: list[int] = []
        for peak in item.get("active_r_peaks") or []:
            try:
                peaks.append(int(peak))
            except (TypeError, ValueError):
                continue
        rows.append(
            {
                "name": name,
                "active": bool(item.get("active")) or bool(peaks),
                "active_r_peaks": peaks,
            }
        )
    return rows


UNATTRIBUTED_KEY = "unattributed"


def feature_snapshot(
    visualization: list[dict[str, Any]] | None,
    beats: list[dict[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    """Feature name to ``{r_peak: value}`` for the beats in this run.

    Values without beat ids sit under ``UNATTRIBUTED_KEY`` as a list; they are never keyed to a beat.
    """
    peaks: list[int] = []
    for beat in beats or []:
        if not isinstance(beat, dict):
            peaks.append(-1)
            continue
        try:
            peaks.append(int(beat["r_peak_sample"]))
        except (TypeError, ValueError, KeyError):
            peaks.append(-1)
    found: dict[str, dict[str, Any]] = {}

    def walk(trace: dict[str, Any]) -> None:
        name = str(trace.get("node_name") or "").strip()
        raw = trace.get("value")
        if name and isinstance(raw, list):
            split = beat_values(trace)
            bucket = found.setdefault(name, {})
            if split.unattributed:
                bucket.setdefault(UNATTRIBUTED_KEY, []).extend(split.unattributed)
            for ordinal, value in split.attributed:
                if 0 <= ordinal < len(peaks) and peaks[ordinal] >= 0:
                    bucket[str(peaks[ordinal])] = value
        elif name and raw is not None and not isinstance(raw, list):
            found.setdefault(name, {})["recording"] = raw
        for child in trace.get("components") or []:
            if isinstance(child, dict):
                walk(child)

    for rule in visualization or []:
        if not isinstance(rule, dict):
            continue
        for trace in rule.get("triggered_symptoms") or []:
            if isinstance(trace, dict):
                walk(trace)
    return found


def history_record(
    *,
    session_id: str,
    started_at: str,
    finished_at: str,
    slot_indexes: list[int],
    start_sample: int,
    end_sample: int,
    start_seconds: float,
    end_seconds: float,
    ranking: list[dict[str, Any]] | None,
    visualization: list[dict[str, Any]] | None,
    beats: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    return {
        "session_id": str(session_id),
        "started_at": str(started_at or ""),
        "finished_at": str(finished_at or ""),
        "slot_indexes": [int(index) for index in slot_indexes],
        "start_sample": int(start_sample),
        "end_sample": int(end_sample),
        "start_seconds": float(start_seconds),
        "end_seconds": float(end_seconds),
        "diagnoses": diagnosis_snapshot(ranking),
        "features": feature_snapshot(visualization, beats),
    }


def _format_history_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return format(value, "g")
    return str(value)


def _history_in_range(
    later: dict[str, Any],
    peak_key: str,
    parsed: dict[str, Any],
    slot_order: list[int],
    peak_ordinals: dict[int, int],
) -> bool:
    kind = str(parsed.get("kind") or "all")
    if kind == "all":
        return True
    if kind == "windows":
        wanted = set(parsed.get("indexes") or [])
        ordinals = [slot_order.index(int(slot)) for slot in (later.get("slot_indexes") or []) if int(slot) in slot_order]
        return any(ordinal in wanted for ordinal in ordinals)
    if kind == "beats":
        wanted = set(parsed.get("ordinals") or [])
        try:
            peak = int(peak_key)
        except (TypeError, ValueError):
            return False
        ordinal = peak_ordinals.get(peak)
        return ordinal in wanted if ordinal is not None else False
    return True


def _trend_events(
    feature: str,
    range_spec: str,
    rows: list[dict[str, Any]],
    slot_order: list[int],
    peak_ordinals: dict[int, int],
) -> list[dict[str, str]]:
    from reasoning.diagnosis_timeline import parse_trend_range

    parsed = parse_trend_range(range_spec or "all")
    if parsed.get("error"):
        parsed = {"kind": "all"}
    events: list[dict[str, str]] = []
    for earlier, later in zip(rows, rows[1:]):
        before = (earlier.get("features") or {}).get(feature) or {}
        after = (later.get("features") or {}).get(feature) or {}
        if not isinstance(before, dict) or not isinstance(after, dict):
            continue
        for key, old in before.items():
            if key not in after or old == after[key]:
                continue
            if not _history_in_range(later, str(key), parsed, slot_order, peak_ordinals):
                continue
            finished = str(later.get("finished_at") or "").strip()
            at = "this run" if later.get("_current") and not finished else (finished or "this run")
            events.append({"at": at, "label": f"{_format_history_value(old)} → {_format_history_value(after[key])}"})
    return events


def _changed_items(previous: dict[str, Any] | None, current: dict[str, Any] | None) -> list[dict[str, str]]:
    if not isinstance(previous, dict) or not isinstance(current, dict):
        return []
    items: list[dict[str, str]] = []
    prev_dx = {
        str(item.get("name")): item
        for item in (previous.get("diagnoses") or [])
        if isinstance(item, dict) and item.get("name")
    }
    cur_dx = {
        str(item.get("name")): item
        for item in (current.get("diagnoses") or [])
        if isinstance(item, dict) and item.get("name")
    }
    names = list(prev_dx) + [name for name in cur_dx if name not in prev_dx]
    for name in names:
        before = prev_dx.get(name) or {}
        after = cur_dx.get(name) or {}
        before_peaks = sorted(int(peak) for peak in (before.get("active_r_peaks") or []))
        after_peaks = sorted(int(peak) for peak in (after.get("active_r_peaks") or []))
        before_active = bool(before.get("active"))
        after_active = bool(after.get("active"))
        if not before_active and after_active:
            items.append({"scheme": "node", "id": name, "change": "enabled"})
        elif before_active and not after_active:
            items.append({"scheme": "node", "id": name, "change": "disabled"})
        elif before_active and after_active and before_peaks != after_peaks:
            items.append({"scheme": "node", "id": name, "change": "peaks changed"})
    prev_features = previous.get("features") if isinstance(previous.get("features"), dict) else {}
    cur_features = current.get("features") if isinstance(current.get("features"), dict) else {}
    for name in sorted(set(prev_features) | set(cur_features)):
        if prev_features.get(name) != cur_features.get(name):
            items.append({"scheme": "feature", "id": str(name), "change": "value changed"})
    return items


def apply_computed_history(
    blocks: list[Any],
    sessions: list[dict[str, Any]] | None,
    current: dict[str, Any] | None,
    *,
    peak_ordinals: dict[int, int] | None = None,
) -> list[Any]:
    """Fill trend events and changed items from stored sessions.

    ``sessions`` are earlier runs only. ``current`` is this run. The agent
    comment is left as written.
    """
    earlier = [item for item in (sessions or []) if isinstance(item, dict)]
    rows = list(earlier)
    if isinstance(current, dict):
        rows.append({**current, "_current": True})
    slot_order: list[int] = []
    for row in rows:
        for slot in row.get("slot_indexes") or []:
            try:
                index = int(slot)
            except (TypeError, ValueError):
                continue
            if index not in slot_order:
                slot_order.append(index)
    slot_order.sort()
    previous = earlier[-1] if earlier else None
    changed = _changed_items(previous, current if isinstance(current, dict) else None)
    ordinals = dict(peak_ordinals or {})

    def fill(items: list[Any]) -> list[Any]:
        filled: list[Any] = []
        for block in items:
            if not isinstance(block, dict):
                filled.append(block)
                continue
            item = dict(block)
            children = item.get("blocks")
            if isinstance(children, list):
                item["blocks"] = fill(children)
            if item.get("type") == "trend":
                item["events"] = _trend_events(
                    str(item.get("feature") or ""),
                    str(item.get("range") or "all"),
                    rows,
                    slot_order,
                    ordinals,
                )
                item["comment"] = str(item.get("comment") or "")
            elif item.get("type") == "changed":
                item["items"] = [dict(entry) for entry in changed]
                item["comment"] = str(item.get("comment") or "")
            filled.append(item)
        return filled

    return fill(list(blocks or []))
