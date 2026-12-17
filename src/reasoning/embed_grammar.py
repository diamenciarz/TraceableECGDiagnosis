"""Closed ``{{name key=value}}`` embed grammar for report markdown (R7 / §2.8).

Eleven placeable widgets plus an inline ``value`` embed that code fills from
the stored measurement or rule value, so the model does not type the number.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping

from reasoning.report_model import STANDARD_LEADS
from reasoning.case_reads import (
    candidate_ids,
    case_reads,
    feature_ids,
    rule_ids,
    split_feature_id,
    window_ordinals,
)
from reasoning.errors import tool_error
from reasoning.refs import (
    BEATS_ALL,
    canonicalize_lead,
    compact_ordinals,
    expand_beat_spec,
    parse_beat_spec,
)

PLACEABLE_WIDGETS = (
    "figure",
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
)

VALUE_EMBED = "value"
ALLOWED_EMBEDS = PLACEABLE_WIDGETS + (VALUE_EMBED,)

WIDGET_KEYS: dict[str, frozenset[str]] = {
    "figure": frozenset({"lead", "beats", "overlays"}),
    "table": frozenset({"features", "beats"}),
    "evidence": frozenset({"diagnosis", "rule", "beats"}),
    "trend": frozenset({"feature", "range"}),
    "impression": frozenset({"diagnosis"}),
    "strip": frozenset({"lead", "beats"}),
    "leads": frozenset({"leads", "met", "rule"}),
    "gauge": frozenset({"feature", "lead"}),
    "changed": frozenset({"range"}),
    "confidence": frozenset({"node"}),
    "missing": frozenset({"diagnosis"}),
    VALUE_EMBED: frozenset({"feature", "lead", "rule", "beats", "cutoff"}),
}

WIDGET_EXAMPLES: dict[str, str] = {
    "figure": "{{figure lead=II beats=2-4 overlays=qrs_duration}}",
    "table": "{{table features=qrs_duration,pr_interval beats=2-4}}",
    "evidence": "{{evidence diagnosis=Right_Bundle_Branch_Block rule=Wide_QRS_Rule beats=all}}",
    "trend": "{{trend feature=qt_interval range=0-8}}",
    "impression": "{{impression diagnosis=Right_Bundle_Branch_Block}}",
    "strip": "{{strip lead=V1 beats=2-4}}",
    "leads": "{{leads leads=V1,V2,V3 met=V1,V2 rule=Wide_QRS_Rule}}",
    "gauge": "{{gauge feature=qrs_duration lead=V1}}",
    "changed": "{{changed range=all}}",
    "confidence": "{{confidence node=Right_Bundle_Branch_Block}}",
    "missing": "{{missing diagnosis=Long_QT}}",
    VALUE_EMBED: "{{value feature=qrs_duration lead=V1}}",
}

WIDGET_EXAMPLES_GENERIC: dict[str, str] = {
    "figure": "{{figure lead=L beats=2-4 overlays=f}}",
    "table": "{{table features=f,g beats=2-4}}",
    "evidence": "{{evidence diagnosis=X rule=R beats=all}}",
    "trend": "{{trend feature=f range=0-8}}",
    "impression": "{{impression diagnosis=X}}",
    "strip": "{{strip lead=L beats=2-4}}",
    "leads": "{{leads leads=L1,L2,L3 met=L1,L2 rule=R}}",
    "gauge": "{{gauge feature=f lead=L}}",
    "changed": "{{changed range=all}}",
    "confidence": "{{confidence node=X}}",
    "missing": "{{missing diagnosis=Y}}",
    VALUE_EMBED: "{{value feature=f lead=L}}",
}

VALUE_EXAMPLE = WIDGET_EXAMPLES[VALUE_EMBED]


def embed_examples_for(config: Mapping[str, Any] | None = None) -> dict[str, str]:
    if isinstance(config, Mapping) and config.get("generic_embed_examples"):
        return dict(WIDGET_EXAMPLES_GENERIC)
    return dict(WIDGET_EXAMPLES)


def value_embed_token(
    *,
    feature: str = "",
    lead: str = "",
    rule: str = "",
    beats: str = "",
    cutoff: bool = False,
) -> str:
    """Build one closed ``{{value ...}}`` token for previews and check errors."""
    parts: list[str] = [VALUE_EMBED]
    feature_name = str(feature or "").strip()
    lead_name = str(lead or "").strip()
    rule_name = str(rule or "").strip()
    beats_spec = str(beats or "").strip()
    if feature_name:
        parts.append(f"feature={feature_name}")
    if lead_name:
        parts.append(f"lead={lead_name}")
    if rule_name and not feature_name:
        parts.append(f"rule={rule_name}")
    if beats_spec and not cutoff:
        parts.append(f"beats={beats_spec}")
    if cutoff and rule_name and not feature_name:
        parts.append("cutoff=true")
    if len(parts) == 1:
        return VALUE_EXAMPLE
    return "{{" + " ".join(parts) + "}}"

_EMBED_RE = re.compile(r"\{\{([a-z]+)((?:\s+[a-z_]+=[^\s}]+)*)\}\}")
_ANY_DOUBLE_BRACE_RE = re.compile(r"\{\{.*?\}\}", re.DOTALL)
_KV_RE = re.compile(r"([a-z_]+)=([^\s}]+)")
_EVIDENCE_RE = re.compile(r"\[E(\d+)\]")
_DIAG_LINK_RE = re.compile(r"\[\[([^\]]+)\]\]")
_SINGLE_BRACE = re.compile(r"(?<!\{)\{(?!\{)|(?<!\})\}(?!\})")


@dataclass(frozen=True)
class EmbedToken:
    raw: str
    name: str
    attrs: dict[str, str]
    start: int
    end: int


def find_embeds(text: str) -> list[EmbedToken]:
    """Return every ``{{...}}`` token in ``text``. Single braces are ignored."""
    found: list[EmbedToken] = []
    for match in _EMBED_RE.finditer(str(text or "")):
        name = match.group(1).strip()
        attrs = _parse_attrs(match.group(2) or "")
        found.append(
            EmbedToken(
                raw=match.group(0),
                name=name,
                attrs=attrs,
                start=match.start(),
                end=match.end(),
            )
        )
    return found


def _parse_attrs(chunk: str) -> dict[str, str]:
    attrs: dict[str, str] = {}
    for key, value in _KV_RE.findall(chunk or ""):
        attrs[str(key).strip()] = str(value).strip()
    return attrs


def feature_stems(case: Mapping[str, Any] | None) -> list[str]:
    stems: set[str] = set()
    for name in feature_ids(case):
        stem, _lead = split_feature_id(name)
        if stem:
            stems.add(stem)
    return sorted(stems)


def allowed_leads() -> list[str]:
    return list(STANDARD_LEADS)


def validate_embed(
    token: EmbedToken,
    *,
    case: Mapping[str, Any] | None,
    candidates: list[str] | None = None,
    config: Mapping[str, Any] | None = None,
) -> str | None:
    """Return a recoverable ``Error: ...`` string, or ``None`` when the embed is valid."""
    examples = embed_examples_for(config)
    value_example = examples.get(VALUE_EMBED, VALUE_EXAMPLE)
    if token.name not in ALLOWED_EMBEDS:
        return tool_error(
            "widget",
            f"{token.name} is not a placeable widget",
            ", ".join(ALLOWED_EMBEDS),
        )
    allowed_keys = WIDGET_KEYS[token.name]
    unknown = sorted(set(token.attrs) - allowed_keys)
    if unknown:
        return tool_error(
            "embed",
            f"unknown key {unknown[0]} for {token.name}",
            ", ".join(sorted(allowed_keys)),
        )
    if token.name == VALUE_EMBED:
        has_feature = bool(str(token.attrs.get("feature") or "").strip())
        has_rule = bool(str(token.attrs.get("rule") or "").strip())
        if not has_feature and not has_rule:
            return tool_error(
                "feature",
                "value embed is incomplete",
                value_example,
            )
        cutoff_attr = str(token.attrs.get("cutoff") or "").strip().lower()
        if "cutoff" in token.attrs and (cutoff_attr != "true" or not has_rule or has_feature):
            return tool_error(
                "cutoff",
                "cutoff=true goes only on a rule token, as {{value rule=R cutoff=true}}",
                "{{value rule=R cutoff=true}}",
            )
        if cutoff_attr == "true" and str(token.attrs.get("beats") or "").strip():
            return tool_error(
                "cutoff",
                "a cut-off has no beats; a token is either an output or its cut-off",
                "{{value rule=R cutoff=true}}",
            )
    else:
        required = _required_keys(token.name)
        missing = [key for key in required if not str(token.attrs.get(key) or "").strip()]
        if missing:
            example = examples[token.name]
            return tool_error(
                missing[0],
                f"{token.name} embed is incomplete",
                example,
            )
    feature_name = str(token.attrs.get("feature") or token.attrs.get("features") or "").strip()
    if token.name == "table":
        parts = [item.strip() for item in feature_name.split(",") if item.strip()]
        for part in parts:
            err = _validate_feature_name(part, case, examples=examples)
            if err:
                return err
    elif token.name in {"gauge", "trend"} or (token.name == VALUE_EMBED and feature_name):
        err = _rule_typed_as_feature(token, feature_name, case) or _validate_feature_name(
            feature_name, case, examples=examples
        )
        if err:
            return err
    if token.name in {"strip", "figure", "gauge", "leads", VALUE_EMBED}:
        lead = str(token.attrs.get("lead") or "").strip()
        if lead:
            err = _validate_lead(lead, examples=examples)
            if err:
                return err
        if token.name == "leads":
            for lead_name in _split_csv(token.attrs.get("leads") or ""):
                err = _validate_lead(lead_name, examples=examples)
                if err:
                    return err
            for lead_name in _split_csv(token.attrs.get("met") or ""):
                err = _validate_lead(lead_name, examples=examples)
                if err:
                    return err
    for key in ("beats", "range"):
        spec = str(token.attrs.get(key) or "").strip()
        if spec and spec.lower() != BEATS_ALL:
            canonical, beat_err = parse_beat_spec(spec)
            if beat_err or canonical is None:
                return tool_error(key, beat_err or "invalid beat range", "all, 2-4, 0,1")
            window = window_ordinals(case)
            allowed_beats = compact_ordinals(window) if window else "(none)"
            _ordinals, expand_err = expand_beat_spec(spec, window)
            if expand_err:
                return tool_error(key, expand_err, f"all, {allowed_beats}")
    cand = candidates if candidates is not None else candidate_ids(case)
    cand_set = set(cand)
    if token.name in {"missing", "impression", "evidence"}:
        dx = str(token.attrs.get("diagnosis") or "").strip()
        if dx and dx not in cand_set:
            return tool_error("diagnosis", f"{dx} is not a candidate", cand or ["(none)"])
    if token.name == "confidence":
        node = str(token.attrs.get("node") or "").strip()
        if node and node not in cand_set:
            return tool_error("node", f"{node} is not a candidate", cand or ["(none)"])
        extra = set(token.attrs) - {"node"}
        if extra:
            return tool_error(
                "confidence",
                "code fills the value (and a source only when the KB marks one); "
                "use {{confidence node=<diagnosis_id>}} only",
                examples["confidence"],
            )
    if token.name in {VALUE_EMBED, "evidence"}:
        rule = str(token.attrs.get("rule") or "").strip()
        allowed = rule_ids(case) or ["(none)"]
        if rule and rule not in set(allowed):
            return tool_error("rule", f"{rule} is not a rule", allowed)
    return None


def _rule_typed_as_feature(
    token: EmbedToken,
    name: str,
    case: Mapping[str, Any] | None,
) -> str | None:
    """``{{value feature=simple_risk_index}}``: a rule output named as a feature."""
    if token.name != VALUE_EMBED or not name:
        return None
    if name in set(feature_stems(case)) or name in set(feature_ids(case)):
        return None
    if name not in set(rule_ids(case)):
        return None
    from reasoning.value_tokens import numeric_outputs, numeric_recording_output

    if numeric_recording_output(case, name) is not None:
        fix = value_embed_token(rule=name)
    else:
        beats = compact_ordinals(numeric_outputs(case, name))
        fix = value_embed_token(rule=name, beats=beats if numeric_outputs(case, name) else "")
    return tool_error("feature", f"{name} is a rule output, not a feature", fix)


def _required_keys(name: str) -> tuple[str, ...]:
    if name == "gauge":
        return ("feature",)
    if name == "strip":
        return ("lead",)
    if name == "missing":
        return ("diagnosis",)
    if name == "impression":
        return ("diagnosis",)
    if name == "evidence":
        return ("diagnosis", "rule")
    if name == "trend":
        return ("feature",)
    if name == "table":
        return ("features",)
    if name == "confidence":
        return ("node",)
    if name == "leads":
        return ("leads", "rule")
    if name == VALUE_EMBED:
        return ("feature",)
    return ()


def _validate_feature_name(
    name: str,
    case: Mapping[str, Any] | None,
    *,
    examples: Mapping[str, str] | None = None,
) -> str | None:
    shown = dict(examples or WIDGET_EXAMPLES)
    stem = str(name or "").strip()
    if not stem:
        return tool_error("feature", "a feature name is required", shown["gauge"])
    allowed = feature_stems(case) or feature_ids(case) or ["(none)"]
    stems = set(allowed) | {split_feature_id(item)[0] for item in feature_ids(case)}
    if stem not in stems and stem not in set(feature_ids(case)):
        listed = ", ".join(sorted(stems)[:12])
        extra = "..." if len(stems) > 12 else ""
        return tool_error(
            "feature",
            f"{stem} is not a feature",
            f"{listed}{extra}. Example: {shown['gauge']}",
        )
    return None


def _validate_lead(
    lead: str,
    *,
    examples: Mapping[str, str] | None = None,
) -> str | None:
    shown = dict(examples or WIDGET_EXAMPLES)
    canonical = canonicalize_lead(lead)
    allowed = allowed_leads()
    if canonical not in allowed:
        return tool_error(
            "lead",
            f"{lead} is not a lead",
            ", ".join(allowed) + f". Example: {shown['gauge']}",
        )
    return None


def _split_csv(text: str) -> list[str]:
    return [item.strip() for item in str(text or "").split(",") if item.strip()]


def scan_markdown_refs(text: str) -> tuple[list[str], list[str]]:
    """Return evidence ids and diagnosis ids referenced in markdown."""
    evidence = [f"E{match.group(1)}" for match in _EVIDENCE_RE.finditer(str(text or ""))]
    diagnoses = [match.group(1).strip() for match in _DIAG_LINK_RE.finditer(str(text or ""))]
    return evidence, diagnoses


def unparsed_embed_spans(text: str) -> list[str]:
    """``{{...}}`` spans that are not a closed-grammar embed (single braces ignored)."""
    parsed = {(token.start, token.end) for token in find_embeds(text)}
    found: list[str] = []
    for match in _ANY_DOUBLE_BRACE_RE.finditer(str(text or "")):
        if (match.start(), match.end()) in parsed:
            continue
        found.append(match.group(0))
    return found


def contains_single_brace_tokens(text: str) -> bool:
    """True when ``text`` has ``{`` or ``}`` that are not part of ``{{`` / ``}}``."""
    return bool(_SINGLE_BRACE.search(str(text or "")))
