"""Findings built by code from the typed rows (STA-475 / R5).

The lead writes one interpretation per present row (a *slot*). Code writes the
rest of each line: the link, the label or standard wording, the beat span, the
value tokens, the cut-offs and the evidence ids. Findings is derived every time
it is read, so a re-decided row or a retired evidence id updates the line by
itself and a slot never has to restate them.

Invariant (D3): in code-owned text a digit appears only inside a ``{{value}}``
token, inside a canonical beat span, or inside a KB label or standard statement
that the number check masks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping

import networkx as nx

from reasoning.case_reads import case_reads, feature_ids, window_ordinals
from reasoning.checks import (
    CHECK_EMBEDS,
    CHECK_REFS,
    CheckIssue,
    RowAllowance,
    _evidence_items,
    _ledger_rows,
    _live_evidence_ids,
    _sole_lead_for_feature,
    write_check_issues,
)
from reasoning.citation_grammar import compact_ordinals
from reasoning.refs import BEATS_ALL
from reasoning.embed_grammar import feature_stems, find_embeds, value_embed_token
from reasoning.errors import tool_error
from reasoning.frozen_rows import _outputs_from_frozen
from reasoning.preclose import STATUS_PRESENT
from reasoning.value_tokens import (
    is_number,
    numeric_outputs,
    numeric_recording_output,
    render_value_attrs,
    rule_row,
)

CONTEXT_ID = "context"
SLOT_WIDGETS = frozenset({"value", "gauge", "missing", "changed"})
_EVIDENCE_ID_RE = re.compile(r"\s*\[E\d+\]")
_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}  # fmt: skip


@dataclass
class ScaffoldRow:
    diagnosis: str
    label: str
    bucket: str
    beats: str
    beats_source: str
    clauses: list[dict[str, Any]]
    groups: list[str]
    evidence_ids: list[str]
    allowance: RowAllowance
    slot: str = ""

    def line(self, *, with_slot: bool = True) -> str:
        parts = [f"- [[{self.diagnosis}]] {self.label}"]
        if self.beats:
            parts[0] += f"; beats {self.beats}"
        for group in self.groups:
            parts[0] += f"; {group}"
        tail = " ".join(f"[{eid}]" for eid in self.evidence_ids)
        text = f"{parts[0]} {tail}".rstrip()
        slot = self.slot.strip()
        return f"{text} {slot}" if with_slot and slot else text


@dataclass
class DerivedFindings:
    markdown: str = ""
    blocks: list[dict[str, Any]] = field(default_factory=list)
    rows: list[ScaffoldRow] = field(default_factory=list)
    not_rendered: list[dict[str, str]] = field(default_factory=list)

    def named_not_rendered(self) -> list[str]:
        return [item["diagnosis"] for item in self.not_rendered]


def present_ids(ledger: Mapping[str, Any]) -> list[str]:
    return [
        dx_id
        for dx_id, row in _ledger_rows(ledger).items()
        if str(row.get("status") or "") == STATUS_PRESENT
    ]


def _label_and_statement(
    dx_id: str,
    labels: Mapping[str, str],
    statements: Mapping[str, Any] | None,
) -> tuple[str, str]:
    """D9: the standard wording when a statement matches, else the KB label."""
    label = str(labels.get(dx_id) or dx_id)
    if statements and statements.get("available"):
        from reasoning.standard_statements import lookup_statements

        for match in lookup_statements(statements, dx_id):
            text = " ".join(str(match.get("statement_text") or "").split())
            if text:
                return text, text
    return label, ""


def _payloads(items: Mapping[str, Mapping[str, Any]], live: list[str]) -> list[tuple[str, int, dict[str, Any]]]:
    """Resolved rule payloads of the row's live evidence (list shape only)."""
    found: list[tuple[str, int, dict[str, Any]]] = []
    for eid in live:
        resolved = (items.get(eid) or {}).get("resolved")
        if not isinstance(resolved, list):
            continue
        for index, payload in enumerate(resolved):
            if isinstance(payload, dict) and str(payload.get("scheme") or "") == "rule" and payload.get("id"):
                found.append((eid, index, payload))
    return found


def _concrete(beats: Any) -> str:
    text = str(beats or "").strip()
    return "" if not text or text.lower() == BEATS_ALL else text


def _digits_and_words(texts: list[str]) -> list[float]:
    found: set[float] = set()
    for text in texts:
        found.update(float(item) for item in re.findall(r"\d+", text))
        for word in re.findall(r"[A-Za-z]+", text.replace("_", " ")):
            number = _NUMBER_WORDS.get(word.lower())
            if number is not None:
                found.add(float(number))
    return sorted(found)


def build_row(
    dx_id: str,
    *,
    case: Mapping[str, Any],
    ledger_row: Mapping[str, Any],
    items: Mapping[str, Mapping[str, Any]],
    labels: Mapping[str, str],
    statements: Mapping[str, Any] | None,
    graph: nx.DiGraph | None,
    config: Mapping[str, Any] | None,
) -> ScaffoldRow:
    from reasoning.report_render import findings_report_bucket

    plain = dict(case)
    live = _live_evidence_ids(ledger_row, items)
    payloads = _payloads(items, live)
    rule_ids = list(dict.fromkeys(str(payload["id"]) for _eid, _i, payload in payloads))

    # Fired means the rule output is True. Numeric outputs and nulls add no beats.
    fired: set[int] = set()
    speakable: set[int] = set()
    for rule in rule_ids:
        outputs = _outputs_from_frozen(rule_row(case, rule))
        speakable.update(outputs)
        fired.update(beat for beat, value in outputs.items() if value is True)
    evaluable: set[int] = set()
    for _eid, _i, payload in payloads:
        for item in payload.get("evaluable_ordinals") or []:
            try:
                evaluable.add(int(item))
            except (TypeError, ValueError):
                continue
    speakable |= evaluable
    beats = compact_ordinals(fired) if fired else ""
    beats_source = (
        "case.reads.rules.{" + ",".join(rule_ids) + "}.outputs is True" if fired else ""
    )

    clauses: list[dict[str, Any]] = []
    groups: list[dict[str, Any]] = []
    stems = set(feature_stems(plain)) | set(feature_ids(plain))

    def clause(token: str, attrs: dict[str, str], source: str) -> dict[str, Any]:
        rendered = render_value_attrs(attrs, case)
        return {
            "token": token,
            "feature": attrs.get("feature", ""),
            "lead": attrs.get("lead", ""),
            "rule": attrs.get("rule", ""),
            "beats": attrs.get("beats", ""),
            "cutoff": attrs.get("cutoff") == "true",
            "rendered": rendered.text,
            "number": rendered.number,
            "source": source,
        }

    def add_group(main: dict[str, Any] | None, cutoff: dict[str, Any] | None) -> None:
        if main is None:
            return
        for group in groups:
            if group["main"]["token"] != main["token"]:
                continue
            if group["cutoff"] is None and cutoff is not None:
                group["cutoff"] = cutoff
                return
            if cutoff is None or group["cutoff"]["token"] == cutoff["token"]:
                return
        groups.append({"main": main, "cutoff": cutoff})

    for eid, index, payload in payloads:
        rule = str(payload["id"])
        base = f"evidence:{eid}.resolved[{index}]"
        span = _concrete(payload.get("beats")) or beats
        cutoff_clause = None
        if is_number(payload.get("cutoff")):
            attrs = {"rule": rule, "cutoff": "true"}
            cutoff_clause = clause(value_embed_token(rule=rule, cutoff=True), attrs, f"{base}.cutoff")
        cutoffs = [item for item in (payload.get("cutoffs") or []) if isinstance(item, dict)]
        for cut_index, cut in enumerate(cutoffs):
            name = str(cut.get("feature") or "").strip()
            source = f"{base}.cutoffs[{cut_index}]"
            main = None
            if name in stems:
                lead = _sole_lead_for_feature(plain, name)
                attrs = {"feature": name}
                if lead:
                    attrs["lead"] = lead
                if span:
                    attrs["beats"] = span
                main = clause(
                    value_embed_token(feature=name, lead=lead, beats=span), attrs, source
                )
            elif numeric_outputs(case, name):
                span_name = span or compact_ordinals(numeric_outputs(case, name))
                attrs = {"rule": name, "beats": span_name}
                main = clause(value_embed_token(rule=name, beats=span_name), attrs, source)
            elif numeric_recording_output(case, name) is not None:
                main = clause(value_embed_token(rule=name), {"rule": name}, source)
            add_group(main, cutoff_clause)
        if not cutoffs:
            if numeric_recording_output(case, rule) is not None:
                add_group(
                    clause(
                        value_embed_token(rule=rule),
                        {"rule": rule},
                        f"case.reads.rules.{rule}.recording_output",
                    ),
                    None,
                )
            elif numeric_outputs(case, rule):
                outputs = numeric_outputs(case, rule)
                concrete = _concrete(payload.get("beats"))
                if concrete:
                    from reasoning.refs import expand_beat_spec

                    ordinals, _err = expand_beat_spec(concrete, sorted(speakable))
                    shown = [beat for beat in (ordinals or []) if beat in outputs]
                else:
                    shown = sorted(outputs)
                if shown:
                    span_rule = compact_ordinals(shown)
                    add_group(
                        clause(
                            value_embed_token(rule=rule, beats=span_rule),
                            {"rule": rule, "beats": span_rule},
                            f"case.reads.rules.{rule}.outputs[{span_rule}]",
                        ),
                        None,
                    )

    rendered_groups: list[str] = []
    for group in groups:
        main, cutoff = group["main"], group["cutoff"]
        for item in (main, cutoff):
            if item is not None and all(item["token"] != seen["token"] for seen in clauses):
                clauses.append(item)
        text = main["token"]
        if cutoff is not None:
            text += f" vs cut-off {cutoff['token']}"
        rendered_groups.append(text)

    reads_rules = case_reads(plain).get("rules") or {}
    id_texts = [dx_id, *rule_ids]
    for rule in rule_ids:
        formula = str((reads_rules.get(rule) or {}).get("formula") or "")
        if formula:
            id_texts.append(formula)
    recording = len(window_ordinals(plain)) or int((plain.get("beat_index") or {}).get("count") or 0)
    counts = [len(fired), len(evaluable), recording, len(speakable)]
    numbers = {float(item) for item in counts if item}
    numbers.update(_digits_and_words(id_texts))
    numbers.update(item["number"] for item in clauses if item.get("number") is not None)

    label, statement = _label_and_statement(dx_id, labels, statements)
    first = items.get(live[0]) if live else None
    bucket = findings_report_bucket(dx_id, graph=graph, case=case, evidence_item=first, config=config)
    allowance = RowAllowance(
        diagnosis=dx_id,
        numbers=tuple(sorted(numbers)),
        speakable=tuple(sorted(speakable)),
        beats_text=beats,
        tokens=tuple(item["token"] for item in clauses),
        labels=tuple(item for item in (label, statement) if item),
        own_evidence=tuple(live),
    )
    return ScaffoldRow(
        diagnosis=dx_id,
        label=label,
        bucket=bucket,
        beats=beats,
        beats_source=beats_source,
        clauses=[{k: v for k, v in item.items() if k != "number"} for item in clauses],
        groups=rendered_groups,
        evidence_ids=live,
        allowance=allowance,
    )


def strip_own_evidence(text: str, row: ScaffoldRow) -> str:
    """D5: the row's own live ids are dropped as duplicates. Foreign ids stay (and are rejected)."""
    own = set(row.evidence_ids)

    def keep(match: re.Match[str]) -> str:
        eid = match.group(0).strip().strip("[]")
        return "" if eid in own else match.group(0)

    return " ".join(_EVIDENCE_ID_RE.sub(keep, str(text or "")).split())


def slot_issues(
    text: str,
    row: ScaffoldRow | None,
    *,
    case: Mapping[str, Any],
    evidence: Mapping[str, Any],
    ledger: Mapping[str, Any],
    graph: nx.DiGraph | None,
    config: Mapping[str, Any] | None,
) -> list[CheckIssue]:
    """Every check one slot must pass. ``row=None`` is the case-level ``context`` note."""
    body = str(text or "")
    issues: list[CheckIssue] = []
    own = set(row.evidence_ids) if row is not None else set()
    for match in re.finditer(r"\[E\d+\]", body):
        eid = match.group(0).strip("[]")
        if row is not None and eid not in own:
            issues.append(
                CheckIssue(
                    CHECK_REFS,
                    tool_error(
                        "refs",
                        f"{eid} is not evidence of {row.diagnosis}",
                        "remove it; code adds this row's own ids: " + ", ".join(row.evidence_ids or ["(none)"]),
                    ),
                    field="refs",
                )
            )
    for token in find_embeds(body):
        if token.name not in SLOT_WIDGETS:
            issues.append(
                CheckIssue(
                    CHECK_EMBEDS,
                    tool_error(
                        "widget",
                        f"{token.name} is not allowed in an interpretation",
                        ", ".join(sorted(SLOT_WIDGETS)),
                    ),
                    field="embed",
                )
            )
    found, _by_evidence, _by_embed = write_check_issues(
        body,
        case=case,
        evidence=evidence,
        ledger=ledger,
        graph=graph,
        config=config,
        allowance=row.allowance if row is not None else None,
    )
    seen = {issue.error for issue in issues}
    issues.extend(issue for issue in found if issue.error not in seen)
    return issues


def derive_findings(
    *,
    case: Mapping[str, Any],
    ledger: Mapping[str, Any],
    evidence: Mapping[str, Any],
    report_store: Mapping[str, Any] | None,
    graph: nx.DiGraph | None = None,
    config: Mapping[str, Any] | None = None,
    check_slots: bool = True,
) -> DerivedFindings:
    """Code-built Findings from the live ledger, evidence and the stored slots (D1)."""
    from reasoning.report_render import FINDINGS_CATEGORY_ORDER, _candidate_labels
    from reasoning.standard_statements import load_statements_file, resolve_statements_path

    store = report_store if isinstance(report_store, Mapping) else {}
    slots = {str(k): str(v) for k, v in (store.get("slots") or {}).items()} if isinstance(store.get("slots"), dict) else {}
    order = [str(item) for item in (store.get("row_order") or [])] if isinstance(store.get("row_order"), list) else []
    items = _evidence_items(evidence)
    ledger_rows = _ledger_rows(ledger)
    labels = _candidate_labels(case)
    statements = load_statements_file(resolve_statements_path(config))
    rows = [
        build_row(
            dx_id,
            case=case,
            ledger_row=ledger_rows[dx_id],
            items=items,
            labels=labels,
            statements=statements,
            graph=graph,
            config=config,
        )
        for dx_id in present_ids(ledger)
    ]
    result = DerivedFindings(rows=rows)
    present = {row.diagnosis for row in rows}
    for dx_id in slots:
        if dx_id != CONTEXT_ID and dx_id not in present and slots[dx_id].strip():
            result.not_rendered.append(
                {"diagnosis": dx_id, "reason": f"{dx_id} is not present in the ledger"}
            )
    for row in rows:
        text = slots.get(row.diagnosis, "").strip()
        if not text:
            continue
        found = (
            slot_issues(text, row, case=case, evidence=evidence, ledger=ledger, graph=graph, config=config)
            if check_slots
            else []
        )
        if found:
            result.not_rendered.append({"diagnosis": row.diagnosis, "reason": found[0].error})
            continue
        row.slot = text

    rank = {dx_id: index for index, dx_id in enumerate(order)}
    lines: list[str] = []
    for bucket_key, heading in FINDINGS_CATEGORY_ORDER:
        members = sorted(
            (row for row in rows if row.bucket == bucket_key),
            key=lambda row: (rank.get(row.diagnosis, len(rank)), row.diagnosis),
        )
        if not members:
            continue
        lines.append(f"### {heading}")
        for row in members:
            line = row.line()
            lines.append(line)
            result.blocks.append({"id": row.diagnosis, "markdown": line, "slot": row.slot})
        lines.append("")
    note = slots.get(CONTEXT_ID, "").strip()
    if note and rows:
        found = (
            slot_issues(note, None, case=case, evidence=evidence, ledger=ledger, graph=graph, config=config)
            if check_slots
            else []
        )
        if found:
            result.not_rendered.append({"diagnosis": CONTEXT_ID, "reason": found[0].error})
        else:
            lines.extend(["### Context", f"- {note}", ""])
            result.blocks.append({"id": CONTEXT_ID, "markdown": f"- {note}", "slot": note})
    result.markdown = "\n".join(lines).strip()
    return result


def scaffold_payload(derived: DerivedFindings) -> list[dict[str, Any]]:
    """Per row ``{diagnosis, label, beats, clauses, evidence_ids, slot}`` for report_scaffold.json."""
    return [
        {
            "diagnosis": row.diagnosis,
            "label": row.label,
            "beats": row.beats,
            "beats_source": row.beats_source,
            "clauses": row.clauses,
            "evidence_ids": row.evidence_ids,
            "slot": row.slot,
        }
        for row in derived.rows
    ]
