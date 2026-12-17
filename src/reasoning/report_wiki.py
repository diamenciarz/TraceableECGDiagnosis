"""Wiki link targets on assembled report sections, blocks, and embeds (R5)."""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping

import networkx as nx

from kb.qualifier_context import incoming_math_tree
from reasoning.case_builder import MATH_STATUS_PENDING
from reasoning.case_reads import case_reads, candidate_ids, split_feature_id
from reasoning.embed_grammar import VALUE_EMBED, find_embeds
from reasoning.citation_grammar import wiki_target_for_scheme, wiki_type_for_scheme
from reasoning.refs import canonicalize_lead, diagnosis_link
from reasoning.refs import BEATS_ALL
from reasoning.run_overrides import (
    BEATS_RECORDING,
    BY_SIGNAL_CHECK,
    KIND_BEAT_ARTIFACT,
    KIND_FEATURE,
    KIND_FIDUCIAL,
    KIND_QUALIFIER,
    KIND_RULE,
    effective_entries,
    effect_for_entry,
)
from reasoning.run_state import EVIDENCE_ITEMS_KEY

_EVIDENCE_RE = re.compile(r"\[E(\d+)\]")
_DIAG_LINK_RE = re.compile(r"\[\[([^\]]+)\]\]")

_CODE_SECTION_IDS = frozenset(
    {
        "header_note",
        "technical_quality",
        "changes_during_review",
        "findings",
        "conclusion",
        "within_normal_limits",
        "measurements",
        "needs_confirmation",
        "questions_for_doctor",
        "not_assessed",
        "considered_excluded",
        "system_limits",
        "lead_quality",
        "ruled_out_by_category",
        "other_recorded_corrections",
    }
)


def section_wiki_target(section_id: str) -> dict[str, str]:
    return {"type": "section", "id": str(section_id or "").strip()}


def diagnosis_wiki_target(dx_id: str) -> dict[str, str]:
    target = wiki_target_for_scheme("node", dx_id)
    return target or {"type": wiki_type_for_scheme("node") or "diagnosis", "id": str(dx_id or "").strip()}


def feature_wiki_target(feature_id: str) -> dict[str, str]:
    target = wiki_target_for_scheme("feature", feature_id)
    return target or {"type": wiki_type_for_scheme("feature") or "feature", "id": str(feature_id or "").strip()}


def rule_wiki_target(rule_id: str) -> dict[str, str]:
    target = wiki_target_for_scheme("rule", rule_id)
    return target or {"type": wiki_type_for_scheme("rule") or "rule", "id": str(rule_id or "").strip()}


def patient_wiki_target(field_id: str) -> dict[str, str]:
    target = wiki_target_for_scheme("patient", field_id)
    return target or {"type": wiki_type_for_scheme("patient") or "patient", "id": str(field_id or "").strip()}


def _dedupe_targets(targets: list[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, str]] = []
    for row in targets:
        kind = str(row.get("type") or "").strip()
        node_id = str(row.get("id") or "").strip()
        if not kind or not node_id:
            continue
        key = (kind, node_id)
        if key in seen:
            continue
        seen.add(key)
        out.append({"type": kind, "id": node_id})
    return out


def _feature_ids_from_attrs(attrs: Mapping[str, Any]) -> list[str]:
    raw = str(attrs.get("features") or attrs.get("feature") or "").strip()
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def embed_wiki_targets(token: Any, *, case: Mapping[str, Any]) -> list[dict[str, str]]:
    del case
    name = str(getattr(token, "name", "") or "")
    attrs = getattr(token, "attrs", {}) or {}
    targets: list[dict[str, str]] = []
    if name == VALUE_EMBED:
        feature = str(attrs.get("feature") or "").strip()
        rule = str(attrs.get("rule") or "").strip()
        if feature:
            targets.append(feature_wiki_target(feature))
        if rule:
            targets.append(rule_wiki_target(rule))
        return targets
    if name == "gauge":
        feature = str(attrs.get("feature") or "").strip()
        rule = str(attrs.get("rule") or "").strip()
        if feature:
            targets.append(feature_wiki_target(feature))
        if rule:
            targets.append(rule_wiki_target(rule))
        return targets
    if name in {"strip", "figure", "table", "trend"}:
        for feature in _feature_ids_from_attrs(attrs):
            targets.append(feature_wiki_target(feature))
        rule = str(attrs.get("rule") or "").strip()
        dx = str(attrs.get("diagnosis") or "").strip()
        if rule:
            targets.append(rule_wiki_target(rule))
        if dx:
            targets.append(diagnosis_wiki_target(dx))
        return targets
    if name == "evidence":
        rule = str(attrs.get("rule") or "").strip()
        dx = str(attrs.get("diagnosis") or "").strip()
        if rule:
            targets.append(rule_wiki_target(rule))
        if dx:
            targets.append(diagnosis_wiki_target(dx))
        return targets
    if name in {"impression", "missing", "confidence"}:
        node = str(attrs.get("diagnosis") or attrs.get("node") or "").strip()
        if node:
            targets.append(diagnosis_wiki_target(node))
        return targets
    if name == "leads":
        rule = str(attrs.get("rule") or "").strip()
        if rule:
            targets.append(rule_wiki_target(rule))
        return targets
    return targets


def embed_wiki_target(token: Any, *, case: Mapping[str, Any]) -> dict[str, str] | None:
    targets = embed_wiki_targets(token, case=case)
    return targets[0] if targets else None


def attach_embed_wiki(widgets: list[dict[str, Any]], markdown: str, *, case: Mapping[str, Any]) -> list[dict[str, Any]]:
    tokens = [token for token in find_embeds(markdown) if token.name != VALUE_EMBED]
    if not widgets:
        return widgets
    updated: list[dict[str, Any]] = []
    for index, row in enumerate(widgets):
        item = dict(row)
        token = tokens[index] if index < len(tokens) else None
        if token is not None:
            targets = embed_wiki_targets(token, case=case)
            if targets:
                item["wiki"] = targets[0]
                item["wiki_targets"] = targets
        updated.append(item)
    return updated


def _refs_from_evidence_item(item: Mapping[str, Any]) -> list[dict[str, str]]:
    targets: list[dict[str, str]] = []
    for ref in item.get("refs") or []:
        text = str(ref or "")
        if text.startswith("rule:"):
            targets.append(rule_wiki_target(text.split(":", 1)[1].split("@", 1)[0]))
        elif text.startswith("feature:"):
            targets.append(feature_wiki_target(text.split(":", 1)[1].split("@", 1)[0]))
        elif text.startswith("patient:"):
            targets.append(patient_wiki_target(text.split(":", 1)[1].split("@", 1)[0]))
    resolved = item.get("resolved")
    if isinstance(resolved, dict):
        for sample in resolved.get("deciding_values") or []:
            if isinstance(sample, dict) and sample.get("feature"):
                targets.append(feature_wiki_target(str(sample["feature"])))
    return targets


def fold_row_wiki_targets(
    fold: Mapping[str, Any],
    *,
    case: Mapping[str, Any],
    evidence: Mapping[str, Any],
) -> list[dict[str, str]]:
    targets: list[dict[str, str]] = []
    fold_id = str(fold.get("id") or "").strip()
    if fold_id.startswith("conclusion_") and fold_id.endswith("_trace"):
        dx_id = fold_id[len("conclusion_") : -len("_trace")]
        if dx_id:
            targets.append(diagnosis_wiki_target(dx_id))
    elif fold_id.startswith("conclusion_"):
        dx_id = fold_id[len("conclusion_") :]
        if dx_id:
            targets.append(diagnosis_wiki_target(dx_id))
    elif fold_id.startswith("not_assessed_"):
        dx_id = fold_id[len("not_assessed_") :]
        if dx_id:
            targets.append(diagnosis_wiki_target(dx_id))

    items = _evidence_items(evidence)
    body = str(fold.get("body") or "")
    for match in _EVIDENCE_RE.finditer(body):
        eid = f"E{match.group(1)}"
        targets.append({"type": "evidence", "id": eid})
        item = items.get(eid) or {}
        if isinstance(item, dict):
            targets.extend(_refs_from_evidence_item(item))

    rules = case_reads(case).get("rules") or {}
    if isinstance(rules, dict):
        for line in body.splitlines():
            head = line.split(" — ", 1)[0].strip()
            if head in rules:
                targets.append(rule_wiki_target(head))
    return _dedupe_targets(targets)


def annotate_folds_wiki(
    folds: list[dict[str, Any]] | None,
    *,
    case: Mapping[str, Any] | None = None,
    evidence: Mapping[str, Any] | None = None,
    graph: nx.DiGraph | None = None,
    effects: list[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]] | None:
    if not folds:
        return folds
    payload = case if isinstance(case, Mapping) else {}
    ev = evidence if isinstance(evidence, Mapping) else {}
    out: list[dict[str, Any]] = []
    for fold in folds:
        if not isinstance(fold, dict):
            out.append(fold)
            continue
        row = dict(fold)
        fold_id = str(row.get("id") or "").strip()
        if fold_id:
            row["wiki"] = section_wiki_target(fold_id)
        content_targets = fold_row_wiki_targets(row, case=payload, evidence=ev)
        if content_targets:
            row["wiki_targets"] = content_targets
            if not row.get("wiki") or row["wiki"].get("type") == "section":
                row["wiki"] = content_targets[0]
        nested = row.get("folds")
        if isinstance(nested, list):
            row["folds"] = annotate_folds_wiki(
                nested, case=payload, evidence=ev, graph=graph, effects=effects
            )
        nested_items = row.get("items")
        if isinstance(nested_items, list):
            row["items"] = [
                annotate_change_item(item, case=payload, graph=graph, effects=effects)
                if isinstance(item, dict)
                else item
                for item in nested_items
            ]
        out.append(row)
    return out


def _diagnoses_for_rule(case: Mapping[str, Any], rule_id: str, graph: nx.DiGraph | None) -> list[str]:
    reads = case_reads(case)
    row = (reads.get("rules") or {}).get(rule_id) if isinstance(reads.get("rules"), dict) else {}
    names: list[str] = []
    if isinstance(row, dict):
        for item in row.get("resulting_diagnoses") or row.get("diagnoses") or []:
            text = str(item or "").strip()
            if text:
                names.append(text)
    if graph is not None and rule_id in graph:
        for _parent, child, attrs in graph.out_edges(rule_id, data=True):
            if str((attrs or {}).get("relationship") or "") == "results_in":
                names.append(str(child))
    return names


def _diagnoses_for_feature(
    case: Mapping[str, Any],
    feature: str,
    graph: nx.DiGraph | None,
) -> list[dict[str, str]]:
    reads = case_reads(case)
    rules = reads.get("rules") if isinstance(reads.get("rules"), dict) else {}
    node = str(feature or "").strip()
    if not node:
        return []
    dx_ids: list[str] = []
    for rule_id, row in (rules or {}).items():
        if not isinstance(row, dict):
            continue
        formula = str(row.get("formula") or "")
        if node not in formula and node.split("_lead_")[0] not in formula:
            continue
        dx_ids.extend(_diagnoses_for_rule(case, str(rule_id), graph))
    return _dedupe_targets([diagnosis_wiki_target(dx) for dx in dx_ids if dx])


def change_entry_wiki_targets(
    entry: Mapping[str, Any],
    *,
    case: Mapping[str, Any],
    graph: nx.DiGraph | None = None,
    effect: Mapping[str, Any] | None = None,
) -> list[dict[str, str]]:
    kind = str(entry.get("kind") or "")
    targets: list[dict[str, str]] = []
    if kind == KIND_FEATURE:
        feature = _feature_name(entry)
        if feature:
            targets.append(feature_wiki_target(feature))
        for row in _diagnoses_for_feature(case, feature, graph):
            targets.append(row)
    elif kind == KIND_RULE:
        rule = str(entry.get("rule") or "").strip()
        if rule:
            targets.append(rule_wiki_target(rule))
        for dx in _diagnoses_for_rule(case, rule, graph):
            targets.append(diagnosis_wiki_target(dx))
    elif kind == KIND_QUALIFIER:
        qualifier = str(entry.get("qualifier") or "").strip()
        if qualifier:
            targets.append({"type": "qualifier", "id": qualifier})
        by = str(entry.get("by") or "").strip()
        if by and by != BY_SIGNAL_CHECK:
            targets.append(diagnosis_wiki_target(by))
    elif kind == KIND_FIDUCIAL:
        targets.extend(_fiducial_feature_targets(entry, case=case, effect=effect))
    by = str(entry.get("by") or "").strip()
    if by and by not in {BY_SIGNAL_CHECK, ""} and kind != KIND_QUALIFIER:
        targets.append(diagnosis_wiki_target(by))
    for node in entry.get("affected") or []:
        target = _wiki_target_for_diff_node(str(node or ""), None, case=case, graph=graph)
        if target:
            targets.append(target)
    if effect is not None:
        changed_by_node = _effect_changed_by_node(effect)
        for node in reached_result_nodes_for_entry(
            entry, effects=[effect], case=case, graph=graph
        ):
            target = _wiki_target_for_diff_node(
                node, changed_by_node.get(node), case=case, graph=graph
            )
            if target:
                targets.append(target)
    return _dedupe_targets(targets)


def annotate_change_item(
    item: Mapping[str, Any],
    *,
    case: Mapping[str, Any],
    graph: nx.DiGraph | None = None,
    effects: list[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    row = dict(item)
    effect = effect_for_entry(str(row.get("id") or ""), effects)
    targets = change_entry_wiki_targets(row, case=case, graph=graph, effect=effect)
    if targets:
        row["wiki"] = targets[0]
        row["wiki_targets"] = targets
    return row


def _change_target_name(entry: Mapping[str, Any]) -> str:
    kind = str(entry.get("kind") or "")
    if kind == KIND_FIDUCIAL:
        return str(entry.get("fiducial") or "").strip()
    if kind == KIND_FEATURE:
        return str(entry.get("feature") or entry.get("node") or "").strip()
    if kind == KIND_RULE:
        return str(entry.get("rule") or "").strip()
    if kind == KIND_QUALIFIER:
        return str(entry.get("qualifier") or "").strip()
    if kind == KIND_BEAT_ARTIFACT:
        return f"beat at sample {entry.get('r_peak_sample')}"
    return str(entry.get("id") or kind or "").strip()


def _qualifier_outcome(entry: Mapping[str, Any]) -> Any:
    """``applies`` / ``does_not_apply`` / ``undetermined`` for a qualifier entry (never a collapsed bool)."""
    from reasoning.qualifier_eval import fact_outcome

    outcome = fact_outcome(entry)
    return outcome if outcome is not None else entry.get("applies")


def _qualifier_outcome_before(entry: Mapping[str, Any]) -> Any:
    from reasoning.qualifier_eval import fact_outcome

    before = entry.get("before")
    return fact_outcome(before) if isinstance(before, Mapping) else None


def _change_old_new(entry: Mapping[str, Any]) -> tuple[Any, Any]:
    kind = str(entry.get("kind") or "")
    if kind == KIND_RULE:
        return entry.get("old"), entry.get("value") if "value" in entry else entry.get("new")
    if kind == KIND_QUALIFIER:
        if "old" in entry or "new" in entry:
            return entry.get("old"), entry.get("new")
        return _qualifier_outcome_before(entry), _qualifier_outcome(entry)
    return entry.get("old"), entry.get("new")


def _beats_are_scoped(beats: Any) -> bool:
    text = str(beats or "").strip().lower()
    if not text:
        return False
    return text not in {BEATS_ALL, BEATS_RECORDING}


def with_beat_artifact_counts(item: dict[str, Any], effect: Mapping[str, Any] | None) -> dict[str, Any]:
    """A beat-artifact entry shows the beat count before and after its rerun (from the effect row)."""
    if str(item.get("kind") or "") != KIND_BEAT_ARTIFACT or not isinstance(effect, Mapping):
        return item
    for row in effect.get("beat_artifacts") or []:
        if isinstance(row, Mapping) and row.get("r_peak_sample") == item.get("r_peak_sample"):
            item["old"] = row.get("old_count")
            item["new"] = row.get("new_count")
            break
    return item


def change_row_signal(entry: Mapping[str, Any]) -> dict[str, Any] | None:
    """Signal-tab target for a beat-scoped fiducial, feature, or rule correction."""
    kind = str(entry.get("kind") or "")
    lead = str(entry.get("lead") or "").strip()
    if kind == KIND_FIDUCIAL:
        row: dict[str, Any] = {"type": "signal", "id": "signal"}
        if lead:
            row["lead"] = lead
        if entry.get("beat") is not None:
            row["beat"] = entry.get("beat")
        return row
    if kind in {KIND_FEATURE, KIND_RULE} and _beats_are_scoped(entry.get("beats")):
        row = {"type": "signal", "id": "signal", "beats": entry.get("beats")}
        if lead:
            row["lead"] = lead
        return row
    return None


def serialize_change_row(item: Mapping[str, Any]) -> dict[str, Any]:
    old, new = _change_old_new(item)
    row: dict[str, Any] = {
        "id": str(item.get("id") or "").strip(),
        "kind": str(item.get("kind") or "").strip(),
        "target": _change_target_name(item),
        "old": old,
        "new": new,
        "reason": str(item.get("reason") or "").strip(),
        "affected": [str(node) for node in (item.get("affected") or []) if str(node).strip()],
    }
    wiki = item.get("wiki")
    if isinstance(wiki, Mapping) and wiki.get("type") and wiki.get("id"):
        row["wiki"] = {"type": str(wiki.get("type")), "id": str(wiki.get("id"))}
    targets = [
        {"type": str(target.get("type")), "id": str(target.get("id"))}
        for target in (item.get("wiki_targets") or [])
        if isinstance(target, Mapping) and target.get("type") and target.get("id")
    ]
    if targets:
        row["wiki_targets"] = targets
    signal = change_row_signal(item)
    if signal:
        row["signal"] = signal
    return row


def change_block_items(
    overrides: Mapping[str, Any] | None,
    *,
    case: Mapping[str, Any] | None = None,
    graph: nx.DiGraph | None = None,
) -> list[dict[str, Any]]:
    """One structured row per effective override, including corrections that changed no rule."""
    payload = case if isinstance(case, Mapping) else {}
    store = overrides if isinstance(overrides, Mapping) else {}
    effects = list(store.get("effects") or [])
    rows: list[dict[str, Any]] = []
    for raw in effective_entries(store.get("entries") or []):
        item = dict(raw)
        effect = effect_for_entry(str(item.get("id") or ""), effects)
        with_beat_artifact_counts(item, effect)
        reached = reached_result_nodes_for_entry(
            item, effects=effects, case=payload, graph=graph
        )
        if reached:
            item["affected"] = list(reached)
        if str(item.get("kind") or "") == KIND_QUALIFIER and effect is not None:
            old_status, new_status = recorded_diagnosis_status(item, effect)
            if old_status is not None or new_status is not None:
                item["old"] = old_status
                item["new"] = new_status
        annotated = annotate_change_item(item, case=payload, graph=graph, effects=effects)
        row = serialize_change_row(annotated)
        if row.get("id"):
            rows.append(row)
    return rows


def correction_entry_ids_for_result(
    node: str,
    entries: Iterable[Mapping[str, Any]],
    *,
    effects: Iterable[Mapping[str, Any]] | None,
    case: Mapping[str, Any] | None = None,
    graph: nx.DiGraph | None = None,
) -> list[str]:
    """Ids of effective corrections whose STA-193 walk reaches this changed result."""
    name = str(node or "").strip()
    if not name or name not in changed_result_nodes(effects):
        return []
    found: list[str] = []
    for item in entries_touching_changed_result(
        entries, name, effects=effects, case=case, graph=graph
    ):
        entry_id = str(item.get("id") or "").strip()
        if entry_id and entry_id not in found:
            found.append(entry_id)
    return found


def apply_correction_entry_ids(
    visualization: list[dict[str, Any]],
    overrides: Mapping[str, Any] | None,
    *,
    case: Mapping[str, Any] | None = None,
    graph: nx.DiGraph | None = None,
) -> list[dict[str, Any]]:
    """Stamp each rule card with the override ids whose walk reaches that rule."""
    store = overrides if isinstance(overrides, Mapping) else {}
    effects = list(store.get("effects") or [])
    entries = effective_entries(store.get("entries") or [])
    out: list[dict[str, Any]] = []
    for raw in visualization:
        if not isinstance(raw, dict):
            continue
        rule = dict(raw)
        name = str(rule.get("rule_name") or "").strip()
        rule["correction_entry_ids"] = (
            correction_entry_ids_for_result(
                name, entries, effects=effects, case=case, graph=graph
            )
            if name
            else []
        )
        out.append(rule)
    return out


def annotate_section_wiki(
    section: dict[str, Any],
    *,
    case: Mapping[str, Any] | None = None,
    evidence: Mapping[str, Any] | None = None,
    graph: nx.DiGraph | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    payload = case if isinstance(case, Mapping) else {}
    ev = evidence if isinstance(evidence, Mapping) else {}
    effects = list((overrides or {}).get("effects") or []) if isinstance(overrides, Mapping) else []
    row = dict(section)
    section_id = str(row.get("id") or "").strip()
    if section_id:
        row["wiki"] = section_wiki_target(section_id)
    blocks = row.get("blocks")
    if isinstance(blocks, list):
        annotated: list[dict[str, Any]] = []
        for block in blocks:
            if not isinstance(block, dict):
                continue
            item = dict(block)
            block_id = str(item.get("id") or "").strip()
            if block_id:
                item["wiki"] = diagnosis_wiki_target(block_id)
                item["wiki_targets"] = [diagnosis_wiki_target(block_id)]
            annotated.append(item)
        row["blocks"] = annotated
    widgets = row.get("widgets")
    if isinstance(widgets, list):
        source = str(row.get("markdown") or row.get("body") or "")
        row["widgets"] = attach_embed_wiki(widgets, source, case=payload)
    items = row.get("items")
    if isinstance(items, list):
        row["items"] = [
            annotate_change_item(item, case=payload, graph=graph, effects=effects)
            if isinstance(item, dict)
            else item
            for item in items
        ]
    folds = row.get("folds")
    if isinstance(folds, list):
        row["folds"] = annotate_folds_wiki(
            folds, case=payload, evidence=ev, graph=graph, effects=effects
        )
    return row


def _evidence_items(evidence: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    items = evidence.get(EVIDENCE_ITEMS_KEY) if isinstance(evidence.get(EVIDENCE_ITEMS_KEY), dict) else {}
    if not items and isinstance(evidence.get("items"), dict):
        items = evidence.get("items") or {}
    return {str(key): dict(value) for key, value in items.items() if isinstance(value, dict)}


def iter_inline_wiki_targets(text: str) -> list[dict[str, str]]:
    targets: list[dict[str, str]] = []
    for match in _EVIDENCE_RE.finditer(str(text or "")):
        targets.append({"type": "evidence", "id": f"E{match.group(1)}"})
    for match in _DIAG_LINK_RE.finditer(str(text or "")):
        targets.append(diagnosis_wiki_target(match.group(1)))
    for token in find_embeds(str(text or "")):
        if token.name == VALUE_EMBED:
            targets.extend(embed_wiki_targets(token, case={}))
    return targets


def _targets_on_row(row: Mapping[str, Any]) -> list[dict[str, str]]:
    collected: list[dict[str, str]] = []
    wiki = row.get("wiki")
    if isinstance(wiki, dict) and wiki.get("type") and wiki.get("id"):
        collected.append({"type": str(wiki["type"]), "id": str(wiki["id"])})
    extra = row.get("wiki_targets")
    if isinstance(extra, list):
        for item in extra:
            if isinstance(item, dict) and item.get("type") and item.get("id"):
                collected.append({"type": str(item["type"]), "id": str(item["id"])})
    return collected


def iter_document_wiki_targets(document: Mapping[str, Any]) -> list[dict[str, str]]:
    targets: list[dict[str, str]] = []
    for section in document.get("sections") or []:
        if not isinstance(section, dict):
            continue
        targets.extend(_targets_on_row(section))
        for block in section.get("blocks") or []:
            if isinstance(block, dict):
                targets.extend(_targets_on_row(block))
        for widget in section.get("widgets") or []:
            if isinstance(widget, dict):
                targets.extend(_targets_on_row(widget))
        for item in section.get("items") or []:
            if isinstance(item, dict):
                targets.extend(_targets_on_row(item))
        for fold in section.get("folds") or []:
            if isinstance(fold, dict):
                targets.extend(_fold_wiki_targets(fold))
        text = str(section.get("markdown") or section.get("body") or "")
        targets.extend(iter_inline_wiki_targets(text))
    return targets


def _fold_wiki_targets(fold: Mapping[str, Any]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    out.extend(_targets_on_row(fold))
    out.extend(iter_inline_wiki_targets(str(fold.get("body") or "")))
    for item in fold.get("items") or []:
        if isinstance(item, dict):
            out.extend(_targets_on_row(item))
    for nested in fold.get("folds") or []:
        if isinstance(nested, dict):
            out.extend(_fold_wiki_targets(nested))
    return out


def _feature_name(entry: Mapping[str, Any]) -> str:
    return str(entry.get("node") or entry.get("feature") or "").strip()


def _diff_payload(row: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    if not isinstance(row, Mapping):
        return None
    after = row.get("after")
    if isinstance(after, Mapping):
        return after
    before = row.get("before")
    if isinstance(before, Mapping):
        return before
    return None


def _is_feature_payload(payload: Mapping[str, Any] | None) -> bool:
    if not isinstance(payload, Mapping):
        return False
    if "values" not in payload:
        return False
    return not any(key in payload for key in ("satisfied", "math_status", "status", "outputs"))


def _is_result_diff_row(row: Mapping[str, Any] | None) -> bool:
    payload = _diff_payload(row)
    if not isinstance(payload, Mapping) or _is_feature_payload(payload):
        return False
    return any(
        key in payload for key in ("math_status", "status", "satisfied", "outputs", "recording_output")
    )


def _diff_node_kind(
    node: str,
    row: Mapping[str, Any] | None,
    *,
    case: Mapping[str, Any],
    graph: nx.DiGraph | None,
) -> str | None:
    payload = _diff_payload(row)
    if _is_feature_payload(payload):
        return "feature"
    if isinstance(payload, Mapping):
        if "math_status" in payload or "status" in payload:
            return "diagnosis"
        if any(key in payload for key in ("satisfied", "outputs", "recording_output")):
            return "rule"
    if graph is not None and graph.has_node(node):
        ntype = str(graph.nodes[node].get("type") or "")
        if ntype == "Diagnosis":
            return "diagnosis"
        if ntype == "Rule":
            return "rule"
        if ntype in {"ECG", "Feature"}:
            return "feature"
        if ntype == "Patient":
            return "patient"
    reads = case_reads(case)
    if node in (reads.get("rules") or {}):
        return "rule"
    if node in set(candidate_ids(case)):
        return "diagnosis"
    patient = reads.get("patient") if isinstance(reads.get("patient"), dict) else {}
    if node in patient:
        return "patient"
    features = reads.get("features") if isinstance(reads.get("features"), dict) else {}
    if node in features:
        return "feature"
    for row in (features or {}).values():
        if isinstance(row, dict) and str(row.get("id") or "") == node:
            return "feature"
    return None


def _wiki_target_for_diff_node(
    node: str,
    row: Mapping[str, Any] | None,
    *,
    case: Mapping[str, Any],
    graph: nx.DiGraph | None,
) -> dict[str, str] | None:
    name = str(node or "").strip()
    if not name:
        return None
    kind = _diff_node_kind(name, row, case=case, graph=graph)
    if kind == "diagnosis":
        return diagnosis_wiki_target(name)
    if kind == "rule":
        return rule_wiki_target(name)
    if kind == "feature":
        return feature_wiki_target(name)
    if kind == "patient":
        return patient_wiki_target(name)
    return None


def _feature_lead(node: str, case: Mapping[str, Any]) -> str | None:
    _stem, lead = split_feature_id(node)
    if lead:
        return canonicalize_lead(lead)
    features = case_reads(case).get("features")
    row = features.get(node) if isinstance(features, dict) else None
    if isinstance(row, dict) and row.get("lead"):
        return canonicalize_lead(str(row.get("lead")))
    return None


def _lead_feature_nodes(case: Mapping[str, Any], lead: str) -> list[str]:
    wanted = canonicalize_lead(lead)
    if not wanted:
        return []
    features = case_reads(case).get("features") if isinstance(case_reads(case).get("features"), dict) else {}
    found: list[str] = []
    for name, row in (features or {}).items():
        if not isinstance(row, dict):
            continue
        node_id = str(row.get("id") or name).strip()
        if not node_id:
            continue
        node_lead = canonicalize_lead(str(row.get("lead") or "")) or _feature_lead(node_id, case)
        if node_lead == wanted and node_id not in found:
            found.append(node_id)
    return found


def _fiducial_feature_targets(
    entry: Mapping[str, Any],
    *,
    case: Mapping[str, Any],
    effect: Mapping[str, Any] | None,
) -> list[dict[str, str]]:
    lead = canonicalize_lead(str(entry.get("lead") or ""))
    targets: list[dict[str, str]] = []
    for row in (effect or {}).get("changed") or []:
        if not isinstance(row, Mapping):
            continue
        node = str(row.get("node") or "").strip()
        if not node or not _is_feature_payload(_diff_payload(row)):
            continue
        node_lead = _feature_lead(node, case)
        if lead and node_lead and node_lead != lead:
            continue
        targets.append(feature_wiki_target(node))
    if targets:
        return targets
    if not lead:
        return []
    return [feature_wiki_target(node) for node in _lead_feature_nodes(case, lead)]


def affected_result_nodes(effect: Mapping[str, Any] | None) -> list[str]:
    found: list[str] = []
    for row in (effect or {}).get("changed") or []:
        if not isinstance(row, Mapping) or not _is_result_diff_row(row):
            continue
        node = str(row.get("node") or "").strip()
        if node and node not in found:
            found.append(node)
    return found


def _effect_changed_by_node(effect: Mapping[str, Any] | None) -> dict[str, Mapping[str, Any]]:
    found: dict[str, Mapping[str, Any]] = {}
    for row in (effect or {}).get("changed") or []:
        if not isinstance(row, Mapping):
            continue
        node = str(row.get("node") or "").strip()
        if node and node not in found:
            found[node] = row
    return found


def _node_aliases(name: str) -> set[str]:
    text = str(name or "").strip()
    if not text:
        return set()
    aliases = {text, text.lower()}
    stem, _lead = split_feature_id(text)
    if stem:
        aliases.add(stem)
        aliases.add(stem.lower())
    if "_lead_" in text:
        head = text.split("_lead_")[0]
        aliases.add(head)
        aliases.add(head.lower())
    return {item for item in aliases if item}


def _aliases_overlap(left: str, right: str) -> bool:
    return bool(_node_aliases(left) & _node_aliases(right))


def _name_in_nodes(name: str, pool: Iterable[str]) -> bool:
    return any(_aliases_overlap(name, item) for item in pool)


def _formula_names(formula: str) -> set[str]:
    text = str(formula or "")
    if not text.strip():
        return set()
    try:
        from graph_building.GraphBuilder import formula_variable_names

        return {str(item) for item in formula_variable_names(text) if str(item).strip()}
    except (TypeError, ValueError, SyntaxError):
        return set()


def _node_formula(node: str, *, case: Mapping[str, Any], graph: nx.DiGraph | None) -> str:
    name = str(node or "").strip()
    if graph is not None and graph.has_node(name):
        data = graph.nodes[name]
        text = str(data.get("formula") or data.get("expression") or "")
        if text:
            return text
    reads = case_reads(case)
    row = (reads.get("rules") or {}).get(name) if isinstance(reads.get("rules"), dict) else None
    if isinstance(row, dict):
        return str(row.get("formula") or row.get("expression") or "")
    return ""


def _result_dependency_nodes(
    node: str,
    *,
    case: Mapping[str, Any],
    graph: nx.DiGraph | None,
) -> set[str]:
    name = str(node or "").strip()
    deps: set[str] = {name} if name else set()
    if not name:
        return deps
    if graph is not None:
        from reasoning.qualifier_eval import diagnosis_tree

        deps |= incoming_math_tree(graph, name)
        deps |= diagnosis_tree(graph, case, name)
    formula = _node_formula(name, case=case, graph=graph)
    if formula:
        deps |= _formula_names(formula)
    return deps


def _fiducial_changed_feature_nodes(
    entry: Mapping[str, Any],
    *,
    case: Mapping[str, Any],
    effect: Mapping[str, Any] | None,
) -> list[str]:
    lead = canonicalize_lead(str(entry.get("lead") or ""))
    found: list[str] = []
    for row in (effect or {}).get("changed") or []:
        if not isinstance(row, Mapping):
            continue
        node = str(row.get("node") or "").strip()
        if not node or not _is_feature_payload(_diff_payload(row)):
            continue
        node_lead = _feature_lead(node, case)
        if lead and node_lead and node_lead != lead:
            continue
        if node not in found:
            found.append(node)
    return found


def _touched_nodes(
    entry: Mapping[str, Any],
    *,
    case: Mapping[str, Any],
    graph: nx.DiGraph | None,
    effect: Mapping[str, Any] | None,
) -> list[str]:
    kind = str(entry.get("kind") or "")
    found: list[str] = []

    def add(value: Any) -> None:
        text = str(value or "").strip()
        if text and text not in found:
            found.append(text)

    if kind == KIND_FEATURE:
        add(_feature_name(entry))
        add(entry.get("feature"))
        add(entry.get("node"))
    elif kind == KIND_FIDUCIAL:
        for node in _fiducial_changed_feature_nodes(entry, case=case, effect=effect):
            add(node)
    elif kind == KIND_QUALIFIER:
        add(entry.get("qualifier"))
        by = str(entry.get("by") or "").strip()
        if by and by != BY_SIGNAL_CHECK:
            add(by)
        qid = str(entry.get("qualifier") or "").strip()
        if graph is not None and qid:
            from reasoning.qualifier_eval import qualifier_targets

            for host in qualifier_targets(graph, qid):
                add(host)
    elif kind == KIND_RULE:
        add(entry.get("rule"))
        by = str(entry.get("by") or "").strip()
        if by and by != BY_SIGNAL_CHECK:
            add(by)
    return found


def _entry_reaches_result(
    entry: Mapping[str, Any],
    node: str,
    *,
    effect: Mapping[str, Any] | None,
    case: Mapping[str, Any],
    graph: nx.DiGraph | None,
) -> bool:
    name = str(node or "").strip()
    if not name:
        return False
    touches = _touched_nodes(entry, case=case, graph=graph, effect=effect)
    if not touches:
        return False
    if any(_aliases_overlap(touch, name) for touch in touches):
        return True
    deps = _result_dependency_nodes(name, case=case, graph=graph)
    return any(_name_in_nodes(touch, deps) for touch in touches)


def changed_result_nodes(effects: Iterable[Mapping[str, Any]] | None) -> list[str]:
    """Rule/diagnosis nodes recorded as changed, in effect order."""
    found: list[str] = []
    for effect in effects or []:
        if not isinstance(effect, Mapping):
            continue
        for node in affected_result_nodes(effect):
            if node not in found:
                found.append(node)
    return found


def reached_result_nodes_for_entry(
    entry: Mapping[str, Any],
    *,
    effects: Iterable[Mapping[str, Any]] | None,
    case: Mapping[str, Any] | None = None,
    graph: nx.DiGraph | None = None,
) -> list[str]:
    """Changed results whose dependency set includes this correction's node."""
    payload = case if isinstance(case, Mapping) else {}
    effect = effect_for_entry(str(entry.get("id") or ""), effects)
    found: list[str] = []
    for node in changed_result_nodes(effects):
        if _entry_reaches_result(entry, node, effect=effect, case=payload, graph=graph):
            found.append(node)
    return found


def entries_touching_changed_result(
    entries: Iterable[Mapping[str, Any]],
    node: str,
    *,
    effects: Iterable[Mapping[str, Any]] | None,
    case: Mapping[str, Any] | None = None,
    graph: nx.DiGraph | None = None,
) -> list[dict[str, Any]]:
    """Recorded corrections whose node is in this result's dependency set."""
    payload = case if isinstance(case, Mapping) else {}
    found: list[dict[str, Any]] = []
    for raw in entries:
        if not isinstance(raw, Mapping):
            continue
        item = dict(raw)
        effect = effect_for_entry(str(item.get("id") or ""), effects)
        if _entry_reaches_result(item, node, effect=effect, case=payload, graph=graph):
            found.append(item)
    return found


def wiki_target_for_changed_result(
    node: str,
    *,
    case: Mapping[str, Any] | None = None,
    graph: nx.DiGraph | None = None,
    effect: Mapping[str, Any] | None = None,
) -> dict[str, str] | None:
    payload = case if isinstance(case, Mapping) else {}
    name = str(node or "").strip()
    row = _effect_changed_by_node(effect).get(name)
    return _wiki_target_for_diff_node(name, row, case=payload, graph=graph)


def format_changed_result_heading(
    node: str,
    *,
    case: Mapping[str, Any] | None = None,
    graph: nx.DiGraph | None = None,
    effect: Mapping[str, Any] | None = None,
) -> str:
    name = str(node or "").strip()
    target = wiki_target_for_changed_result(name, case=case, graph=graph, effect=effect)
    if target and target.get("type") == "diagnosis":
        return diagnosis_link(name)
    return name


def format_change_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, dict):
        return "{...}"
    if value is None:
        return "none"
    return str(value)


def format_change_line(entry: Mapping[str, Any]) -> str:
    kind = str(entry.get("kind") or "")
    reason = str(entry.get("reason") or "").strip()
    if kind == KIND_FIDUCIAL:
        label = (
            f"Fiducial {entry.get('fiducial')} on {entry.get('lead')} "
            f"beat {entry.get('beat')}"
        )
        old = entry.get("old")
        new = entry.get("new")
    elif kind == KIND_FEATURE:
        label = (
            f"Feature {entry.get('feature')} "
            f"{entry.get('lead') or 'all'} beats {entry.get('beats') or 'all'}"
        )
        old = entry.get("old")
        new = entry.get("new")
    elif kind == KIND_RULE:
        label = f"Rule {entry.get('rule')} beats {entry.get('beats') or 'all'}"
        old = entry.get("old")
        new = entry.get("value")
    elif kind == KIND_BEAT_ARTIFACT:
        label = f"Beat flagged as artifact at sample {entry.get('r_peak_sample')} (beat count)"
        old = entry.get("old")
        new = entry.get("new")
    elif kind == KIND_QUALIFIER:
        label = f"Qualifier {entry.get('qualifier')}"
        if "old" in entry or "new" in entry:
            old = entry.get("old")
            new = entry.get("new")
        else:
            old = _qualifier_outcome_before(entry)
            new = _qualifier_outcome(entry)
    else:
        label = kind or "change"
        old = entry.get("old")
        new = entry.get("new")
    parts = [label, f"{format_change_value(old)} → {format_change_value(new)}"]
    if reason:
        parts.append(reason)
    return " — ".join(parts)


def recorded_diagnosis_status(entry: Mapping[str, Any], effect: Mapping[str, Any] | None) -> tuple[Any, Any]:
    by = str(entry.get("by") or "").strip()
    picked: Mapping[str, Any] | None = None
    for row in (effect or {}).get("changed") or []:
        if not isinstance(row, Mapping) or not _is_result_diff_row(row):
            continue
        payload = _diff_payload(row)
        if not isinstance(payload, Mapping):
            continue
        if "math_status" not in payload and "status" not in payload:
            continue
        node = str(row.get("node") or "").strip()
        if by and node == by:
            picked = row
            break
        if picked is None:
            picked = row
    if picked is None:
        return None, None

    def _status(payload: Any) -> Any:
        if isinstance(payload, Mapping):
            if payload.get("status") is not None:
                value = payload.get("status")
            else:
                value = payload.get("math_status")
            if str(value or "").strip().lower() == MATH_STATUS_PENDING:
                return MATH_STATUS_PENDING
            return value
        return payload

    return _status(picked.get("before")), _status(picked.get("after"))


def override_entry_changed_result(
    entry: Mapping[str, Any],
    *,
    case: Mapping[str, Any] | None = None,
    graph: nx.DiGraph | None = None,
    facts_before: Mapping[str, Any] | None = None,
    effects: list[Mapping[str, Any]] | None = None,
) -> bool | None:
    del facts_before
    if not effects:
        return None
    payload = case if isinstance(case, Mapping) else {}
    return bool(
        reached_result_nodes_for_entry(entry, effects=effects, case=payload, graph=graph)
    )


def wiki_target_resolvable(
    target: Mapping[str, str],
    *,
    case: Mapping[str, Any],
    evidence: Mapping[str, Any],
    graph: nx.DiGraph | None,
) -> bool:
    kind = str(target.get("type") or "").strip()
    node_id = str(target.get("id") or "").strip()
    if not kind or not node_id:
        return False
    if kind == "section":
        if node_id in _CODE_SECTION_IDS:
            return True
        return node_id.startswith(("not_assessed_", "conclusion_"))
    if kind == "diagnosis":
        if node_id in set(candidate_ids(case)):
            return True
        return graph is not None and node_id in graph
    if kind == "evidence":
        return node_id in _evidence_items(evidence)
    reads = case_reads(case)
    if kind == "rule":
        rules = reads.get("rules") or {}
        return isinstance(rules, dict) and node_id in rules
    if kind == "qualifier":
        catalog = reads.get("qualifiers") or {}
        return isinstance(catalog, dict) and node_id in catalog
    if kind == "patient":
        patient = reads.get("patient") or {}
        return isinstance(patient, dict) and node_id in patient
    if kind == "feature":
        features = reads.get("features") or {}
        if isinstance(features, dict):
            for row in features.values():
                if not isinstance(row, dict):
                    continue
                stem = str(row.get("stem") or row.get("id") or "")
                if stem == node_id or str(row.get("id") or "") == node_id:
                    return True
        return graph is not None and node_id in graph
    return False


def validate_document_wiki_targets(
    document: Mapping[str, Any],
    *,
    case: Mapping[str, Any],
    evidence: Mapping[str, Any],
    graph: nx.DiGraph | None = None,
) -> list[str]:
    errors: list[str] = []
    for target in iter_document_wiki_targets(document):
        if not wiki_target_resolvable(target, case=case, evidence=evidence, graph=graph):
            errors.append(f"{target.get('type')}:{target.get('id')}")
    return errors


def iter_report_items_needing_wiki(document: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    rows: list[Mapping[str, Any]] = []
    for section in document.get("sections") or []:
        if not isinstance(section, dict):
            continue
        for widget in section.get("widgets") or []:
            if isinstance(widget, dict) and "raw" in widget:
                rows.append(widget)
        for item in section.get("items") or []:
            if isinstance(item, dict) and str(item.get("kind") or ""):
                rows.append(item)
        for fold in section.get("folds") or []:
            if isinstance(fold, dict):
                rows.extend(_fold_rows_needing_wiki(fold))
    return rows


def _fold_rows_needing_wiki(fold: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    rows: list[Mapping[str, Any]] = [fold]
    for item in fold.get("items") or []:
        if isinstance(item, dict) and str(item.get("kind") or ""):
            rows.append(item)
    for nested in fold.get("folds") or []:
        if isinstance(nested, dict):
            rows.extend(_fold_rows_needing_wiki(nested))
    return rows


def validate_report_item_wiki_targets(
    document: Mapping[str, Any],
    *,
    case: Mapping[str, Any],
    evidence: Mapping[str, Any],
    graph: nx.DiGraph | None = None,
) -> list[str]:
    errors = validate_document_wiki_targets(document, case=case, evidence=evidence, graph=graph)
    for row in iter_report_items_needing_wiki(document):
        targets = _targets_on_row(row)
        if not targets:
            errors.append("missing_targets")
            continue
        if not any(
            wiki_target_resolvable(target, case=case, evidence=evidence, graph=graph) for target in targets
        ):
            errors.append("unresolvable_item")
    return errors
