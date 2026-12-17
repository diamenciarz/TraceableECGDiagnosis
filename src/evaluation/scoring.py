"""Score pipeline output against dataset ``GroundTruth`` only.

Layer 1: no LLM calls, no imports above this layer. Report-structure checks
stay in ``app.evaluation_service`` because they read reasoning helpers.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

from ecgpipeline.content_hash import graph_content_sha256
from ecgpipeline.signal_labels import MUST_NOT_CALL_GROUP
from evaluation.ground_truth import GroundTruth
from evaluation.label_map import (
    BROADER,
    EXACT,
    MAPPED_DATASETS,
    UNAVAILABLE_CHANGED,
    UNAVAILABLE_NO_MAP,
    UNAVAILABLE_NODES,
    UNAVAILABLE_WRONG_GRAPH,
    LabelMap,
    description_sha256,
    load_label_map,
)
from symptom_detection.delineation_cache import delineation_is_non_evaluable

_STATUS_RANK = {"match": 2, "semi-match": 1, "miss": 0}
_LEDGER_PRESENT = "present"


class ExpectedLabel(NamedTuple):
    """One expected dataset label. ``group`` and ``dataset`` key the label map."""

    label: str
    group: str = ""
    dataset: str = ""


class SubtypeIndex:
    """Transitive ``subtype_of`` closure for one KB, plus its dataset label map.

    Edges point from the more specific diagnosis to the broader parent.
    ``up[node][ancestor]`` is the shortest hop count along those edges.
    ``label_map`` is the map written for this KB's ``kb_hash`` and graph. When
    there is none, or it is refused, ``label_map_status`` says why and dataset
    labels are not scored.
    """

    def __init__(self) -> None:
        self.ids: set[str] = set()
        self.alias: dict[str, str] = {}
        self.up: dict[str, dict[str, int]] = {}
        self.loaded: bool = False
        self.label_map: LabelMap | None = None
        self.label_map_status: str = UNAVAILABLE_NO_MAP
        self.loaded_label_map_digest: str = ""

    def resolve(self, name: str) -> str | None:
        if name in self.ids:
            return name
        return self.alias.get(name)

    def needs_label_map(self, dataset: str) -> bool:
        return dataset in MAPPED_DATASETS

    def label_targets(self, expected: ExpectedLabel) -> tuple[tuple[str, str], ...]:
        """``(KB diagnosis id, exact|broader)`` the label map gives a dataset label."""
        if self.label_map is None or not self.needs_label_map(expected.dataset):
            return ()
        return tuple(
            (entry.diagnosis, entry.relation)
            for entry in self.label_map.lookup(expected.dataset, expected.group, expected.label)
        )

    def relation(self, called: str, expected: str | ExpectedLabel) -> tuple[str, int | None]:
        """How ``called`` sits relative to ``expected``.

        ``match`` is the same diagnosis or a more specific subtype, or the KB
        diagnosis the label map gives as ``exact`` for a dataset label.
        ``semi-match`` is a strictly more general ancestor, or the KB diagnosis
        the label map gives as ``broader``. Anything else, including a sibling,
        is ``miss``. Hops are None on a miss.
        """
        wanted = expected if isinstance(expected, ExpectedLabel) else ExpectedLabel(expected)
        if self.needs_label_map(wanted.dataset):
            # A dataset label reaches the KB only through its label map entries.
            called_id = self.resolve(called)
            best: tuple[str, int | None] = ("miss", None)
            for node, mapped in self.label_targets(wanted):
                if called_id != node:
                    continue
                if mapped == EXACT:
                    return "match", 0
                best = ("semi-match", 0)
            return best
        expected = wanted.label
        if called == expected:
            return "match", 0
        called_id = self.resolve(called)
        expected_id = self.resolve(expected)
        if called_id is not None and called_id == expected_id:
            return "match", 0
        if called_id is None or expected_id is None:
            return "miss", None
        specific = self.up.get(called_id, {}).get(expected_id)
        if specific is not None:
            return "match", specific
        general = self.up.get(expected_id, {}).get(called_id)
        if general is not None:
            return "semi-match", general
        return "miss", None


def _graph_sha256(graph: Any | None) -> str:
    """The system's canonical ``graph_sha256`` (``app.kb_identity``) of a loaded graph; "" when it cannot be hashed."""
    if graph is None:
        return ""
    try:
        return graph_content_sha256(graph)
    except (AttributeError, TypeError, ValueError):
        return ""


def _node_problems(label_map: LabelMap, graph: Any) -> str:
    """Why the map's nodes do not fit ``graph``: missing nodes and changed descriptions. "" when they fit."""
    try:
        attrs = {str(node): data for node, data in graph.nodes(data=True)}
    except (AttributeError, TypeError, ValueError):
        return ""
    missing: list[str] = []
    changed: list[str] = []
    seen: set[str] = set()
    for entry in label_map.entries:
        if entry.diagnosis in seen:
            continue
        seen.add(entry.diagnosis)
        data = attrs.get(entry.diagnosis)
        if data is None:
            missing.append(entry.diagnosis)
        elif description_sha256((data or {}).get("description")) != entry.description_sha256:
            changed.append(entry.diagnosis)
    parts = []
    if missing:
        parts.append("missing: " + ", ".join(missing))
    if changed:
        parts.append("description changed: " + ", ".join(changed))
    return "; ".join(parts)


def subtype_index_from_graph(
    graph: Any | None,
    kb_hash: str,
    *,
    setup_label_map_digest: str | None = None,
    label_map_root: Path | None = None,
) -> SubtypeIndex:
    """Index of one KB. ``kb_hash`` selects its label map; "" means no KB identity.

    The map is used only for the graph it was written for: its stored
    ``graph_sha256`` must equal the ``graph_sha256`` of ``graph``. A map for
    another graph, or no graph to check it against, is refused and
    ``label_map_status`` says so. So is a map that names a KB node the graph does
    not have, or whose description no longer has the stored ``description_sha256``
    (the status lists the node ids).

    ``setup_label_map_digest`` is the digest of the map a setup captured when it
    was confirmed ("" when the KB had none then). When it is given, the map on
    disk must have exactly that digest, or the map is refused: a score is never
    computed with a map the setup did not confirm. ``loaded_label_map_digest``
    is the digest of the map that was found, used or not.
    """
    index = SubtypeIndex()
    label_map = load_label_map(kb_hash, label_map_root)
    if label_map is not None:
        index.loaded_label_map_digest = label_map.digest
        problems = _node_problems(label_map, graph) if graph is not None else ""
        if problems:
            index.label_map_status = f"{UNAVAILABLE_NODES} ({problems})"
        elif _graph_sha256(graph) != label_map.graph_sha256:
            index.label_map_status = UNAVAILABLE_WRONG_GRAPH
        elif setup_label_map_digest is not None and setup_label_map_digest != label_map.digest:
            index.label_map_status = UNAVAILABLE_CHANGED
        else:
            index.label_map = label_map
            index.label_map_status = "ok"
    elif setup_label_map_digest:
        index.label_map_status = UNAVAILABLE_CHANGED
    if graph is None:
        return index
    nodes = getattr(graph, "nodes", None)
    edges = getattr(graph, "edges", None)
    if not callable(nodes) or not callable(edges):
        return index
    try:
        node_items = list(nodes(data=True))
        edge_items = list(edges(data=True))
    except (TypeError, ValueError):
        return index
    parents: dict[str, list[str]] = {}
    for item in edge_items:
        if len(item) < 3 or not isinstance(item[2], dict):
            data: dict[str, Any] = {}
            src, dst = item[0], item[1]
        else:
            src, dst, data = item[0], item[1], item[2]
        relation = str(data.get("relationship") or data.get("relation") or "")
        if relation != "subtype_of":
            continue
        child = str(src)
        parent = str(dst)
        if not child or not parent or child == parent:
            continue
        row = parents.setdefault(child, [])
        if parent not in row:
            row.append(parent)
    raw_nodes: list[tuple[str, dict[str, Any]]] = []
    for node, data in node_items:
        raw_nodes.append((str(node), data if isinstance(data, dict) else {}))
    endpoints: set[str] = set()
    for child, row in parents.items():
        endpoints.add(child)
        endpoints.update(row)
    ids: set[str] = set(endpoints)
    for node_id, data in raw_nodes:
        if str(data.get("type") or "") == "Diagnosis":
            ids.add(node_id)
    alias_hits: dict[str, set[str]] = {}
    for node_id, data in raw_nodes:
        if node_id not in ids:
            continue
        for key in ("Name", "label"):
            text = str(data.get(key) or "").strip()
            if not text or text == node_id or text in ids:
                continue
            alias_hits.setdefault(text, set()).add(node_id)
    index.ids = ids
    index.alias = {
        text: next(iter(owners))
        for text, owners in alias_hits.items()
        if len(owners) == 1
    }
    up: dict[str, dict[str, int]] = {}
    for start in ids:
        dist: dict[str, int] = {}
        seen = {start}
        pending = [(start, 0)]
        while pending:
            node, hops = pending.pop(0)
            for parent in parents.get(node, []):
                if parent in seen:
                    continue
                seen.add(parent)
                dist[parent] = hops + 1
                pending.append((parent, hops + 1))
        up[start] = dist
    index.up = up
    index.loaded = True
    return index


def diagnoses_from_truth(truth: GroundTruth) -> tuple[list[ExpectedLabel], list[ExpectedLabel]]:
    expected: list[ExpectedLabel] = []
    blocked: list[ExpectedLabel] = []
    dataset = str(truth.dataset or "")
    for row in truth.diagnoses:
        if not isinstance(row, dict):
            continue
        label = str(row.get("label") or "").strip()
        if not label:
            continue
        group = str(row.get("group") or "")
        if group == MUST_NOT_CALL_GROUP:
            item = ExpectedLabel(label, group, dataset)
            if item not in blocked:
                blocked.append(item)
            continue
        item = ExpectedLabel(label, group, dataset)
        if item not in expected:
            expected.append(item)
    return expected, blocked


def _no_qrs_status(result: Mapping[str, Any] | None) -> str | None:
    """Return the delineation status when scoring must refuse the payload.

    Looks at the result, a nested ``signal``, and ``evaluability``. Both
    ``no_qrs`` and delineation-missing are non-evaluable. An absent status
    stays unknown.
    """
    if not isinstance(result, Mapping):
        return None
    blocks: list[Mapping[str, Any]] = [result]
    signal = result.get("signal")
    if isinstance(signal, Mapping):
        blocks.append(signal)
    evaluability = result.get("evaluability")
    if isinstance(evaluability, Mapping):
        blocks.append(evaluability)
    for block in blocks:
        status = str(block.get("delineation_status") or "").strip()
        if delineation_is_non_evaluable(status):
            return status
    return None


def _unavailable(reason: str) -> dict[str, Any]:
    """No label map for this KB: the dataset labels are not scored, and it is said."""
    return {
        "verdict": "unavailable",
        "called": [],
        "checks": {},
        "unavailable": reason,
        "reason": reason,
    }


def _not_scored(status: str) -> dict[str, Any]:
    """A non-evaluable delineation is not a pass or a fail on empty findings."""
    return {
        "verdict": "not_evaluable",
        "called": [],
        "checks": {},
        "delineation_status": status,
    }


def score(
    truth: object,
    result: dict[str, Any] | None,
    *,
    mode: str = "free",
    graph: Any | None = None,
) -> dict[str, Any]:
    """Score ``result`` against ``truth``.

    Raises ``TypeError`` unless ``truth`` is a ``GroundTruth`` instance.
    A ``no_qrs`` delineation is not scored.
    """
    if not isinstance(truth, GroundTruth):
        raise TypeError("scorer accepts only GroundTruth")
    refused = _no_qrs_status(result if isinstance(result, dict) else None)
    if refused:
        return _not_scored(refused)
    index = graph if isinstance(graph, SubtypeIndex) else subtype_index_from_graph(graph, "")
    if index.needs_label_map(str(truth.dataset or "")) and index.label_map is None:
        return _unavailable(index.label_map_status)
    expected, blocked = diagnoses_from_truth(truth)
    return score_diagnoses(expected, blocked, result, mode=mode, graph=index)


def blocked_calls(blocked: list[ExpectedLabel], called: list[str], index: SubtypeIndex) -> list[str]:
    """The called diagnoses a ``must_not_call`` row forbids, in call order.

    A blocked name that is a KB diagnosis id forbids that diagnosis. A blocked
    dataset label forbids the KB diagnoses its label map entry gives as ``exact``
    (the call contradicts the label); a ``broader`` entry never forbids a call.
    """
    forbidden: set[str] = set()
    for item in blocked:
        forbidden.add(item.label)
        forbidden.update(node for node, relation in index.label_targets(item) if relation == EXACT)
    return [name for name in dict.fromkeys(called) if name in forbidden]


def score_diagnoses(
    expected_names: list[str | ExpectedLabel],
    blocked_names: list[str | ExpectedLabel],
    result: dict[str, Any] | None,
    *,
    mode: str = "free",
    graph: Any | None = None,
) -> dict[str, Any]:
    payload = result if isinstance(result, dict) else {}
    refused = _no_qrs_status(payload)
    if refused:
        return _not_scored(refused)
    index = graph if isinstance(graph, SubtypeIndex) else subtype_index_from_graph(graph, "")
    called = (
        called_from_ranking(payload.get("diagnosis_ranking"))
        if mode == "free"
        else called_from_reasoning(payload)
    )
    blocked = [item if isinstance(item, ExpectedLabel) else ExpectedLabel(item) for item in blocked_names]
    if index.label_map is None and any(index.needs_label_map(item.dataset) for item in blocked):
        return _unavailable(index.label_map_status)
    present = blocked_calls(blocked, called, index)
    if mode == "free":
        cited = rule_citations(payload) | explicit_citations(payload)
    else:
        cited = explicit_citations(payload)
    uncited = [name for name in called if name not in cited]
    checks: dict[str, Any] = {
        "expected_present": expected_check(expected_names, called, index),
        "must_not_call_absent": {"pass": not present, "present": present},
        "every_call_cited": {"pass": not uncited, "uncited": uncited},
    }
    passed = all(bool(item.get("pass")) for item in checks.values())
    return {"verdict": "pass" if passed else "fail", "called": called, "checks": checks}


def score_expected(
    expected_names: list[str | ExpectedLabel],
    called: list[str],
    index: SubtypeIndex,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in expected_names:
        expected = item if isinstance(item, ExpectedLabel) else ExpectedLabel(item)
        best_status = "miss"
        best_hops: int | None = None
        best_via: str | None = None
        best_order: int | None = None
        for order, name in enumerate(called):
            status, hops = index.relation(name, expected)
            if status == "miss":
                continue
            better = best_via is None or _STATUS_RANK[status] > _STATUS_RANK[best_status]
            if not better and status == best_status and hops is not None and best_hops is not None:
                if hops < best_hops:
                    better = True
                elif hops == best_hops and best_order is not None and order < best_order:
                    better = True
            if better:
                best_status = status
                best_hops = hops
                best_via = name
                best_order = order
        rows.append({
            "expected": expected.label,
            "group": expected.group,
            "dataset": expected.dataset,
            "status": best_status,
            "via": best_via,
        })
    return rows


def expected_check(
    expected_names: list[str | ExpectedLabel],
    called: list[str],
    index: SubtypeIndex,
) -> dict[str, Any]:
    rows = score_expected(expected_names, called, index)
    missing = [row["expected"] for row in rows if row["status"] != "match"]
    return {"pass": not missing, "missing": missing, "diagnoses": rows}


def call_grade(called: str, expected_names: list[str | ExpectedLabel], index: SubtypeIndex) -> str:
    best = "miss"
    for expected in expected_names:
        status, _hops = index.relation(called, expected)
        if status == "match":
            return "match"
        if status == "semi-match":
            best = "semi-match"
    return best


def called_from_ranking(ranking: Any) -> list[str]:
    names: list[str] = []
    if not isinstance(ranking, list):
        return names
    for item in ranking:
        if not isinstance(item, dict):
            continue
        peaks = item.get("active_r_peaks") or []
        if item.get("active") or item.get("overlay_active") or peaks:
            name = str(item.get("name") or "").strip()
            if name and name not in names:
                names.append(name)
    return names


def called_from_reasoning(result: dict[str, Any]) -> list[str]:
    ledger_names = _called_from_v5_ledger(result)
    if ledger_names:
        return ledger_names
    names = called_from_ranking(result.get("diagnosis_ranking"))
    log = result.get("log") if isinstance(result.get("log"), dict) else {}
    overlay = log.get("overlay") if isinstance(log.get("overlay"), dict) else {}
    diagnoses = overlay.get("diagnoses") if isinstance(overlay.get("diagnoses"), dict) else {}
    for name, item in diagnoses.items():
        if not isinstance(item, dict):
            continue
        if item.get("active") or item.get("active_r_peaks"):
            text = str(name).strip()
            if text and text not in names:
                names.append(text)
    for item in log.get("diagnoses") or []:
        if isinstance(item, dict) and item.get("overlay_active"):
            text = str(item.get("name") or "").strip()
            if text and text not in names:
                names.append(text)
    if names:
        return names
    return called_from_ranking(log.get("diagnosis_ranking"))


def rule_citations(result: dict[str, Any]) -> set[str]:
    rules = result.get("rules") if isinstance(result.get("rules"), dict) else {}
    visualization = rules.get("visualization") if isinstance(rules, dict) else None
    if not isinstance(visualization, list):
        visualization = result.get("visualization") if isinstance(result.get("visualization"), list) else []
    cited: set[str] = set()
    for rule in visualization:
        if not isinstance(rule, dict) or rule.get("satisfied") is False:
            continue
        if not str(rule.get("rule_name") or "").strip():
            continue
        for name in rule.get("resulting_diagnoses") or []:
            text = str(name).strip()
            if text:
                cited.add(text)
    return cited


def explicit_citations(result: dict[str, Any]) -> set[str]:
    cited: set[str] = set()
    ranking = result.get("diagnosis_ranking")
    if isinstance(ranking, list):
        for item in ranking:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip()
            if name and (_nonempty(item.get("citations")) or _motivation_cited(item.get("motivations"))):
                cited.add(name)
    log = result.get("log") if isinstance(result.get("log"), dict) else {}
    for item in log.get("diagnoses") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if name and (_nonempty(item.get("citations")) or _motivation_cited(item.get("motivations"))):
            cited.add(name)
    cited.update(_called_from_v5_ledger(result))
    return cited


def metric_block(
    true_expected: int,
    true_called: int,
    n_expected: int,
    n_called: int,
) -> dict[str, Any]:
    return {
        "accuracy": _ratio(true_expected + true_called, n_expected + n_called),
        "precision": _ratio(true_called, n_called),
        "recall": _ratio(true_expected, n_expected),
        "expected": n_expected,
        "called": n_called,
        "true_expected": true_expected,
        "true_called": true_called,
    }


def diagnosis_pool(verdicts: list[dict[str, Any]], index: SubtypeIndex) -> dict[str, Any]:
    n_expected = 0
    n_called = 0
    expected_match = 0
    expected_semi = 0
    called_match = 0
    called_semi = 0
    for verdict in verdicts:
        called = [str(name) for name in (verdict.get("called") or []) if str(name).strip()]
        checks = verdict.get("checks") if isinstance(verdict.get("checks"), dict) else {}
        present = checks.get("expected_present") if isinstance(checks.get("expected_present"), dict) else {}
        raw_rows = present.get("diagnoses") if isinstance(present.get("diagnoses"), list) else []
        expected_names: list[ExpectedLabel] = []
        for row in raw_rows:
            if not isinstance(row, dict):
                continue
            name = str(row.get("expected") or "").strip()
            if not name:
                continue
            status = str(row.get("status") or "miss")
            expected_names.append(
                ExpectedLabel(name, str(row.get("group") or ""), str(row.get("dataset") or ""))
            )
            n_expected += 1
            if status == "match":
                expected_match += 1
            elif status == "semi-match":
                expected_semi += 1
        n_called += len(called)
        for name in called:
            grade = call_grade(name, expected_names, index)
            if grade == "match":
                called_match += 1
            elif grade == "semi-match":
                called_semi += 1
    # Lenient: a broader or ancestor hit is a true positive. Strict: it is a
    # missed expectation, and the call is not a false positive either, so it
    # leaves the called count.
    return {
        "semi_as_match": metric_block(
            expected_match + expected_semi,
            called_match + called_semi,
            n_expected,
            n_called,
        ),
        "semi_as_miss": metric_block(
            expected_match,
            called_match,
            n_expected,
            n_called - called_semi,
        ),
    }


def report_outcome_fields(result: Mapping[str, Any] | None) -> dict[str, Any]:
    """How the report of one reasoning test ended (STA-474).

    ``report_outcome`` is ``"submitted"`` or ``"fallback"`` (the ledger fallback report,
    with its ``fallback_reason``); ``report_downgraded_checks`` lists the checks that were
    downgraded to a warning on this test, empty when none. A result that carries no report
    store has no outcome to state.
    """
    payload = result if isinstance(result, Mapping) else {}
    report = payload.get("report")
    if not isinstance(report, Mapping):
        return {}
    fields: dict[str, Any] = {}
    if report.get("submitted"):
        fields["report_outcome"] = "submitted"
    else:
        fields["report_outcome"] = "fallback"
        fields["fallback_reason"] = str(report.get("fallback_reason") or "report not submitted")
    downgraded = payload.get("report_downgraded_checks")
    fields["report_downgraded_checks"] = [str(item) for item in downgraded] if isinstance(downgraded, list) else []
    return fields


def _called_from_v5_ledger(result: dict[str, Any]) -> list[str]:
    ledger = result.get("ledger") if isinstance(result.get("ledger"), dict) else {}
    if not ledger:
        log = result.get("log") if isinstance(result.get("log"), dict) else {}
        ledger = log.get("ledger") if isinstance(log.get("ledger"), dict) else {}
    rows = ledger.get("rows") if isinstance(ledger.get("rows"), dict) else {}
    names: list[str] = []
    for dx_id, row in rows.items():
        if not isinstance(row, dict):
            continue
        if str(row.get("status") or "") != _LEDGER_PRESENT:
            continue
        text = str(dx_id).strip()
        if text and text not in names:
            names.append(text)
    return names


def _nonempty(value: Any) -> bool:
    if isinstance(value, list):
        return len(value) > 0
    if isinstance(value, dict):
        return any(isinstance(item, list) and item for item in value.values())
    return False


def _motivation_cited(motivations: Any) -> bool:
    if not isinstance(motivations, list):
        return False
    for item in motivations:
        if not isinstance(item, dict):
            continue
        if _nonempty(item.get("citations")) or _nonempty(item.get("grounds")):
            return True
    return False


def _ratio(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator
