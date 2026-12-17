"""STA-464: a value list without beat ids is never beats 0..n-1.

Real case B data only: ``caseB_rules_stage.json`` (45 verbatim engine rows) and the
real KB. The id-less rows come from the real producer: the real engine
(``AnomalyDetector.evaluate_rules`` over the real KB) run on the real stored leaf
values, with each metric leaf built by ``AnomalyDetector._build_metric_trace(...,
beat_ids=None)``, which emits ``beat_ids: []`` (AnomalyDetector.py:918). No dict is
hand-stripped. The rule-level output rows are built by ``SymptomEvaluation.as_trace_dict``
(the real serializer), which omits ``beat_ids`` when there are none.

Per reader: (a) the values stay visible, unattributed; (b) no beat index appears;
(c) the same values WITH ids keep their ids unchanged.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from helpers import caseB_real as real  # noqa: E402
from reasoning import case_reads, diagnosis_timeline, long_signal, pack, report_model, rerun  # noqa: E402
from reasoning.run_state import CASE_STORE  # noqa: E402
from reasoning.seed import seed_reasoning_run  # noqa: E402
from ecgpipeline.beat_values import beat_values  # noqa: E402
from symptom_detection.AnomalyDetector import AnomalyDetector  # noqa: E402
from symptom_detection.provenance import SymptomEvaluation  # noqa: E402
from symptom_detection.rule_cache import GraphRuleStore  # noqa: E402
from app.values_snapshots import math_run_id_for  # noqa: E402

RULE = "pe_suspicion_pattern"
FEATURE = "ST_deviation_J_point_lead_V1"
OUT_RULE = "rule_six_lead_st_depression"


def _walk(trace: dict[str, Any]):
    yield trace
    for child in trace.get("components") or []:
        yield from _walk(child)


def _trace(rows: list[dict[str, Any]], rule: str, name: str) -> dict[str, Any]:
    row = next(r for r in rows if r["rule_name"] == rule)
    return next(t for top in row["triggered_symptoms"] for t in _walk(top) if t.get("node_name") == name)


def _all_values(rows: list[dict[str, Any]], name: str) -> list[Any]:
    """Every value of the feature across all rules, in reader walk order (it recurs in many rules)."""
    return [
        v
        for row in rows
        for top in row["triggered_symptoms"]
        for t in _walk(top)
        if t.get("node_name") == name and isinstance(t.get("value"), list)
        for v in t["value"]
    ]


@pytest.fixture(scope="module")
def with_ids() -> list[dict[str, Any]]:
    return real.verbatim_rows()


@pytest.fixture(scope="module")
def producer_idless() -> list[dict[str, Any]]:
    """Real engine rows whose metric leaves were produced without beat ids."""
    stage = real.load_stage()
    detector = AnomalyDetector.from_graphml(real.REAL / "kb160701_Graph.graphml")
    leaves: dict[str, dict[str, Any]] = {}
    for rule in stage["visualization"]:
        for top in rule["triggered_symptoms"]:
            for trace in _walk(top):
                if trace.get("source") in ("metric", "script") and trace.get("node_name"):
                    leaves[trace["node_name"]] = trace
    cache = {}
    for name, leaf in leaves.items():
        value = leaf["value"]
        array = np.asarray(value, dtype=float) if isinstance(value, list) else value
        points = np.asarray(leaf["indexes"].get("points") or [], dtype=int)
        if leaf.get("source") == "metric":
            trace = detector._build_metric_trace(
                name, leaf.get("metric_name") or name, leaf.get("lead") or "", array, points, beat_ids=None
            )
        else:
            trace = dict(leaf, beat_ids=[])
        cache[name] = SymptomEvaluation(name, array, points, trace, beat_ids=np.array([], dtype=int))
    ir = types.SimpleNamespace(beats=list(range(int(stage["heartbeat_count"]))))
    detector._resolve_ir = lambda *args, **kwargs: ir
    result = detector.evaluate_rules({}, 250, None, include_trace=True, _cache=cache)
    by_name = {row["rule_name"]: row for row in result["trace"]["rules"]}
    return [by_name[row["rule_name"]] for row in stage["visualization"]]


@pytest.fixture(scope="module")
def beats() -> list[dict[str, Any]]:
    return real.load_stage()["beats"]


def test_producer_really_emits_idless_lists(with_ids, producer_idless) -> None:
    leaf = _trace(producer_idless, RULE, FEATURE)
    assert isinstance(leaf["value"], list) and leaf["value"]
    assert not leaf.get("beat_ids")
    assert _all_values(producer_idless, FEATURE) == _all_values(with_ids, FEATURE)
    assert _trace(with_ids, RULE, FEATURE)["beat_ids"]


def test_accessor_rule() -> None:
    assert beat_values({"value": [1, 2], "beat_ids": [4, 7]}).attributed == ((4, 1), (7, 2))
    for ids in (None, [], [1], [1, 2, 3], ["x", 2], [True, 2]):
        got = beat_values({"value": [1, 2], "beat_ids": ids})
        assert got.attributed == () and got.unattributed == (1, 2)
    assert beat_values({"value": 3.5}) == ((), (3.5,))
    assert beat_values({"value": None}) == ((), ())


def test_case_reads_align_trace_values(with_ids, producer_idless) -> None:
    ref = _trace(with_ids, RULE, FEATURE)
    aligned, loose = case_reads._align_trace_values(ref)
    assert aligned == dict(zip(ref["beat_ids"], ref["value"])) and loose == []  # (c)
    per_beat, _scalars, unattributed = case_reads._rule_inputs(
        next(r for r in with_ids if r["rule_name"] == RULE)
    )
    assert {b for b, v in per_beat.items() if FEATURE in v} == set(ref["beat_ids"])  # (c)

    row = next(r for r in producer_idless if r["rule_name"] == RULE)
    aligned, loose = case_reads._align_trace_values(_trace(producer_idless, RULE, FEATURE))
    assert aligned == {} and loose == ref["value"]  # (a)
    per_beat, _scalars, unattributed = case_reads._rule_inputs(row)
    assert [b for b, v in per_beat.items() if FEATURE in v] == []  # (b)
    assert unattributed[FEATURE] == ref["value"]  # (a)


def test_case_reads_output_by_beat(with_ids) -> None:
    ref = next(r for r in with_ids if r["rule_name"] == OUT_RULE)
    outputs, loose = case_reads._output_by_beat(ref)
    assert outputs == dict(zip(ref["beat_ids"], ref["value"])) and loose == []  # (c)

    produced = SymptomEvaluation(
        OUT_RULE, np.asarray(ref["value"], dtype=object), np.array([], dtype=int), {}, beat_ids=np.array([], dtype=int)
    ).as_trace_dict()
    assert "beat_ids" not in produced and produced["value"] == ref["value"]
    outputs, loose = case_reads._output_by_beat({"rule_name": OUT_RULE, **produced})
    assert outputs == {}  # (b)
    assert loose == ref["value"]  # (a)


def test_report_model_feature_snapshot(with_ids, producer_idless, beats) -> None:
    ref = _trace(with_ids, RULE, FEATURE)
    peaks = {b["ordinal"]: str(b["r_peak_sample"]) for b in beats}
    got = report_model.feature_snapshot(with_ids, beats)[FEATURE]
    assert {peaks[b]: v for b, v in zip(ref["beat_ids"], ref["value"])}.items() <= got.items()  # (c)
    assert report_model.UNATTRIBUTED_KEY not in got

    loose = report_model.feature_snapshot(producer_idless, beats)[FEATURE]
    assert loose[report_model.UNATTRIBUTED_KEY] == _all_values(producer_idless, FEATURE)  # (a)
    assert [k for k in loose if k not in (report_model.UNATTRIBUTED_KEY, "recording")] == []  # (b)


def _store(rows: list[dict[str, Any]], beats: list[dict[str, Any]]) -> GraphRuleStore:
    snap = {"slot_index": 0, "r_peaks": [b["r_peak_sample"] for b in beats], "rules": {"visualization": rows}}
    return GraphRuleStore(snapshots={"0": snap})


def test_long_signal_collect_feature_points(with_ids, producer_idless, beats) -> None:
    ref = _trace(with_ids, RULE, FEATURE)
    points = long_signal.collect_feature_points(feature=FEATURE, rule_store=_store(with_ids, beats))
    assert [(p.beat, p.value) for p in points] == sorted(zip(ref["beat_ids"], ref["value"]))  # (c)

    store = _store(producer_idless, beats)
    assert long_signal.collect_feature_points(feature=FEATURE, rule_store=store) == []  # (b)
    loose = long_signal.collect_unattributed_feature_values(feature=FEATURE, rule_store=store)
    assert loose == _all_values(producer_idless, FEATURE)  # (a)


def test_diagnosis_timeline_feature_trend(with_ids, producer_idless, beats) -> None:
    ref = _trace(with_ids, RULE, FEATURE)
    out = diagnosis_timeline.feature_trend(FEATURE, visualization=with_ids, beats=beats)
    rows = [b for w in out["windows"] for b in w["beats"]]
    assert [(b["ordinal"], b["value"]) for b in rows] == sorted(zip(ref["beat_ids"], ref["value"]))  # (c)

    out = diagnosis_timeline.feature_trend(FEATURE, visualization=producer_idless, beats=beats)
    assert out.get("ok", True) is not False
    windows = out["windows"]
    assert [b for w in windows for b in w["beats"]] == []  # (b)
    assert [v for w in windows for v in w.get("unattributed_values", [])] == _all_values(producer_idless, FEATURE)  # (a)


def _produced_rule(ref: dict[str, Any]) -> dict[str, Any]:
    """A rule row as the real serializer writes it when the engine has no beat ids."""
    produced = SymptomEvaluation(
        ref["rule_name"], np.asarray(ref["value"], dtype=object), np.array([], dtype=int), {}, beat_ids=np.array([], dtype=int)
    ).as_trace_dict()
    assert "beat_ids" not in produced
    return {"rule_name": ref["rule_name"], "satisfied": ref["satisfied"], **produced}


def test_diagnosis_ranking_truthy_beats(with_ids) -> None:
    from reasoning import diagnosis_ranking

    ref = next(r for r in with_ids if r["rule_name"] == OUT_RULE)
    assert any(ref["value"])
    expected = {b for b, v in zip(ref["beat_ids"], ref["value"]) if v}
    assert diagnosis_ranking.rule_truthy_beats(ref) == expected  # (c)
    loose = _produced_rule(ref)
    assert loose["value"] == ref["value"]  # (a) the values stay on the row
    assert diagnosis_ranking.rule_truthy_beats(loose) == set()  # (b)


def test_diagnosis_timeline_reindex_keeps_idless_values_unattributed(with_ids, beats) -> None:
    ref = next(r for r in with_ids if r["rule_name"] == OUT_RULE)
    other = next(r for r in with_ids if r["rule_name"] == "rule_distal_lad_occlusion_suggested")
    snap = {
        "slot_index": 0,
        "r_peaks": [b["r_peak_sample"] for b in beats],
        "rules": {"visualization": [ref, _produced_rule(other)]},
    }
    out = diagnosis_timeline.combine_slot_snapshots([snap])["rules"]["visualization"]
    with_row = next(r for r in out if r.get("beat_ids"))
    assert with_row["beat_ids"] == ref["beat_ids"] and with_row["value"] == ref["value"]  # (c)
    loose_row = next(r for r in out if not r.get("beat_ids"))
    assert loose_row["value"] == other["value"]  # (a)
    assert "beat_ids" not in loose_row  # (b)

    # A window that keeps only some peaks must not silently drop id-less values by position.
    peaks = [b["r_peak_sample"] for b in beats]
    out = diagnosis_timeline.combine_slot_snapshots([snap], peak_start=peaks[4], peak_end=peaks[9])["rules"]["visualization"]
    loose_row = next(r for r in out if not r.get("beat_ids"))
    assert loose_row["value"] == other["value"]  # (a) nothing dropped
    with_row = next(r for r in out if r.get("beat_ids"))
    inside = [(b, v) for b, v in zip(ref["beat_ids"], ref["value"]) if peaks[4] <= peaks[b] < peaks[9]]
    assert with_row["value"] == [v for _b, v in inside] and 0 < len(inside) < len(ref["value"])  # (c)


# ---------------------------------------------------------------------------
# Round 2: scalars behave as on master; id-less values stay visible on the real long-signal
# tool path; math_snapshot sees them; the frozen case and the pack never invent beats.
# ---------------------------------------------------------------------------

SCALAR_FEATURE = "heart_rate"
LOOSE_RULE_FEATURE = "lbbb_mi_score"
LOOSE_RULE = "lbbb_mi_score_support"


@pytest.fixture(scope="module")
def graph():
    return real.load_graph()


@pytest.fixture(scope="module")
def stage() -> dict[str, Any]:
    return real.load_stage()


@pytest.fixture(scope="module")
def idless_rows(with_ids, producer_idless) -> list[dict[str, Any]]:
    """The real-producer rows, with each rule that has real output values written as the
    real serializer writes it without beat ids (``value`` kept, no ``beat_ids``)."""
    refs = {row["rule_name"]: row for row in with_ids}
    out: list[dict[str, Any]] = []
    for row in producer_idless:
        ref = refs[row["rule_name"]]
        if isinstance(ref["value"], list) and ref["value"]:
            row = {**{k: v for k, v in row.items() if k != "beat_ids"}, "value": list(ref["value"])}
        out.append(row)
    return out


@pytest.fixture(scope="module")
def frozen(idless_rows) -> dict[str, Any]:
    """Real build_case_store + attach_case_reads (freeze_case_reads) over the id-less rows."""
    return real.build_case(idless_rows)


def _strip_ids(node: Any) -> Any:
    if isinstance(node, list):
        return [_strip_ids(item) for item in node]
    if not isinstance(node, dict):
        return node
    return {k: _strip_ids(v) for k, v in node.items() if k != "beat_ids"} | (
        {"beat_ids": []} if "node_name" in node else {}
    )


def _scalar_trace(rows: list[dict[str, Any]]) -> dict[str, Any]:
    for row in rows:
        for top in row["triggered_symptoms"]:
            for t in _walk(top):
                if t.get("node_name") == SCALAR_FEATURE and not isinstance(t.get("value"), list):
                    return t
    raise AssertionError("no scalar heart_rate in case B")


def test_long_signal_scalar_is_beat_minus_one_as_on_master(with_ids, beats) -> None:
    value = float(_scalar_trace(with_ids)["value"])
    points = long_signal.collect_feature_points(feature=SCALAR_FEATURE, rule_store=_store(with_ids, beats))
    assert points == [long_signal.BeatPoint(beat=-1, value=value)]


def test_diagnosis_timeline_scalar_feature_trend_as_on_master(with_ids, beats) -> None:
    out = diagnosis_timeline.feature_trend(SCALAR_FEATURE, visualization=with_ids, beats=beats)
    assert out.get("ok", True) is not False
    assert out["windows"] == []  # master: a scalar is beat -1, which is never a window row
    assert "unattributed_values" not in json.dumps(out)
    collected = diagnosis_timeline._collect_feature(with_ids, SCALAR_FEATURE)
    assert collected[0] and list(collected[1]) == [-1]


@pytest.fixture(scope="module")
def seeded(tmp_path_factory, idless_rows, graph, stage):
    run = tmp_path_factory.mktemp("sta464_run") / "run"
    return seed_reasoning_run(
        run, graph=graph, visualization=idless_rows, beats=stage["beats"], signal_id=real.SIGNAL_ID, persist=True
    )


def test_feature_series_tool_shows_idless_values_from_the_frozen_case(seeded, graph, frozen, idless_rows) -> None:
    out = json.loads(long_signal.format_feature_series(seeded, FEATURE, graph=graph))
    assert out["n"] == 0 and out["bins"] == []  # (b) never a beat series
    assert out["unattributed_values"] == [float(v) for v in _all_values(idless_rows, FEATURE)]  # (a)
    # a lead-free feature that only has id-less values is still known and lead-agnostic
    tool = json.loads(long_signal.format_feature_series(seeded, "PR_interval", lead="II", graph=graph))
    assert tool["n"] == 0 and tool["unattributed_values"]
    case = seeded.read().payload(CASE_STORE)
    assert long_signal._allowed_leads_for_feature("PR_interval", case, None, None) is None


def test_feature_series_tool_shows_idless_values_from_the_rule_store(
    seeded, graph, idless_rows, beats, monkeypatch
) -> None:
    store = _store(idless_rows, beats)
    monkeypatch.setattr(
        long_signal, "_caches_for", lambda state: {"delineation": None, "rule_store": store, "window": None}
    )
    out = json.loads(long_signal.format_feature_series(seeded, FEATURE, graph=graph))
    assert out["n"] == 0 and out["bins"] == []
    assert out["unattributed_values"] == _all_values(idless_rows, FEATURE)


def test_rule_timeline_tool_shows_idless_values(seeded, graph, with_ids, beats, monkeypatch) -> None:
    rows = _strip_ids(with_ids)
    store = _store(rows, beats)
    monkeypatch.setattr(
        long_signal, "_caches_for", lambda state: {"delineation": None, "rule_store": store, "window": None}
    )
    out = json.loads(long_signal.format_rule_timeline(seeded, LOOSE_RULE, graph=graph))
    assert out["feature"] == LOOSE_RULE_FEATURE
    assert out["n"] == 0 and out["kind"] == "empty"  # (b)
    exact = _all_values(rows, LOOSE_RULE_FEATURE)  # (a) every real value of the cutoff feature is listed
    got = out["unattributed_values"]
    assert exact and any(v is not None for v in exact)
    assert all(got.count(v) >= exact.count(v) for v in exact)  # name matching also lists the *_support node


def test_math_snapshot_sees_a_changed_idless_value(idless_rows, frozen) -> None:
    changed_rows = json.loads(json.dumps(idless_rows))
    changed_trace = next(
        t
        for row in changed_rows
        for top in row["triggered_symptoms"]
        for t in _walk(top)
        if t.get("node_name") == FEATURE and isinstance(t.get("value"), list) and t["value"]
    )
    changed_trace["value"][0] += 1.0  # only an id-less feature value changes
    changed = real.build_case(changed_rows)
    before, after = rerun.math_snapshot(frozen), rerun.math_snapshot(changed)
    assert before[FEATURE]["values"] == after[FEATURE]["values"] == {}
    assert before[FEATURE]["unattributed_values"] != after[FEATURE]["unattributed_values"]
    assert math_run_id_for(frozen) != math_run_id_for(changed)
    assert FEATURE in {row["node"] for row in rerun.diff_math_nodes(before, after)}

    flipped_rows = json.loads(json.dumps(idless_rows))
    flipped = next(r for r in flipped_rows if r["rule_name"] == OUT_RULE)
    flipped["value"] = [not v for v in flipped["value"]]  # only an id-less rule output changes
    flipped_case = real.build_case(flipped_rows)
    assert math_run_id_for(frozen) != math_run_id_for(flipped_case)
    assert OUT_RULE in {row["node"] for row in rerun.diff_math_nodes(before, rerun.math_snapshot(flipped_case))}


def test_frozen_case_rule_rows_keep_idless_outputs_and_inputs(frozen, with_ids) -> None:
    ref = next(r for r in with_ids if r["rule_name"] == OUT_RULE)
    row = frozen["reads"]["rules"][OUT_RULE]
    assert row["outputs"] == {} and row["inputs_per_beat"] == {}  # (b)
    assert row["unattributed_outputs"] == ref["value"]  # (a)
    assert row["unattributed_inputs"]
    assert all(values for values in row["unattributed_inputs"].values())
    assert all(not r["outputs"] for r in frozen["reads"]["rules"].values())


def test_frozen_case_feature_rows_keep_idless_values(frozen, idless_rows) -> None:
    row = frozen["reads"]["features"][FEATURE]
    assert row["values"] == {}  # (b)
    assert row["unattributed_values"] == [float(v) for v in _all_values(idless_rows, FEATURE)]  # (a)
    assert all(not r["values"] for r in frozen["reads"]["features"].values() if r["unattributed_values"])


def test_pack_trace_pairs_idless_lists_give_no_feature_pairs(idless_rows, graph, stage, frozen) -> None:
    loose_features = {n for n, r in frozen["reads"]["features"].items() if r["unattributed_values"]}
    assert FEATURE in loose_features
    built = pack.build_case_pack(graph, visualization=idless_rows, beats=stage["beats"])
    summarised = {f["id"] for dx in built["diagnoses"] for f in dx["features"]}
    assert summarised.isdisjoint(loose_features)  # no 0..n-1 pairs, so no per-beat summary
    assert pack.trace_pairs({"value": [1.0, 2.0], "beat_ids": []}) == []
    assert pack.trace_pairs({"value": [1.0, 2.0], "beat_ids": [3, 5]}) == [(3, 1.0), (5, 2.0)]


def test_pack_window_ordinals_are_not_taken_from_idless_value_length(idless_rows, graph) -> None:
    assert any(isinstance(r["value"], list) and r["value"] for r in idless_rows)
    assert pack.window_ordinals(None, idless_rows) == []
    built = pack.build_case_pack(graph, visualization=idless_rows, beats=None)
    assert "Window: 0 beats (no beats)" in built["case_file"]
    reads = case_reads.freeze_case_reads({}, graph, visualization=idless_rows, beats=None)
    assert reads["rules"][OUT_RULE]["outputs"] == {} and reads["rules"][OUT_RULE]["unattributed_outputs"]
    assert all(not rule["true_ordinals"] and not rule["false_ordinals"] for dx in built["diagnoses"] for rule in dx["rules"])


def test_pack_rule_window_falls_back_to_the_whole_window(idless_rows, graph, stage) -> None:
    window = list(range(len(stage["beats"])))
    assert pack.window_ordinals(stage["beats"], idless_rows) == window
    built = pack.build_case_pack(graph, visualization=idless_rows, beats=stage["beats"])
    sized = {r["rule_name"]: len(r["value"]) for r in idless_rows if isinstance(r["value"], list) and r["value"]}
    assert sized and all(0 < n < len(window) for n in sized.values())
    seen = {rule["id"]: rule for dx in built["diagnoses"] for rule in dx["rules"]}
    for rule_id in sized:
        assert seen[rule_id]["true_ordinals"] == []
        assert seen[rule_id]["false_ordinals"] == window  # not range(len(value))
