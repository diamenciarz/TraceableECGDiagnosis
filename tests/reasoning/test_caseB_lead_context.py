"""Case B item 7: lead context redundancy fixed at the source (no caps).

Fixture provenance: ``tests/fixtures/caseB/PROVENANCE.md``. The graph is a real
``nx.subgraph`` of the case B KB (run_20261201_160701): the 21 diagnoses of the lead's
first ``inspect_diagnosis`` call, their math trees, the qualifiers that target them and
all 73 Patient leaves (the global missing list). All tools and the context middleware are
real; no model is called except the scripted lead in the clear test.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx
import pytest

if not (Path(__file__).resolve().parents[1] / "fixtures" / "caseB").is_dir():
    pytest.skip("needs private KB run fixtures tests/fixtures/caseB (not in the public release)", allow_module_level=True)

from reasoning.case_builder import build_case_store, missing_patient_for_math, _missing_names_from_rules
from reasoning.case_reads import attach_case_reads, candidate_ids, case_reads
from reasoning.decide import decide
from reasoning.diagnosis_delivery import DiagnosisDelivery, content_hash
from reasoning.read_tools import _diagnosis_payload, make_read_tools
from reasoning.run_state import CASE_STORE, ReasoningRunState, discard_reasoning_run_state

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "caseB"
N_BEATS = 6


# --- case B shaped case (real KB slice) -------------------------------------------


def _graph() -> nx.DiGraph:
    return nx.read_graphml(FIXTURES / "lead_context_slice.graphml")


def _visualization(graph: nx.DiGraph) -> list[dict]:
    beats = list(range(N_BEATS))
    viz: list[dict] = []
    for rule, data in graph.nodes(data=True):
        if data.get("type") != "Rule":
            continue
        diagnoses = [s for s in graph.successors(rule) if graph.nodes[s].get("type") == "Diagnosis"]
        traces = []
        for pred in graph.predecessors(rule):
            kind = graph.nodes[pred].get("type")
            if kind == "ECG":
                traces.append({"node_name": pred, "value": [0.1 * b for b in beats],
                               "beat_ids": beats, "components": []})
            elif kind == "Patient":
                traces.append({"node_name": pred, "value": None, "beat_ids": [], "components": [],
                               "missing_patient": True})
        viz.append({
            "rule_name": rule, "satisfied": False, "resulting_diagnoses": diagnoses,
            "value": [False] * N_BEATS, "beat_ids": beats, "triggered_symptoms": traces,
            "missing_patient": any(t.get("missing_patient") for t in traces),
        })
    return viz


def _case(graph: nx.DiGraph | None = None) -> dict[str, Any]:
    graph = graph or _graph()
    viz = _visualization(graph)
    beats = [{"ordinal": i, "r_peak_sample": 100 * (i + 1), "time_s": (i + 1) * 0.2} for i in range(N_BEATS)]
    kwargs = {"visualization": viz, "beats": beats}
    case = build_case_store(graph, delineation_status="ok", **kwargs)
    case = attach_case_reads(case, graph, **kwargs)
    facts = {
        str(node): {
            "qualifier": str(node), "applies": True,
            "reason": f"Reason the case supports {node}.", "source": "context.txt",
        }
        for node, data in graph.nodes(data=True)
        if data.get("type") == "Qualifier"
    }
    case["qualifier_facts"] = {"facts": facts}
    return case


@pytest.fixture()
def lead(tmp_path: Path):
    case = _case()
    state = ReasoningRunState.load(tmp_path / "lead-run")
    with state.write("case") as tx:
        tx.replace(CASE_STORE, case)
    tools = {tool.name: tool for tool in make_read_tools(state, deliver_once=True)}
    try:
        yield state, case, tools
    finally:
        discard_reasoning_run_state(state.run_dir)


def _call(tools: dict, name: str, **args: Any) -> Any:
    return json.loads(tools[name].invoke(args))


def _oracle(case: dict, dx: str) -> dict:
    """The full first-delivery row: what ``inspect_diagnosis`` returns with no dedup."""
    return {"diagnosis": dx, **_diagnosis_payload(case, dx)}


def _with_definitions(item: dict, delivered: dict[str, dict]) -> dict:
    """Rebuild a delivered row by putting back each qualifier definition the lead got earlier."""
    row = {key: value for key, value in item.items() if key != "content_hash"}
    rebuilt = []
    for qualifier in row.get("qualifiers") or []:
        qualifier = dict(qualifier)
        if "definition_delivered_in" in qualifier:
            qualifier.pop("definition_delivered_in")
            qualifier = {**delivered[qualifier["id"]], **qualifier}
        else:
            delivered[qualifier["id"]] = {
                key: qualifier[key] for key in ("text", "targets", "effect", "condition") if key in qualifier
            }
        rebuilt.append(qualifier)
    if "qualifiers" in row:
        row["qualifiers"] = rebuilt
    return row


def _tree_patients(graph: nx.DiGraph, dx: str) -> set[str]:
    from kb.qualifier_context import incoming_math_tree

    found: set[str] = set()
    for node in incoming_math_tree(graph, dx):
        if graph.nodes[node].get("type") == "Patient":
            found.add(node)
            found.add(str(graph.nodes[node].get("subject_key") or node))  # the field the tree node stands for
    return found


DX = json.loads((FIXTURES / "real" / "caseB_first_inspect_diagnoses.json").read_text(encoding="utf-8"))


# a diagnosis whose qualifier (lad_localization_caveat) is shared with two other diagnoses of the 21
FIRST = "distal_lad_occlusion_suggested"


def test_fixture_is_case_b_shaped(lead):
    _state, case, _tools = lead
    assert len(DX) == 21 and set(DX) <= set(candidate_ids(case))
    global_missing = case["evaluability"]["patient_fields"]["missing"]
    assert len(global_missing) == 73  # every Patient leaf of the case B KB (160701)
    rows = [_oracle(case, dx) for dx in DX]
    shared = {}
    for row in rows:
        for q in row.get("qualifiers") or []:
            shared[q["id"]] = shared.get(q["id"], 0) + 1
    assert sum(1 for count in shared.values() if count > 1) >= 3  # qualifiers repeated across diagnoses


# --- 1. per-diagnosis missing lists at the three sources -------------------------


def test_missing_patient_is_per_diagnosis_at_all_three_sources(lead):
    state, case, tools = lead
    graph = _graph()
    global_missing = set(case["evaluability"]["patient_fields"]["missing"])
    reads = case_reads(case)["diagnoses"]
    subsets = 0
    for dx in DX:
        own = _tree_patients(graph, dx)
        # source 1: _missing_for_diagnosis (frozen reads, what inspect_diagnosis attaches)
        frozen = {ref.split(":", 1)[1] for ref in reads[dx].get("missing_patient") or []}
        assert frozen <= own, (dx, sorted(frozen - own))
        assert frozen >= own & global_missing
        row = _oracle(case, dx)
        shown = {ref.split(":", 1)[1] for ref in row.get("missing_patient") or []}
        assert shown == frozen
        if len(frozen) < len(global_missing):
            subsets += 1
    assert subsets == len(DX)  # no diagnosis got the global list

    # source 2: _missing_names_from_rules never returns the global candidate list
    assert _missing_names_from_rules([], sorted(global_missing), graph) == []
    assert _missing_names_from_rules(
        [{"rule_name": "r", "triggered_symptoms": [{"node_name": "age", "missing_patient": True}]}],
        sorted(global_missing), graph,
    ) == ["age"]
    # source 3: missing_patient_for_math has no fallback to evaluability.patient_fields.missing
    bare = {
        "candidates": [{"id": "d1", "missing_patient": []}],
        "evaluability": {"patient_fields": {"missing": sorted(global_missing)}},
    }
    assert missing_patient_for_math(bare, "d1") == []

    # decide.missing_fields uses the same per-diagnosis list
    dx = "takotsubo_syndrome"
    own_missing = {ref.split(":", 1)[1] for ref in reads[dx]["missing_patient"]}
    assert 0 < len(own_missing) < len(global_missing)
    result = json.loads(decide(state, dx, "undetermined"))
    assert set(result["missing_fields"]) == own_missing
    assert not set(result["missing_fields"]) >= global_missing


# --- 2/3. shared definitions once, per-diagnosis pointers, deltas -----------------


def test_first_inspect_delivers_every_fact_once_without_repeats(lead):
    _state, case, tools = lead
    raw = tools["inspect_diagnosis"].invoke({"diagnoses": DX})
    items = json.loads(raw)["diagnoses"]
    assert [item["diagnosis"] for item in items] == DX

    delivered: dict[str, dict] = {}
    rebuilt = [_with_definitions(item, delivered) for item in items]
    oracle = [_oracle(case, dx) for dx in DX]
    assert rebuilt == oracle  # every requested fact reached the lead in full at least once
    assert [item["content_hash"] for item in items] == [content_hash(row) for row in oracle]

    # a shared qualifier definition body is delivered once in the whole result
    shared = {}
    for row in oracle:
        for q in row.get("qualifiers") or []:
            shared.setdefault(q["id"], []).append(row["diagnosis"])
    repeated = [qid for qid, owners in shared.items() if len(owners) > 1]
    assert len(repeated) >= 3
    for qid in repeated:
        bodies = [
            q for item in items for q in item.get("qualifiers") or [] if q["id"] == qid and "text" in q
        ]
        assert len(bodies) == 1, qid  # one definition for every diagnosis the qualifier applies to
        assert sum(1 for item in items for q in item.get("qualifiers") or [] if q["id"] == qid) == len(shared[qid])
    # the lead gets the shorter text, and never the global missing list on every row
    assert len(raw) < len(json.dumps({"diagnoses": oracle}, default=str, ensure_ascii=False))
    global_missing = case["evaluability"]["patient_fields"]["missing"]
    assert all(len(item.get("missing_patient") or []) < len(global_missing) for item in items)


def test_subset_rerequest_returns_pointers_not_rows(lead):
    _state, case, tools = lead
    first_raw = tools["inspect_diagnosis"].invoke({"diagnoses": DX})
    subset = DX[3:18]  # a different, partly overlapping subset like case B calls 11 / 13 / 82 / 219
    raw = tools["inspect_diagnosis"].invoke({"diagnoses": list(reversed(subset))})
    items = json.loads(raw)["diagnoses"]
    assert [item["diagnosis"] for item in items] == list(reversed(subset))
    for item in items:
        assert set(item) == {"diagnosis", "content_hash", "unchanged"}
        assert item["content_hash"] == content_hash(_oracle(case, item["diagnosis"]))
        assert "inspect_diagnosis_detail" in item["unchanged"]
    assert len(raw) * 10 < len(first_raw)  # real rows: ~270 chars per pointer, ~3000 per full row
    for dx in subset:  # no row fact, no qualifier text, no missing list is sent again
        for q in _oracle(case, dx).get("qualifiers") or []:
            assert q["text"] not in raw
            assert q["reason"] not in raw


def test_changed_diagnosis_returns_only_the_delta(lead):
    state, case, tools = lead
    tools["inspect_diagnosis"].invoke({"diagnoses": DX})
    target = "proximal_lad_occlusion_suggested"
    changed_qid = _oracle(case, target)["qualifiers"][0]["id"]
    new_case = json.loads(json.dumps(case))
    new_case["qualifier_facts"]["facts"][changed_qid]["reason"] = "The record now states a different reason."
    with state.write("case") as tx:
        tx.replace(CASE_STORE, new_case)

    items = json.loads(tools["inspect_diagnosis"].invoke({"diagnoses": [target, "lbbb_mi_criterion_1_diagnosis", target]}))["diagnoses"]
    delta, unchanged = items[0], items[1]
    assert set(unchanged) == {"diagnosis", "content_hash", "unchanged"}
    assert set(delta) <= {"diagnosis", "content_hash", "changed_since", "delta", "removed"}
    assert delta["changed_since"] == content_hash(_oracle(case, target))
    assert delta["content_hash"] == content_hash(_oracle(new_case, target))
    assert set(delta["delta"]) == {"qualifiers"}
    changed = [q for q in delta["delta"]["qualifiers"] if q["id"] == changed_qid]
    assert changed[0]["reason"] == "The record now states a different reason."
    # no fact that did not change is repeated: not the rules, scope, math_status or missing list
    for key in ("rules", "scope", "math_status", "missing_patient"):
        assert key not in delta["delta"]
    # the same id twice in one call: the second is now unchanged
    assert set(items[2]) == {"diagnosis", "content_hash", "unchanged"}


def test_detail_tool_returns_the_first_delivery_row(lead):
    state, case, tools = lead
    first = json.loads(tools["inspect_diagnosis"].invoke({"diagnoses": [FIRST]}))["diagnoses"][0]
    detail = _call(tools, "inspect_diagnosis_detail", diagnosis=FIRST)
    assert detail == first  # first row of a fresh conversation carries every definition inline
    assert detail == {**_oracle(case, FIRST), "content_hash": content_hash(_oracle(case, FIRST))}

    # a diagnosis whose qualifier definitions were delivered under another id still gets them inline
    first_ids = {q["id"] for q in _oracle(case, FIRST)["qualifiers"]}
    other = next(dx for dx in DX if dx != FIRST and first_ids & {q["id"] for q in _oracle(case, dx).get("qualifiers") or []})
    later = json.loads(tools["inspect_diagnosis"].invoke({"diagnoses": [other]}))
    row = later["diagnoses"][0]
    assert any("definition_delivered_in" in q for q in row.get("qualifiers") or [])
    full = _call(tools, "inspect_diagnosis_detail", diagnosis=other)
    assert {k: v for k, v in full.items() if k != "content_hash"} == _oracle(case, other)
    assert all("text" in q for q in full["qualifiers"])

    # one id only; unknown ids name the allowed ones
    assert tools["inspect_diagnosis_detail"].invoke({"diagnosis": "nope"}).startswith("Error: diagnosis:")
    # durable map is on disk, independent of any conversation
    stored = json.loads((state.run_dir / "diagnosis_delivery.json").read_text(encoding="utf-8"))
    assert stored["rows"][FIRST]["content_hash"] == content_hash(_oracle(case, FIRST))
    again = {t.name: t for t in make_read_tools(state, deliver_once=True)}  # a new process / resumed lead
    items = json.loads(again["inspect_diagnosis"].invoke({"diagnoses": [FIRST]}))["diagnoses"]
    assert "unchanged" in items[0]


def test_content_hash_is_canonical_and_covers_the_row():
    row = {"diagnosis": "d", "rules": [{"ref": "rule:r@all"}], "scope": "s", "math_status": "absent"}
    assert content_hash(row) == content_hash(dict(reversed(list(row.items()))))
    assert content_hash(row) == content_hash({**row, "content_hash": "x"})
    assert content_hash(row) != content_hash({**row, "math_status": "present"})
    assert len(content_hash(row)) == 64


def test_large_batch_is_delivered_in_full_no_caps(tmp_path: Path):
    """No runtime token / size cap and no rejection of a large batch."""
    delivery = DiagnosisDelivery.for_run_dir(tmp_path)
    huge = {"diagnosis": "d", "scope": "x" * 1_500_000, "rules": [{"n": i} for i in range(20_000)]}
    item = delivery.deliver("d", huge)
    assert item["scope"] == huge["scope"] and item["rules"] == huge["rules"]
    assert delivery.full_row("d", huge)["scope"] == huge["scope"]


# --- decide and accept_verdicts ---------------------------------------------------


def test_decide_does_not_echo_the_callers_evidence_or_rule_internals(lead):
    state, case, tools = lead
    graph = _graph()
    dx = "type_1_myocardial_infarction"
    rule = next(iter(_oracle(case, dx)["rules"]))["ref"]
    claim = "The type 1 MI rule did not fire on any beat in this window and the record names no plaque rupture."
    out = decide(
        state, dx, "absent",
        evidence_items=[{"direction": "against", "claim": claim, "refs": [rule]}],
        next_step="Report absent.",
    )
    body = json.loads(out)
    assert claim not in out and "refs" not in body["items"][0]
    item = body["items"][0]
    assert set(item) == {"id", "resolved"}
    resolved = item["resolved"][0]
    assert resolved["ref"] == rule
    assert not {"formula", "output_runs", "evaluable_ordinals", "cutoffs"} & set(resolved)
    # the evidence itself is still stored in full for the report
    from reasoning.run_state import EVIDENCE_STORE

    stored = state.read().payload(EVIDENCE_STORE)["items"][body["evidence_ids"][0]]
    assert stored["claim"] == claim and stored["resolved"][0]["formula"] == _formula(case, rule)
    # missing_fields is this diagnosis's own list, not the global one
    assert len(body["missing_fields"]) < len(case["evaluability"]["patient_fields"]["missing"])
    assert graph is not None


def _formula(case: dict, ref: str) -> str:
    rule_id = ref.split(":", 1)[1].split("@", 1)[0]
    return case_reads(case)["rules"][rule_id]["formula"]


def test_accept_verdicts_error_names_the_failing_ref_and_does_not_dump_allowed(tmp_path: Path):
    from reasoning.lead_corrections import accept_verdicts, latest_results
    from reasoning.lead_worker import _record_event
    from reasoning.worker_log import load_worker_index
    from reasoning.workers import run_worker
    from tests.reasoning.test_reasoning_workers import RHYTHM_ID, _returning_model, _seed_linked

    state, graph = _seed_linked(tmp_path)
    try:
        run_worker(
            state, RHYTHM_ID, llm=_returning_model(RHYTHM_ID), graph=graph, wave=0,
            recording_id="uploaded:demo/workers", graph_label="graph", slot_range="all",
        )
        worker_id = next(
            row["id"] for row in load_worker_index(state.run_dir)["workers"] if row.get("diagnosis") == RHYTHM_ID
        )
        proposal = dict(latest_results(state)[RHYTHM_ID])
        proposal.update({"verdict": "present", "refs": ["rule:renamed_rule@all"]})
        _record_event(state.run_dir, worker_id, "result", proposal)

        error = accept_verdicts(state, [RHYTHM_ID], graph=graph)
        assert error.startswith(f"Error: {RHYTHM_ID}: refs:")  # STA-473: diagnosis id first
        assert "rule:renamed_rule@all" in error  # names the failing ref
        assert "Allowed:" not in error  # no dump of every allowed ref
        assert "rhythm_rule" not in error and "stemi_rule" not in error
        assert f"inspect_diagnosis(diagnoses=['{RHYTHM_ID}'])" in error  # says how to list them
        assert len(error) < 400
    finally:
        discard_reasoning_run_state(state.run_dir)


# --- 3. pointers survive a real context clear (real middleware, scripted lead) ----------


def test_after_a_forced_context_clear_the_pointer_still_resolves_to_the_first_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent_harness.context_clear import is_cleared_stub, is_trimmed_result
    from reasoning.harness import LONG_QT_ID, RBBB_ID, STEMI_ID, ai_stop, ai_tool_call
    from tests.agent_harness.test_duplicate_results import _reasoning, _status
    from tests.reasoning.test_v8_lead_prefix_stable import CLEAR_PROMPT, _with_prompt

    script = [
        ai_tool_call("inspect_diagnosis", {"diagnoses": [STEMI_ID, LONG_QT_ID, RBBB_ID]}, call_id="c1"),
        _status("c2"),
        _status("c3"),
        _with_prompt(_status("c4"), CLEAR_PROMPT),  # billed over clear_high_tokens: c1 is cleared
        _status("c5"),
        _status("c6"),
        ai_tool_call("inspect_diagnosis", {"diagnoses": [STEMI_ID, LONG_QT_ID]}, call_id="c7"),
        ai_tool_call("inspect_diagnosis_detail", {"diagnosis": STEMI_ID}, call_id="c8"),
        ai_stop("Done."),
    ]
    session = _reasoning(tmp_path, script, monkeypatch)

    first_seen = next(results["c1"] for results in session.requests if "c1" in results)
    first = {row["diagnosis"]: row for row in json.loads(first_seen)["diagnoses"]}
    assert set(first) == {STEMI_ID, LONG_QT_ID, RBBB_ID}
    assert all("content_hash" in row and "rules" in row for row in first.values())

    # the clear really removed the first delivery from the window
    last = session.requests[-1]
    assert is_cleared_stub(last["c1"]) or is_trimmed_result(last["c1"])

    # re-request after the clear: pointers keyed by (diagnosis, content_hash), no row re-sent
    again = json.loads(last["c7"])["diagnoses"]
    assert [row["diagnosis"] for row in again] == [STEMI_ID, LONG_QT_ID]
    for row in again:
        assert set(row) == {"diagnosis", "content_hash", "unchanged"}
        assert row["content_hash"] == first[row["diagnosis"]]["content_hash"]

    # the fact is not lost: the detail tool answers from the durable map, equal to the first delivery
    detail = json.loads(last["c8"])
    assert detail == first[STEMI_ID]
