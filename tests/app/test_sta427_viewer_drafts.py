"""STA-427: viewer patient-value drafts and the Update report button, server side.

Route tests through ``POST /api/case-sessions`` with no ``evaluate_fn`` (the real evaluator), a run
key under ``REASONING_RUNS_ROOT`` and a call-counting fake model. No paid call, every root is a temp dir.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import re
import shutil
import threading
from pathlib import Path
from typing import Any

import pytest

from app.case_session import CaseSession
from tests.app.sta428_rig import GRAPH_PATH, SIGNAL, CountingModel, Rig

REPO = Path(__file__).resolve().parents[2]
PURE_MODULE = REPO / "apps" / "viewer" / "src" / "utils" / "updateReportLogic.ts"
LAB = {"metric": "troponin", "value": 20, "unit": "ng/L", "url": 14, "assay": "hs", "time": "2026-11-02T10:00"}
D13 = "mapping is not finished: wait for it to run, or accept the mapping review"
GET_KEYS = {
    "rev", "mapping_settled", "run_id", "paid_update", "fields", "cost_limit_usd",
    "lab_drafts", "draft_count", "unsaved",
}
FIELD_KEYS = {
    "id", "label", "datatype", "unit", "input", "value", "typed", "overrides_pick",
    "draft", "draft_id", "deferred",
}


@pytest.fixture()
def rig(tmp_path, monkeypatch) -> Rig:
    monkeypatch.setenv("ECG_LOCK_TEST_MODE", "1")
    from app import app_lock

    app_lock.clear_sensitive_events()
    return Rig(tmp_path, monkeypatch)


def url(session: CaseSession, tail: str) -> str:
    return f"/api/case-sessions/{session.id}/{tail}"


def put(rig: Rig, session: CaseSession, body: dict[str, Any]):
    return rig.client.put(url(session, "patient-values/draft"), json=body)


def post_update(rig: Rig, session: CaseSession, expect_rev: int | None = "current"):  # type: ignore[assignment]
    if expect_rev == "current":
        expect_rev = rig.values(session).json()["rev"]
    body = {} if expect_rev is None else {"expect_rev": expect_rev}
    return rig.client.post(url(session, "update-report"), json=body)


def get(rig: Rig, session: CaseSession) -> dict[str, Any]:
    response = rig.values(session)
    assert response.status_code == 200, response.text
    return response.json()


def field(body: dict[str, Any], name: str) -> dict[str, Any]:
    return next(row for row in body["fields"] if row["id"] == name)


def cost_rows(run: Path, kind: str = "update_report") -> list[dict[str, Any]]:
    path = run / "cost.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.is_file() else []
    return [row for row in rows if kind in json.dumps(row)]


def tree(root: Path) -> dict[str, bytes]:
    return {str(path.relative_to(root)): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


def set_mapping(session: CaseSession, state: str) -> None:
    session.stages["mapping"] = {"state": state}


# ---------------------------------------------------------------------------------------- AC1
def test_ac1_get_body_matches_the_contract_exactly(rig: Rig) -> None:
    session = rig.open()
    body = get(rig, session)
    assert set(body) == GET_KEYS
    assert body["mapping_settled"] is True and body["run_id"] is None and body["paid_update"] is False
    assert body["cost_limit_usd"] is None and body["draft_count"] == 0 and body["unsaved"] is False
    assert [row["id"] for row in body["fields"]] == ["age", "chest_pain", "has_diabetes"]
    assert all(set(row) >= FIELD_KEYS for row in body["fields"])
    age = field(body, "age")
    assert age["input"] == {"kind": "node", "datatype": "number"} and age["datatype"] == "number"
    assert age["typed"] is False and age["draft"] is None and age["draft_id"] is None and age["deferred"] is False
    unknown = rig.client.get("/api/case-sessions/nope/patient-values")
    assert unknown.status_code == 404


def test_ac1_put_adds_replaces_removes_and_removes_labs_by_id(rig: Rig) -> None:
    session = rig.open()
    first = put(rig, session, {"values": {"age": "71", "chest_pain": True}, "labs": [LAB]})
    assert first.status_code == 200, first.text
    body = first.json()
    assert set(body) == GET_KEYS and body == get(rig, session)
    assert field(body, "age")["draft"] == 71 and field(body, "chest_pain")["draft"] is True
    assert body["draft_count"] == 3 and body["rev"] >= 1
    age_id = field(body, "age")["draft_id"]
    (lab,) = body["lab_drafts"]
    assert set(lab) == {"draft_id", "metric", "value", "unit", "time", "url", "assay"}
    assert lab["metric"] == "troponin" and lab["value"] == 20 and lab["unit"] == "ng/L"

    replaced = put(rig, session, {"values": {"age": 72}}).json()
    assert field(replaced, "age")["draft"] == 72 and field(replaced, "age")["draft_id"] != age_id
    assert replaced["rev"] > body["rev"]
    removed = put(rig, session, {"values": {"age": None}, "remove_labs": [lab["draft_id"]]}).json()
    assert field(removed, "age")["draft"] is None and removed["lab_drafts"] == []
    assert field(removed, "chest_pain")["draft"] is True and removed["draft_count"] == 1
    assert "age" not in session.value_drafts and session.lab_drafts == []

    unchanged = put(rig, session, {"values": {"age": None}}).json()
    assert unchanged["rev"] == removed["rev"]  # nothing changed, nothing written


def test_ac1_a_bad_value_gives_a_422_per_field_and_saves_nothing(rig: Rig) -> None:
    session = rig.open()
    assert put(rig, session, {"values": {"age": 70}}).status_code == 200
    before = get(rig, session)
    file_before = rig.values_file().read_bytes()
    response = put(rig, session, {
        "values": {"age": "nope", "chest_pain": True, "ghost": 1},
        "labs": [{"metric": "troponin", "value": "x", "unit": ""}],
        "remove_labs": ["no-such-draft"],
    })
    assert response.status_code == 422
    detail = response.json()["detail"]
    fields = {row["field"]: row["error"] for row in detail}
    assert {"age", "ghost", "labs[0].value", "labs[0].unit"} <= set(fields)
    assert all(isinstance(text, str) and text for text in fields.values())
    assert get(rig, session) == before and rig.values_file().read_bytes() == file_before
    gone = put(rig, session, {"remove_labs": ["no-such-draft"]})
    assert gone.status_code == 422 and gone.json()["detail"][0]["field"] == "remove_labs[0]"
    assert get(rig, session) == before


def test_ac1_every_listed_field_accepts_a_valid_value(rig: Rig) -> None:
    session = rig.open()
    body = get(rig, session)
    for row in body["fields"]:
        good: Any = True if row["datatype"] == "bool" else 1
        response = put(rig, session, {"values": {row["id"]: good}})
        assert response.status_code == 200, (row, response.text)
        assert field(response.json(), row["id"])["draft"] == good


def test_ac1_the_field_set_falls_back_to_the_kb_leaf_nodes(rig: Rig) -> None:
    session = rig.open()
    session.mapping_artifact = None
    session._mapping_scope_id = "nothing-here"
    names = [row["node_name"] for row in session.typed_fields()]
    assert "age" in names and "chest_pain" in names and "has_diabetes" in names
    assert "age_band" not in names and "type_4b_mi" not in names  # formula and diagnosis nodes are not inputs
    body = get(rig, session)
    assert [row["id"] for row in body["fields"]] == names
    for name in names:
        assert put(rig, session, {"values": {name: 1 if name == "age" else True}}).status_code == 200


def test_ac1_no_draft_id_reaches_labs_the_run_scope_or_the_file_labs(rig: Rig) -> None:
    session = rig.open()
    run = rig.link_run(session)
    assert put(rig, session, {"values": {"age": 71}, "labs": [{**LAB, "draft_id": "client-made"}]}).status_code == 200
    (lab,) = get(rig, session)["lab_drafts"]
    assert lab["draft_id"] != "client-made"
    assert post_update(rig, session).status_code == 200
    from reasoning.run_scope import load_run_scope

    assert "draft_id" not in json.dumps(load_run_scope(run))
    assert session.labs and all("draft_id" not in row for row in session.labs)
    saved = rig.read_file()
    assert saved["labs"] and all("draft_id" not in row for row in saved["labs"])
    assert [row["edit_id"] for row in saved["labs"]] == [lab["draft_id"]]
    assert saved["value_drafts"] == {} and saved["lab_drafts"] == []


@pytest.mark.parametrize("how", ["running", "action_required", "in_flight"])
def test_ac1_drafts_are_refused_while_mapping_is_unsettled(rig: Rig, how: str) -> None:
    session = rig.open()
    put(rig, session, {"values": {"age": 70}, "labs": [LAB]})
    before = get(rig, session)
    file_before = rig.values_file().read_bytes()
    assert before["mapping_settled"] is True
    (lab,) = before["lab_drafts"]
    if how == "in_flight":
        session._mapping_in_flight = True
    else:
        set_mapping(session, how)
    assert get(rig, session)["mapping_settled"] is False
    for body in (
        {"values": {"age": 72}},
        {"labs": [LAB]},
        {"values": {"age": None}},
        {"remove_labs": [lab["draft_id"]]},
    ):
        response = put(rig, session, body)
        assert response.status_code == 409 and response.json()["detail"] == D13
    after = get(rig, session)
    assert {k: v for k, v in after.items() if k != "mapping_settled"} == {k: v for k, v in before.items() if k != "mapping_settled"}
    assert rig.values_file().read_bytes() == file_before and after["rev"] == before["rev"]


@pytest.mark.parametrize("state", ["needs_budget", "error", "incomplete", "done"])
def test_ac1_a_settled_mapping_state_accepts_drafts(rig: Rig, state: str) -> None:
    session = rig.open()
    set_mapping(session, state)
    assert get(rig, session)["mapping_settled"] is True
    response = put(rig, session, {"values": {"age": 70}})
    assert response.status_code == 200 and response.json()["mapping_settled"] is True


def test_ac1_a_graph_with_no_patient_nodes_accepts_drafts(tmp_path, monkeypatch) -> None:
    import networkx as nx

    original = CaseSession._mapping_payload
    rig = Rig(tmp_path, monkeypatch)
    monkeypatch.setattr(CaseSession, "_mapping_payload", original)
    graph = nx.DiGraph()
    graph.add_node("type_4b_mi", type="Diagnosis", Name="Type 4b MI")
    nx.write_graphml(graph, rig.graphs / "demo" / "empty.graphml")
    session = rig.open(graph_path="demo/empty.graphml")
    body = get(rig, session)
    assert body["mapping_settled"] is True and body["fields"] == []
    assert put(rig, session, {"values": {"anything": 3}}).status_code == 200


def test_ac1_one_predicate_serves_get_draft_and_update() -> None:
    import app.case_session as module

    refusal = inspect.getsource(CaseSession._phase1_update_refusal)
    assert "mapping_unsettled(self)" in refusal and "action_required" not in refusal and '"running"' not in refusal
    assert "mapping_unsettled(" in inspect.getsource(module.mapping_settled)
    assert "mapping_settled(self)" in inspect.getsource(CaseSession.patient_values_state)
    assert "mapping_unsettled(self)" in inspect.getsource(CaseSession._refuse_draft_write)
    source = inspect.getsource(module)
    assert source.count('{"running", MAPPING_ACTION_REQUIRED}') == 1  # the one place the states are named


def test_ac1_a_run_with_no_recorded_limit_updates_once_and_a_zero_limit_refuses(rig: Rig) -> None:
    from reasoning.run_scope import save_run_scope

    session = rig.open()
    run = rig.link_run(session)
    save_run_scope(run, {"cost_limit_usd": None})
    session.cost_limit_usd = None
    body = get(rig, session)
    assert body["paid_update"] is True and body["cost_limit_usd"] is None and body["run_id"] == session.reasoning_run_id
    assert put(rig, session, {"values": {"age": 71}}).status_code == 200
    updated = post_update(rig, session)
    assert updated.status_code == 200, updated.text
    assert updated.json()["model_calls"] == 1 and CountingModel.calls == 1
    assert len(cost_rows(run)) == 1

    save_run_scope(run, {"cost_limit_usd": 0})
    assert get(rig, session)["cost_limit_usd"] == 0
    assert put(rig, session, {"values": {"age": 72}}).status_code == 200
    calls = CountingModel.calls
    refused = post_update(rig, session)
    assert refused.status_code == 409 and refused.json()["detail"].startswith("Report update stopped")
    assert CountingModel.calls == calls and len(cost_rows(run)) == 1


def test_ac1_the_shared_closed_limit_rule_is_unchanged() -> None:
    from app.evaluation_cost import JobBudget, budget_blocks, job_budget, raise_if_spent
    from graph_building.cost import CostLimitReached

    assert budget_blocks({"usd": 0.0, "usd_known": True}, None) is True
    assert budget_blocks({"usd": 0.0, "usd_known": True}, 1.0) is False
    with pytest.raises(CostLimitReached):
        JobBudget(None).begin_call()
    JobBudget(None, unlimited=True).begin_call()  # only an explicit opt-out is open
    assert JobBudget(2.0, unlimited=True).unlimited is False  # a number always wins
    with pytest.raises(CostLimitReached):
        JobBudget(0.0, unlimited=True).begin_call()
    with job_budget(None) as closed:
        with pytest.raises(CostLimitReached):
            raise_if_spent(closed)
    with job_budget(None, unlimited=True) as opened:
        raise_if_spent(opened)
        assert opened.remaining() is None and opened.blocks() is False


# ---------------------------------------------------------------------------------------- AC2
def test_ac2_server_texts_equal_the_pure_module_texts() -> None:
    import app.case_session as module
    from app.tree_delete import BUSY_DETAIL

    source = PURE_MODULE.read_text(encoding="utf-8")
    block = source[source.index("SERVER_TEXTS"):]
    block = block[: block.index("}")]
    found = dict(re.findall(r'^\s*(\w+):\s*"([^"\n]*)",?\s*$', block, flags=re.MULTILINE))
    expected = {
        "sessionClosed": module.SESSION_CLOSED_DETAIL,
        "draftMappingUnsettled": module.DRAFT_MAPPING_UNSETTLED_DETAIL,
        "updateInProgress": module.UPDATE_IN_PROGRESS_DETAIL,
        "mappingUnsettled": module.MAPPING_UNSETTLED_DETAIL,
        "mathInFlight": module.MATH_IN_FLIGHT_DETAIL,
        "runIsRunning": module.RUN_IS_RUNNING_DETAIL,
        "reportNotSubmitted": module.REPORT_NOT_SUBMITTED_DETAIL,
        "exportInputsStale": module.EXPORT_INPUTS_STALE_DETAIL,
        "draftsChanged": module.DRAFTS_CHANGED_DETAIL,
        "busyRetry": BUSY_DETAIL,
        "changedRetry": module.CHANGED_RETRY_DETAIL,
        "inputsChanged": module.INPUTS_CHANGED_DETAIL,
        "costLimit": module.REPORT_UPDATE_COST_LIMIT_DETAIL,
        "noAgent": module.REPORT_UPDATE_NO_AGENT_DETAIL,
        "runLinkUnchecked": module.RUN_LINK_UNCHECKED_DETAIL,
        "caseChanged": module.TYPED_STALE_DETAIL,
    }
    assert found == expected
    assert "mapping is still running" not in source and "mapping is still running" not in inspect.getsource(module)


# ---------------------------------------------------------------------------------------- AC3
def use_default_agent(session: CaseSession, run: Path) -> str:
    """Record the app's default reasoning agent on the run, so GET evaluate reads the entry Update patches."""
    from app.reasoning_cache import reasoning_cache_identity
    from graph_building.continuation import write_continuation

    agent = reasoning_cache_identity()[0]
    write_continuation(run, status="waiting", agent_name=agent)
    return agent


def plant_reasoning_entry(session: CaseSession, run_agent: str) -> None:
    from app.reasoning_cache import (
        get_reasoning_cache,
        reasoning_cache_identity,
        run_key_from_graph_path,
        save_reasoning_cache,
    )

    strategy = reasoning_cache_identity(run_agent, str(session.strategy or "") or None)[1]
    entry = get_reasoning_cache(session.signal_id, session.graph_path, 0.0, None, strategy, run_agent)
    entry.graph_path = session.graph_path
    entry.signal_id = session.signal_id
    entry.corrected_values = {"math_run_id": "before", "visualization": [{"id": "type_4b_mi"}]}
    entry.math_values = {"math_run_id": "before", "visualization": [{"id": "type_4b_mi"}]}
    entry.log = {"note": "kept"}
    save_reasoning_cache(session.signal_id, run_key_from_graph_path(session.graph_path), entry)


def evaluate_log(rig: Rig, session: CaseSession) -> dict[str, Any]:
    response = rig.client.post(
        "/api/signals/evaluate",
        json={"graph_path": GRAPH_PATH, "signal_id": SIGNAL, "delineation_strategy": "NeurokitDwt"},
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_ac3_update_end_to_end(rig: Rig) -> None:
    from app.values_snapshots import REASON_MATH_CHANGED
    from reasoning.run_state import LEDGER_ROWS_KEY, LEDGER_STORE

    session = rig.open()
    run = rig.link_run(session)
    agent = use_default_agent(session, run)
    plant_reasoning_entry(session, agent)
    before_rows = dict((rig.state.read().payload(LEDGER_STORE) or {}).get(LEDGER_ROWS_KEY) or {})
    assert put(rig, session, {"values": {"age": 71}}).status_code == 200
    rev_before = get(rig, session)["rev"]
    response = post_update(rig, session)
    assert response.status_code == 200, response.text
    body = response.json()
    assert {"ran", "touched", "run_deleted", "model_calls", "rev", "saved"} <= set(body)
    assert body["ran"] is True and body["model_calls"] == 1 and body["run_deleted"] is False and body["saved"] is True
    assert CountingModel.calls == 1 and len(cost_rows(run)) == 1
    assert body["rev"] > rev_before and get(rig, session)["rev"] == body["rev"]

    report = rig.client.get("/api/reasoning/report", params={"path": session.reasoning_run_id})
    assert report.status_code == 200, report.text
    shown = report.json()
    assert "findings" not in shown["sections"]  # code-derived; no present rows (STA-475)
    assert shown["sections"]["conclusion"]["markdown"] == "Conclusion kept."
    document = json.dumps(shown["document"])
    assert "Conclusion kept." in document
    rows = (rig.state.read().payload(LEDGER_STORE) or {}).get(LEDGER_ROWS_KEY) or {}
    assert body["touched"], body
    for name in body["touched"]:
        assert rows[name]["status"] == "undetermined" and rows[name]["reason"]
    untouched = [name for name in before_rows if name not in body["touched"]]
    assert all(rows[name] == before_rows[name] for name in untouched)

    log = evaluate_log(rig, session)["reasoning_log"]
    assert log["current"] is False
    assert log["corrections_unavailable_reason"] == REASON_MATH_CHANGED
    assert evaluate_log(rig, session)["corrections_unavailable_reason"] == REASON_MATH_CHANGED

    from app.reasoning_cache import load_exact_entry, reasoning_cache_identity

    strategy = reasoning_cache_identity(agent, str(session.strategy or "") or None)[1]
    entry = load_exact_entry(session.signal_id, session.graph_path, agent_version=agent, strategy=strategy)
    assert entry is not None and entry.math_values["math_run_id"] != "before"
    from app.values_snapshots import math_run_id_for

    assert entry.math_values["math_run_id"] == math_run_id_for(session.case)
    assert session.value_drafts == {} and session.patient_values["age"] == 71


# ---------------------------------------------------------------------------------------- AC4
class Blocking(CountingModel):
    """Holds the call until released, so a second POST meets the update in progress."""

    entered = threading.Event()
    release = threading.Event()

    def invoke(self, messages: Any):
        Blocking.entered.set()
        assert Blocking.release.wait(20)
        return super().invoke(messages)


def test_ac4_two_posts_pay_once(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    session = rig.open()
    run = rig.link_run(session)
    Blocking.entered, Blocking.release = threading.Event(), threading.Event()
    monkeypatch.setattr("app.reasoning_service.llm_for_reasoning_run", lambda: (Blocking(), "replay"))
    assert put(rig, session, {"values": {"age": 71}}).status_code == 200
    rev = get(rig, session)["rev"]
    results: dict[str, Any] = {}
    first = threading.Thread(target=lambda: results.setdefault("first", post_update(rig, session, rev)))
    first.start()
    try:
        assert Blocking.entered.wait(20)
        second = post_update(rig, session, rev)
        third = post_update(rig, session, rev)
        assert second.status_code == 409 and second.json()["detail"] == "update in progress"
        assert third.status_code == 409 and third.json()["detail"] == "update in progress"
    finally:
        Blocking.release.set()
        first.join(30)
    assert results["first"].status_code == 200
    assert CountingModel.calls == 1 and len(cost_rows(run)) == 1


def test_ac4_a_stale_expect_rev_is_refused_before_any_call(rig: Rig) -> None:
    session = rig.open()
    rig.link_run(session)
    assert put(rig, session, {"values": {"age": 71}}).status_code == 200
    stale = get(rig, session)["rev"]
    assert put(rig, session, {"values": {"chest_pain": True}}).status_code == 200  # a second tab
    snapshot = copy.deepcopy(session.typed)
    refused = post_update(rig, session, stale)
    assert refused.status_code == 409 and refused.json()["detail"] == "drafts changed, reload"
    assert CountingModel.calls == 0 and session.typed == snapshot


def test_ac4_expect_rev_is_optional_for_the_cli(rig: Rig) -> None:
    session = rig.open()
    rig.link_run(session)
    assert put(rig, session, {"values": {"age": 71}}).status_code == 200
    bare = rig.client.post(url(session, "update-report"))
    assert bare.status_code == 200 and bare.json()["model_calls"] == 1


# ---------------------------------------------------------------------------------------- AC5
class MovesGeneration(CountingModel):
    """A commit lands during the paid call, as a math chunk does in a live session."""

    session: CaseSession | None = None

    def invoke(self, messages: Any):
        assert MovesGeneration.session is not None
        MovesGeneration.session._commit_session_change({"out_of_date": True})
        return super().invoke(messages)


def changed_retry(rig: Rig, monkeypatch: pytest.MonkeyPatch, values=None, labs=None):
    session = rig.open()
    run = rig.link_run(session)
    MovesGeneration.session = session
    monkeypatch.setattr("app.reasoning_service.llm_for_reasoning_run", lambda: (MovesGeneration(), "replay"))
    assert put(rig, session, {"values": values or {"age": 71}, "labs": labs}).status_code == 200
    first = post_update(rig, session)
    assert first.status_code == 409 and first.json()["detail"] == "changed, retry"
    assert CountingModel.calls == 1 and len(cost_rows(run)) == 1
    assert session._kept_patch is not None
    return session, run


def test_ac5_a_retry_after_changed_retry_is_free(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    session, run = changed_retry(rig, monkeypatch)
    retry = post_update(rig, session)
    assert retry.status_code == 200, retry.text
    assert retry.json()["model_calls"] == 0 and CountingModel.calls == 1 and len(cost_rows(run)) == 1
    assert session._kept_patch is None and session.value_drafts == {}
    from reasoning.run_state import REPORT_STORE

    assert rig.state.read().payload(REPORT_STORE)["sections"]["conclusion"]["markdown"] == "Conclusion kept."
    # single use: nothing is kept and a further press has no drafts, so it calls nothing
    again = post_update(rig, session)
    assert again.status_code == 200 and again.json()["model_calls"] == 0
    assert CountingModel.calls == 1 and len(cost_rows(run)) == 1


def test_ac5_changed_drafts_between_refuse_the_retry_without_a_call(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    session, run = changed_retry(rig, monkeypatch)
    assert put(rig, session, {"values": {"chest_pain": True}}).status_code == 200
    retry = post_update(rig, session)
    assert retry.status_code == 409 and retry.json()["detail"].startswith("inputs changed since the paid call")
    assert CountingModel.calls == 1 and len(cost_rows(run)) == 1
    assert session._kept_patch is None  # the next press is a fresh paid call, and says so


def test_ac5_a_changed_lab_draft_between_refuses_the_retry(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    session, run = changed_retry(rig, monkeypatch, labs=[LAB])
    (lab,) = get(rig, session)["lab_drafts"]
    assert put(rig, session, {"remove_labs": [lab["draft_id"]], "labs": [LAB]}).status_code == 200  # same row, new id
    retry = post_update(rig, session)
    assert retry.status_code == 409 and retry.json()["detail"].startswith("inputs changed")
    assert CountingModel.calls == 1


def test_ac5_a_changed_ledger_row_between_refuses_the_retry(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    from reasoning import report_tools
    from reasoning.run_state import LEDGER_ROWS_KEY, LEDGER_STORE

    session, run = changed_retry(rig, monkeypatch)
    with rig.state.write("test_row_change") as tx:
        stored = report_tools.thaw(tx.current(LEDGER_STORE))
        ledger = dict(stored)
        rows = dict(ledger[LEDGER_ROWS_KEY])
        name = "type_4b_mi"
        rows[name] = {**rows[name], "reason": "changed between the 409 and the retry"}
        ledger[LEDGER_ROWS_KEY] = rows
        tx.replace(LEDGER_STORE, ledger)
    retry = post_update(rig, session)
    assert retry.status_code == 409 and retry.json()["detail"].startswith("inputs changed")
    assert CountingModel.calls == 1 and len(cost_rows(run)) == 1


def test_ac5_a_changed_report_between_refuses_the_retry(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    from reasoning import report_tools
    from reasoning.run_state import REPORT_STORE

    session, _run = changed_retry(rig, monkeypatch)
    with rig.state.write("test_report_change") as tx:
        report = dict(report_tools.thaw(tx.current(REPORT_STORE)))
        sections = dict(report["sections"])
        sections["conclusion"] = {**sections["conclusion"], "markdown": "Someone edited the conclusion."}
        report["sections"] = sections
        tx.replace(REPORT_STORE, report)
    retry = post_update(rig, session)
    assert retry.status_code == 409 and retry.json()["detail"].startswith("inputs changed")
    assert CountingModel.calls == 1


def test_ac5_a_run_link_change_drops_the_kept_patch(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    session, _run = changed_retry(rig, monkeypatch)
    session._commit_session_change({"reasoning_run_id": None})
    assert session._kept_patch is None


def test_ac5_closing_the_session_drops_the_kept_patch(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    session, _run = changed_retry(rig, monkeypatch)
    session.stop()
    assert session._kept_patch is None


def test_ac5_the_digest_is_canonical_and_covers_every_input() -> None:
    from datetime import datetime

    from app.case_session import update_inputs_digest

    base: dict[str, Any] = {
        "previous_findings": "Befunde: Herzfrequenz ł",
        "previous_conclusion": "Schluss",
        "changed_rows": {"b": {"z": 1, "a": [1, 2]}, "a": {"status": "x"}},
        "new_values": {"age": 71, "chest_pain": True},
        "touched": ["type_4b_mi"],
        "run_key": "kb/uploaded/p/run/V9",
        "lab_drafts": [{"metric": "troponin", "value": 20.0, "unit": "ng/L", "draft_id": "d1"}],
    }
    text = json.dumps(base, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert update_inputs_digest(**base) == hashlib.sha256(text.encode("utf-8")).hexdigest()
    reordered = {**base, "changed_rows": {"a": {"status": "x"}, "b": {"a": [1, 2], "z": 1}}}
    assert update_inputs_digest(**reordered) == update_inputs_digest(**base)
    perturbed: dict[str, Any] = {
        "previous_findings": "other",
        "previous_conclusion": "other",
        "changed_rows": {"a": {"status": "y"}},
        "new_values": {"age": 72, "chest_pain": True},
        "touched": ["type_4a_mi"],
        "run_key": "kb/uploaded/p/run/V10",
        "lab_drafts": [{"metric": "troponin", "value": 20.0, "unit": "ng/L", "draft_id": "d2"}],
    }
    seen = {update_inputs_digest(**base)}
    for name, value in perturbed.items():
        digest = update_inputs_digest(**{**base, name: value})
        assert digest not in seen, name
        seen.add(digest)
    with pytest.raises(TypeError):  # no default=str: an input that is not plain JSON is a bug
        update_inputs_digest(**{**base, "new_values": {"when": datetime(2026, 11, 18)}})


# ---------------------------------------------------------------------------------------- AC6
def refusal_cases(rig: Rig, session: CaseSession, monkeypatch: pytest.MonkeyPatch, run: Path):
    def closed() -> str:
        session._stop.set()
        return "session is closed"

    def in_progress() -> str:
        session._update_in_progress = True
        return "update in progress"

    def unsettled() -> str:
        set_mapping(session, "running")
        return "mapping is unsettled"

    def math() -> str:
        session._math_lock.acquire()
        return "math in flight"

    def running() -> str:
        monkeypatch.setattr("app.reasoning_service.reasoning_run_is_running", lambda _folder: True)
        return "run is running"

    def not_submitted() -> str:
        monkeypatch.setattr("reasoning.report_fallback.report_is_submitted", lambda _report: False)
        return "report is not submitted"

    def stale_inputs() -> str:
        monkeypatch.setattr("symptom_detection.cache_input_versions.write_allowed", lambda _inputs: False)
        return "export inputs are stale"

    def no_agent() -> str:
        from graph_building.continuation import write_continuation

        write_continuation(run, status="waiting", agent_name="")
        from app.case_session import REPORT_UPDATE_NO_AGENT_DETAIL

        return REPORT_UPDATE_NO_AGENT_DETAIL

    def unchecked() -> str:
        monkeypatch.setattr(session, "_run_link_state", lambda raw=None: ("unchecked", None))
        return "run link can't be checked, retry"

    def zero_limit() -> str:
        from reasoning.run_scope import save_run_scope

        save_run_scope(run, {"cost_limit_usd": 0})
        return "Report update stopped: the reasoning run has reached its cost limit."

    return [closed, in_progress, unsettled, math, running, not_submitted, stale_inputs, no_agent, unchecked, zero_limit]


@pytest.mark.parametrize("index", range(10))
def test_ac6_each_phase1_refusal_makes_no_call_and_changes_no_bytes(
    rig: Rig, monkeypatch: pytest.MonkeyPatch, index: int
) -> None:
    session = rig.open()
    run = rig.link_run(session)
    assert put(rig, session, {"values": {"age": 71}, "labs": [LAB]}).status_code == 200
    rev = get(rig, session)["rev"]
    case = refusal_cases(rig, session, monkeypatch, run)[index]
    expected = case()
    drafts = (copy.deepcopy(session.value_drafts), copy.deepcopy(session.lab_drafts))
    run_before, file_before = tree(run), rig.values_file().read_bytes()
    values_before = (dict(session.patient_values), list(session.labs))
    try:
        response = rig.client.post(url(session, "update-report"), json={"expect_rev": rev})
    finally:
        if session._math_lock.locked():
            session._math_lock.release()
    assert response.status_code == 409, response.text
    assert response.json()["detail"] == expected
    assert CountingModel.calls == 0 and cost_rows(run) == []
    assert tree(run) == run_before and rig.values_file().read_bytes() == file_before
    assert (session.value_drafts, session.lab_drafts) == drafts
    assert (dict(session.patient_values), list(session.labs)) == values_before


def test_ac6_a_post_call_failure_keeps_drafts_and_leaves_only_the_cost_row(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = rig.open()
    run = rig.link_run(session)
    assert put(rig, session, {"values": {"age": 71}}).status_code == 200
    run_before, file_before = tree(run), rig.values_file().read_bytes()
    monkeypatch.setattr("app.case_session._blocking_submit_detail", lambda **_kwargs: "candidate report is blocked")
    response = post_update(rig, session)
    assert response.status_code == 422 and response.json()["detail"] == "candidate report is blocked"
    assert CountingModel.calls == 1
    after = tree(run)
    changed = {name for name in set(after) | set(run_before) if after.get(name) != run_before.get(name)}
    assert changed <= {"cost.jsonl"}, changed
    assert len(cost_rows(run)) == 1 and rig.values_file().read_bytes() == file_before
    assert field(get(rig, session), "age")["draft"] == 71 and session.patient_values.get("age") != 71


# ---------------------------------------------------------------------------------------- AC7
def test_ac7_a_draft_that_no_longer_validates_is_a_422_with_no_call(rig: Rig) -> None:
    session = rig.open()
    run = rig.link_run(session)
    assert put(rig, session, {"values": {"age": 71, "chest_pain": True}}).status_code == 200
    nodes = [node for node in session.mapping_artifact["nodes"] if node["node_name"] != "age"]
    session.mapping_artifact = {**session.mapping_artifact, "nodes": nodes}  # the KB or mapping moved on
    run_before = tree(run)
    response = post_update(rig, session)
    assert response.status_code == 422
    assert [row["field"] for row in response.json()["detail"]] == ["age"]
    assert CountingModel.calls == 0 and tree(run) == run_before
    assert session.value_drafts.get("age") == 71 and session.value_drafts.get("chest_pain") is True


def test_ac7_a_lab_draft_that_no_longer_validates_is_a_422_with_no_call(rig: Rig) -> None:
    session = rig.open()
    rig.link_run(session)
    assert put(rig, session, {"labs": [LAB]}).status_code == 200
    session.typed["lab_drafts"][0]["value"] = "not a number"
    response = post_update(rig, session, None)
    assert response.status_code == 422 and response.json()["detail"][0]["field"] == "labs[0].value"
    assert CountingModel.calls == 0


# ---------------------------------------------------------------------------------------- AC8
def test_ac8_with_no_run_update_applies_the_values_for_free(rig: Rig) -> None:
    session = rig.open()
    assert put(rig, session, {"values": {"age": 71}}).status_code == 200
    body = get(rig, session)
    assert body["run_id"] is None and body["paid_update"] is False
    response = post_update(rig, session)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["ran"] is True and result["model_calls"] == 0 and result["run_deleted"] is False
    assert CountingModel.calls == 0 and session.patient_values["age"] == 71
    after = get(rig, session)
    assert field(after, "age")["typed"] is True and field(after, "age")["value"] == 71 and after["draft_count"] == 0


def test_ac8_a_deleted_run_applies_the_values_with_no_call(rig: Rig) -> None:
    from app.values_snapshots import REASON_MATH_CHANGED

    session = rig.open()
    run = rig.link_run(session)
    agent = use_default_agent(session, run)
    plant_reasoning_entry(session, agent)
    assert put(rig, session, {"values": {"age": 71}}).status_code == 200
    shutil.rmtree(run)
    after_delete = get(rig, session)
    assert after_delete["run_id"] is None and after_delete["paid_update"] is False
    response = post_update(rig, session)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["run_deleted"] is True and result["model_calls"] == 0 and CountingModel.calls == 0
    assert session.reasoning_run_id is None and session.patient_values["age"] == 71
    log = evaluate_log(rig, session)["reasoning_log"]
    assert log["current"] is False and log["corrections_unavailable_reason"] == REASON_MATH_CHANGED


# ---------------------------------------------------------------------------------------- AC9
def test_ac9_apply_and_rerun_on_an_open_case_keeps_drafts_and_typed_values(rig: Rig) -> None:
    session = rig.open()
    rig.link_run(session)
    assert put(rig, session, {"values": {"age": 71}}).status_code == 200
    assert post_update(rig, session).status_code == 200  # age is now a typed value
    assert put(rig, session, {"values": {"has_diabetes": True}}).status_code == 200
    typed_before = copy.deepcopy(session.typed)
    session.out_of_date = False
    response = rig.client.put(
        "/api/diagnosis/assign-patient",
        json={
            "graph_path": GRAPH_PATH,
            "patient_id": session.patient_id,
            "signal_id": session.signal_id,
            "assignments": [
                {"node_name": "chest_pain", "value": True, "status": "ok"},
                {"node_name": "age", "value": 40, "status": "ok"},
            ],
        },
    )
    assert response.status_code == 200, response.text
    assert str(session.patient_values["chest_pain"]).lower() == "true"  # the mapping layer moved at once
    assert session.patient_values["age"] == 71  # typed values still win
    assert session.out_of_date is True
    assert session.typed == typed_before
    assert field(get(rig, session), "has_diabetes")["draft"] is True


def test_ac9_a_no_op_draft_put_does_not_touch_the_file(rig: Rig) -> None:
    session = rig.open()
    assert put(rig, session, {"values": {"age": 71}}).status_code == 200
    before = rig.values_file().read_bytes()
    assert put(rig, session, {}).status_code == 200
    assert rig.values_file().read_bytes() == before
