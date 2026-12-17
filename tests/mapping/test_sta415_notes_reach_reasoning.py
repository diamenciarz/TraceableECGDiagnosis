"""STA-415: mapped notes reach reasoning, except an unsupported verdict.

Real review, bundle, digest, cache, and case-session wiring. Scripted models
only. Every write stays under tmp_path.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import networkx as nx
import pytest

from ecgpipeline.atomic_io import replace_text
from ecgpipeline.content_hash import cache_key_hash
from mapping.merge import MergeResult
from mapping.projection import build_mapping_artifact
from mapping.review import (
    _load_json_list,
    accept_review,
    empty_payload,
    mapping_stage_from_disk,
    publish_review,
    review_counts,
    review_dir_for,
    review_payload,
    save_draft,
)
from mapping.types import STATUS_READ, DocumentResult
from reasoning.harness import ScriptedChatModel, ai_stop
from reasoning.mapped_context import (
    assign_routing,
    cache_view,
    delivery_text,
    evaluation_visible_digest,
    model_item,
    notes_for_reasoning,
    prepare_bundle,
    render_clinician_block,
)
from reasoning.read_tools import make_read_tools
from reasoning.resolve import resolve_ref
from reasoning.run_state import CASE_STORE, LEDGER_STORE, ReasoningRunState, discard_reasoning_run_state
from reasoning.seed import seed_reasoning_run

PATIENT = "sta415_patient"
SIGNAL = "uploaded:sta415_patient/rec"
NOTE_TEXT = "STA415_NOTE_N"
UNSUPPORTED_TEXT = "STA415_UNSUPPORTED_NOTE"
SUPPORTED_TEXT = "STA415_SUPPORTED_NOTE"
LINKED_TEXT = "STA415_LINKED_NOTE"
QUOTE = "STA415_NOTE_QUOTE"


def _isolate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import mapping.paths as mapping_paths

    monkeypatch.setattr(mapping_paths, "REVIEWS_DIR", tmp_path / "reviews")
    monkeypatch.setattr(mapping_paths, "CACHE_DIR", tmp_path / "extract")
    monkeypatch.setattr(mapping_paths, "RESOLUTION_CACHE_DIR", tmp_path / "resolve")
    monkeypatch.setattr(mapping_paths, "LEAD_RUNS_DIR", tmp_path / "leads")
    monkeypatch.setattr(mapping_paths, "RUNS_DIR", tmp_path / "mapping-runs")
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", tmp_path / "reasoning_runs")
    monkeypatch.setattr("app.case_session_records.case_sessions_root", lambda: tmp_path / "case_sessions")
    import app.mapped_context_bind  # noqa: F401


def _graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("wide_qrs", type="Diagnosis", Name="Wide QRS")
    graph.add_node("age", type="Patient", Name="Age", subject_key="age", datatype="number")
    graph.add_node("q_paced", type="Qualifier", Name="Paced", activation="text", text="paced", targets=["age"])
    graph.add_edge("age", "wide_qrs")
    return graph


def _note(note_id: str, text: str, links: list[str], *, why: str = "changes the reading") -> dict[str, Any]:
    return {
        "note_id": note_id,
        "text": text,
        "why_relevant": why,
        "quotes": [QUOTE],
        "spans": [{"doc_id": "clinic", "start": 0, "end": 4}],
        "document_id": "clinic",
        "links": links,
        "subject_keys": [],
        "origin": "agent",
    }


def _bundle(notes: list[dict[str, Any]], verdicts: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "patient_id": PATIENT,
        "signal_id": SIGNAL,
        "scope_id": "",
        "status": "complete",
        "notes": notes,
        "note_verdicts": list(verdicts or []),
        "documents": [{"document_id": "clinic", "name": "clinic", "text": "clinic body"}],
        "rules_projection": {"values": {"age": 70}},
    }


def _node() -> dict[str, Any]:
    return {
        "node_name": "has_diabetes",
        "subject_key": "has_diabetes",
        "label": "Diabetes",
        "datatype": "bool",
    }


def _merged(notes: list[dict[str, Any]], *, status: str = "conflict") -> MergeResult:
    return MergeResult(
        assignments=[],
        conflicts=[],
        notes=notes,
        resolutions=[
            {
                "subject_key": "has_diabetes",
                "status": status,
                "value": True,
                "candidate_set_hash": "csh-sta415",
                "candidates": [{"value": True, "quotes": [QUOTE]}],
            }
        ],
    )


def _write_json(path: Path, payload: Any) -> None:
    replace_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _seed(tmp_path: Path, bundle: dict[str, Any], *, signal_id: str = SIGNAL) -> ReasoningRunState:
    return seed_reasoning_run(
        tmp_path / "run",
        graph=_graph(),
        beats=[],
        documents=list(bundle.get("documents") or []),
        signal_id=signal_id,
        graph_path="sta415/Graph.graphml",
        agent_name="V10",
        mapping_bundle=bundle,
        labels={"patient_values": {"age": 70}},
        persist=False,
    )


def _note_ids(case: dict[str, Any]) -> list[Any]:
    mapping = (case.get("reads") or {}).get("mapping") or {}
    return [row.get("note_id") for row in mapping.get("notes") or []]


def _save_artifact(artifact: dict[str, Any], *, key: str, signal_id: str) -> None:
    from app.mapping_service import _save_artifact as save

    body = dict(artifact)
    body["signal_id"] = signal_id
    body["patient_id"] = PATIENT
    body["scope_id"] = ""
    save(key, body)


def _artifact_for(notes: list[dict[str, Any]], verdicts: list[dict[str, Any]]) -> dict[str, Any]:
    merged = MergeResult(
        assignments=[],
        conflicts=[],
        notes=notes,
        note_verdicts=verdicts,
        resolutions=[],
    )
    artifact = build_mapping_artifact(
        merged,
        documents=[{"document_id": "clinic", "name": "clinic", "text": "clinic body"}],
        nodes=[],
        version="V3",
        model="fake",
        config_digest="cfg",
        node_projection_digest="nodes",
        context_fingerprint="fp",
        workers_complete=True,
        lead_invoked=False,
    )
    artifact["graph_path"] = "sta415/Graph.graphml"
    return artifact


_NOTE_PICK_SYMBOLS = re.compile(
    r"excluded_note_ids|filter_notes|setNoteInclude|KIND_NOTE|pickForNote|"
    r"MappingReviewNote|NoteRow|_note_row|counts\.notes|mapping-review-note|"
    r"snapshot\.get\(\"notes\"\)"
)


def test_ac1_note_pick_symbols_are_gone() -> None:
    root = Path(__file__).resolve().parents[2]
    hits: list[str] = []
    for folder in ("src", "apps/viewer/src", "docs"):
        base = root / folder
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            if _NOTE_PICK_SYMBOLS.search(text):
                hits.append(str(path.relative_to(root)))
    assert hits == []
    counts = review_counts(MergeResult(assignments=[], conflicts=[], notes=[_note("n", NOTE_TEXT, [])], resolutions=[]))
    assert "notes" not in counts
    assert "notes" not in empty_payload()
    assert "notes" not in empty_payload()["counts"]
    from mapping.review import _pick_key

    assert _pick_key({"kind": "note", "note_id": "n"}) == ("", "")
    source = (root / "apps/viewer/src/utils/caseSession.ts").read_text(encoding="utf-8")
    start = source.index("export function mappingReviewCounts")
    body = source[start:source.index("export type CaseStagePlaceholderStatus")]
    assert "notes" not in body


def test_ac3_notes_only_publish_writes_no_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _isolate(monkeypatch, tmp_path)
    notes = [_note("note_only", NOTE_TEXT, [])]
    payload = publish_review(PATIENT, MergeResult(assignments=[], conflicts=[], notes=notes), [], [])
    assert payload["state"] == "done"
    assert "notes" not in payload["counts"]
    assert not review_dir_for(PATIENT).exists()
    assert mapping_stage_from_disk(PATIENT) is None


def test_ac4_note_text_edit_does_not_stale_or_block_accept(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate(monkeypatch, tmp_path)
    note = _note("note_n", NOTE_TEXT, [])
    publish_review(PATIENT, _merged([note]), [_node()], [])
    accepted = accept_review(
        PATIENT,
        [{
            "kind": "node",
            "node_name": "has_diabetes",
            "value": True,
            "unknown": False,
            "candidate_set_hash": "csh-sta415",
        }],
    )
    assert accepted["accepted"] is True
    edited = dict(note)
    edited["text"] = "STA415_NOTE_EDITED"
    again = publish_review(PATIENT, _merged([edited]), [_node()], [])
    assert again["stale"] is False
    assert again["accepted"] is True
    assert again["can_accept"] is True
    assert "notes" not in again


def test_ac5_saved_exclude_pick_still_reaches_reasoning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate(monkeypatch, tmp_path)
    note = _note("note_n", NOTE_TEXT, ["wide_qrs"])
    publish_review(PATIENT, _merged([note]), [_node()], [])
    accept_review(
        PATIENT,
        [{
            "kind": "node",
            "node_name": "has_diabetes",
            "value": True,
            "unknown": False,
            "candidate_set_hash": "csh-sta415",
        }],
    )
    folder = review_dir_for(PATIENT)
    picks = json.loads((folder / "picks.json").read_text(encoding="utf-8"))
    picks.append({"kind": "note", "note_id": "note_n", "include": False, "note_hash": "old"})
    _write_json(folder / "picks.json", picks)
    bundle = _bundle([note])
    config = {"mapped_context_only": True}
    prepared = prepare_bundle(bundle, config=config, graph=_graph(), signal_id=SIGNAL)
    prepared_ids = [row.get("note_id") for row in prepared["notes"]]
    assert "note_n" in prepared_ids
    digest = evaluation_visible_digest(bundle)
    edited = _bundle([dict(note, text="STA415_NOTE_OTHER")])
    assert evaluation_visible_digest(edited) != digest
    values, items, _block = cache_view(SIGNAL, "", artifact=bundle)
    assert any(row.get("id") == "note_n" and NOTE_TEXT in str(row.get("text")) for row in items)
    assert "has_diabetes" in values or values.get("age") == 70 or "age" in values


def test_ac6_unreadable_review_keeps_notes_and_blanks_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate(monkeypatch, tmp_path)
    note = _note("note_n", NOTE_TEXT, ["wide_qrs"])
    bundle = _bundle([note])
    import reasoning.mapped_context as mapped

    def _boom(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise OSError("review unreadable")

    monkeypatch.setattr(mapped, "_REVIEW_PAYLOAD", _boom)
    prepared = prepare_bundle(bundle, config={"mapped_context_only": True}, graph=_graph(), signal_id=SIGNAL)
    assert [row.get("note_id") for row in prepared["notes"]] == ["note_n"]
    assert prepared["clinician_block"] == render_clinician_block("", [])
    assert prepared["clinician_block"] != "review unreadable"
    items = [
        model_item(row, {"mapped_context_only": True})
        for row in notes_for_reasoning(bundle["notes"], bundle.get("note_verdicts"))
    ]
    expected = cache_key_hash({
        "values_rendered": json.dumps({}, sort_keys=True, ensure_ascii=False, default=str),
        "items_rendered": json.dumps(items, sort_keys=True, ensure_ascii=False, default=str),
        "clinician_block": "review unreadable",
    })
    assert evaluation_visible_digest(bundle) == expected
    dropped = cache_key_hash({
        "values_rendered": json.dumps({}, sort_keys=True, ensure_ascii=False, default=str),
        "items_rendered": json.dumps([], sort_keys=True, ensure_ascii=False, default=str),
        "clinician_block": "review unreadable",
    })
    assert evaluation_visible_digest(bundle) != dropped
    values, items, block = cache_view(SIGNAL, "", artifact=bundle)
    assert values == {}
    assert block == "review unreadable"
    assert [row.get("id") for row in items] == ["note_n"]


def test_ac7_v10_key_follows_artifact_notes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _isolate(monkeypatch, tmp_path)
    from app.mapping_service import artifact_for_signal, set_artifact_root
    from app.reasoning_cache import _content_key

    set_artifact_root(tmp_path / "artifacts")
    monkeypatch.setattr("app.cache_resolve.signal_content_for", lambda _signal_id: "sig-sta415")
    monkeypatch.setattr("app.cache_resolve.delineation_key_for", lambda _signal_id, strategy: f"delin-{strategy}")
    monkeypatch.setattr(
        "app.patient_assignment_cache.load_assignment_cache",
        lambda *_args, **_kwargs: {"status": "ok", "assignments": []},
    )
    signal = f"uploaded:{PATIENT}/rec"
    graph = "sta415/Graph.graphml"
    first_note = _note("note_n", NOTE_TEXT, [])
    try:
        _save_artifact(_artifact_for([first_note], []), key="sta415-a", signal_id=signal)
        loaded = artifact_for_signal(signal)
        assert loaded is not None
        assert [row.get("note_id") for row in loaded["notes"]] == ["note_n"]
        first = _content_key(signal, graph, agent_version="V10", strategy="OpenEcg")
        changed = _note("note_n", "STA415_NOTE_EDITED", [])
        _save_artifact(_artifact_for([changed], []), key="sta415-a", signal_id=signal)
        second = _content_key(signal, graph, agent_version="V10", strategy="OpenEcg")
        assert second != first
        added = [changed, _note("note_added", "STA415_NOTE_ADDED", [])]
        _save_artifact(_artifact_for(added, []), key="sta415-a", signal_id=signal)
        third = _content_key(signal, graph, agent_version="V10", strategy="OpenEcg")
        assert third != second
    finally:
        set_artifact_root(None)


def test_ac8_note_only_picks_read_as_accepted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _isolate(monkeypatch, tmp_path)
    folder = review_dir_for(PATIENT)
    folder.mkdir(parents=True)
    _write_json(folder / "snapshot.json", {
        "patient_id": PATIENT,
        "nodes": [],
        "notes": [_note("note_old", NOTE_TEXT, [])],
        "counts": {"escalated": 0, "decided": 0},
        "documents": [],
        "resolutions": [],
    })
    _write_json(folder / "picks.json", [{
        "kind": "note",
        "note_id": "note_old",
        "include": False,
        "note_hash": "old",
    }])
    _write_json(folder / "draft.json", [])
    payload = review_payload(PATIENT)
    assert payload["accepted"] is True
    assert payload["picks"] == []
    assert "notes" not in payload
    stage = mapping_stage_from_disk(PATIENT)
    assert stage is not None
    assert stage["state"] == "done"


def test_ac9_note_draft_rows_are_dropped_on_accept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _isolate(monkeypatch, tmp_path)
    folder = review_dir_for(PATIENT)
    folder.mkdir(parents=True)
    _write_json(folder / "snapshot.json", {
        "patient_id": PATIENT,
        "nodes": [],
        "notes": [_note("note_old", NOTE_TEXT, [])],
        "counts": {"escalated": 0, "decided": 0},
        "documents": [],
        "resolutions": [],
    })
    _write_json(folder / "draft.json", [
        {"kind": "note", "note_id": "note_old", "include": True, "note_hash": "old"},
        {"kind": "note", "note_id": "note_other", "include": False},
    ])
    accepted = accept_review(PATIENT)
    assert accepted["accepted"] is True
    assert accepted.get("error") in (None, "")
    written = json.loads((folder / "picks.json").read_text(encoding="utf-8"))
    assert written == []
    assert all(row.get("kind") != "note" for row in written)
    assert all(str(row.get("node_name") or "") for row in written if row.get("kind") == "node")


def test_accept_review_drops_a_note_pick_passed_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``_normalize_pick`` drops a note row on the accept argument, before any disk read."""
    _isolate(monkeypatch, tmp_path)
    publish_review(PATIENT, _merged([_note("note_n", NOTE_TEXT, [])]), [_node()], [])
    accepted = accept_review(
        PATIENT,
        [
            {"kind": "note", "note_id": "note_n", "include": False, "note_hash": "old"},
            {
                "kind": "node",
                "node_name": "has_diabetes",
                "value": True,
                "unknown": False,
                "candidate_set_hash": "csh-sta415",
            },
        ],
    )
    assert accepted["accepted"] is True
    written = json.loads((review_dir_for(PATIENT) / "picks.json").read_text(encoding="utf-8"))
    assert [row.get("kind") for row in written] == ["node"]
    assert written[0]["node_name"] == "has_diabetes"
    snapshot = json.loads((review_dir_for(PATIENT) / "snapshot.json").read_text(encoding="utf-8"))
    assert "notes" not in snapshot


def test_save_draft_drops_a_note_pick_passed_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``save_draft`` drops a note row on the argument. The written draft is empty."""
    _isolate(monkeypatch, tmp_path)
    publish_review(PATIENT, _merged([_note("note_n", NOTE_TEXT, [])]), [_node()], [])
    saved = save_draft(
        PATIENT,
        [{"kind": "note", "note_id": "note_n", "include": False, "note_hash": "old"}],
    )
    written = json.loads((review_dir_for(PATIENT) / "draft.json").read_text(encoding="utf-8"))
    assert written == []
    assert saved["draft"] == []


def test_load_json_list_drops_saved_note_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The disk reader drops note rows on its own. Accept and annotate are not in this path."""
    _isolate(monkeypatch, tmp_path)
    publish_review(PATIENT, _merged([_note("note_n", NOTE_TEXT, [])]), [_node()], [])
    accept_review(
        PATIENT,
        [{
            "kind": "node",
            "node_name": "has_diabetes",
            "value": True,
            "unknown": False,
            "candidate_set_hash": "csh-sta415",
        }],
    )
    folder = review_dir_for(PATIENT)
    picks = json.loads((folder / "picks.json").read_text(encoding="utf-8"))
    picks.append({"kind": "note", "note_id": "note_n", "include": False, "note_hash": "old"})
    _write_json(folder / "picks.json", picks)
    loaded = _load_json_list(folder / "picks.json")
    assert [row.get("kind") for row in loaded] == ["node"]
    assert loaded[0]["node_name"] == "has_diabetes"


def test_ac11_identity_tokens_redact_on_missing_and_unreadable_review(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate(monkeypatch, tmp_path)
    signal = "uploaded:sta415group/recordstem"
    tokens = ["sta415group", "recordstem", "sta415group/recordstem", signal]
    leaked = " ".join(tokens)
    notes = [
        _note("note_tree", leaked, ["wide_qrs"], why=leaked),
        _note("note_free", leaked, [], why=leaked),
    ]
    bundle = _bundle(notes)
    bundle["patient_id"] = "sta415group"
    bundle["signal_id"] = signal

    def _visible(state: ReasoningRunState) -> str:
        case = state.read().payload(CASE_STORE)
        with state.write("open") as tx:
            tx.replace(LEDGER_STORE, {"rows": {"wide_qrs": {"status": "open", "evidence_ids": [], "note": ""}}})
        assign_routing(case, _graph(), state.read().payload(LEDGER_STORE))
        with state.write("route") as tx:
            tx.replace(CASE_STORE, case)
        case = state.read().payload(CASE_STORE)
        chunks = [
            delivery_text(case, "tree", "wide_qrs"),
            delivery_text(case, "lead"),
            delivery_text(case, "qualifier", "q_paced"),
        ]
        tools = {tool.name: tool for tool in make_read_tools(state)}
        chunks.append(tools["read_context_note"].invoke({"id": "note_tree"}))
        chunks.append(tools["read_context_note"].invoke({"id": "note_free"}))
        resolved, err = resolve_ref(case, "note:note_tree")
        assert err is None and resolved is not None
        chunks.append(json.dumps(resolved))
        return "\n".join(chunks)

    missing = _seed(tmp_path / "missing", bundle, signal_id=signal)
    try:
        case = missing.read().payload(CASE_STORE)
        case_id = str((case.get("recording") or {}).get("case_id") or "")
        assert case_id.startswith("case-")
        visible = _visible(missing)
        assert case_id in visible
        for token in tokens:
            assert token not in visible
    finally:
        discard_reasoning_run_state(missing.run_dir)

    import reasoning.mapped_context as mapped

    def _boom(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise OSError("review unreadable")

    monkeypatch.setattr(mapped, "_REVIEW_PAYLOAD", _boom)
    failed = _seed(tmp_path / "failed", bundle, signal_id=signal)
    try:
        case = failed.read().payload(CASE_STORE)
        case_id = str((case.get("recording") or {}).get("case_id") or "")
        visible = _visible(failed)
        assert _note_ids(case) == ["note_tree", "note_free"]
        assert case_id in visible
        for token in tokens:
            assert token not in visible
    finally:
        discard_reasoning_run_state(failed.run_dir)


def test_ac12_digest_is_rendered_notes_values_and_clinician_block(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate(monkeypatch, tmp_path)
    note = _note("note_n", NOTE_TEXT, ["wide_qrs"])
    publish_review(PATIENT, _merged([note], status="clear"), [_node()], [])
    accept_review(
        PATIENT,
        [{
            "kind": "node",
            "node_name": "has_diabetes",
            "value": True,
            "unknown": False,
            "candidate_set_hash": "csh-sta415",
        }],
    )
    bundle = _bundle([note])
    items = [model_item(row, {"mapped_context_only": True}) for row in notes_for_reasoning(bundle["notes"], [])]
    payload = review_payload(PATIENT)
    from reasoning.mapped_context import values_after_picks

    values = values_after_picks({"age": 70}, payload["picks"])
    block = render_clinician_block("", [])
    expected = cache_key_hash({
        "values_rendered": json.dumps(values, sort_keys=True, ensure_ascii=False, default=str),
        "items_rendered": json.dumps(items, sort_keys=True, ensure_ascii=False, default=str),
        "clinician_block": block,
    })
    assert evaluation_visible_digest(bundle) == expected
    same_doc = dict(bundle)
    same_doc["documents"] = [{"document_id": "clinic", "name": "clinic", "text": "different body"}]
    assert evaluation_visible_digest(same_doc) == expected
    changed = _bundle([dict(note, text="STA415_NOTE_EDITED")])
    assert evaluation_visible_digest(changed) != expected


def test_ac13_unresolved_conflict_still_blocks_accept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _isolate(monkeypatch, tmp_path)
    note = _note("note_n", NOTE_TEXT, [])
    merged = MergeResult(
        assignments=[],
        conflicts=[],
        notes=[note],
        resolutions=[
            {
                "subject_key": "has_diabetes",
                "status": "escalated",
                "candidate_set_hash": "csh-open",
                "candidates": [{"value": True, "quotes": [QUOTE]}, {"value": False, "quotes": [QUOTE]}],
            },
            {
                "subject_key": "sex",
                "status": "conflict",
                "value": "female",
                "candidate_set_hash": "csh-sex",
                "candidates": [{"value": "female"}],
            },
        ],
    )
    nodes = [
        _node(),
        {"node_name": "sex", "subject_key": "sex", "label": "Sex", "datatype": "enum", "allowed_values": ["female", "male"]},
    ]
    published = publish_review(PATIENT, merged, nodes, [])
    assert published["escalated"]
    assert published["decided"]
    assert published["decided"][0]["node_name"] == "sex"
    refused = accept_review(PATIENT, [{
        "kind": "node",
        "node_name": "sex",
        "value": "female",
        "candidate_set_hash": "csh-sex",
    }])
    assert refused["accepted"] is False
    assert refused.get("error")
    assert refused["decided"]
    accepted = accept_review(PATIENT, [
        {"kind": "node", "node_name": "sex", "value": "female", "candidate_set_hash": "csh-sex"},
        {"kind": "node", "node_name": "has_diabetes", "value": True, "unknown": False, "candidate_set_hash": "csh-open"},
    ])
    assert accepted["accepted"] is True


def test_ac15_scripted_case_session_carries_notes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app import reasoning_service
    from app.case_session import CaseSession, _SESSIONS, start_case_session
    from app.reasoning_service import _run_dir_for_id

    _isolate(monkeypatch, tmp_path)
    monkeypatch.setattr("app.reasoning_service.REASONING_RUNS_ROOT", tmp_path / "reasoning_runs")
    notes = [_note("note_keep", NOTE_TEXT, ["wide_qrs"]), _note("note_free", LINKED_TEXT, [])]
    bundle = _bundle(notes)
    bundle["patient_id"] = PATIENT
    published = publish_review(PATIENT, MergeResult(assignments=[], conflicts=[], notes=notes), [], [])
    assert published["state"] == "done"
    assert mapping_stage_from_disk(PATIENT) is None

    def assign(_session: CaseSession) -> dict[str, Any]:
        return {"assignments": [], "mapping_artifact": bundle, "mapping_complete": True}

    def evaluate(_session: CaseSession) -> dict[str, Any]:
        return {"candidates": [{"id": "wide_qrs", "math_status": "present"}]}

    def delineate(_session: CaseSession):
        yield {"start_sample": 0, "end_sample": 40}

    monkeypatch.setattr("app.reasoning_service.LLM_FACTORY", lambda: ScriptedChatModel(responses=[ai_stop("stop")]))
    session = start_case_session(
        patient_id=PATIENT,
        signal_id=SIGNAL,
        graph_path="sta415/Graph.graphml",
        graph_root=tmp_path,
        signal_root=tmp_path,
        uploaded_root=tmp_path,
        load_signal_fn=lambda _session: {"sampling_rate": 500, "n_samples": 40, "lead_order": ["II"]},
        delineate_fn=delineate,
        evaluate_fn=evaluate,
        assign_fn=assign,
        synchronous=True,
    )
    session.graph = _graph()
    try:
        assert session.stages["mapping"]["state"] == "done"
        session.request_run(agent="V10", cost_limit_usd=0.5)
        stored = ReasoningRunState.load(_run_dir_for_id(str(session.reasoning_run_id))).read().payload(CASE_STORE)
        assert _note_ids(stored) == ["note_keep", "note_free"]
        assert NOTE_TEXT in json.dumps((stored.get("reads") or {}).get("mapping"))
    finally:
        _SESSIONS.pop(session.id, None)
        reasoning_service._RUNS.clear()
        if session.reasoning_run_id:
            discard_reasoning_run_state(_run_dir_for_id(str(session.reasoning_run_id)))


def test_ac16_unsupported_note_is_dropped_and_stays_in_the_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate(monkeypatch, tmp_path)
    supported = _note("note_s", SUPPORTED_TEXT, ["wide_qrs"])
    unsupported = _note("note_u", UNSUPPORTED_TEXT, ["wide_qrs", "q_paced"])
    linked = _note("note_l", LINKED_TEXT, ["wide_qrs"])
    verdicts = [
        {"note_id": "note_s", "verdict": "supported"},
        {"note_id": "note_u", "verdict": "unsupported"},
    ]
    notes = [supported, unsupported, linked]
    bundle = _bundle(notes, verdicts)
    config = {"mapped_context_only": True}
    prepared = prepare_bundle(bundle, config=config, graph=_graph(), signal_id=SIGNAL)
    assert [row.get("note_id") for row in prepared["notes"]] == ["note_s", "note_l"]
    _values, items, _block = cache_view(SIGNAL, "", artifact=bundle)
    assert [row.get("id") for row in items] == ["note_s", "note_l"]
    kept = evaluation_visible_digest(bundle)
    promoted = _bundle(notes, [{"note_id": "note_s", "verdict": "supported"}, {"note_id": "note_u", "verdict": "supported"}])
    assert evaluation_visible_digest(promoted) != kept

    state = _seed(tmp_path / "routed", bundle)
    try:
        case = state.read().payload(CASE_STORE)
        assert _note_ids(case) == ["note_s", "note_l"]
        with state.write("open") as tx:
            tx.replace(LEDGER_STORE, {"rows": {"wide_qrs": {"status": "open", "evidence_ids": [], "note": ""}}})
        assign_routing(case, _graph(), state.read().payload(LEDGER_STORE))
        with state.write("route") as tx:
            tx.replace(CASE_STORE, case)
        case = state.read().payload(CASE_STORE)
        from reasoning.qualifier_judge import qualifier_tail
        from reasoning.workers import worker_own_message

        tree = worker_own_message(state, "wide_qrs", graph=_graph()).content
        lead = delivery_text(case, "lead")

        qualifier = qualifier_tail(_graph(), "q_paced", case)
        for text in (tree, lead, qualifier):
            assert UNSUPPORTED_TEXT not in text
            assert "note_u" not in text
        assert SUPPORTED_TEXT in tree
        assert LINKED_TEXT in tree
    finally:
        discard_reasoning_run_state(state.run_dir)

    from mapping.evidence import documents_with_evidence

    cards = documents_with_evidence(
        [{"document_id": "clinic", "name": "clinic"}],
        [DocumentResult(document_id="clinic", document_name="clinic", status=STATUS_READ, notes=notes)],
    )
    rendered = json.dumps(cards)
    assert UNSUPPORTED_TEXT in rendered
    assert QUOTE in rendered
    assert any(card.get("kind") == "note" and card.get("text") == UNSUPPORTED_TEXT for row in cards for card in row["cards"])

    from app.mapping_service import artifact_for_signal, set_artifact_root
    from app.reasoning_cache import _content_key

    set_artifact_root(tmp_path / "artifacts")
    monkeypatch.setattr("app.cache_resolve.signal_content_for", lambda _signal_id: "sig-sta415")
    monkeypatch.setattr("app.cache_resolve.delineation_key_for", lambda _signal_id, strategy: f"delin-{strategy}")
    monkeypatch.setattr(
        "app.patient_assignment_cache.load_assignment_cache",
        lambda *_args, **_kwargs: {"status": "ok", "assignments": []},
    )
    try:
        _save_artifact(_artifact_for(notes, verdicts), key="sta415-u", signal_id=SIGNAL)
        stored = artifact_for_signal(SIGNAL)
        assert stored is not None
        assert any(row.get("note_id") == "note_u" for row in stored["notes"])
        blocked = _content_key(SIGNAL, "sta415/Graph.graphml", agent_version="V10", strategy="OpenEcg")
        _save_artifact(
            _artifact_for(notes, [{"note_id": "note_s", "verdict": "supported"}, {"note_id": "note_u", "verdict": "supported"}]),
            key="sta415-u",
            signal_id=SIGNAL,
        )
        opened = _content_key(SIGNAL, "sta415/Graph.graphml", agent_version="V10", strategy="OpenEcg")
        assert opened != blocked
    finally:
        set_artifact_root(None)


def test_ac14_docs_say_every_mapped_note_reaches_reasoning() -> None:
    root = Path(__file__).resolve().parents[2]
    guide = (root / "docs/reasoning_agent/REASONING_AGENT.md").read_text(encoding="utf-8")
    assert "Every supported or unjudged mapped note reaches reasoning" in guide
    assert "unsupported" in guide
    from reasoning.mapped_context import _load_review, bind_context_sources, cache_view as view
    from reasoning.mapped_context import prepare_bundle as prepare

    for fn in (bind_context_sources, _load_review, view, prepare, notes_for_reasoning):
        text = fn.__doc__ or ""
        assert "unsupported" in text
