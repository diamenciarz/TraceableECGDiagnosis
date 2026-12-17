"""Issue 1: RunState, versioned persistence, and worker-result partial apply.

Fake workers and scripted leads only. No LLM calls and no source-document text.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from types import MappingProxyType

import pytest

from graph_building.lead_worker import (
    ask_sections,
    decide_finding,
    finish_section,
    wrap_graph_writes,
)
from graph_building.run_state import (
    FINDINGS_STORE,
    LEDGER_STORE,
    RULES_STORE,
    RunState,
    RunStateError,
    WorkerResult,
    apply_worker_result,
    commit_point,
    discard_run_state,
    freeze,
    persist_run,
    replace_store,
    save_error_text,
    state_dir,
    store_payload,
    thaw,
)
from graph_building.section_ledger import (
    render_ledger_view,
    render_ledger_view_from,
    start_section,
)
from tests.graph_building.test_lead_worker import (
    NODE,
    SID,
    _accepting_judge,
    _conflict_runner,
    _lookup,
    _question_request,
    _record,
    _zedq_graph,
)


def _finding(
    fid: str,
    *,
    section_id: str = SID,
    statement: str = "A shared criterion is stated.",
    spans: list[dict] | None = None,
    relation: str = "",
    target: str = "",
    worker_id: str = "w12",
    name: str = "",
) -> dict:
    row = {
        "id": fid,
        "section_id": section_id,
        "statement": statement,
        "spans": spans
        or [{"section_id": section_id, "start": 0, "end": 12, "text": "criterion"}],
        "relation": relation,
        "target": target,
        "worker_id": worker_id,
        "decision": "",
        "decision_target": "",
    }
    if name:
        row["Name"] = name
    return row


def _result(
    *,
    worker_id: str,
    findings: list[dict],
    answers: list[dict] | None = None,
    snapshot_version: int = 0,
    section_id: str = SID,
    digest: str = "One finding.",
    cache_row: list[dict] | None = None,
) -> WorkerResult:
    return WorkerResult(
        worker_id=worker_id,
        section_id=section_id,
        snapshot_version=snapshot_version,
        findings=tuple(findings),
        ledger_answers=tuple(answers or ()),
        digest=digest,
        cache_row=cache_row,
    )


def _open_section(tmp_path: Path, question: str = "What is recorded?") -> None:
    start_section(tmp_path, SID, [question], _lookup({SID: _record(SID)}))


class _Nodes:
    def __init__(self, ids: dict[str, str] | list[str]):
        if isinstance(ids, dict):
            self._data = {key: {"Name": value} for key, value in ids.items()}
        else:
            self._data = {key: {"Name": ""} for key in ids}

    def nodes(self, data: bool = True):
        if data:
            for node_id, payload in self._data.items():
                yield node_id, payload
            return
        yield from self._data

    def has_node(self, node_id: str) -> bool:
        return node_id in self._data


class _Graph:
    def __init__(self, ids: dict[str, str] | list[str]):
        self.G = _Nodes(ids)


def _patch_replace(monkeypatch, flaky):
    monkeypatch.setattr(os, "replace", flaky)


def test_persister_retries_permissionerror_then_succeeds(tmp_path: Path, monkeypatch):
    import graph_building.run_state as run_state

    monkeypatch.setattr(run_state, "REPLACE_BACKOFF_START_S", 0.0)
    monkeypatch.setattr(run_state, "REPLACE_BUDGET_S", 1.0)
    replace_store(
        tmp_path,
        FINDINGS_STORE,
        {
            "schema_version": 1,
            "next_worker": 1,
            "findings": {"w12-f1": _finding("w12-f1")},
            "sections": {},
        },
    )
    calls = {"n": 0}
    real = os.replace

    def flaky(src, dst, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] <= 3:
            raise PermissionError("WinError 5")
        return real(src, dst, *args, **kwargs)

    _patch_replace(monkeypatch, flaky)
    result = commit_point(tmp_path, "Recorded decision.")
    assert result == "Recorded decision."
    assert "Error:" not in str(result)
    state = RunState.for_run(tmp_path)
    newest = state.persister.list_manifest_paths()[0]
    payload = json.loads(newest[1].read_text(encoding="utf-8"))
    findings_meta = payload["files"]["findings"]
    stored = json.loads((state_dir(tmp_path) / findings_meta["path"]).read_text(encoding="utf-8"))
    assert stored["findings"]["w12-f1"]["statement"] == "A shared criterion is stated."
    assert stored["findings"]["w12-f1"]["id"] == "w12-f1"


def test_persist_failure_returns_save_error_then_retry_writes_new_version(
    tmp_path: Path, monkeypatch
):
    import graph_building.run_state as run_state

    monkeypatch.setattr(run_state, "REPLACE_BACKOFF_START_S", 0.0)
    monkeypatch.setattr(run_state, "REPLACE_BUDGET_S", 0.0)
    row = _finding("w12-f1")
    replace_store(
        tmp_path,
        FINDINGS_STORE,
        {"schema_version": 1, "next_worker": 1, "findings": {"w12-f1": row}, "sections": {}},
    )

    def always_fail(src, dst, *args, **kwargs):
        raise PermissionError("WinError 5")

    _patch_replace(monkeypatch, always_fail)
    first = commit_point(tmp_path, "Recorded decision.")
    assert "Error: saved in memory, but writing state v" in first
    assert "Do not repeat this call. The next tool call retries the save." in first
    assert "WinError 5" in first
    stored = store_payload(tmp_path, FINDINGS_STORE)
    assert list(stored["findings"]) == ["w12-f1"]
    monkeypatch.undo()
    monkeypatch.setattr(run_state, "REPLACE_BACKOFF_START_S", 0.0)
    second = commit_point(tmp_path, "next tool")
    assert second == "next tool"
    discard_run_state(tmp_path)
    loaded = RunState.load(tmp_path)
    findings = thaw(loaded.stores[FINDINGS_STORE])["findings"]
    assert list(findings) == ["w12-f1"]
    assert loaded.version >= 1


def test_crash_after_two_of_three_files_loads_previous_manifest(tmp_path: Path):
    replace_store(tmp_path, FINDINGS_STORE, {"schema_version": 1, "next_worker": 1, "findings": {}, "sections": {}})
    replace_store(tmp_path, LEDGER_STORE, {"schema_version": 1, "sections": {}})
    replace_store(tmp_path, RULES_STORE, {"schema_version": 1, "rules": [{"id": "r1", "statement": "Keep one."}]})
    first = persist_run(tmp_path)
    assert first.ok
    previous = first.version
    replace_store(
        tmp_path,
        FINDINGS_STORE,
        {
            "schema_version": 1,
            "next_worker": 1,
            "findings": {"w12-f1": _finding("w12-f1")},
            "sections": {},
        },
    )
    replace_store(tmp_path, LEDGER_STORE, {"schema_version": 1, "sections": {SID: {"status": "in_progress"}}})
    replace_store(tmp_path, RULES_STORE, {"schema_version": 1, "rules": [{"id": "r1"}, {"id": "r2"}]})
    with pytest.raises(SystemExit):
        persist_run(tmp_path, crash_after_files=2)
    discard_run_state(tmp_path)
    loaded = RunState.load(tmp_path)
    assert loaded.version == previous
    assert thaw(loaded.stores[FINDINGS_STORE])["findings"] == {}

    folder = state_dir(tmp_path)
    bad_version = previous + 1
    findings_name = f"findings.v{bad_version:06d}.json"
    (folder / findings_name).write_text('{"schema_version": 1, "findings": {"x": {}}}\n', encoding="utf-8")
    (folder / f"manifest.v{bad_version:06d}.json").write_text(
        json.dumps(
            {
                "format": 1,
                "version": bad_version,
                "created_at": "2026-10-28T00:00:00Z",
                "label": None,
                "files": {
                    "findings": {
                        "path": findings_name,
                        "sha256": "0" * 64,
                        "bytes": 12,
                    }
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    discard_run_state(tmp_path)
    skipped = RunState.load(tmp_path)
    assert skipped.version == previous
    assert thaw(skipped.stores[FINDINGS_STORE])["findings"] == {}


def test_pruning_keeps_three_plus_labelled_and_retries_held_file(tmp_path: Path, monkeypatch):
    for index in range(5):
        replace_store(
            tmp_path,
            FINDINGS_STORE,
            {
                "schema_version": 1,
                "next_worker": 1,
                "findings": {f"f{index}": _finding(f"f{index}", statement=f"row {index}")},
                "sections": {},
            },
        )
        outcome = persist_run(tmp_path)
        assert outcome.ok
    labelled = persist_run(tmp_path, label="ckpt-keep")
    assert labelled.ok
    labelled_version = labelled.version
    for index in range(5, 8):
        replace_store(
            tmp_path,
            FINDINGS_STORE,
            {
                "schema_version": 1,
                "next_worker": 1,
                "findings": {f"f{index}": _finding(f"f{index}", statement=f"row {index}")},
                "sections": {},
            },
        )
        persist_run(tmp_path)
    folder = state_dir(tmp_path)
    manifests = sorted(path.name for path in folder.glob("manifest.v*.json"))
    versions = [int(name.split(".v")[1].split(".")[0]) for name in manifests]
    newest = sorted(versions, reverse=True)[:3]
    assert labelled_version in versions
    assert set(versions) <= set(newest) | {labelled_version}

    held = folder / f"findings.v{1:06d}.json"
    held.write_text('{"held": true}\n', encoding="utf-8")
    real_unlink = Path.unlink

    def blocked(self, *args, **kwargs):
        if self.name == held.name:
            raise PermissionError("held by reader")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", blocked)
    replace_store(
        tmp_path,
        FINDINGS_STORE,
        {
            "schema_version": 1,
            "next_worker": 1,
            "findings": {"f8": _finding("f8", statement="row 8")},
            "sections": {},
        },
    )
    persist_run(tmp_path)
    assert held.exists()
    monkeypatch.undo()
    replace_store(
        tmp_path,
        FINDINGS_STORE,
        {
            "schema_version": 1,
            "next_worker": 1,
            "findings": {"f9": _finding("f9", statement="row 9")},
            "sections": {},
        },
    )
    persist_run(tmp_path)
    assert not held.exists()


def test_disk_is_write_only_mid_run(tmp_path: Path, monkeypatch):
    lookup = _lookup({SID: _record(SID)})
    RunState.load(tmp_path)
    real_read_text = Path.read_text
    real_read_bytes = Path.read_bytes
    real_open = open

    def in_state(path: Path | str) -> bool:
        return "state" in Path(path).parts

    def blocked_read_text(self, *args, **kwargs):
        if in_state(self):
            raise AssertionError(f"mid-run read_text of {self}")
        return real_read_text(self, *args, **kwargs)

    def blocked_read_bytes(self, *args, **kwargs):
        if in_state(self):
            raise AssertionError(f"mid-run read_bytes of {self}")
        return real_read_bytes(self, *args, **kwargs)

    def blocked_open(path, mode="r", *args, **kwargs):
        text = str(mode)
        reading = "r" in text and "w" not in text and "a" not in text and "+" not in text
        if reading and in_state(path):
            raise AssertionError(f"mid-run open({path!s}, {mode!r})")
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", blocked_read_text)
    monkeypatch.setattr(Path, "read_bytes", blocked_read_bytes)
    monkeypatch.setattr("builtins.open", blocked_open)

    raw = ask_sections(
        tmp_path,
        [_question_request(SID, "What criterion does this section state?", [NODE])],
        lookup=lookup,
        worker_runner=_conflict_runner(),
        graph=_zedq_graph(),
        finding_judge=_accepting_judge,
    )
    payload = json.loads(raw)
    assert payload["results"][0]["ok"] is True
    finding_id = payload["results"][0]["findings"][0]["id"]
    decided = decide_finding(tmp_path, finding_id, "created", NODE)
    assert "Error:" not in decided
    from langchain.tools import tool

    @tool
    def propose_node(findings: list[str] | None = None) -> str:
        """Cite findings on a graph write."""
        return "Created node zedq_node."

    wrapped = wrap_graph_writes([propose_node], tmp_path, graph=_zedq_graph())
    proposed = wrapped[0].invoke({"findings": [finding_id]})
    assert "Error:" not in str(proposed) or "saved in memory" in str(proposed)
    finished = finish_section(
        tmp_path, SID, [NODE], "Section closed.", lookup=lookup
    )
    assert "Error:" not in finished or "saved in memory" in str(finished)


def test_concurrent_apply_and_snapshots_stay_consistent(tmp_path: Path):
    state = RunState.load(tmp_path)
    errors: list[BaseException] = []
    snapshots: list[int] = []

    def apply_one(index: int) -> None:
        try:
            fid = f"w{index:02d}-f1"
            apply_worker_result(
                state,
                _result(
                    worker_id=f"w{index:02d}",
                    findings=[_finding(fid, worker_id=f"w{index:02d}", statement=f"row {index}")],
                    digest=f"d{index}",
                ),
            )
        except BaseException as exc:  # noqa: BLE001 — collect any thread failure
            errors.append(exc)

    def snap_one() -> None:
        try:
            snap = state.read()
            snapshots.append(snap.version)
            findings = snap.store(FINDINGS_STORE)
            assert isinstance(findings, MappingProxyType)
            with pytest.raises(TypeError):
                findings["mutated"] = True  # type: ignore[index]
            rows = findings["findings"]
            with pytest.raises(TypeError):
                rows["mutated"] = True  # type: ignore[index]
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    apply_threads = [threading.Thread(target=apply_one, args=(index,)) for index in range(16)]
    snap_threads = [threading.Thread(target=snap_one) for _ in range(16)]
    for thread in apply_threads + snap_threads:
        thread.start()
    for thread in apply_threads + snap_threads:
        thread.join()
    assert errors == []
    assert snapshots
    persist_run(tmp_path)
    live = thaw(state.stores[FINDINGS_STORE])
    discard_run_state(tmp_path)
    loaded = RunState.load(tmp_path)
    assert thaw(loaded.stores[FINDINGS_STORE])["findings"] == live["findings"]
    committed = loaded.read().store(FINDINGS_STORE)
    with pytest.raises(TypeError):
        committed["x"] = 1  # type: ignore[index]


def test_identical_duplicate_merges_quietly_and_real_conflict_drops(tmp_path: Path):
    state = RunState.load(tmp_path)
    _open_section(tmp_path)
    first = apply_worker_result(
        state,
        _result(
            worker_id="w07",
            findings=[_finding("w07-f1", worker_id="w07")],
            answers=[{"question": "What is recorded?", "answer": "found", "finding_ids": ["w07-f1"]}],
        ),
    )
    assert first.ok is True
    assert first.dropped == []
    second = apply_worker_result(
        state,
        _result(
            worker_id="w12",
            findings=[_finding("w12-f3", worker_id="w12")],
        ),
    )
    assert second.ok is True
    assert second.dropped == []
    assert second.partial is False
    findings = thaw(state.stores[FINDINGS_STORE])["findings"]
    assert list(findings) == ["w07-f1"]

    conflict = apply_worker_result(
        state,
        _result(
            worker_id="w13",
            findings=[
                _finding("w13-f1", worker_id="w13", target="other_node", relation="adds_to"),
                _finding(
                    "w13-f2",
                    worker_id="w13",
                    statement="A clean extra finding.",
                    spans=[{"section_id": SID, "start": 20, "end": 24, "text": "extra"}],
                ),
            ],
            answers=[
                {"question": "What else?", "answer": "found", "finding_ids": ["w13-f2"]},
            ],
            digest="two findings",
        ),
    )
    assert conflict.ok is True
    assert conflict.partial is True
    kinds = {row["kind"] for row in conflict.dropped}
    assert "duplicate_finding" in kinds
    dropped_ids = {row.get("finding") for row in conflict.dropped}
    assert "w13-f1" in dropped_ids
    findings = thaw(state.stores[FINDINGS_STORE])["findings"]
    assert "w13-f1" not in findings
    assert "w13-f2" in findings
    assert "w07-f1" in findings

    again = apply_worker_result(
        state,
        _result(worker_id="w07", findings=[_finding("w07-f1", worker_id="w07")]),
    )
    assert again.ok is True
    assert again.dropped == []
    assert list(thaw(state.stores[FINDINGS_STORE])["findings"]) == ["w07-f1", "w13-f2"]

    two_answers = apply_worker_result(
        state,
        _result(
            worker_id="w20",
            findings=[],
            answers=[{"question": "What is recorded?", "answer": "found", "finding_ids": ["w07-f1"]}],
            snapshot_version=0,
        ),
    )
    assert any(row.get("kind") == "ledger_answer" for row in two_answers.dropped)

    removed = apply_worker_result(
        state,
        _result(
            worker_id="w30",
            findings=[
                _finding(
                    "w30-f1",
                    worker_id="w30",
                    statement="Cites a removed node.",
                    target="gone_node",
                    relation="adds_to",
                    spans=[{"section_id": SID, "start": 40, "end": 44, "text": "gone"}],
                )
            ],
        ),
        graph=_Graph(["kept_node"]),
    )
    assert any(row.get("kind") == "removed_target" for row in removed.dropped)
    assert "w30-f1" not in thaw(state.stores[FINDINGS_STORE])["findings"]


def test_partial_apply_drops_dependents_and_merges_identical_quietly(tmp_path: Path):
    state = RunState.load(tmp_path)
    _open_section(tmp_path)
    apply_worker_result(
        state,
        _result(
            worker_id="w07",
            findings=[_finding("w07-f1", worker_id="w07")],
        ),
    )
    outcome = apply_worker_result(
        state,
        _result(
            worker_id="w12",
            findings=[
                _finding("w12-f3", worker_id="w12", target="other", relation="adds_to"),
                _finding(
                    "w12-f4",
                    worker_id="w12",
                    statement="A clean finding from the same worker.",
                    spans=[{"section_id": SID, "start": 8, "end": 16, "text": "clean"}],
                ),
            ],
            answers=[
                {
                    "question": "What is recorded?",
                    "answer": "found",
                    "finding_ids": ["w12-f3"],
                }
            ],
        ),
    )
    assert outcome.ok is True
    assert outcome.partial is True
    dropped_findings = {row.get("finding") for row in outcome.dropped}
    assert "w12-f3" in dropped_findings
    dependents = []
    for row in outcome.dropped:
        dependents.extend(row.get("dependents") or [])
    assert any("answer" in str(item) for item in dependents) or any(
        row.get("kind") == "ledger_answer" for row in outcome.dropped
    )
    findings = thaw(state.stores[FINDINGS_STORE])["findings"]
    assert "w12-f4" in findings
    assert "w12-f3" not in findings
    quiet = apply_worker_result(
        state,
        _result(
            worker_id="w99",
            findings=[_finding("w99-f1", worker_id="w99")],
        ),
    )
    assert quiet.dropped == []
    assert quiet.partial is False
    assert list(thaw(state.stores[FINDINGS_STORE])["findings"]) == ["w07-f1", "w12-f4"]


def test_sta96_state_message_matches_payload_render(tmp_path: Path):
    ledger = {
        "schema_version": 1,
        "sections": {
            "book/v9/1": {
                "status": "in_progress",
                "questions": [{"question": "What is recorded?", "answer": "found", "finding_ids": ["w07-f1"]}],
                "open_conflicts": [],
            },
            "book/v9/2": {"status": "done", "questions": [], "open_conflicts": []},
        },
    }
    findings = {
        "schema_version": 1,
        "next_worker": 3,
        "findings": {
            "w07-f1": {
                "id": "w07-f1",
                "section_id": "book/v9/1",
                "statement": "token-one",
                "decision": "",
            },
            "w08-f1": {
                "id": "w08-f1",
                "section_id": "book/v9/2",
                "statement": "token-two",
                "decision": "created",
            },
        },
        "sections": {},
    }
    from_payload = render_ledger_view_from(ledger, findings)
    replace_store(tmp_path, LEDGER_STORE, ledger)
    replace_store(tmp_path, FINDINGS_STORE, findings)
    from_state = render_ledger_view(tmp_path)
    assert from_state == from_payload
    assert from_state.encode("utf-8") == from_payload.encode("utf-8")


def test_save_error_text_tells_the_lead_what_to_do():
    text = save_error_text(412, PermissionError("WinError 5"))
    assert text == (
        "Error: saved in memory, but writing state v412 failed (WinError 5). "
        "Do not repeat this call. The next tool call retries the save."
    )


def test_freeze_rejects_mutation():
    frozen = freeze({"findings": {"a": {"id": "a"}}})
    assert isinstance(frozen, MappingProxyType)
    with pytest.raises(TypeError):
        frozen["findings"] = {}
    with pytest.raises(TypeError):
        frozen["findings"]["a"] = {}


def test_load_raises_when_only_incomplete_manifests_exist(tmp_path: Path):
    folder = state_dir(tmp_path)
    folder.mkdir(parents=True)
    (folder / "findings.v000001.json").write_text('{"schema_version": 1}\n', encoding="utf-8")
    (folder / "manifest.v000001.json").write_text(
        json.dumps(
            {
                "format": 1,
                "version": 1,
                "files": {
                    "findings": {
                        "path": "findings.v000001.json",
                        "sha256": "deadbeef",
                        "bytes": 3,
                    }
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RunStateError):
        RunState.load(tmp_path)
