"""V8 run 20261130: the code-written handoff must cover every open source."""

from __future__ import annotations

import json
from pathlib import Path

from graph_building.run_state import FINDINGS_STORE, LEDGER_STORE, replace_store
from graph_building.section_ledger import HANDOFF_LINE_LIMIT, latest_handoff
from graph_building.v7_context import write_builder_handoff

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "v8_run_20261130"
ISCHEMIA = "AHA_Ischemia_Infarction_2009_PartVI"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _seed(run: Path, sections: dict, decisions: dict | None = None) -> None:
    (run / "source_selection.json").write_text(
        (FIXTURES / "source_selection.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    replace_store(run, LEDGER_STORE, {"schema_version": 1, "sections": sections, "handoffs": []})
    findings = {
        fid: {"id": fid, "section_id": row["section_id"], "decision": "created" if row["decided"] else ""}
        for fid, row in (decisions or {}).items()
    }
    replace_store(run, FINDINGS_STORE, {"schema_version": 1, "next_worker": 1, "findings": findings, "sections": {}})


def _fixture_handoff(tmp_path: Path) -> dict:
    _seed(tmp_path, _load("ledger_at_first_reset.json")["sections"], _load("findings_decisions.json"))
    write_builder_handoff(tmp_path)
    handoff = latest_handoff(tmp_path)
    assert handoff is not None
    return handoff


def test_turn12_ledger_handoff(tmp_path: Path) -> None:
    handoff = _fixture_handoff(tmp_path)
    target = handoff["next_step"].removeprefix("Work ").removesuffix(".")
    ledger = _load("ledger_at_first_reset.json")["sections"]
    decisions = _load("findings_decisions.json")
    undecided = {row["section_id"] for row in decisions.values() if not row["decided"]}
    assert ledger[target]["status"] == "in_progress"
    assert target in undecided
    assert not target.startswith(ISCHEMIA)
    leanings = handoff["open_leanings"]
    assert len(leanings) <= 8
    sources = {item.rsplit("/", 2)[0] for item in leanings}
    assert sources == {
        "AHA_Ischemia_Infarction_2009_PartVI",
        "AHA_Standard_Statements_2007_PartII",
        "ECG_Emergency_Decision_Making",
        "Fourth_Definition_of_MI_2018",
    }
    assert "AHA_Standard_Statements_2007_PartII 13" in handoff["plan"]
    assert len(handoff["plan"]) <= HANDOFF_LINE_LIMIT


def test_natural_index_order(tmp_path: Path) -> None:
    sections = {
        f"Src/V1/{i}": {"section_id": f"Src/V1/{i}", "status": "pending"} for i in (10, 2, 1, 0)
    }
    _seed(tmp_path, sections)
    write_builder_handoff(tmp_path)
    handoff = latest_handoff(tmp_path)
    assert handoff["next_step"] == "Work Src/V1/0."
    assert handoff["open_leanings"] == ["Src/V1/0", "Src/V1/1", "Src/V1/2", "Src/V1/10"]


def test_deterministic(tmp_path: Path) -> None:
    runs = []
    for name in ("a", "b"):
        run = tmp_path / name
        run.mkdir()
        runs.append(_fixture_handoff(run))
    for key in ("plan", "next_step", "open_leanings"):
        assert runs[0][key] == runs[1][key]
