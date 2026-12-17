"""Case B / A: the thin-KB table recomputed from selection_current5.json and the real packages.

The in/out column is computed here, not written down, so it cannot rot. It does not read the
superseded selection_current4.json. Rows are the diagnoses build 1 lacked against the 160701 KB
(spec "A. Root cause of the thin KB") and the sections 160701 cites for them.
"""

from __future__ import annotations

import json
from pathlib import Path

from graph_building.source_selection import load_source_selection

REPO = Path(__file__).resolve().parents[2]
SELECTION = REPO / "data" / "graph_building" / "agents" / "V8" / "selection_current5.json"
LIT = REPO / "data" / "literature"
F4 = ("Fourth_Definition_of_MI_2018", "V2")
AHA09 = ("AHA_Ischemia_Infarction_2009_PartVI", "V1")
ED = ("ECG_Emergency_Decision_Making", "V1")

# diagnosis -> [(source, section index, expected in the new list)]
TABLE = {
    "type 1 MI": [(F4, 10, True), (F4, 9, True)],
    "type 2 MI": [(F4, 12, True), (F4, 11, True)],
    "type 3 MI": [(F4, 15, True), (F4, 14, True)],
    "type 4a MI": [(F4, 19, True), (F4, 18, True)],
    "type 5 MI": [(F4, 22, True), (F4, 23, True)],
    "myocardial injury": [(F4, 1, True), (F4, 5, True)],
    "procedural myocardial injury": [(F4, 17, True)],
    "MINOCA": [(F4, 31, True)],
    "acute MI (operational criteria)": [(F4, 37, True)],
    "reinfarction": [(F4, 26, True)],
    "prior / silent MI": [(F4, 42, True), (F4, 43, True), (F4, 44, True)],
    "pericarditis": [(ED, 73, True)],
    "pulmonary embolism": [(ED, 72, True)],
    "takotsubo": [(F4, 30, True)],
    "localization (LAD)": [(AHA09, 8, True), (AHA09, 7, True)],
    "posterolateral STE": [(ED, 37, True)],
    # decision D-A1: the one cut rule has no exception, the prognosis index stays out
    "risk-index diagnoses (5)": [(ED, 39, False)],
}


def _sections() -> dict[tuple[str, str], set[int]]:
    selection = load_source_selection(SELECTION)
    return {(row.name, row.version): set(row.sections) for row in selection.rows}


def _book(source: tuple[str, str]) -> dict[int, dict]:
    name, version = source
    path = LIT / name / "generated_documents" / version / "book_documents.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {int(row["metadata"]["index"]): row for row in rows}


def test_the_table_is_recomputed_from_selection_current5_and_the_real_book():
    selected = _sections()
    for diagnosis, cited in TABLE.items():
        for source, index, expected in cited:
            book = _book(source)
            assert index in book, (diagnosis, source, index)  # a real section of a real package
            assert (index in selected[source]) is expected, (diagnosis, source, index)


def test_the_diagnosis_defining_sections_are_in_and_ed39_stays_out():
    selected = _sections()
    assert {1, 17, 31, 37, 5} <= selected[F4]
    assert 6 not in selected[F4]  # F4/6 is a stub folded into F4/5, not a separate id
    assert 39 not in selected[ED]
    # ED/39 is the section the lost risk-index diagnoses cite: it is a real, non-empty section
    risk = _book(ED)[39]
    assert risk["page_content"].strip()
    assert "Risk" in str(risk["metadata"].get("heading_path") or risk["metadata"].get("title"))

