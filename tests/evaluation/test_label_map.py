"""Dataset label maps: real label.json texts, the real V8 diagnosis set, the real scorer wiring."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Any

import networkx as nx
import pytest

from evaluation import label_map as LM
from evaluation.diagnosis_metrics import observations_from_rules, resolve_label, table
from evaluation.ground_truth import load_ground_truth
from evaluation.label_map import LabelMapError, load_label_map, parse_label_map
from evaluation.scoring import diagnosis_pool, score, subtype_index_from_graph
from tests.evaluation.label_map_support import (
    ANTERIOR,
    DATASETS,
    KB_HASH,
    NEGATIVE_NODES,
    NODES,
    POSTEROLATERAL,
    PRIOR_MI,
    REAL_GRAPH_SHA256,
    REPO,
    STEMI,
    committed_map,
    entry as map_entry,
    fires,
    install_map,
    v8_graph as _v8_graph,
    v8_index as _index,
    write_map,
)

CATALOGS = REPO / "data" / "evaluation" / "catalogs"
STAFF_NEGATIVE = "no myocardial ischaemia (balloon baseline or post-occlusion recording)"


def _record(dataset: str, record_id: str) -> Path:
    return DATASETS / dataset / "records" / record_id


def _label(dataset: str, record_id: str) -> dict[str, Any]:
    return json.loads((_record(dataset, record_id) / "label.json").read_text(encoding="utf-8"))


def _index_of(graph: nx.DiGraph, folder: Path):
    """The scoring index of a test graph, with the committed entries tied to that graph."""
    write_map(folder, graph=graph)
    return subtype_index_from_graph(graph, KB_HASH, label_map_root=folder)


def _find(dataset: str, group: str, label: str) -> dict[str, Any]:
    """A committed record's own diagnosis row with exactly this group and label text."""
    for path in sorted((DATASETS / dataset / "records").glob("*/label.json")):
        for item in json.loads(path.read_text(encoding="utf-8"))["diagnoses"]:
            if item["group"] == group and item["label"] == label:
                return item
    raise AssertionError(f"no {dataset} record has {group!r} / {label!r}")


# --- the file -----------------------------------------------------------------


def test_the_map_for_the_v8_kb_is_valid_and_matches_that_kb() -> None:
    label_map = load_label_map(KB_HASH)
    assert label_map is not None and label_map.kb_hash == KB_HASH
    assert len(NODES) == 43
    for entry in label_map.entries:
        assert entry.diagnosis in NODES, entry
    raw = committed_map()
    for row in raw["entries"]:
        assert NODES[row["diagnosis"]] == row["diagnosis_name"]
        assert row["relation"] in {"exact", "broader"}
        assert (REPO / row["source"]["file"]).is_file()
        assert row["rationale"].strip()
    assert raw["digest"] == LM.map_digest(raw) == label_map.digest
    # MF4: the map names the canonical graph_sha256 of its KB (kb_stamp.json on runs/v8-full-20261201).
    assert raw["graph_sha256"] == label_map.graph_sha256 == REAL_GRAPH_SHA256
    assert "kb_graph_sha256" not in raw


def test_every_entry_is_an_in_scope_label_of_its_dataset() -> None:
    label_map = load_label_map(KB_HASH)
    assert label_map is not None
    with (CATALOGS / "scp_statements.csv").open(encoding="utf-8", newline="") as handle:
        scp = {row[""]: row for row in csv.DictReader(handle)}
    scp_by_label = {(row["diagnostic_class"], row["description"]): code for code, row in scp.items()}
    ludb_text = (CATALOGS / "ludb.csv").read_text(encoding="utf-8").lower()
    for entry in label_map.entries:
        if entry.dataset == "ptb_xl":
            assert (entry.group, entry.label) in scp_by_label, entry
            assert entry.group in {"MI", "STTC"}
        elif entry.dataset == "ludb":
            assert entry.group == "Ischemia"
            assert entry.label.lower() in ludb_text or entry.label.split(": ")[-1] in ludb_text
        else:
            assert entry.dataset == "staff_iii"
    # Nothing outside ischaemia and MI is mapped.
    mapped_text = " ".join(entry.label.lower() for entry in label_map.entries)
    for word in ("fibrillation", "sinus", "bundle", "axis", "hypertrophy", "block", "extrasystole", "pacing"):
        assert word not in mapped_text


def test_entry_counts_per_dataset() -> None:
    label_map = load_label_map(KB_HASH)
    assert label_map is not None
    # LUDB: 5 STEMI labels -> STEMI node and 6 scar labels -> prior-MI node are exact;
    # STAFF's 13 exact entries are the negative "no ischaemia" label.
    assert LM.counts(label_map) == {
        "ptb_xl": {"exact": 0, "broader": 4},
        "ludb": {"exact": 11, "broader": 6},
        "staff_iii": {"exact": 13, "broader": 2},
    }
    assert len(committed_map()["reviewed_without_match"]) == 27
    assert {
        (item.label, item.diagnosis) for item in label_map.entries
        if item.relation == "exact" and item.dataset == "ludb"
    } == {
        *((f"STEMI: {wall}", STEMI) for wall in ("anterior wall", "apical", "inferior wall", "lateral wall", "septal")),
        *((f"Scar formation: {wall}", PRIOR_MI) for wall in (
            "anterior wall", "apical", "inferior wall", "lateral wall", "posterior wall", "septal")),
    }
    # Wider-node labels stay broader: a STEMI of the anterior wall inside the anterior node, ischaemia labels.
    assert {
        (item.label, item.diagnosis) for item in label_map.entries
        if item.relation == "broader" and item.dataset == "ludb"
    } == {
        ("STEMI: anterior wall", ANTERIOR), ("anterior wall", ANTERIOR),
        ("Scar formation: anterior wall", ANTERIOR),
        ("Undefined ischemia/scar/supp.NSTEMI: anterior wall", ANTERIOR),
        ("lateral wall", POSTEROLATERAL), ("posterior wall", POSTEROLATERAL),
    }
    assert {
        (item.label, item.diagnosis) for item in label_map.entries
        if item.relation == "broader" and item.dataset == "ptb_xl"
    } == {
        ("anterior myocardial infarction", ANTERIOR), ("ischemic in anterior leads", ANTERIOR),
        ("ischemic in lateral leads", POSTEROLATERAL), ("subendocardial injury in lateral leads", POSTEROLATERAL),
    }


def test_mapped_datasets_are_the_dataset_names() -> None:
    from evaluation.dataset_migration import DATASET_NAMES

    assert set(LM.MAPPED_DATASETS) == set(DATASET_NAMES)


def test_a_changed_entry_or_a_missing_digest_is_refused() -> None:
    raw = committed_map()
    parse_label_map(raw)
    raw["entries"][0]["relation"] = "exact" if raw["entries"][0]["relation"] == "broader" else "broader"
    with pytest.raises(LabelMapError, match="digest"):
        parse_label_map(raw)
    raw["digest"] = ""
    with pytest.raises(LabelMapError, match="digest"):
        parse_label_map(raw)
    # The graph the map is for is part of what the digest covers, and is required.
    other = committed_map()
    other["graph_sha256"] = "0" * 64
    with pytest.raises(LabelMapError, match="digest"):
        parse_label_map(other)
    missing = committed_map()
    del missing["graph_sha256"]
    with pytest.raises(LabelMapError, match="graph_sha256"):
        parse_label_map(missing)


def test_lookup_is_exact_text_only() -> None:
    label_map = load_label_map(KB_HASH)
    assert label_map is not None
    assert label_map.lookup("ludb", "Ischemia", "STEMI: anterior wall")
    for dataset, group, label in (
        ("ludb", "Ischemia", "stemi: anterior wall"),
        ("ludb", "Ischemia", "STEMI: anterior wall "),
        ("ludb", "Ischemia", "STEMI anterior wall"),
        ("ludb", "ischemia", "STEMI: anterior wall"),
        ("ptb_xl", "Ischemia", "STEMI: anterior wall"),
    ):
        assert label_map.lookup(dataset, group, label) == ()


def test_a_kb_with_no_map_gets_none_and_never_another_kbs_map(tmp_path: Path) -> None:
    assert load_label_map("kb1:0000000000000000") is None
    assert load_label_map("") is None
    assert load_label_map(KB_HASH, tmp_path / "missing") is None
    assert LM.label_map_digest_for("kb1:0000000000000000") == ""


def test_map_files_are_found_by_content_not_by_file_name(tmp_path: Path) -> None:
    raw = committed_map()
    raw["kb_hash"] = "kb1:ABCDEF0123456789"
    (tmp_path / "Any Name.JSON".lower()).write_text(json.dumps(raw), encoding="utf-8")
    LM.stamp(tmp_path / "any name.json")
    assert load_label_map("kb1:ABCDEF0123456789", tmp_path) is not None
    assert load_label_map("kb1:abcdef0123456789", tmp_path) is None


# --- resolve_label ------------------------------------------------------------


def test_the_exact_entries_are_the_negative_label_and_count_in_both_readings() -> None:
    found = resolve_label(STAFF_NEGATIVE, _index(), group="must_not_call", dataset="staff_iii")
    assert {item["node_id"] for item in found} == set(NEGATIVE_NODES) and len(found) == 13
    for item in found:
        assert item["status"] == "mapped" and item["via"] == "label_map"
        assert item["relation"] == "exact" and item["strict"] is True and item["lenient"] is True


def test_a_broader_entry_counts_only_when_lenient() -> None:
    [found] = resolve_label("ischemic in anterior leads", _index(), group="STTC", dataset="ptb_xl")
    assert found["node_id"] == ANTERIOR
    assert found["relation"] == "broader" and found["strict"] is False and found["lenient"] is True


def test_a_label_can_map_to_several_diagnoses() -> None:
    found = resolve_label("STEMI: anterior wall", _index(), group="Ischemia", dataset="ludb")
    assert {item["node_id"] for item in found} == {STEMI, ANTERIOR}


@pytest.mark.parametrize(
    ("dataset", "group", "label"),
    [
        ("ptb_xl", "rhythm", "atrial fibrillation"),
        ("ptb_xl", "rhythm", "sinus rhythm"),
        ("ptb_xl", "CD", "complete left bundle branch block"),
        ("ptb_xl", "HYP", "left ventricular hypertrophy"),
        ("ptb_xl", "NORM", "normal ECG"),
        ("ludb", "Rhythm", "Atrial fibrillation"),
        ("ludb", "Rhythm", "Sinus rhythm"),
        ("ludb", "Conduction abnormalities", "Complete left bundle branch block"),
        ("ludb", "Electric axis of the heart", "left axis deviation"),
        ("ludb", "Hypertrophies", "Left ventricular hypertrophy"),
        # D6: "normal" is LUDB's normal-axis label, not a normal ECG.
        ("ludb", "Electric axis of the heart", "normal"),
    ],
)
def test_other_labels_stay_unmapped(dataset: str, group: str, label: str) -> None:
    item = _find(dataset, group, label)
    [found] = resolve_label(item["label"], _index(), group=item["group"], dataset=dataset)
    assert found["status"] == "unmapped" and found["node_id"] is None
    assert found["strict"] is False and found["lenient"] is False


def test_ludb_normal_is_the_axis_label_and_stays_uncovered() -> None:
    """D6. A record whose only normal-labelled finding is the axis stays uncovered, whatever fires."""
    label_map = load_label_map(KB_HASH)
    assert label_map is not None
    assert not [item for item in label_map.entries if item.label.lower() == "normal"]
    assert label_map.lookup("ludb", "Electric axis of the heart", "normal") == ()
    reviewed = {(row["dataset"], row["label"]) for row in committed_map()["reviewed_without_match"]}
    assert ("ludb", "normal") not in reviewed  # not in scope at all, not a decision about ischaemia
    truth = load_ground_truth(_record("ludb", "100"))
    assert ("Electric axis of the heart", "normal") in {(item["group"], item["label"]) for item in truth.diagnoses}
    checked = score(truth, fires(*NODES), mode="free", graph=_index())
    rows = {row["expected"]: row["status"] for row in checked["checks"]["expected_present"]["diagnoses"]}
    assert rows["normal"] == "miss"


def test_the_same_text_in_another_group_is_not_ischaemia() -> None:
    ischaemia = _find("ludb", "Ischemia", "lateral wall")
    other = _find("ludb", "Non-specific repolarization abnormalities", "lateral wall")
    [mapped] = resolve_label(ischaemia["label"], _index(), group=ischaemia["group"], dataset="ludb")
    [unmapped] = resolve_label(other["label"], _index(), group=other["group"], dataset="ludb")
    assert mapped["status"] == "mapped" and unmapped["status"] == "unmapped"


def test_a_dataset_label_is_not_resolved_by_node_name(tmp_path: Path) -> None:
    graph = _v8_graph()
    graph.add_node("clash", type="Diagnosis", Name="anterior wall", label="anterior wall")
    index = _index_of(graph, tmp_path)
    [found] = resolve_label("anterior wall", index, group="Non-specific repolarization abnormalities", dataset="ludb")
    assert found["status"] == "unmapped"


def test_a_label_of_another_kind_still_resolves_by_id_or_unique_name() -> None:
    index = _index("")
    [by_id] = resolve_label(STEMI, index)
    [by_name] = resolve_label(NODES[STEMI], index)
    assert by_id["node_id"] == by_name["node_id"] == STEMI
    assert by_id["via"] == "node" and by_name["via"] == "alias" and by_name["strict"]


# --- D1 / D2 / D3: what the map says about septum, old infarction and balloon ischaemia ---


def _entries_by_label(label_map: LM.LabelMap) -> dict[tuple[str, str, str], dict[str, str]]:
    found: dict[tuple[str, str, str], dict[str, str]] = {}
    for item in label_map.entries:
        found.setdefault((item.dataset, item.group, item.label), {})[item.diagnosis] = item.relation
    return found


def test_the_anterior_node_takes_the_labels_its_description_covers_and_not_the_septum_labels() -> None:
    """The anterior node says "Anterior-wall ischemia/infarction ...": anterior ischaemia, infarction and scar, no septum."""
    label_map = load_label_map(KB_HASH)
    assert label_map is not None
    anterior_labels = {
        (item.dataset, item.group, item.label) for item in label_map.entries if item.diagnosis == ANTERIOR
    }
    assert anterior_labels == {
        ("ptb_xl", "MI", "anterior myocardial infarction"),
        ("ptb_xl", "STTC", "ischemic in anterior leads"),
        ("ludb", "Ischemia", "STEMI: anterior wall"),
        ("ludb", "Ischemia", "Scar formation: anterior wall"),
        ("ludb", "Ischemia", "Undefined ischemia/scar/supp.NSTEMI: anterior wall"),
        ("ludb", "Ischemia", "anterior wall"),
        ("staff_iii", "balloon occlusion", "myocardial ischaemia during balloon occlusion: LAD"),
        ("staff_iii", "must_not_call", STAFF_NEGATIVE),
    }
    by_label = _entries_by_label(label_map)
    assert all(by_label[key][ANTERIOR] == "broader" for key in anterior_labels if key[1] != "must_not_call")
    reviewed = {
        (row["dataset"], row["group"], row["label"]): row["reason"]
        for row in committed_map()["reviewed_without_match"]
    }
    # Septum labels: the node says "Anterior-wall", which does not cover the septum.
    for key in (
        ("ptb_xl", "MI", "anteroseptal myocardial infarction"),
        ("ptb_xl", "STTC", "ischemic in anteroseptal leads"),
        ("ptb_xl", "MI", "subendocardial injury in anteroseptal leads"),
        ("ludb", "Ischemia", "septal"),
        ("ludb", "Ischemia", "Undefined ischemia/scar/supp.NSTEMI: septal"),
    ):
        assert key in reviewed and key not in by_label, key
        assert "Anterior-wall" in reviewed[key] and "septum" in reviewed[key]
    # Scar and NSTEMI are infarction; the posterolateral node says ischaemia only.
    for wall in ("lateral wall", "posterior wall"):
        key = ("ludb", "Ischemia", f"Undefined ischemia/scar/supp.NSTEMI: {wall}")
        assert key in reviewed and key not in by_label
        assert "ischemia" in reviewed[key] and "infarction" in reviewed[key]
    # A decision is one or the other: no label is both mapped and reviewed without a match.
    assert not set(reviewed) & set(by_label)
    for reason in reviewed.values():
        assert reason.strip() and "\"" in reason


def test_the_added_anterior_entries_resolve_and_score_through_the_real_path() -> None:
    index = _index()
    for dataset, group, label in (
        ("ptb_xl", "MI", "anterior myocardial infarction"),
        ("ludb", "Ischemia", "Scar formation: anterior wall"),
        ("ludb", "Ischemia", "Undefined ischemia/scar/supp.NSTEMI: anterior wall"),
    ):
        found = {item["node_id"]: item for item in resolve_label(label, index, group=group, dataset=dataset)}
        assert found[ANTERIOR]["relation"] == "broader" and found[ANTERIOR]["via"] == "label_map"
        assert found[ANTERIOR]["strict"] is False and found[ANTERIOR]["lenient"] is True
    scar = {item["node_id"]: item["relation"] for item in resolve_label(
        "Scar formation: anterior wall", index, group="Ischemia", dataset="ludb")}
    assert scar == {PRIOR_MI: "exact", ANTERIOR: "broader"}

    # Real records: PTB-XL 01014_hr (AMI), LUDB 109 (Undefined ... anterior wall), LUDB 129 (Scar anterior, septal).
    for dataset, record, label, called in (
        ("ptb_xl", "01014_hr", "anterior myocardial infarction", ANTERIOR),
        ("ludb", "109", "Undefined ischemia/scar/supp.NSTEMI: anterior wall", ANTERIOR),
    ):
        truth = load_ground_truth(_record(dataset, record))
        checked = score(truth, fires(called), mode="free", graph=index)
        rows = {row["expected"]: row["status"] for row in checked["checks"]["expected_present"]["diagnoses"]}
        assert rows[label] == "semi-match"
        labels = _label(dataset, record)["diagnoses"]
        observed = observations_from_rules(fires(called), labels, index, record_id=record, dataset=dataset)
        [row] = [item for item in observed if item["diagnosis"] == ANTERIOR]
        assert row["relation"] == "broader" and row["prediction"] == "present" and row["truth"] == "positive"
        quality = {item["id"]: item for item in table(observed, include_rows=False)["diagnoses"]}[ANTERIOR]
        assert quality["strict"]["tp"] == 0 and quality["strict"]["fn"] == 1
        assert quality["lenient"]["tp"] == 1 and quality["lenient"]["fn"] == 0

    scar_truth = load_ground_truth(_record("ludb", "129"))
    checked = score(scar_truth, fires(PRIOR_MI), mode="free", graph=index)
    rows = {row["expected"]: row["status"] for row in checked["checks"]["expected_present"]["diagnoses"]}
    assert rows["Scar formation: anterior wall"] == rows["Scar formation: septal"] == "match"
    observed = observations_from_rules(
        fires(ANTERIOR, PRIOR_MI), _label("ludb", "129")["diagnoses"], index, record_id="129", dataset="ludb"
    )
    by_node = {item["diagnosis"]: item for item in observed}
    assert by_node[PRIOR_MI]["relation"] == "exact" and by_node[ANTERIOR]["relation"] == "broader"


def test_scar_keeps_its_prior_mi_entry_and_septal_stemi_keeps_its_stemi_entry() -> None:
    label_map = load_label_map(KB_HASH)
    assert label_map is not None
    by_label = _entries_by_label(label_map)
    for wall in ("anterior wall", "apical", "inferior wall", "lateral wall", "posterior wall", "septal"):
        expected = {PRIOR_MI: "exact"} | ({ANTERIOR: "broader"} if wall == "anterior wall" else {})
        assert by_label[("ludb", "Ischemia", f"Scar formation: {wall}")] == expected
    assert by_label[("ludb", "Ischemia", "STEMI: septal")] == {STEMI: "exact"}
    assert by_label[("ludb", "Ischemia", "STEMI: anterior wall")] == {STEMI: "exact", ANTERIOR: "broader"}
    # D5: posterior follows LUDB's own definition of the label.
    assert by_label[("ludb", "Ischemia", "posterior wall")] == {POSTEROLATERAL: "broader"}


def test_balloon_ischaemia_is_broader_never_exact() -> None:
    label_map = load_label_map(KB_HASH)
    assert label_map is not None
    by_label = _entries_by_label(label_map)
    prefix = "myocardial ischaemia during balloon occlusion: "
    assert by_label[("staff_iii", "balloon occlusion", prefix + "LAD")] == {ANTERIOR: "broader"}
    assert by_label[("staff_iii", "balloon occlusion", prefix + "LCX")] == {POSTEROLATERAL: "broader"}
    for artery in ("RCA", "LM"):
        assert ("staff_iii", "balloon occlusion", prefix + artery) not in by_label
    for row in committed_map()["entries"]:
        if row["dataset"] == "staff_iii" and row["group"] == "balloon occlusion":
            assert row["relation"] == "broader"
            assert row["source"]["file"] == "src/evaluation/staff_labels.py" and row["source"]["reason"]
    lcx = next(row for row in committed_map()["entries"] if row["label"].endswith("LCX"))
    assert "lateral" in lcx["rationale"] and "An ECG pattern suggestive of posterolateral ischemia" in lcx["rationale"]
    reviewed = {row["label"]: row["reason"] for row in committed_map()["reviewed_without_match"]}
    assert "inferobasal" in reviewed[prefix + "RCA"].lower() or "Inferobasal" in reviewed[prefix + "RCA"]
    assert "Multivessel or Left Main" in reviewed[prefix + "LM"]
    # No occlusion-localisation node is a STAFF positive target.
    assert not {
        item.diagnosis for item in label_map.entries if item.dataset == "staff_iii" and item.group == "balloon occlusion"
    } - {ANTERIOR, POSTEROLATERAL}


def test_the_negative_label_maps_to_every_acute_ischaemia_infarction_or_occlusion_node_and_no_other() -> None:
    label_map = load_label_map(KB_HASH)
    assert label_map is not None
    found = label_map.lookup("staff_iii", "must_not_call", STAFF_NEGATIVE)
    assert {(item.diagnosis, item.relation) for item in found} == {(node, "exact") for node in NEGATIVE_NODES}
    assert len(found) == 13
    positives = {
        item.diagnosis for item in label_map.entries if item.dataset == "staff_iii" and item.group == "balloon occlusion"
    }
    assert positives <= set(NEGATIVE_NODES)
    # Left out on purpose: prior MI (a prior-MI call is never a false ischaemia call), the post-ischaemic
    # T-wave node (expected after balloon release), injury, biomarker-defined MI types and risk indexes.
    for node in (
        PRIOR_MI, "postischemic_t_wave_pattern_diagnosis", "myocardial_injury", "type_1_myocardial_infarction",
        "type_2_myocardial_infarction", "minoca", "reinfarction", "cardiac_procedural_myocardial_injury",
        "high_simple_risk_mortality", "intermediate_simple_risk_mortality",
    ):
        if node in NODES:
            assert node not in {item.diagnosis for item in found}, node
    assert set(NEGATIVE_NODES) <= set(NODES)
    assert not [item for item in label_map.entries if item.group == "must_not_call" and item.diagnosis not in NEGATIVE_NODES]


# --- the scorer ---------------------------------------------------------------


def test_a_broader_hit_is_lenient_true_positive_strict_miss_and_never_a_false_positive() -> None:
    truth = load_ground_truth(_record("ludb", "100"))
    index = _index()
    checked = score(truth, fires(ANTERIOR, "type_2_myocardial_infarction"), mode="free", graph=index)
    rows = {row["expected"]: row for row in checked["checks"]["expected_present"]["diagnoses"]}
    assert rows["anterior wall"]["status"] == "semi-match" and rows["anterior wall"]["via"] == ANTERIOR
    assert rows["lateral wall"]["status"] == "miss"
    pooled = diagnosis_pool([checked], index)
    lenient, strict = pooled["semi_as_match"], pooled["semi_as_miss"]
    assert lenient["expected"] == strict["expected"] == 7
    assert lenient["true_expected"] == 1 and lenient["true_called"] == 1
    assert strict["true_expected"] == 0 and strict["true_called"] == 0
    # The broader call is a false positive for neither reading: strict drops it from the called count.
    assert lenient["called"] == 2 and strict["called"] == 1
    assert strict["precision"] == 0.0 and lenient["precision"] == 0.5
    assert strict["recall"] == 0.0 and lenient["recall"] == pytest.approx(1 / 7)


def test_an_exact_entry_matches_in_both_readings(tmp_path: Path) -> None:
    """The exact path of the scorer, with a map that has an exact positive entry (the committed one has none)."""
    write_map(
        tmp_path, graph=_v8_graph(),
        entries=[map_entry("ludb", "Ischemia", "anterior wall", ANTERIOR, "exact")],
    )
    index = subtype_index_from_graph(_v8_graph(), KB_HASH, label_map_root=tmp_path)
    truth = load_ground_truth(_record("ludb", "100"))
    checked = score(truth, fires(ANTERIOR), mode="free", graph=index)
    rows = {row["expected"]: row["status"] for row in checked["checks"]["expected_present"]["diagnoses"]}
    assert rows["anterior wall"] == "match"
    pooled = diagnosis_pool([checked], index)
    assert pooled["semi_as_match"]["true_expected"] == pooled["semi_as_miss"]["true_expected"] == 1
    assert pooled["semi_as_match"]["true_called"] == pooled["semi_as_miss"]["true_called"] == 1


def test_unmapped_labels_stay_uncovered_whatever_the_kb_calls() -> None:
    truth = load_ground_truth(_record("ptb_xl", "16566_hr"))
    index = _index()
    assert {"atrial fibrillation"} <= {item["label"] for item in truth.diagnoses}
    checked = score(truth, fires(STEMI, ANTERIOR), mode="free", graph=index)
    assert checked["verdict"] == "fail"
    rows = {row["expected"]: row["status"] for row in checked["checks"]["expected_present"]["diagnoses"]}
    assert rows["atrial fibrillation"] == "miss"
    # Labels that are not ischaemia or MI never match, however many diagnoses fire.
    out_of_scope = {
        item["label"] for item in truth.diagnoses if item["group"] in {"rhythm", "CD", "HYP", "NORM", "form"}
    }
    assert out_of_scope and all(rows[label] == "miss" for label in out_of_scope)
    # D1: anteroseptal MI is not contained in the anterior-wall node, so a call of it does not match.
    assert rows["anteroseptal myocardial infarction"] == "miss"


def test_a_dataset_label_never_matches_by_name_even_when_the_kb_has_that_name(tmp_path: Path) -> None:
    graph = _v8_graph()
    graph.add_node("sinus rhythm", type="Diagnosis", Name="Sinus rhythm", label="sinus rhythm")
    index = _index_of(graph, tmp_path)
    truth = load_ground_truth(_record("ptb_xl", "00400_hr"))
    assert "sinus rhythm" in {item["label"] for item in truth.diagnoses}
    checked = score(truth, fires("sinus rhythm"), mode="free", graph=index)
    rows = {row["expected"]: row["status"] for row in checked["checks"]["expected_present"]["diagnoses"]}
    assert rows["sinus rhythm"] == "miss"


def test_observations_carry_the_relation_and_the_table_reads_both_ways() -> None:
    labels = _label("ludb", "100")["diagnoses"]
    index = _index()
    present = observations_from_rules(fires(ANTERIOR), labels, index, record_id="r1", dataset="ludb")
    by_label = {row["diagnosis"]: row for row in present}
    row = by_label[ANTERIOR]
    assert row["relation"] == "broader" and row["prediction"] == "present" and row["truth"] == "positive"
    # The labels with no map entry are uncovered, never absent.
    unmapped = [item for item in present if item["unmapped"]]
    assert len(unmapped) == 5 and {item["prediction"] for item in unmapped} == {"uncovered"}
    quality = {item["id"]: item for item in table(present, include_rows=False)["diagnoses"]}[ANTERIOR]
    assert quality["positive_support"] == 1
    assert quality["strict"]["tp"] == 0 and quality["strict"]["fn"] == quality["positive_support"]
    assert quality["lenient"]["tp"] == quality["positive_support"] and quality["lenient"]["fn"] == 0
    assert quality["strict"]["fp"] == quality["lenient"]["fp"] == 0
    assert quality["strict"]["recall"] == 0.0 and quality["lenient"]["recall"] == 1.0

    absent = observations_from_rules(
        {"rules": {"visualization": [{"rule_name": "R", "value": False, "resulting_diagnoses": [ANTERIOR]}]}},
        labels, index, record_id="r1", dataset="ludb",
    )
    miss = {item["id"]: item for item in table(absent, include_rows=False)["diagnoses"]}[ANTERIOR]
    assert miss["strict"]["fn"] == miss["lenient"]["fn"] == miss["positive_support"]
    assert miss["lenient"]["tp"] == 0


# --- MF5: one observation per record, KB diagnosis and truth ---------------------


def test_one_stemi_rule_over_four_stemi_labels_is_one_observation() -> None:
    """LUDB record 21 has STEMI anterior, lateral, septal and apical labels; all map to the STEMI node."""
    labels = _label("ludb", "21")["diagnoses"]
    stemi_labels = [item for item in labels if item["label"].startswith("STEMI: ")]
    assert len(stemi_labels) == 4
    index = _index()
    rows = observations_from_rules(fires(STEMI), labels, index, record_id="21", dataset="ludb")
    stemi = [row for row in rows if row["diagnosis"] == STEMI]
    assert len(stemi) == 1 and stemi[0]["relation"] == "exact" and stemi[0]["prediction"] == "present"
    quality = {item["id"]: item for item in table(rows, include_rows=False)["diagnoses"]}[STEMI]
    # The four labels are STEMI: one exact observation, so strict and lenient both count it.
    assert quality["positive_support"] == 1
    assert quality["strict"]["tp"] == quality["lenient"]["tp"] == 1
    assert quality["strict"]["fn"] == quality["lenient"]["fn"] == 0
    # The anterior-wall STEMI label also maps to the anterior node: one observation there too.
    anterior = {item["id"]: item for item in table(rows, include_rows=False)["diagnoses"]}[ANTERIOR]
    assert anterior["positive_support"] == 1 and anterior["cohort"] == 1


def test_one_observation_is_exact_when_any_contributing_entry_is_exact(tmp_path: Path) -> None:
    write_map(
        tmp_path, graph=_v8_graph(),
        entries=[
            map_entry("ludb", "Ischemia", "STEMI: anterior wall", STEMI, "exact"),
            map_entry("ludb", "Ischemia", "STEMI: septal", STEMI, "broader"),
            map_entry("ludb", "Ischemia", "STEMI: apical", STEMI, "broader"),
        ],
    )
    index = subtype_index_from_graph(_v8_graph(), KB_HASH, label_map_root=tmp_path)
    labels = _label("ludb", "21")["diagnoses"]
    rows = observations_from_rules(fires(STEMI), labels, index, record_id="21", dataset="ludb")
    [stemi] = [row for row in rows if row["diagnosis"] == STEMI]
    assert stemi["relation"] == "exact"
    quality = {item["id"]: item for item in table(rows, include_rows=False)["diagnoses"]}[STEMI]
    assert quality["positive_support"] == 1
    assert quality["strict"]["tp"] == quality["lenient"]["tp"] == 1
    assert quality["strict"]["fn"] == quality["lenient"]["fn"] == 0
    # The order of the labels does not matter.
    flipped = observations_from_rules(fires(STEMI), list(reversed(labels)), index, record_id="21", dataset="ludb")
    assert [row for row in flipped if row["diagnosis"] == STEMI][0]["relation"] == "exact"


# --- MF9: STAFF baseline and post recordings expect no ischaemia -------------------


def test_a_baseline_recording_expects_no_ischaemia_and_a_prior_mi_call_is_not_a_false_positive() -> None:
    labels = _label("staff_iii", "001a")["diagnoses"]
    assert [(item["group"], item["label"]) for item in labels] == [("must_not_call", STAFF_NEGATIVE)]
    index = _index()
    # A prior-MI call (and any other non-ischaemia node) is not a false ischaemia call.
    rows = observations_from_rules(
        fires(PRIOR_MI, "type_2_myocardial_infarction"), labels, index, record_id="001a", dataset="staff_iii"
    )
    # One observation per (record, node) for each of the 13 nodes of the negative.
    assert sorted(row["diagnosis"] for row in rows) == sorted(NEGATIVE_NODES)
    assert all(row["truth"] == "negative" and row["relation"] == "exact" for row in rows)
    assert all(row["prediction"] == "uncovered" for row in rows)
    quality = {item["id"]: item for item in table(rows, include_rows=False)["diagnoses"]}
    assert PRIOR_MI not in quality
    for item in quality.values():
        assert item["strict"]["fp"] == item["lenient"]["fp"] == 0

    # An ischaemia call on the same recording is a false positive, strict and lenient alike.
    called = observations_from_rules(
        fires(ANTERIOR, PRIOR_MI), labels, index, record_id="001a", dataset="staff_iii"
    )
    quality = {item["id"]: item for item in table(called, include_rows=False)["diagnoses"]}
    assert quality[ANTERIOR]["strict"]["fp"] == quality[ANTERIOR]["lenient"]["fp"] == 1
    # An ischaemia node that is evaluated and false is a true negative.
    clean = observations_from_rules(
        fires(ANTERIOR, POSTEROLATERAL, value=False), labels, index, record_id="001a", dataset="staff_iii"
    )
    quality = {item["id"]: item for item in table(clean, include_rows=False)["diagnoses"]}
    assert quality[ANTERIOR]["strict"]["tn"] == quality[POSTEROLATERAL]["lenient"]["tn"] == 1
    assert len(clean) == 13
    # Pooled metrics read positives only: the negative adds no expected diagnosis.
    from evaluation.scoring import diagnosis_pool

    truth = load_ground_truth(_record("staff_iii", "001a"))
    pooled = diagnosis_pool([score(truth, fires(PRIOR_MI), mode="free", graph=index)], index)
    assert pooled["semi_as_match"]["expected"] == pooled["semi_as_miss"]["expected"] == 0


def test_a_broader_negative_is_never_a_false_positive_but_an_exact_one_is(tmp_path: Path) -> None:
    """How a negative entry's relation is read (data/label_maps/README.md, 'Negative labels')."""
    write_map(
        tmp_path, graph=_v8_graph(),
        entries=[
            map_entry("staff_iii", "must_not_call", STAFF_NEGATIVE, ANTERIOR, "exact"),
            map_entry("staff_iii", "must_not_call", STAFF_NEGATIVE, STEMI, "broader"),
        ],
    )
    index = subtype_index_from_graph(_v8_graph(), KB_HASH, label_map_root=tmp_path)
    labels = _label("staff_iii", "001a")["diagnoses"]
    rows = observations_from_rules(fires(ANTERIOR, STEMI), labels, index, record_id="001a", dataset="staff_iii")
    quality = {item["id"]: item for item in table(rows, include_rows=False)["diagnoses"]}
    assert quality[ANTERIOR]["strict"]["fp"] == quality[ANTERIOR]["lenient"]["fp"] == 1
    assert quality[STEMI]["strict"]["fp"] == quality[STEMI]["lenient"]["fp"] == 0


def test_a_negative_expectation_never_counts_a_broader_diagnosis_as_a_false_positive() -> None:
    rows = [
        {"diagnosis": "Dx", "truth": "negative", "prediction": "present", "relation": "broader"},
        {"diagnosis": "Dx", "truth": "negative", "prediction": "present", "relation": "exact"},
    ]
    quality = table(rows)["diagnoses"][0]
    assert quality["strict"]["fp"] == quality["lenient"]["fp"] == 1


# --- MF4: a map belongs to one graph ---------------------------------------------


def test_the_same_kb_hash_with_another_graph_is_refused(tmp_path: Path) -> None:
    graph = _v8_graph()
    index = _index_of(graph, tmp_path)
    assert index.label_map is not None and index.label_map_status == "ok"
    other = _v8_graph()
    other.add_node("extra", type="Diagnosis", Name="Extra", label="extra")
    refused = subtype_index_from_graph(other, KB_HASH, label_map_root=tmp_path)
    assert refused.label_map is None
    assert refused.label_map_status == LM.UNAVAILABLE_WRONG_GRAPH
    assert "graph_sha256" in refused.label_map_status
    # No graph to check it against is refused as well; and the committed map is not for a test graph.
    assert subtype_index_from_graph(None, KB_HASH, label_map_root=tmp_path).label_map is None
    committed = subtype_index_from_graph(graph, KB_HASH)
    assert committed.label_map is None and LM.is_unavailable_reason(committed.label_map_status)
    truth = load_ground_truth(_record("ludb", "100"))
    checked = score(truth, fires(ANTERIOR), mode="free", graph=refused)
    assert checked["verdict"] == "unavailable" and checked["unavailable"] == LM.UNAVAILABLE_WRONG_GRAPH


def test_the_stored_graph_sha256_is_what_graph_sha256_computes(tmp_path: Path) -> None:
    from app.kb_identity import graph_sha256
    from ecgpipeline.content_hash import graph_content_sha256

    path = tmp_path / "small.graphml"
    nx.write_graphml(_v8_graph(), path)
    from_file = graph_sha256(path)
    assert from_file == graph_content_sha256(nx.read_graphml(path))
    write_map(tmp_path / "maps", graph=nx.read_graphml(path))
    loaded = nx.read_graphml(path)
    accepted = subtype_index_from_graph(loaded, KB_HASH, label_map_root=tmp_path / "maps")
    assert accepted.label_map is not None and accepted.label_map.graph_sha256 == from_file
    # The committed map stores the value kb_stamp.json holds for run_20261201_160701.
    assert load_label_map(KB_HASH).graph_sha256 == REAL_GRAPH_SHA256  # type: ignore[union-attr]


def test_a_missing_map_is_refused_and_says_so() -> None:
    index = _index("kb1:0000000000000000")
    assert index.label_map is None and index.label_map_status == LM.UNAVAILABLE_NO_MAP
    truth = load_ground_truth(_record("ptb_xl", "03568_hr"))
    checked = score(truth, fires(ANTERIOR), mode="free", graph=index)
    assert checked["verdict"] == "unavailable"
    assert checked["unavailable"] == "unavailable: no label map for this KB"
    assert checked["checks"] == {}
    [found] = resolve_label("anteroseptal myocardial infarction", index, group="MI", dataset="ptb_xl")
    assert found["status"] == "unavailable"
    # A dataset label is never resolved by node name when there is no map, even if the text is a node id.
    [by_id] = resolve_label(STEMI, index, group="Ischemia", dataset="ludb")
    assert by_id["status"] == "unavailable" and by_id["node_id"] is None
    with pytest.raises(Exception, match="no label map"):
        observations_from_rules(
            fires(ANTERIOR), _label("ptb_xl", "03568_hr")["diagnoses"], index, record_id="r", dataset="ptb_xl"
        )
    # Another KB's map is not reused: only the hash names a map.
    assert subtype_index_from_graph(_v8_graph(), "kb1:e65a9c90ffae8dce").label_map is None


def test_ground_truth_of_a_user_case_is_not_a_dataset_label() -> None:
    index = _index("kb1:0000000000000000")
    truth = load_ground_truth(_record("ptb_xl", "03568_hr"))
    user = type(truth)(
        dataset="uploaded", record_id="x", documents=(), delineation={}, regions=(), events=(), territories=(),
        scalars={}, diagnoses=({"id": "d", "label": STEMI},), _token=truth._token,
    )
    checked = score(user, fires(STEMI), mode="free", graph=index)
    assert checked["verdict"] == "pass"


# --- the app wiring -----------------------------------------------------------


@pytest.fixture
def kb_on_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The V8 diagnosis set as a graph file, with a copy of the V8 map keyed to that file's hash."""
    import app.evaluation_job as job
    from app.kb_identity import kb_hash_for_graph

    root = tmp_path / "graphs"
    root.mkdir()
    nx.write_graphml(_v8_graph(), root / "v8.graphml")
    job._GRAPHS.clear()
    job._KB_HASHES.clear()
    kb_hash = kb_hash_for_graph(root / "v8.graphml", stamp_unfinished_finished=False)
    maps = tmp_path / "maps"
    digest = write_map(maps, kb_hash=kb_hash, graph=nx.read_graphml(root / "v8.graphml"))
    return {"root": root, "maps": maps, "kb_hash": kb_hash, "digest": digest, "monkeypatch": monkeypatch}


def _copy_record(dataset: str, record_id: str, tmp_path: Path) -> Path:
    folder = tmp_path / "records" / record_id
    folder.mkdir(parents=True)
    shutil.copyfile(_record(dataset, record_id) / "label.json", folder / "label.json")
    return folder / "label.json"


def test_score_from_label_file_uses_the_map_of_the_kbs_hash(kb_on_disk: dict[str, Any], tmp_path: Path) -> None:
    from app.evaluation_job import score_from_label_file

    kb_on_disk["monkeypatch"].setattr(LM, "LABEL_MAP_DIR", kb_on_disk["maps"])
    label = _copy_record("ludb", "100", tmp_path)
    scored = score_from_label_file(
        label, fires(ANTERIOR), graph_path="v8.graphml", graph_root=kb_on_disk["root"],
        label_map_digest=kb_on_disk["digest"],
    )
    assert scored["status"] == "complete"
    assert scored["label_map_digest"] == kb_on_disk["digest"]
    rows = {row["expected"]: row for row in scored["free"]["checks"]["expected_present"]["diagnoses"]}
    assert rows["anterior wall"]["status"] == "semi-match"


def test_score_from_label_file_refuses_a_kb_without_a_map(kb_on_disk: dict[str, Any], tmp_path: Path) -> None:
    from app.evaluation_job import _kb_observations, score_from_label_file

    # LABEL_MAP_DIR is the repo's: it has no map for this graph file's hash.
    label = _copy_record("ptb_xl", "03568_hr", tmp_path)
    scored = score_from_label_file(label, fires(ANTERIOR), graph_path="v8.graphml", graph_root=kb_on_disk["root"])
    assert scored["status"] == "unknown"
    assert scored["reason"] == scored["free"]["reason"] == "unavailable: no label map for this KB"
    assert scored["label_fingerprint"]
    assert scored["label_map_digest"] == ""


def test_run_totals_show_the_map_or_its_absence(kb_on_disk: dict[str, Any]) -> None:
    from app.evaluation_job import _run_totals

    tests = [{"signal_id": "s", "status": "complete", "free": {"verdict": None, "reason": LM.UNAVAILABLE_NO_MAP}}]
    refused, _ = _run_totals(tests, run_dir=kb_on_disk["root"], index=_index("kb1:0000000000000000"))
    assert refused["label_map"]["status"] == LM.UNAVAILABLE_NO_MAP and refused["label_map"]["digest"] == ""
    assert refused["kb_quality"]["status"] == LM.UNAVAILABLE_NO_MAP and refused["kb_quality"]["diagnoses"] == []

    labels = _label("ludb", "100")["diagnoses"]
    rows = observations_from_rules(fires(ANTERIOR), labels, _index(), record_id="r", dataset="ludb")
    tests = [{
        "signal_id": "s", "status": "complete", "kb_observations": rows,
        "free": {"verdict": "fail", "called": [], "checks": {}},
    }]
    shown, _ = _run_totals(tests, run_dir=kb_on_disk["root"], index=_index())
    assert shown["label_map"]["status"] == "ok" and shown["label_map"]["digest"] == _index().label_map.digest
    anterior = {row["id"]: row for row in shown["kb_quality"]["diagnoses"]}[ANTERIOR]
    assert anterior["strict"]["tp"] == 0 and anterior["lenient"]["tp"] == anterior["positive_support"]
    assert shown["kb_quality"]["label_map_digest"] == shown["label_map"]["digest"]


def test_the_setup_is_tied_to_one_map() -> None:
    from evaluation.setup import identity_digest
    from tests.evaluation.test_sta375_376_379 import _manifest

    first = _manifest(label_map_digest="a" * 64)
    second = _manifest(label_map_digest="b" * 64)
    assert first["label_map_digest"] == "a" * 64
    assert first["setup_id"] != second["setup_id"]
    assert identity_digest(first) == first["setup_digest"]


def test_the_score_key_follows_the_map_digest() -> None:
    from evaluation.setup import score_dependencies, stage_key

    base = dict(
        prediction_digests={"rules": "x"}, label_fingerprint="l", cohort_fingerprint="c", split_fingerprint="s"
    )
    assert stage_key(score_dependencies(label_map_digest="a", **base)) != stage_key(
        score_dependencies(label_map_digest="b", **base)
    )


def test_two_kb_summaries_with_different_maps_are_not_compared() -> None:
    from evaluation.diagnosis_metrics import cohort_compatible

    left = {"label_map_digest": "a"}
    assert cohort_compatible(left, {"label_map_digest": "b"}) == "label_map_digest does not match"
    assert cohort_compatible(left, {"label_map_digest": "a"}) is None


# --- every entry names its node by id and by a hash of the node's description ----------


def test_every_entry_carries_the_description_hash_of_its_node() -> None:
    label_map = load_label_map(KB_HASH)
    assert label_map is not None
    per_node: dict[str, set[str]] = {}
    for item in label_map.entries:
        assert len(item.description_sha256) == 64 and int(item.description_sha256, 16) >= 0, item
        per_node.setdefault(item.diagnosis, set()).add(item.description_sha256)
    assert all(len(found) == 1 for found in per_node.values())
    assert set(NEGATIVE_NODES) <= set(per_node)  # the 13 negative nodes carry it too
    # The hash is part of the digest: changing it without restamping is refused.
    raw = committed_map()
    raw["entries"][0]["description_sha256"] = "f" * 64
    with pytest.raises(LabelMapError, match="digest"):
        parse_label_map(raw)
    raw = committed_map()
    del raw["entries"][0]["description_sha256"]
    raw["digest"] = LM.map_digest(raw)
    with pytest.raises(LabelMapError, match="description_sha256"):
        parse_label_map(raw)


def test_the_description_hash_is_sha256_of_the_utf8_text_as_read() -> None:
    import hashlib

    assert LM.description_sha256("Anterior-wall ischemia") == hashlib.sha256(b"Anterior-wall ischemia").hexdigest()
    assert LM.description_sha256("  x \n") != LM.description_sha256("x")  # no normalisation
    assert LM.description_sha256("é") == hashlib.sha256("é".encode("utf-8")).hexdigest()
    assert LM.description_sha256(None) == LM.description_sha256("") == hashlib.sha256(b"").hexdigest()


def _unavailable_through_the_scorer(index) -> None:
    assert index.label_map is None
    assert index.label_map_status.startswith(LM.UNAVAILABLE_NODES) and LM.is_unavailable_reason(index.label_map_status)
    truth = load_ground_truth(_record("ludb", "100"))
    checked = score(truth, fires(ANTERIOR), mode="free", graph=index)
    assert checked["verdict"] == "unavailable" and checked["unavailable"] == index.label_map_status
    with pytest.raises(Exception, match="label map names KB nodes"):
        observations_from_rules(
            fires(ANTERIOR), _label("ludb", "100")["diagnoses"], index, record_id="r", dataset="ludb"
        )


def test_a_map_node_missing_from_the_graph_is_refused_visibly(tmp_path: Path) -> None:
    graph = _v8_graph()
    write_map(
        tmp_path, graph=graph,
        entries=[
            map_entry("ludb", "Ischemia", "anterior wall", ANTERIOR, "broader"),
            map_entry("ludb", "Ischemia", "lateral wall", "ghost_node", "broader"),
        ],
    )
    # The graph digest fits, so only the node check can refuse this map.
    assert load_label_map(KB_HASH, tmp_path).graph_sha256 == LM_graph_sha(graph)  # type: ignore[union-attr]
    index = subtype_index_from_graph(graph, KB_HASH, label_map_root=tmp_path)
    assert "missing: ghost_node" in index.label_map_status and "description changed:" not in index.label_map_status
    _unavailable_through_the_scorer(index)


def test_a_changed_node_description_is_refused_visibly(tmp_path: Path) -> None:
    graph = _v8_graph()
    write_map(tmp_path, graph=graph)
    # (1) The graph digest fits but the stored hash of one node differs: only the node check can refuse it.
    raw = json.loads((tmp_path / "map.json").read_text(encoding="utf-8"))
    for row in raw["entries"]:
        if row["diagnosis"] == ANTERIOR:
            row["description_sha256"] = LM.description_sha256("another description")
    (tmp_path / "map.json").write_text(json.dumps(raw), encoding="utf-8")
    LM.stamp(tmp_path / "map.json")
    index = subtype_index_from_graph(graph, KB_HASH, label_map_root=tmp_path)
    assert f"description changed: {ANTERIOR}" in index.label_map_status and "missing:" not in index.label_map_status
    _unavailable_through_the_scorer(index)
    # (2) The description is edited in the graph after the map was written.
    write_map(tmp_path, graph=graph)
    edited = _v8_graph()
    edited.nodes[ANTERIOR]["description"] = "Anterior-wall ischemia/infarction, reworded."
    index = subtype_index_from_graph(edited, KB_HASH, label_map_root=tmp_path)
    assert f"description changed: {ANTERIOR}" in index.label_map_status
    _unavailable_through_the_scorer(index)
    assert subtype_index_from_graph(graph, KB_HASH, label_map_root=tmp_path).label_map is not None


def LM_graph_sha(graph: nx.Graph) -> str:
    from ecgpipeline.content_hash import graph_content_sha256

    return graph_content_sha256(graph)
