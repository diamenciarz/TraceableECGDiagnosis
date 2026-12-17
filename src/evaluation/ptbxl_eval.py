"""PTB-XL evaluation helpers: graph diagnoses vs SCP-ECG labels.

Graph Visualizer functions are imported, not copied. Mapping is the dict
``DIAGNOSIS_TO_SCP`` below — every Diagnosis node from
``LangChain/data/runs/run_20260907_141406/Graph.graphml`` onto PTB-XL SCP
codes. Edit that dict (and ``FAMILIES`` / ``ENABLED_FAMILIES``) when the
graph or the labels change. There is no substring matcher.

An empty ``resulting_diagnoses`` list is a predicted normal ECG: every rule
has requirements, so if none fire the tracing is treated as normal.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from evaluation import common as C
from evaluation import staff_eval as S
from evaluation import viewer_labels as VL
from evaluation.delineation_cache import load_cached, save_cached

# ---------------------------------------------------------------------------
# SCP groups (dataset side)
# ---------------------------------------------------------------------------

QWAVE_MI: tuple[str, ...] = (
    "AMI",
    "ASMI",
    "ALMI",
    "IMI",
    "ILMI",
    "IPLMI",
    "IPMI",
    "LMI",
    "PMI",
)

INJURY: tuple[str, ...] = (
    "INJAS",
    "INJAL",
    "INJIN",
    "INJLA",
    "INJIL",
)

ISCHEMIA: tuple[str, ...] = (
    "ISC_",
    "ISCAL",
    "ISCIN",
    "ISCIL",
    "ISCAS",
    "ISCLA",
    "ISCAN",
)

ACUTE_STADIUMS: tuple[str, ...] = ("acute (stadium I)", "acute (stadium I-II)", "Stadium I", "Stadium I-II")
OLD_STADIUMS: tuple[str, ...] = ("old (stadium III)", "old (stadium II-III)", "Stadium III", "Stadium II-III")

SCP_TO_WALLS: dict[str, tuple[str, ...]] = {
    "AMI": ("anterior",),
    "ASMI": ("anterior", "septal"),
    "ALMI": ("anterior", "lateral"),
    "IMI": ("inferior",),
    "ILMI": ("inferior", "lateral"),
    "IPLMI": ("inferior", "posterior", "lateral"),
    "IPMI": ("inferior", "posterior"),
    "LMI": ("lateral",),
    "PMI": ("posterior",),
    "INJAS": ("anterior", "septal"),
    "INJAL": ("anterior", "lateral"),
    "INJIN": ("inferior",),
    "INJLA": ("lateral",),
    "INJIL": ("inferior", "lateral"),
}

WALL_LEADS: dict[str, tuple[str, ...]] = {
    "anterior": ("V1", "V2", "V3", "V4"),
    "septal": ("V1", "V2", "V3"),
    "inferior": ("II", "III", "aVF"),
    "posterior": ("V1", "V2", "V3"),
    "lateral": ("I", "aVL", "V5", "V6"),
}


# ---------------------------------------------------------------------------
# Graph Diagnosis node id → PTB-XL SCP codes
# ---------------------------------------------------------------------------
# Comments are the node descriptions from run_20260907_141406.
# () means this node has no PTB-XL counterpart and is not scored.

DIAGNOSIS_TO_SCP: dict[str, tuple[str, ...]] = {
    # ST-segment elevation myocardial infarction: chest pain with ST elevation
    # in two or more ECG leads. STE_ is PTB-XL's only ST-elevation form code.
    "STEMI": QWAVE_MI + ("STE_",),
    # Non-ST-segment elevation myocardial infarction.
    "non_STEMI": INJURY,
    # Left main coronary artery occlusion; may present with ST depression.
    "left_main_occlusion": ("AMI", "ASMI", "ALMI", "LMI"),
    # Circumflex occlusion; posterior/lateral patterns, not non-STEMI.
    "CX_occlusion": ("LMI", "ILMI", "IPLMI", "PMI"),
    # Ischemic territory large enough that timely reperfusion salvages myocardium.
    "large_ischemic_area": (),
    # Inferoposterior ST elevation MI caused by RCA or CX occlusion.
    "inferoposterior_STEMI": ("IMI", "ILMI", "IPLMI", "IPMI", "STE_"),
    # Right coronary artery occlusion causing inferior/posteromedial LV ischemia.
    "RCA_occlusion": ("IMI", "ILMI", "IPMI", "IPLMI"),
    # RCA occlusion proximal to the RV branch with RV involvement.
    "proximal_RCA_occlusion": ("IMI", "ILMI", "IPMI", "IPLMI"),
    # RCA occlusion distal to the RV branch without RV involvement.
    "distal_RCA_occlusion": ("IMI", "ILMI"),
    # Right ventricular wall involvement in inferoposterior ischemia.
    "RV_involvement": (),
    # Extension of inferoposterior MI to the posterior LV wall.
    "posterior_wall_extension": ("PMI", "IPMI", "IPLMI"),
    # Extension of MI to the lateral wall (STE in I, aVL, V5, V6).
    "lateral_wall_extension": ("LMI", "ALMI", "ILMI"),
    # Posterior wall MI from occluded CX branch.
    "posterior_MI_CX_branch": ("PMI", "IPMI"),
    # Isolated right ventricular STEMI. PTB-XL has no RV-infarct code.
    "isolated_RV_STEMI": ("STE_",),
    # Anterior wall ST elevation MI; culprit typically LAD.
    "anterior_STEMI": ("AMI", "ASMI", "ALMI", "STE_"),
    # Left anterior descending occlusion causing anterior wall STEMI.
    "LAD_occlusion": ("AMI", "ASMI", "ALMI"),
    # LAD occlusion proximal to first septal and first diagonal.
    "proximal_LAD_pre_S1_D1": ("AMI", "ASMI"),
    # LAD occlusion distal to S1 and proximal to D1; high anterolateral.
    "LAD_distal_S1_proximal_D1": ("AMI", "ALMI"),
    # LAD occlusion distal to D1 and proximal to S1.
    "LAD_distal_D1_proximal_S1": ("AMI", "ASMI"),
    # LAD occlusion distal to diagonal branches; apical ischemia.
    "distal_LAD_occlusion": ("AMI",),
    # Grade 3 ischemia: terminal QRS distortion + ST elevation.
    "grade_3_ischemia": (),
    # Grade 2 ischemia: ST elevation without terminal QRS distortion.
    "grade_2_ischemia": (),
    # Grade 1 ischemia: peaked T waves without ST elevation.
    "grade_1_ischemia": ISCHEMIA,
    # STEMI patient at high risk warranting transfer for primary PCI.
    "high_risk_STEMI": QWAVE_MI + ("STE_",),
    # Sinus bradycardia in acute MI.
    "sinus_bradycardia_in_MI": ("SBRAD",),
    # Grade 2 or complete SA block or sinus arrest.
    "SA_block_or_sinus_arrest": (),
    # Second-degree or complete AV nodal block in acute MI.
    "AV_nodal_block_high_degree": ("2AVB", "3AVB"),
    # Conduction disturbance below the AV node (His-Purkinje).
    "sub_AV_nodal_block": ("IVCD",),
    # RBBB caused by acute MI (typically very proximal LAD).
    "acquired_RBBB_in_MI": ("CRBBB",),
    # RBBB present before MI.
    "preexisting_RBBB": ("CRBBB",),
    # Left bundle branch block in the setting of MI.
    "LBBB_with_MI": ("CLBBB",),
    # Myocardial infarction or acute ischemia in the presence of LBBB.
    "MI_with_LBBB": ("CLBBB",),
    # Ventricular paced rhythm with possible ischemia.
    "paced_rhythm_with_ischemia": ("PACE",),
    # Ventricular preexcitation via accessory pathway.
    "ventricular_preexcitation": ("WPW",),
    # Patency of infarct-related artery / restored myocardial perfusion.
    "successful_reperfusion": (),
    # Accelerated idioventricular rhythm as a reperfusion arrhythmia.
    "AIVR_reperfusion": (),
    # Sustained monomorphic VT; not a reperfusion arrhythmia.
    "sustained_monomorphic_VT": (),
    # Acute massive PE that may mimic acute MI.
    "acute_pulmonary_embolism": (),
    # Acute pericarditis; MI mimic.
    "acute_pericarditis": (),
    # Aortic dissection; clinical MI mimic.
    "aortic_dissection": (),
    # Pancreatitis or cholecystitis mimicking acute MI.
    "pancreatitis_or_cholecystitis": (),
    # Transient LV apical ballooning (tako-tsubo).
    "tako_tsubo_cardiomyopathy": (),
    # Polymorphic VT or ventricular fibrillation.
    "polymorphic_VT_or_VF": (),
    # Myocarditis that can mimic acute MI.
    "myocarditis": (),
    # Nonsustained VT.
    "nonsustained_VT": (),
    # Prolonged PR >200 ms (first-degree AV delay).
    "AV_nodal_conduction_delay_first_degree": ("1AVB",),
}

DIAGNOSIS_TO_WALLS: dict[str, tuple[str, ...]] = {
    "STEMI": (),
    "non_STEMI": (),
    "left_main_occlusion": ("anterior", "septal", "lateral"),
    "CX_occlusion": ("lateral", "posterior"),
    "large_ischemic_area": (),
    "inferoposterior_STEMI": ("inferior", "posterior"),
    "RCA_occlusion": ("inferior",),
    "proximal_RCA_occlusion": ("inferior",),
    "distal_RCA_occlusion": ("inferior",),
    "RV_involvement": (),
    "posterior_wall_extension": ("posterior",),
    "lateral_wall_extension": ("lateral",),
    "posterior_MI_CX_branch": ("posterior",),
    "isolated_RV_STEMI": (),
    "anterior_STEMI": ("anterior",),
    "LAD_occlusion": ("anterior",),
    "proximal_LAD_pre_S1_D1": ("anterior", "septal"),
    "LAD_distal_S1_proximal_D1": ("anterior", "lateral"),
    "LAD_distal_D1_proximal_S1": ("anterior", "septal"),
    "distal_LAD_occlusion": ("anterior",),
    "grade_3_ischemia": (),
    "grade_2_ischemia": (),
    "grade_1_ischemia": (),
    "high_risk_STEMI": (),
    "sinus_bradycardia_in_MI": (),
    "SA_block_or_sinus_arrest": (),
    "AV_nodal_block_high_degree": (),
    "sub_AV_nodal_block": (),
    "acquired_RBBB_in_MI": (),
    "preexisting_RBBB": (),
    "LBBB_with_MI": (),
    "MI_with_LBBB": (),
    "paced_rhythm_with_ischemia": (),
    "ventricular_preexcitation": (),
    "successful_reperfusion": (),
    "AIVR_reperfusion": (),
    "sustained_monomorphic_VT": (),
    "acute_pulmonary_embolism": (),
    "acute_pericarditis": (),
    "aortic_dissection": (),
    "pancreatitis_or_cholecystitis": (),
    "tako_tsubo_cardiomyopathy": (),
    "polymorphic_VT_or_VF": (),
    "myocarditis": (),
    "nonsustained_VT": (),
    "AV_nodal_conduction_delay_first_degree": (),
}

# Binary tasks: family name → GT SCP codes. Predicted positive iff a fired
# diagnosis maps onto at least one of those codes (NORM is empty graph).
FAMILIES: dict[str, tuple[str, ...]] = {
    "STEMI_acute": QWAVE_MI,
    "MI_any": QWAVE_MI + INJURY,
    "STE_form": ("STE_",),
    "NORM": ("NORM",),
    "LBBB": ("CLBBB",),
    "RBBB": ("CRBBB",),
    "AVB_1": ("1AVB",),
    "AVB_2": ("2AVB",),
    "AVB_3": ("3AVB",),
    "sinus_bradycardia": ("SBRAD",),
    "ventricular_pacing": ("PACE",),
    "WPW": ("WPW",),
    "injury": INJURY,
    "ischemia": ISCHEMIA,
}

ENABLED_FAMILIES: list[str] = [
    "STEMI_acute",
    "MI_any",
    "STE_form",
    "NORM",
    "LBBB",
    "RBBB",
    "AVB_1",
    "AVB_2",
    "AVB_3",
    "sinus_bradycardia",
    "ventricular_pacing",
]


# ---------------------------------------------------------------------------
# SCP / stadium
# ---------------------------------------------------------------------------


def present_scp(labels: dict[str, Any], min_likelihood: float | None = None) -> set[str]:
    out: set[str] = set()
    for item in labels.get("diagnoses") or []:
        if not isinstance(item, dict):
            continue
        if item.get("group") in {"superclass", "subclass"}:
            continue
        code = str(item.get("id") or "")
        if not code:
            continue
        if min_likelihood is not None:
            raw = item.get("likelihood")
            if raw is None:
                continue
            try:
                if float(raw) < float(min_likelihood):
                    continue
            except (TypeError, ValueError):
                continue
        out.add(code)
    return out


def _stadium_value(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    return text


def _stadium_from(labels: dict[str, Any], friendly: str, raw_name: str) -> str | None:
    ground = labels.get("ground_truth") if isinstance(labels.get("ground_truth"), dict) else {}
    for key in (friendly, raw_name):
        found = _stadium_value(ground.get(key))
        if found:
            return found
    return None


def _ecg_id_from_labels(labels: dict[str, Any]) -> int | None:
    ground = labels.get("ground_truth") if isinstance(labels.get("ground_truth"), dict) else {}
    raw = ground.get("ecg_id")
    if raw is not None:
        try:
            return int(float(raw))
        except (TypeError, ValueError):
            pass
    record_id = str(labels.get("record_id") or "")
    digits = "".join(ch for ch in record_id if ch.isdigit())
    if digits:
        return int(digits)
    return None


def attach_stadium2(labels: dict[str, Any], catalog: pd.DataFrame | None) -> dict[str, Any]:
    """Fill ``infarct_stage_2`` from the PTB-XL catalogue if the JSON lacks it."""
    s1, s2 = stadiums(labels)
    if s2 or catalog is None or catalog.empty:
        return labels
    if "ecg_id" not in catalog.columns:
        return labels
    ecg_id = _ecg_id_from_labels(labels)
    if ecg_id is None:
        return labels
    rows = catalog.loc[catalog["ecg_id"].astype(int) == int(ecg_id)]
    if rows.empty or "infarction_stadium2" not in rows.columns:
        return labels
    labels = dict(labels)
    ground = dict(labels.get("ground_truth") if isinstance(labels.get("ground_truth"), dict) else {})
    stage2 = VL._infarct_stage_text(rows.iloc[0]["infarction_stadium2"])
    if stage2:
        ground["infarct_stage_2"] = stage2
    if not s1 and "infarction_stadium1" in rows.columns:
        stage1 = VL._infarct_stage_text(rows.iloc[0]["infarction_stadium1"])
        if stage1:
            ground["infarct_stage"] = stage1
    labels["ground_truth"] = ground
    return labels


def stadiums(labels: dict[str, Any]) -> tuple[str | None, str | None]:
    return (
        _stadium_from(labels, "infarct_stage", "infarction_stadium1"),
        _stadium_from(labels, "infarct_stage_2", "infarction_stadium2"),
    )


def stadium_bucket(labels: dict[str, Any], acute: Sequence[str] = ACUTE_STADIUMS) -> str:
    s1, s2 = stadiums(labels)
    values = [v for v in (s1, s2) if v]
    acute_set = set(acute)
    if any(v in acute_set or str(v).startswith("acute") for v in values):
        return "acute"
    if any(v in set(OLD_STADIUMS) or str(v).startswith("old") for v in values):
        return "old"
    if any(v not in {"unknown"} for v in values):
        return "other"
    if values:
        return "unknown"
    return "none"


def has_qwave_mi(labels: dict[str, Any], min_likelihood: float | None = None) -> bool:
    return bool(present_scp(labels, min_likelihood) & set(QWAVE_MI))


# ---------------------------------------------------------------------------
# Mapping helpers
# ---------------------------------------------------------------------------


def graph_diagnoses(rules: dict[str, Any] | None) -> list[str]:
    return [str(d) for d in ((rules or {}).get("resulting_diagnoses") or []) if d]


def mapped_scp(diagnoses: Sequence[str], mapping: dict[str, tuple[str, ...]] | None = None) -> set[str]:
    table = mapping if mapping is not None else DIAGNOSIS_TO_SCP
    out: set[str] = set()
    for name in diagnoses:
        out.update(table.get(str(name), ()))
    return out


def _is_norm(labels: dict[str, Any]) -> bool:
    groups = {
        str(item.get("group") or "")
        for item in (labels.get("diagnoses") or [])
        if isinstance(item, dict)
    }
    ids = {
        str(item.get("id") or "")
        for item in (labels.get("diagnoses") or [])
        if isinstance(item, dict)
    }
    if groups & {"MI", "STTC", "CD", "HYP"}:
        return False
    return "NORM" in ids or "NORM" in groups


def family_gt(
    labels: dict[str, Any],
    family: str,
    *,
    families: dict[str, tuple[str, ...]] | None = None,
    min_likelihood: float | None = None,
    acute_stadiums: Sequence[str] = ACUTE_STADIUMS,
) -> bool:
    table = families if families is not None else FAMILIES
    codes = present_scp(labels, min_likelihood)
    if family == "NORM":
        return _is_norm(labels)
    if family == "STEMI_acute":
        return bool(codes & set(QWAVE_MI)) and stadium_bucket(labels, acute_stadiums) == "acute"
    return bool(codes & set(table.get(family, ())))


def family_pred(
    rules: dict[str, Any] | None,
    family: str,
    *,
    mapping: dict[str, tuple[str, ...]] | None = None,
    families: dict[str, tuple[str, ...]] | None = None,
) -> bool:
    """Predicted positive for ``family``.

    NORM is true iff the graph produced no diagnosis.
    """
    diagnoses = graph_diagnoses(rules)
    if family == "NORM":
        return not diagnoses
    table = families if families is not None else FAMILIES
    return bool(mapped_scp(diagnoses, mapping) & set(table.get(family, ())))


def gt_walls(labels: dict[str, Any], min_likelihood: float | None = None) -> set[str]:
    hits: set[str] = set()
    for code in present_scp(labels, min_likelihood) & set(SCP_TO_WALLS):
        hits.update(SCP_TO_WALLS[code])
    return hits


def pred_walls(
    rules: dict[str, Any] | None,
    *,
    mapping: dict[str, tuple[str, ...]] | None = None,
) -> set[str]:
    table = mapping if mapping is not None else DIAGNOSIS_TO_WALLS
    hits: set[str] = set()
    for name in graph_diagnoses(rules):
        hits.update(table.get(name, ()))
    leads = fired_leads(rules)
    if leads:
        for wall, wall_leads in WALL_LEADS.items():
            if leads & set(wall_leads):
                hits.add(wall)
    return hits


def fired_leads(rules: dict[str, Any] | None) -> set[str]:
    leads: set[str] = set()
    for block in ((rules or {}).get("trace") or {}).get("rules") or []:
        for symptom in block.get("triggered_symptoms") or []:
            lead = S.lead_from_symptom(symptom.get("node_name") or "", symptom)
            if lead:
                leads.add(lead)
    return leads


def mapping_table(graph=None, mapping: dict[str, tuple[str, ...]] | None = None) -> pd.DataFrame:
    """One row per Diagnosis node: mapped SCP codes, visible in the notebook."""
    table = mapping if mapping is not None else DIAGNOSIS_TO_SCP
    descriptions: dict[str, str] = {}
    graph_ids: list[str] = []
    if graph is not None:
        for node, attrs in graph.nodes(data=True):
            if attrs.get("type") == "Diagnosis":
                graph_ids.append(str(node))
                descriptions[str(node)] = str(attrs.get("description") or "")
    ids = list(dict.fromkeys([*graph_ids, *table.keys()]))
    rows = []
    for node in ids:
        labels = table.get(node, ())
        families = [name for name, codes in FAMILIES.items() if set(labels) & set(codes)]
        rows.append(
            {
                "graph_node": node,
                "in_graph": node in descriptions or (graph is None and node in table),
                "mapped_scp": ", ".join(labels) or "(none)",
                "walls": ", ".join(DIAGNOSIS_TO_WALLS.get(node, ())) or "",
                "families": ", ".join(families) or "",
                "description": descriptions.get(node, ""),
            }
        )
    return pd.DataFrame(rows)


def unmapped_graph_nodes(graph, mapping: dict[str, tuple[str, ...]] | None = None) -> list[str]:
    table = mapping if mapping is not None else DIAGNOSIS_TO_SCP
    missing = []
    for node, attrs in graph.nodes(data=True):
        if attrs.get("type") == "Diagnosis" and str(node) not in table:
            missing.append(str(node))
    return sorted(missing)


# ---------------------------------------------------------------------------
# Load processed PTB-XL
# ---------------------------------------------------------------------------


def list_processed_records(processed_dir: Path | None = None) -> pd.DataFrame:
    proc = Path(processed_dir) if processed_dir is not None else C.PROCESSED_ROOT / "ptb_xl"
    index = C.load_index(proc)
    if index.empty:
        ids = C.processed_record_ids(proc)
        index = pd.DataFrame({"record_id": ids})
    return index


def load_record(record_id: str, processed_dir: Path | None = None):
    proc = Path(processed_dir) if processed_dir is not None else C.PROCESSED_ROOT / "ptb_xl"
    return C.load_processed_record(proc, record_id)


def label_inventory(processed_dir: Path | None = None, catalog: pd.DataFrame | None = None) -> pd.DataFrame:
    index = list_processed_records(processed_dir)
    rows = []
    for rid in index["record_id"].astype(str):
        _, _, labels = load_record(rid, processed_dir)
        labels = attach_stadium2(labels, catalog)
        codes = present_scp(labels)
        rows.append(
            {
                "record_id": rid,
                "is_norm": _is_norm(labels),
                "superclasses": ";".join(
                    sorted(
                        {
                            str(item.get("group") or "")
                            for item in (labels.get("diagnoses") or [])
                            if isinstance(item, dict) and item.get("group") in {"NORM", "MI", "STTC", "CD", "HYP"}
                        }
                    )
                ),
                "scp": ";".join(sorted(codes)),
                "stadium1": stadiums(labels)[0],
                "stadium2": stadiums(labels)[1],
                "stadium_bucket": stadium_bucket(labels),
                "qwave_mi": has_qwave_mi(labels),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _outcome(gt: bool, pred: bool) -> str:
    if gt and pred:
        return "tp"
    if (not gt) and pred:
        return "fp"
    if gt and not pred:
        return "fn"
    return "tn"


def score_families(
    *,
    record_id: str,
    labels: dict[str, Any],
    rules: dict[str, Any] | None,
    families: dict[str, tuple[str, ...]] | None = None,
    enabled: Sequence[str] | None = None,
    mapping: dict[str, tuple[str, ...]] | None = None,
    min_likelihood: float | None = None,
    acute_stadiums: Sequence[str] = ACUTE_STADIUMS,
) -> dict[str, Any]:
    table = families if families is not None else FAMILIES
    names = list(enabled) if enabled is not None else list(ENABLED_FAMILIES)
    diagnoses = graph_diagnoses(rules)
    row: dict[str, Any] = {
        "record_id": record_id,
        "scp": ";".join(sorted(present_scp(labels, min_likelihood))),
        "graph_diagnoses": "; ".join(diagnoses),
        "is_norm": _is_norm(labels),
        "stadium_bucket": stadium_bucket(labels, acute_stadiums),
        "qwave_mi": has_qwave_mi(labels, min_likelihood),
    }
    for name in names:
        if name not in table:
            continue
        gt = family_gt(
            labels,
            name,
            families=table,
            min_likelihood=min_likelihood,
            acute_stadiums=acute_stadiums,
        )
        pred = family_pred(rules, name, mapping=mapping, families=table)
        row[f"gt_{name}"] = gt
        row[f"pred_{name}"] = pred
        row[f"outcome_{name}"] = _outcome(gt, pred)

    gt_w = gt_walls(labels, min_likelihood)
    pred_w = pred_walls(rules)
    row["gt_walls"] = ",".join(sorted(gt_w))
    row["pred_walls"] = ",".join(sorted(pred_w))
    stemi_gt = bool(row.get("gt_STEMI_acute") or row.get("gt_MI_any"))
    stemi_pred = bool(row.get("pred_STEMI_acute") or row.get("pred_MI_any"))
    row["wall_n"] = int(stemi_gt and stemi_pred and bool(gt_w))
    row["wall_hit"] = int(stemi_gt and stemi_pred and bool(gt_w & pred_w))
    return row


def family_confusion(summary: pd.DataFrame, family: str) -> dict[str, float]:
    col = f"outcome_{family}"
    if col not in summary.columns:
        return {
            "family": family,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "tn": 0,
            "precision": float("nan"),
            "recall": float("nan"),
            "specificity": float("nan"),
            "f1": float("nan"),
        }
    counts = summary[col].value_counts()
    tp = int(counts.get("tp", 0))
    fp = int(counts.get("fp", 0))
    fn = int(counts.get("fn", 0))
    tn = int(counts.get("tn", 0))
    return {"family": family, **S.confusion_metrics([{"tp": tp, "fp": fp, "fn": fn, "tn": tn}])}


def wall_confusion(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for wall in WALL_LEADS:
        tp = fp = fn = tn = 0
        for _, rec in summary.iterrows():
            gt = wall in str(rec.get("gt_walls") or "").split(",") if rec.get("gt_walls") else False
            pred = wall in str(rec.get("pred_walls") or "").split(",") if rec.get("pred_walls") else False
            if gt and pred:
                tp += 1
            elif (not gt) and pred:
                fp += 1
            elif gt and not pred:
                fn += 1
            else:
                tn += 1
        rows.append({"wall": wall, **S.confusion_metrics([{"tp": tp, "fp": fp, "fn": fn, "tn": tn}])})
    return pd.DataFrame(rows)


def stadium_breakdown(summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty or "stadium_bucket" not in summary.columns:
        return pd.DataFrame()
    pred_col = "pred_STEMI_acute" if "pred_STEMI_acute" in summary.columns else None
    rows = []
    for bucket, grp in summary.groupby("stadium_bucket"):
        n = len(grp)
        fired = int(grp[pred_col].sum()) if pred_col else 0
        rows.append(
            {
                "stadium_bucket": bucket,
                "n": n,
                "qwave_mi": int(grp["qwave_mi"].sum()) if "qwave_mi" in grp.columns else 0,
                "graph_stemi_fire": fired,
            }
        )
    return pd.DataFrame(rows)


# Delineation results go through evaluation.delineation_cache (content-hash key).
# Notebooks call load_cached / save_cached.
