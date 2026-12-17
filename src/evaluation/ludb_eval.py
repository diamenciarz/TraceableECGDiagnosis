"""LUDB evaluation helpers: fiducial matching and graph-vs-report scoring.

Graph Visualizer functions are imported, not copied. Mapping is the dict
``DIAGNOSIS_TO_LUDB`` — every Diagnosis node from
``LangChain/data/runs/run_20260907_141406/Graph.graphml`` onto exact LUDB
report strings. Edit that dict (and ``FAMILIES`` / ``ENABLED_FAMILIES``)
when the graph or the labels change. There is no substring matcher.

An empty ``resulting_diagnoses`` list is a predicted normal ECG: every rule
has requirements, so if none fire the tracing is treated as normal.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from evaluation import common as C
from evaluation import staff_eval as S
from evaluation.delineation_cache import load_cached, save_cached

FIDUCIALS: tuple[str, ...] = (
    "P_onsets",
    "P_peaks",
    "P_offsets",
    "R_onsets",
    "R_peaks",
    "R_offsets",
    "T_onsets",
    "T_peaks",
    "T_offsets",
)

P_FIDUCIALS = ("P_onsets", "P_peaks", "P_offsets")

# CSE committee 2σ limits (ms), as used in LUDB papers.
CSE_TWO_SIGMA_MS: dict[str, float] = {
    "P_onsets": 10.2,
    "P_offsets": 12.7,
    "R_onsets": 6.5,
    "R_offsets": 11.6,
    "T_offsets": 30.6,
}

WALLS: tuple[str, ...] = (
    "anterior",
    "septal",
    "apical",
    "inferior",
    "posterior",
    "lateral",
)

WALL_LEADS: dict[str, tuple[str, ...]] = {
    "anterior": ("V1", "V2", "V3", "V4"),
    "septal": ("V1", "V2", "V3"),
    "apical": ("V3", "V4"),
    "inferior": ("II", "III", "aVF"),
    "posterior": ("V1", "V2", "V3"),
    "lateral": ("I", "aVL", "V5", "V6"),
}

STEMI_LUDB: tuple[str, ...] = (
    "STEMI: anterior wall",
    "STEMI: septal",
    "STEMI: apical",
    "STEMI: inferior wall",
    "STEMI: posterior wall",
    "STEMI: lateral wall",
)

NSTEMI_LUDB: tuple[str, ...] = (
    "Undefined ischemia/scar/supp.NSTEMI: anterior wall",
    "Undefined ischemia/scar/supp.NSTEMI: septal",
    "Undefined ischemia/scar/supp.NSTEMI: apical",
    "Undefined ischemia/scar/supp.NSTEMI: inferior wall",
    "Undefined ischemia/scar/supp.NSTEMI: posterior wall",
    "Undefined ischemia/scar/supp.NSTEMI: lateral wall",
)

LBBB_LUDB: tuple[str, ...] = ("Complete left bundle branch block",)
RBBB_LUDB: tuple[str, ...] = ("Complete right bundle branch block",)
AVB1_LUDB: tuple[str, ...] = ("I degree AV block",)
AVB3_LUDB: tuple[str, ...] = ("III degree AV-block",)
BRADY_LUDB: tuple[str, ...] = ("Sinus bradycardia",)
PACING_LUDB: tuple[str, ...] = (
    "UNIpolar ventricular pacing",
    "BIpolar ventricular pacing",
    "Biventricular pacing",
)

LUDB_STEMI_WALL: dict[str, str] = {
    "STEMI: anterior wall": "anterior",
    "STEMI: septal": "septal",
    "STEMI: apical": "apical",
    "STEMI: inferior wall": "inferior",
    "STEMI: posterior wall": "posterior",
    "STEMI: lateral wall": "lateral",
}

SINUS_RHYTHM: tuple[str, ...] = (
    "Sinus rhythm",
    "Sinus bradycardia",
    "Sinus arrhythmia",
    "Sinus tachycardia",
    "Irregular sinus rhythm",
)

PATHOLOGY_FIELDS: tuple[str, ...] = (
    "Ischemia",
    "Conduction abnormalities",
    "Extrasystolies",
    "Hypertrophies",
    "Cardiac pacing",
)


# ---------------------------------------------------------------------------
# Graph Diagnosis node id → exact LUDB report strings
# ---------------------------------------------------------------------------
# Comments are the node descriptions from run_20260907_141406.
# () means this node has no LUDB counterpart and is not scored.

DIAGNOSIS_TO_LUDB: dict[str, tuple[str, ...]] = {
    # ST-segment elevation myocardial infarction.
    "STEMI": STEMI_LUDB,
    # Non-ST-segment elevation myocardial infarction.
    "non_STEMI": NSTEMI_LUDB,
    # Left main coronary artery occlusion.
    "left_main_occlusion": ("STEMI: anterior wall", "STEMI: lateral wall", "STEMI: septal"),
    # Circumflex occlusion; posterior/lateral patterns.
    "CX_occlusion": ("STEMI: lateral wall", "STEMI: posterior wall"),
    # Large ischemic territory (ST deviation score).
    "large_ischemic_area": (),
    # Inferoposterior ST elevation MI.
    "inferoposterior_STEMI": ("STEMI: inferior wall", "STEMI: posterior wall"),
    # Right coronary artery occlusion.
    "RCA_occlusion": ("STEMI: inferior wall",),
    "proximal_RCA_occlusion": ("STEMI: inferior wall",),
    "distal_RCA_occlusion": ("STEMI: inferior wall",),
    # Right ventricular wall involvement. LUDB has no RV-infarct string.
    "RV_involvement": (),
    "posterior_wall_extension": ("STEMI: posterior wall",),
    "lateral_wall_extension": ("STEMI: lateral wall",),
    "posterior_MI_CX_branch": ("STEMI: posterior wall",),
    "isolated_RV_STEMI": (),
    "anterior_STEMI": ("STEMI: anterior wall", "STEMI: septal", "STEMI: apical"),
    "LAD_occlusion": ("STEMI: anterior wall", "STEMI: septal"),
    "proximal_LAD_pre_S1_D1": ("STEMI: anterior wall", "STEMI: septal"),
    "LAD_distal_S1_proximal_D1": ("STEMI: anterior wall", "STEMI: lateral wall"),
    "LAD_distal_D1_proximal_S1": ("STEMI: anterior wall", "STEMI: septal"),
    "distal_LAD_occlusion": ("STEMI: anterior wall", "STEMI: apical"),
    "grade_3_ischemia": (),
    "grade_2_ischemia": (),
    "grade_1_ischemia": (),
    "high_risk_STEMI": STEMI_LUDB,
    "sinus_bradycardia_in_MI": BRADY_LUDB,
    "SA_block_or_sinus_arrest": ("Sinoatrial blockade, undefined",),
    "AV_nodal_block_high_degree": AVB3_LUDB,
    "sub_AV_nodal_block": (),
    "acquired_RBBB_in_MI": RBBB_LUDB,
    "preexisting_RBBB": RBBB_LUDB,
    "LBBB_with_MI": LBBB_LUDB,
    "MI_with_LBBB": LBBB_LUDB,
    "paced_rhythm_with_ischemia": PACING_LUDB,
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
    "AV_nodal_conduction_delay_first_degree": AVB1_LUDB,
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
    "distal_LAD_occlusion": ("anterior", "apical"),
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

# Binary tasks: family name → GT LUDB strings. Predicted positive iff a fired
# diagnosis maps onto at least one of those strings (NORM is empty graph).
FAMILIES: dict[str, tuple[str, ...]] = {
    "STEMI": STEMI_LUDB,
    "NSTEMI_or_ischemia": NSTEMI_LUDB,
    "NORM": (),
    "LBBB": LBBB_LUDB,
    "RBBB": RBBB_LUDB,
    "AVB_1": AVB1_LUDB,
    "AVB_3": AVB3_LUDB,
    "sinus_bradycardia": BRADY_LUDB,
    "ventricular_pacing": PACING_LUDB,
}

ENABLED_FAMILIES: list[str] = [
    "STEMI",
    "NORM",
    "LBBB",
    "RBBB",
    "AVB_1",
    "AVB_3",
    "sinus_bradycardia",
    "ventricular_pacing",
]


# ---------------------------------------------------------------------------
# LUDB report
# ---------------------------------------------------------------------------


def flatten_diagnoses(
    labels: dict[str, Any],
    fields: Sequence[str] | None = None,
) -> list[str]:
    dx = labels.get("diagnoses") or {}
    out: list[str] = []
    if isinstance(dx, list):
        wanted = set(fields) if fields is not None else None
        for item in dx:
            if isinstance(item, dict):
                group = item.get("group")
                if wanted is not None and group not in wanted:
                    continue
                label = item.get("label")
                if label:
                    out.append(str(label))
            elif item:
                out.append(str(item))
        return out
    keys = list(fields) if fields is not None else list(dx.keys())
    for key in keys:
        for item in dx.get(key) or []:
            if item:
                out.append(str(item))
    return out


def graph_diagnoses(rules: dict[str, Any] | None) -> list[str]:
    return [str(d) for d in ((rules or {}).get("resulting_diagnoses") or []) if d]


def mapped_ludb(diagnoses: Sequence[str], mapping: dict[str, tuple[str, ...]] | None = None) -> set[str]:
    table = mapping if mapping is not None else DIAGNOSIS_TO_LUDB
    out: set[str] = set()
    for name in diagnoses:
        out.update(table.get(str(name), ()))
    return out


def ludb_is_normal(labels: dict[str, Any]) -> bool:
    """GT-normal for this graph: sinus rhythm only, no ischemia / conduction / extrasystoles / hypertrophy / pacing."""
    if flatten_diagnoses(labels, PATHOLOGY_FIELDS):
        return False
    rhythm = flatten_diagnoses(labels, ("Rhythm",))
    return (not rhythm) or all(item in SINUS_RHYTHM for item in rhythm)


def family_gt(
    labels: dict[str, Any],
    family: str,
    *,
    families: dict[str, tuple[str, ...]] | None = None,
) -> bool:
    if family == "NORM":
        return ludb_is_normal(labels)
    table = families if families is not None else FAMILIES
    present = set(flatten_diagnoses(labels))
    return bool(present & set(table.get(family, ())))


def family_pred(
    rules: dict[str, Any] | None,
    family: str,
    *,
    mapping: dict[str, tuple[str, ...]] | None = None,
    families: dict[str, tuple[str, ...]] | None = None,
) -> bool:
    diagnoses = graph_diagnoses(rules)
    if family == "NORM":
        return not diagnoses
    table = families if families is not None else FAMILIES
    return bool(mapped_ludb(diagnoses, mapping) & set(table.get(family, ())))


def stemi_walls(labels: dict[str, Any]) -> set[str]:
    """Walls named on exact ``STEMI: …`` ischemia lines."""
    hits: set[str] = set()
    for text in flatten_diagnoses(labels, ("Ischemia",)):
        wall = LUDB_STEMI_WALL.get(text)
        if wall:
            hits.add(wall)
    return hits


def pred_walls(rules: dict[str, Any] | None) -> set[str]:
    hits: set[str] = set()
    for name in graph_diagnoses(rules):
        hits.update(DIAGNOSIS_TO_WALLS.get(name, ()))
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
    """One row per Diagnosis node: mapped LUDB strings, visible in the notebook."""
    table = mapping if mapping is not None else DIAGNOSIS_TO_LUDB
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
                "mapped_ludb": ", ".join(labels) or "(none)",
                "walls": ", ".join(DIAGNOSIS_TO_WALLS.get(node, ())) or "",
                "families": ", ".join(families) or "",
                "description": descriptions.get(node, ""),
            }
        )
    return pd.DataFrame(rows)


def unmapped_graph_nodes(graph, mapping: dict[str, tuple[str, ...]] | None = None) -> list[str]:
    table = mapping if mapping is not None else DIAGNOSIS_TO_LUDB
    missing = []
    for node, attrs in graph.nodes(data=True):
        if attrs.get("type") == "Diagnosis" and str(node) not in table:
            missing.append(str(node))
    return sorted(missing)


# ---------------------------------------------------------------------------
# Load processed LUDB
# ---------------------------------------------------------------------------


def list_processed_records(processed_dir: Path | None = None) -> pd.DataFrame:
    proc = Path(processed_dir) if processed_dir is not None else C.PROCESSED_ROOT / "ludb"
    index = C.load_index(proc)
    if index.empty:
        ids = C.processed_record_ids(proc)
        index = pd.DataFrame({"record_id": ids})
    return index


def load_record(record_id: str, processed_dir: Path | None = None):
    proc = Path(processed_dir) if processed_dir is not None else C.PROCESSED_ROOT / "ludb"
    return C.load_processed_record(proc, record_id)


# ---------------------------------------------------------------------------
# Delineator: one-to-one matching within a tolerance window
# ---------------------------------------------------------------------------


def pred_fiducials_from_ir(ir) -> dict[str, dict[str, list[int]]]:
    """Lead → fiducial → sample indexes from a ``DelineationIR``."""
    out: dict[str, dict[str, list[int]]] = {lead: {k: [] for k in FIDUCIALS} for lead in ir.lead_names}
    for beat in ir.beats:
        for lead, feats in (beat.leads or {}).items():
            bucket = out.setdefault(lead, {k: [] for k in FIDUCIALS})
            for key in FIDUCIALS:
                value = feats.get(key) if feats else None
                if value is None:
                    continue
                try:
                    bucket[key].append(int(value))
                except (TypeError, ValueError):
                    continue
    for lead in out:
        for key in FIDUCIALS:
            out[lead][key] = sorted(set(out[lead][key]))
    return out


def _as_int_samples(values: Any) -> list[int]:
    if not values:
        return []
    out: list[int] = []
    for item in values:
        if item is None:
            continue
        try:
            number = int(item)
        except (TypeError, ValueError):
            continue
        if number >= 0:
            out.append(number)
    return sorted(out)


def match_points(
    gt: Sequence[int],
    pred: Sequence[int],
    *,
    tol_samples: int,
    n_samples: int,
    edge_samples: int,
) -> dict[str, Any]:
    """Greedy nearest-neighbor, one-to-one, within ``tol_samples``.

    Unmatched predictions inside the unannotated first/last ``edge_samples``
    are ignored (not FP).
    """
    gt_pts = _as_int_samples(gt)
    pred_pts = _as_int_samples(pred)
    used: set[int] = set()
    errors: list[int] = []
    for g in gt_pts:
        best_i = None
        best_d = None
        for i, p in enumerate(pred_pts):
            if i in used:
                continue
            delta = abs(p - g)
            if delta <= tol_samples and (best_d is None or delta < best_d):
                best_i = i
                best_d = delta
        if best_i is None:
            continue
        used.add(best_i)
        errors.append(pred_pts[best_i] - g)
    tp = len(errors)
    fn = len(gt_pts) - tp
    fp = 0
    for i, p in enumerate(pred_pts):
        if i in used:
            continue
        if p < edge_samples or p >= n_samples - edge_samples:
            continue
        fp += 1
    return {"tp": tp, "fp": fp, "fn": fn, "errors_samples": errors}


def score_fiducials(
    *,
    record_id: str,
    labels: dict[str, Any],
    ir,
    tolerance_ms: float = 150.0,
    edge_s: float = 1.0,
) -> pd.DataFrame:
    """One row per (lead, fiducial) for this recording."""
    fs = int(labels.get("fs") or ir.fs)
    n_samples = int(labels.get("n_samples") or ir.signal_length)
    tol = max(1, int(round(float(tolerance_ms) * fs / 1000.0)))
    edge = max(0, int(round(float(edge_s) * fs)))
    gt_all = labels.get("delineation") or {}
    pred_all = pred_fiducials_from_ir(ir)
    leads = list(labels.get("channels") or ir.lead_names)
    rows = []
    for lead in leads:
        gt_lead = gt_all.get(lead) or {}
        pred_lead = pred_all.get(lead) or {}
        skip_p = not any(gt_lead.get(key) for key in P_FIDUCIALS)
        for key in FIDUCIALS:
            if skip_p and key in P_FIDUCIALS:
                continue
            matched = match_points(
                gt_lead.get(key) or [],
                pred_lead.get(key) or [],
                tol_samples=tol,
                n_samples=n_samples,
                edge_samples=edge,
            )
            errors_ms = [e * 1000.0 / fs for e in matched["errors_samples"]]
            rows.append(
                {
                    "record_id": record_id,
                    "lead": lead,
                    "fiducial": key,
                    "tp": matched["tp"],
                    "fp": matched["fp"],
                    "fn": matched["fn"],
                    "n_gt": matched["tp"] + matched["fn"],
                    "n_pred": matched["tp"] + matched["fp"],
                    "errors_ms": errors_ms,
                }
            )
    return pd.DataFrame(rows)


def summarize_fiducials(rows: pd.DataFrame) -> pd.DataFrame:
    """Se / PPV / F1 / mean±std error (ms), plus CSE 2σ flag when defined."""
    if rows.empty:
        return pd.DataFrame()
    summaries = []
    for fiducial, grp in rows.groupby("fiducial"):
        tp = int(grp["tp"].sum())
        fp = int(grp["fp"].sum())
        fn = int(grp["fn"].sum())
        errors: list[float] = []
        for chunk in grp["errors_ms"]:
            errors.extend(chunk)
        se = tp / (tp + fn) if (tp + fn) else float("nan")
        ppv = tp / (tp + fp) if (tp + fp) else float("nan")
        f1 = 2 * se * ppv / (se + ppv) if (se == se and ppv == ppv and (se + ppv)) else float("nan")
        mean = float(np.mean(errors)) if errors else float("nan")
        std = float(np.std(errors, ddof=1)) if len(errors) > 1 else (0.0 if errors else float("nan"))
        cse = CSE_TWO_SIGMA_MS.get(str(fiducial))
        summaries.append(
            {
                "fiducial": fiducial,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "sensitivity": se,
                "ppv": ppv,
                "f1": f1,
                "error_mean_ms": mean,
                "error_std_ms": std,
                "cse_2sigma_ms": cse,
                "within_cse": (std <= cse) if (cse is not None and std == std) else None,
            }
        )
    return pd.DataFrame(summaries)


def fiducial_lead_table(rows: pd.DataFrame, metric: str = "sensitivity") -> pd.DataFrame:
    if rows.empty:
        return pd.DataFrame()
    pieces = []
    for (lead, fiducial), grp in rows.groupby(["lead", "fiducial"]):
        tp = int(grp["tp"].sum())
        fp = int(grp["fp"].sum())
        fn = int(grp["fn"].sum())
        se = tp / (tp + fn) if (tp + fn) else float("nan")
        ppv = tp / (tp + fp) if (tp + fp) else float("nan")
        f1 = 2 * se * ppv / (se + ppv) if (se == se and ppv == ppv and (se + ppv)) else float("nan")
        pieces.append({"lead": lead, "fiducial": fiducial, "sensitivity": se, "ppv": ppv, "f1": f1})
    table = pd.DataFrame(pieces)
    return table.pivot(index="fiducial", columns="lead", values=metric)


# ---------------------------------------------------------------------------
# Graph: record-level families + walls
# ---------------------------------------------------------------------------


def score_families(
    *,
    record_id: str,
    labels: dict[str, Any],
    rules: dict[str, Any] | None,
    families: dict[str, tuple[str, ...]] | None = None,
    enabled: Sequence[str] | None = None,
    mapping: dict[str, tuple[str, ...]] | None = None,
    walls: Any = None,
) -> dict[str, Any]:
    table = families if families is not None else FAMILIES
    names = list(enabled) if enabled is not None else list(ENABLED_FAMILIES)
    row: dict[str, Any] = {"record_id": record_id}
    diagnoses = flatten_diagnoses(labels)
    row["ludb_diagnoses"] = "; ".join(diagnoses)
    graph_dx = graph_diagnoses(rules)
    row["graph_diagnoses"] = "; ".join(graph_dx)
    for name in names:
        if name not in table:
            continue
        gt = family_gt(labels, name, families=table)
        pred = family_pred(rules, name, mapping=mapping, families=table)
        row[f"gt_{name}"] = gt
        row[f"pred_{name}"] = pred
        if gt and pred:
            outcome = "tp"
        elif (not gt) and pred:
            outcome = "fp"
        elif gt and not pred:
            outcome = "fn"
        else:
            outcome = "tn"
        row[f"outcome_{name}"] = outcome

    gt_w = stemi_walls(labels)
    pred_w = pred_walls(rules)
    row["gt_walls"] = ",".join(sorted(gt_w))
    row["pred_walls"] = ",".join(sorted(pred_w))
    stemi_gt = bool(row.get("gt_STEMI"))
    stemi_pred = bool(row.get("pred_STEMI"))
    row["wall_n"] = int(stemi_gt and stemi_pred and bool(gt_w))
    row["wall_hit"] = int(stemi_gt and stemi_pred and bool(gt_w & pred_w))
    return row


def family_confusion(summary: pd.DataFrame, family: str) -> dict[str, float]:
    col = f"outcome_{family}"
    if col not in summary.columns:
        return {"family": family, "tp": 0, "fp": 0, "fn": 0, "tn": 0, "precision": float("nan"), "recall": float("nan"), "specificity": float("nan"), "f1": float("nan")}
    counts = summary[col].value_counts()
    tp = int(counts.get("tp", 0))
    fp = int(counts.get("fp", 0))
    fn = int(counts.get("fn", 0))
    tn = int(counts.get("tn", 0))
    return {"family": family, **S.confusion_metrics([{"tp": tp, "fp": fp, "fn": fn, "tn": tn}])}


def wall_confusion(summary: pd.DataFrame, walls: Any = None) -> pd.DataFrame:
    """Per-wall presence from ``gt_walls`` / ``pred_walls``."""
    names = list(walls) if walls is not None else list(WALLS)
    rows = []
    for wall in names:
        wall_name = wall if isinstance(wall, str) else str(wall)
        tp = fp = fn = tn = 0
        for _, rec in summary.iterrows():
            gt = wall_name in str(rec.get("gt_walls") or "").split(",") if rec.get("gt_walls") else False
            pred = wall_name in str(rec.get("pred_walls") or "").split(",") if rec.get("pred_walls") else False
            if gt and pred:
                tp += 1
            elif (not gt) and pred:
                fp += 1
            elif gt and not pred:
                fn += 1
            else:
                tn += 1
        rows.append({"wall": wall_name, **S.confusion_metrics([{"tp": tp, "fp": fp, "fn": fn, "tn": tn}])})
    return pd.DataFrame(rows)


# Delineation results go through evaluation.delineation_cache (content-hash key).
# Notebooks call load_cached / save_cached.


# ---------------------------------------------------------------------------
# Overlay plot: GT vs predicted marks on one lead
# ---------------------------------------------------------------------------


def plot_fiducial_overlay(
    signal_12ch,
    fs: int,
    channels: Sequence[str],
    gt: dict[str, list[int]],
    pred: dict[str, list[int]],
    *,
    lead: str = "II",
    title: str = "LUDB GT vs detector",
):
    import plotly.graph_objects as go

    if lead not in channels:
        lead = channels[1] if len(channels) > 1 else channels[0]
    idx = list(channels).index(lead)
    y = np.asarray(signal_12ch[idx], dtype=float)
    t = np.arange(len(y)) / float(fs)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=y, mode="lines", line=dict(color="#444", width=1), name=str(lead)))
    colors = {
        "P_peaks": "#2ca02c",
        "R_peaks": "#d62728",
        "T_peaks": "#1f77b4",
        "P_onsets": "#98df8a",
        "P_offsets": "#98df8a",
        "R_onsets": "#ff9896",
        "R_offsets": "#ff9896",
        "T_onsets": "#aec7e8",
        "T_offsets": "#aec7e8",
    }
    for key in FIDUCIALS:
        color = colors.get(key, "#333")
        for samples, symbol, name in (
            (gt.get(key) or [], "x", f"GT {key}"),
            (pred.get(key) or [], "circle-open", f"pred {key}"),
        ):
            pts = [int(s) for s in samples if 0 <= int(s) < len(y)]
            if not pts:
                continue
            fig.add_trace(
                go.Scatter(
                    x=[p / float(fs) for p in pts],
                    y=[float(y[p]) for p in pts],
                    mode="markers",
                    marker=dict(color=color, size=8, symbol=symbol),
                    name=name,
                )
            )
    fig.update_layout(
        title=title,
        xaxis_title="Time (s)",
        yaxis_title="mV",
        height=480,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=1, xanchor="right"),
    )
    return fig
