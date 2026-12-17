"""STA-288: pack and case store bytes do not depend on PYTHONHASHSEED."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from graph_building.GraphBuilder import GraphBuilder
from reasoning.case_builder import build_case_store
from reasoning.case_reads import attach_case_reads
from reasoning.pack import build_case_pack
from symptom_detection.AnomalyDetector import AnomalyDetector
from tests.graph_building.span_factory import quotes

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
S = "ECG_Emergency_Decision_Making/V1/8"


def _fixture_payload() -> dict:
    """Qualifier graph with several roots, plus a rule whose symptom has two components."""
    gb = GraphBuilder()
    gb.define_diagnosis_node("dx_alpha", "alpha", [S], quote=quotes(gb, {S: "alpha"}))
    gb.define_diagnosis_node("dx_beta", "beta", [S], quote=quotes(gb, {S: "beta"}))
    gb.define_patient_node("age", "number", "age", [S], quote=quotes(gb, {S: "age"}), subject_key="age")
    gb.define_patient_node("sex", "string", "sex", [S], quote=quotes(gb, {S: "sex"}), subject_key="sex")
    gb.define_patient_node(
        "male_40_or_older",
        "bool",
        "male 40+",
        [S],
        quote=quotes(gb, {S: "male 40"}),
        formula="sex == 'M' and age >= 40",
    )
    gb.define_rule_node(
        "v2_v3_elevation_threshold",
        "male_40_or_older",
        "threshold",
        [S],
        quote=quotes(gb, {S: "threshold"}),
        diagnosis="dx_alpha",
    )
    gb.define_qualifier_node(
        "q_zeta",
        "zeta text",
        [S],
        "always",
        quote=quotes(gb, {S: "zeta"}),
        description="zeta",
    )
    gb.define_qualifier_node(
        "q_eta",
        "eta text",
        [S],
        "always",
        quote=quotes(gb, {S: "eta"}),
        description="eta",
    )
    gb.define_qualifier_node(
        "q_theta",
        "theta text",
        [S],
        "always",
        quote=quotes(gb, {S: "theta"}),
        description="theta",
    )
    gb.link_qualifier("q_zeta", "dx_alpha", [S])
    gb.link_qualifier("q_eta", "dx_alpha", [S])
    gb.link_qualifier("q_theta", "dx_beta", [S])

    detector = AnomalyDetector(gb.G)
    ir = type("IR", (), {"beats": []})()
    result = detector.evaluate_rules(
        {"II": np.zeros(10)},
        fs=500,
        delineations=ir,  # type: ignore[arg-type]
        include_trace=True,
        subject={"age": 55, "sex": "M"},
    )
    visualization = result["trace"]["rules"]
    labels = {"patient_values": {"age": 55, "sex": "M"}}
    pack = build_case_pack(gb.G, visualization=visualization, labels=labels)
    case = attach_case_reads(
        build_case_store(gb.G, visualization=visualization, labels=labels),
        gb.G,
        visualization=visualization,
        labels=labels,
    )
    return {"pack": pack, "case": case}


def test_pack_and_case_store_match_across_pythonhashseed(tmp_path: Path) -> None:
    dumps: list[bytes] = []
    pythonpath = os.pathsep.join([str(SRC), str(REPO)])
    for seed in ("0", "12345"):
        out = tmp_path / f"seed_{seed}.json"
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = seed
        env["PYTHONPATH"] = pythonpath
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), str(out)],
            check=True,
            env=env,
            cwd=str(REPO),
        )
        dumps.append(out.read_bytes())
    assert dumps[0] == dumps[1]


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(
        json.dumps(_fixture_payload(), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
