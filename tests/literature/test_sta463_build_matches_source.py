"""STA-463: the extractor reproduces each committed ``source.md`` byte-for-byte.

The defect tests read only committed generated data, so emptying ``FLOATS`` / ``BOXES`` /
``SPLITS`` / ``DROP`` in ``scripts/extract_pdf_package.py`` would not fail them. This test
re-runs ``build_source_md`` on ``original.pdf`` (same inputs as ``extract_pdf_package.main``:
title from ``pdf_package_metadata.json``) and compares with the committed ``source.md``.
"""

import difflib
import json
import sys

import pytest

from ecgpipeline.paths import LITERATURE_ROOT

pytest.importorskip("pdfplumber")
sys.path.insert(0, str(LITERATURE_ROOT.parents[1] / "scripts"))
import extract_pdf_package as epp  # noqa: E402

PACKAGES = [
    "Updated_ECG_Classification_of_ACS_Nikus_2014",
    "SBC_Chest_Pain_Emergency_Guideline_2025",
    "ECG_Critical_Care_Do_Not_Miss_MI_2022",
    "SBC_ECG_Reporting_Guidelines_2022",
    "J_Wave_Syndromes_Expert_Consensus_2016",
    "JCS_JHRS_Arrhythmia_Diagnosis_Guideline_2022",
]


@pytest.mark.parametrize("source_id", PACKAGES)
def test_build_source_md_equals_committed_source_md(source_id):
    pkg = LITERATURE_ROOT / source_id
    title = json.loads(epp.METADATA_PATH.read_text(encoding="utf-8"))[source_id]["title"]
    built = epp.build_source_md(pkg / "original.pdf", source_id, title)[0]
    committed = (pkg / "generated_documents" / "V1" / "source.md").read_bytes().decode("utf-8")
    if built != committed:
        diff = list(difflib.unified_diff(
            committed.splitlines(), built.splitlines(),
            "committed source.md", "build_source_md()", lineterm="", n=0))
        pytest.fail(f"{source_id}: built != committed; first diff lines:\n" + "\n".join(diff[:20]))
