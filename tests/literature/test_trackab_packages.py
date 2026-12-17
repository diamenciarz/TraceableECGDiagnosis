"""STA-463: the six Track A/B PDF packages exist, validate and have real sections."""

import json
import re

import pytest

from ecgpipeline.paths import LITERATURE_ROOT
from literature.packages import discover_packages
from literature.source_metadata import load_source_metadata

# source_id -> minimum number of heading sections
TRACK_AB = {
    "Updated_ECG_Classification_of_ACS_Nikus_2014": 10,
    "SBC_Chest_Pain_Emergency_Guideline_2025": 60,
    "ECG_Critical_Care_Do_Not_Miss_MI_2022": 8,
    "SBC_ECG_Reporting_Guidelines_2022": 200,
    "J_Wave_Syndromes_Expert_Consensus_2016": 20,
    "JCS_JHRS_Arrhythmia_Diagnosis_Guideline_2022": 150,
}
FILES = (
    "raw_source.docx", "page_objects.json", "source.md", "interface.py", "documents.jsonl",
    "book_documents.jsonl", "hierarchy.json", "section_index.txt", "book_section_index.txt",
)


def test_trackab_packages_are_discovered():
    names = {path.name for path in discover_packages(LITERATURE_ROOT)}
    assert set(TRACK_AB) <= names


@pytest.mark.parametrize("source_id,minimum", TRACK_AB.items())
def test_trackab_package_is_complete(source_id, minimum):
    pkg = LITERATURE_ROOT / source_id
    meta = load_source_metadata(pkg)
    assert meta is not None and meta.source_id == source_id
    assert (pkg / "original.pdf").is_file()
    vdir = pkg / "generated_documents" / "V1"
    for name in FILES:
        assert (vdir / name).is_file(), name
    assert not (pkg / "agents").exists() and not (vdir / "agents").exists()
    index = (vdir / "book_section_index.txt").read_text(encoding="utf-8").splitlines()
    assert len(index) >= minimum
    pages = re.findall(r"^===== PAGE (\d+) =====$", (vdir / "source.md").read_text(encoding="utf-8"), re.M)
    # markers repeat only around relocated floats / side boxes (STA-463 extractor fixes)
    firsts = list(dict.fromkeys(int(p) for p in pages))
    import pdfplumber

    with pdfplumber.open(str(pkg / "original.pdf")) as pdf:
        n_pdf_pages = len(pdf.pages)
    assert firsts == list(range(1, len(firsts) + 1)) and len(firsts) == n_pdf_pages
    rows = [json.loads(l) for l in (vdir / "book_documents.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["metadata"]["index"] for r in rows] == list(range(len(rows)))


@pytest.mark.parametrize("raw,expected", [
    ("I.4.2.3 WPW Syndrome and Ventricular Pre-E xcitation Syndrome",
     "I.4.2.3 WPW Syndrome and Ventricular Pre-Excitation Syndrome"),
    ("II.4.4 Early Repolarization Syndrome (ERS) and J-W ave Syndrome",
     "II.4.4 Early Repolarization Syndrome (ERS) and J-Wave Syndrome"),
    ("I.3.1 12- Lead ECG", "I.3.1 12-Lead ECG"),
    ("I.3.1.2 T- Wave Abnormalities", "I.3.1.2 T-Wave Abnormalities"),
    ("I.3.1.3 ST- T Changes", "I.3.1.3 ST-T Changes"),
    ("II.1.2.3 Diagnosis 6", "II.1.2.3 Diagnosis"),
    ("ST-T por Fármacos", "ST-T por Fármacos"),
    ("CASE 1", "CASE 1"),
    ("2.1 Myocardial infarction type 1", "2.1 Myocardial infarction type 1"),
    ("2.1", "2.1"),
    ("ST-ELEVATION- AND NON-ST ELEVATION", "ST-ELEVATION- AND NON-ST ELEVATION"),
])
def test_clean_heading_title(raw, expected):
    import sys
    sys.path.insert(0, str(LITERATURE_ROOT.parents[1] / "scripts"))
    from extract_pdf_package import clean_heading_title
    assert clean_heading_title(raw) == expected
