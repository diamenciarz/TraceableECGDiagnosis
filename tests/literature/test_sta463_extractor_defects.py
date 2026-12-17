"""STA-463 extractor defects (A2 citation/floats, A3 side boxes, A4/B1 order, B3 Figure 30).

Reads the committed generated packages; the one PDF-level check re-reads a single page.
"""

import json
import re
import sys

import pytest

from ecgpipeline.paths import LITERATURE_ROOT

A2 = "SBC_Chest_Pain_Emergency_Guideline_2025"
A3 = "ECG_Critical_Care_Do_Not_Miss_MI_2022"
A4 = "SBC_ECG_Reporting_Guidelines_2022"
B3 = "JCS_JHRS_Arrhythmia_Diagnosis_Guideline_2022"


def sections(source_id):
    path = LITERATURE_ROOT / source_id / "generated_documents" / "V1" / "book_documents.jsonl"
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    return {r["metadata"]["index"]: (r["metadata"]["title"], r["page_content"]) for r in rows}


def by_title(source_id, prefix):
    secs = sections(source_id)
    hits = [(i, t, c) for i, (t, c) in secs.items() if t == prefix]
    hits = hits or [(i, t, c) for i, (t, c) in secs.items() if t.startswith(prefix)]
    assert len(hits) == 1, (prefix, [h[1] for h in hits])
    return hits[0]


ALLOWLIST = LITERATURE_ROOT.parents[1] / "docs" / "specs" / "STA-463" / "trackAB-allowlist.json"


def test_a2_4314_percentile_is_pinned_as_source_wording():
    """Pin (Mike 2026-12-02): 4.3.1.4 is source wording, not an extraction defect.

    The PDF text layer has "percentil" + raised citation 114 and no "99" in this sentence;
    the 99th-percentile threshold is stated in 4.3.1.3, which is kept whole.
    """
    secs = sections(A2)
    title_48, body_48 = secs[48]
    assert title_48.startswith("4.3.1.4. ")
    # (a) rendered as written, citation tagged, no invented 99 in that sentence
    assert "percentil [114]" in body_48
    i = body_48.index("percentil [114]")
    lo = body_48.rfind(". ", 0, i)
    hi = body_48.find(".", i + len("percentil [114]"))
    sentence = body_48[lo + 1 : hi if hi != -1 else len(body_48)]
    assert "99" not in sentence, sentence
    # (b) 4.3.1.3 (47) carries the 99th percentile and is a whole keep
    title_47, body_47 = secs[47]
    assert title_47.startswith("4.3.1.3. ")
    assert "percentil 99 do kit utilizado" in body_47
    a2 = json.loads(ALLOWLIST.read_text(encoding="utf-8"))["sources"][f"{A2}/V1"]
    assert 47 in a2["core"]
    assert any(e["index"] == 47 for e in a2["partial_section_kept_whole"])
    # (c) the allow-list records 4.3.1.4 as source wording
    assert "4.3.1.4" in a2["source_wording"]


def test_superscript_run_is_tagged_in_the_pdf_text_layer():
    pdfplumber = pytest.importorskip("pdfplumber")
    sys.path.insert(0, str(LITERATURE_ROOT.parents[1] / "scripts"))
    import pdf_columns

    with pdfplumber.open(str(LITERATURE_ROOT / A2 / "original.pdf")) as doc:
        lines, _ = pdf_columns.page_lines(doc.pages[35])
    text = "\n".join(lines)
    assert "percentil [114]" in text and "percentil 114" not in text


def test_a2_floats_are_their_own_sections_and_figure_10_moves_to_4_2_3():
    t10 = by_title(A2, "Tabela 10 –")
    f4 = by_title(A2, "Figura 4 –")
    t11 = by_title(A2, "Tabela 11 –")
    assert t10[0] < by_title(A2, "4.1. ")[0] < f4[0] < t11[0] < by_title(A2, "4.1.1. ")[0]
    # not inside the (cut) management sections any more
    for prefix in ("4. ", "4.1. "):
        body = by_title(A2, prefix)[2]
        assert "ECG IAM com supra" not in body
        assert "Pacientes com quadro clínico suspeito e alterações diagnósticas" not in body
        assert "Se instabilidade hemodinâmica" not in body
    assert "ECG IAM com supra" in t10[2]
    fig10 = "Figura 10 – Fluxograma para diagnóstico de tromboembolismo pulmonar"
    assert fig10 in by_title(A2, "4.2.3. ")[2]
    assert fig10 not in by_title(A2, "4.2.4. ")[2]


@pytest.mark.parametrize("source_id", [A2, A4])
def test_running_header_diretrizes_is_stripped(source_id):
    md = (LITERATURE_ROOT / source_id / "generated_documents" / "V1" / "source.md").read_text(encoding="utf-8")
    assert not re.search(r"^Diretrizes?$", md, re.M)


def test_a3_side_boxes_do_not_interleave_with_cases():
    case2 = by_title(A3, "CASE 2")[2]
    assert "between 80 and 90 mm Hg" in " ".join(case2.split())
    assert "99% ostial stenosis of the left main coronary artery (LMCA)" in " ".join(case2.split())
    lo = by_title(A3, "LEARNING OBJECTIVES")[2]
    assert "recognize the ECG features" in lo and "mm Hg" not in lo and "LMCA" not in lo
    case4 = by_title(A3, "CASE 4")[2]
    assert "de Winter pattern" in case4 and "emergency room" not in case4 and "ER =" not in case4
    disc = by_title(A3, "DISCUSSION")[2]
    assert "emergency room" not in disc and "ECG =" not in disc
    abbr = by_title(A3, "ABBREVIATIONS AND ACRONYMS")[2]
    assert "ER = emergency room" in abbr and "LMCA = left main coronary" in abbr


def test_a4_14_1_order_and_14_1_2_has_its_body():
    i1, _, _ = by_title(A4, "14.1. ")
    i11, _, b11 = by_title(A4, "14.1.1. ")
    i12, _, b12 = by_title(A4, "14.1.2. ")
    assert i1 < i11 < i12
    assert len(b12) > 200 and "DCEI normofuncionante" in b12
    assert "Espícula – Corresponde" in b11 and "Inibição normal" in b11


def test_b3_figure_30_stays_out_of_ii_4_7():
    body = by_title(B3, "II.4.7 ")[2]
    assert "FIGURE 30" not in body and "Low voltage in limb leads" not in body
    assert "Table 35" in body or "TABLE 35" in body
    assert "FIGURE 30" in by_title(B3, "II.4.6.8")[2]


def test_a2_4_4_5_2_is_split_at_the_cmr_marker():
    marker = "A RM consiste em"
    secs = sections(A2)
    head_i, head_title, head = by_title(A2, "4.4.5.2. ")
    assert head_title.startswith("4.4.5.2.")
    assert marker not in head
    assert head.rstrip().endswith("[88]")  # body ends immediately before the marker
    tail_title, tail = secs[head_i + 1]
    assert tail_title == "Ressonância Magnética Cardiovascular no TINOCA / MINOCA (cauda de 4.4.5.2)"
    assert tail.lstrip().startswith(marker)
    assert by_title(A2, "4.4.5.3. ")[0] == head_i + 2
