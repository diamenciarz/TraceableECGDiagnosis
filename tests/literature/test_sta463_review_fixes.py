"""STA-463 review fixes (Mike, PR 371): header leaks, symbol glyphs, B3 citation markers.

Every test reads the committed ``generated_documents/V1`` of a Track A/B package and the kept
section ids of ``docs/specs/STA-463/trackAB-allowlist.json``; none runs the extractor.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import pytest

from ecgpipeline.paths import LITERATURE_ROOT

ALLOWLIST = Path(__file__).resolve().parents[2] / "docs/specs/STA-463/trackAB-allowlist.json"

A1 = "Updated_ECG_Classification_of_ACS_Nikus_2014"
A3 = "ECG_Critical_Care_Do_Not_Miss_MI_2022"
B2 = "J_Wave_Syndromes_Expert_Consensus_2016"
B3 = "JCS_JHRS_Arrhythmia_Diagnosis_Guideline_2022"


def _vdir(source_id: str) -> Path:
    return LITERATURE_ROOT / source_id / "generated_documents" / "V1"


@lru_cache(maxsize=None)
def _source_lines(source_id: str) -> tuple[str, ...]:
    return tuple((_vdir(source_id) / "source.md").read_text(encoding="utf-8").splitlines())


@lru_cache(maxsize=None)
def _sections(source_id: str) -> dict[int, str]:
    rows = [json.loads(l) for l in (_vdir(source_id) / "book_documents.jsonl").read_text(encoding="utf-8").splitlines()]
    return {r["metadata"]["index"]: r["page_content"] for r in rows}


@lru_cache(maxsize=None)
def _kept(source_id: str) -> tuple[int, ...]:
    allow = json.loads(ALLOWLIST.read_text(encoding="utf-8"))["final_allow_list"]
    return tuple(allow[f"{source_id}/V1"])


def _kept_lines(source_id: str) -> list[tuple[int, str]]:
    return [(i, l) for i in _kept(source_id) for l in _sections(source_id)[i].splitlines()]


def _leaks(source_id: str, patterns: list[str]) -> list[str]:
    rx = [re.compile(p) for p in patterns]
    hits = [f"source.md:{n}: {l}" for n, l in enumerate(_source_lines(source_id), 1)
            if any(r.search(l.strip()) for r in rx)]
    hits += [f"id {i}: {l}" for i, l in _kept_lines(source_id) if any(r.search(l.strip()) for r in rx)]
    return hits


# ---- 1. running headers (whitespace-tolerant) --------------------------------------------------

HEADER_LEAKS = {
    # B2: "C. Antzelevitch et al. / Journal of Arrhythmia 32 (2016) 315 – 339" with page numbers
    B2: [r"Antzelevitch\s+et\s+al", r"Journal\s+of\s+Arrhythmia\s+32\s*\(\s*2016\s*\)\s*315"],
    # B3: "TAKASE et al ." / "TAKASE . | 695" / "656 | TAKASE ." and the wrapped "et al" line
    B3: [r"^(\d+\s*\|\s*)?TAKASE(\s+et)?(\s+al)?\s*\.?(\s*\|\s*\d+)?$", r"^et\s+al$"],
    # A1: "230 Current Cardiology Reviews, 2014 , Vol. 10, No. 3", "Send Orders for Reprints ..."
    A1: [r"Current\s+Cardiology\s+Reviews\s*,\s*2014\s*,\s*Vol", r"Send\s+Orders", r"^Nikus\s+et\s+al\s*\.?$"],
    # A3: "1302 Chyu and Shah JACC: CASE REPORTS, VOL. 4, NO. 19, 2022" / "STEMI Equivalent ECGs OCTOBER 5 , 2022:1297 – 13 05"
    A3: [r"JACC\s*:\s*CASE\s+REPORTS\s*,\s*VOL", r"OCTOBER\s*5\s*,\s*2\s*0\s*2\s*2\s*:", r"Chyu\s+and\s+Shah",
         r"^STEMI\s+Equivalent\s+ECGs"],
}


@pytest.mark.parametrize("source_id", HEADER_LEAKS)
def test_no_running_header_in_source_or_kept_sections(source_id):
    hits = _leaks(source_id, HEADER_LEAKS[source_id])
    assert not hits, f"{len(hits)} running-header lines left, e.g. {hits[:5]}"


# ---- 2. symbol glyphs --------------------------------------------------------------------------

def _source_text(source_id: str) -> str:
    return "\n".join(_source_lines(source_id))


def test_b2_has_no_undecoded_cid_and_kept_ids_carry_the_real_operators():
    assert "(cid:" not in _source_text(B2)
    for i in _kept(B2):
        assert "(cid:" not in _sections(B2)[i], i
    kept = "\n".join(_sections(B2)[i] for i in _kept(B2))
    # page 3 / 15: Els-ent5 'Z' is rendered as >= ("J-point elevation >= 0.1 mV")
    assert re.search(r"J-point elevation\s*≥\s*0\.1\s*mV", kept)
    # page 2: "... elevation >= 2 mm in >= 1 right precordial lead"
    assert re.search(r"≥\s*2\s*mm\s*\(0\.2\s*mV\)\s*in\s*≥\s*1", kept)


def test_b2_symbol_letters_are_not_left_behind():
    text = _source_text(B2)
    assert not re.search(r"\bZ\s*0\.[12]\s*mV", text)  # was ">= 0.1 mV" / ">= 0.2 mV"
    assert not re.search(r"\bZ\s*[12]\s*(mm|contiguous|lead)", text)
    assert "¼" not in text  # was "="
    assert not re.search(r"\bP\s*o\s*\.00?\d", text)  # was "P < .001"
    assert re.search(r"P\s*<\s*\.001", text)


def test_b2_lead_ranges_keep_their_subscripts_and_symbols_are_decoded():
    text = _source_text(B2)
    # MacMthSyN (cid:1) is a minus; between V-lead tokens the decoder emits an en dash (U+2013).
    # These three phrases used a minus at 1b4abe8b (source.md 169/601/1308); some other V1–V3
    # already had a text-layer en dash, so a bare "leads V1–V3" search would not fail-before.
    assert not re.search(r"V1\s*\u2212\s*V3", text)
    assert re.search(r"right precordial leads V1\s*–\s*V3", text)
    assert re.search(r"excluding leads V1\s*–\s*V3", text)
    assert re.search(r"J waves in V1\s*–\s*V3", text)
    assert "≈ 35%" in text or "≈35%" in text  # page 12 (Els-ent7 'E' draws the approx. sign)
    assert re.search(r"majority \(\s*~\s*63%\)", text)  # page 12 (cid:4) draws a tilde
    assert "• Atypical right bundle branch block" in text  # page 4 table bullets (cid:3)


def test_b2_body_font_operators_are_decoded_in_kept_sections():
    """B2 body font (AdvOT863180fb) writes < / > as ``o`` / ``4`` at a word boundary before a number.

    Kept ids 3/4/8 at 1b4abe8b still had ``o45 years``, ``o1 mm``, ``o30 years``, ``4130%``,
    ``o120 ms``, ``o200 ms``. The AdvEls-ent4 / AdvPi1 glyphs of the same operators render as
    < / > at 600 dpi; these leftovers have the same metrics as letter o / digit 4, so the
    decoder uses font + neighbour context (not a text replace). ``age 45 years`` stays a number.
    """
    text = _source_text(B2)
    kept = "\n".join(_sections(B2)[i] for i in (3, 4, 8))
    assert "o45 years" not in kept
    assert "o30 years" not in kept
    assert "o1 mm" not in kept and "o1mm" not in kept.replace(" ", "")
    assert "o120 ms" not in kept
    assert "4130%" not in text
    assert re.search(r"<\s*45\s*years", kept)
    assert re.search(r"<\s*30\s*years", kept)
    assert re.search(r"<\s*1\s*mm", kept)
    assert re.search(r"<\s*120\s*ms", kept)
    assert re.search(r">\s*130\s*%", text)
    # line 1392 at 1b4abe8b sits in a later (cut) section
    assert "o200 ms" not in text
    assert re.search(r"<\s*200\s*ms", text)
    # do not treat the start of 45 as a greater-than
    assert re.search(r"age\s+45\s+years", text)
    assert not re.search(r"age\s*>\s*5\s*years", text)


def test_b2_cut_table_glued_operators_are_decoded():
    """p.13–14 cut tables at 1a572606: ``490 ms in lead V2`` and ``o.0001`` / ``o.002`` / ``o.001``.

    The text layer glues ``90msinlead``, so a word boundary after ``ms`` missed the ``4``→``>``;
    a decimal after ``o`` missed the P-values. These lines sit in cut ids, but the QRS figure
    at former source.md:1399 is the wrong number until decoded (``>90 ms``).
    """
    text = _source_text(B2)
    assert "490 ms in lead V2" not in text
    assert re.search(r">\s*90\s*ms in lead V2", text)
    assert "o.0001" not in text
    assert "o.002" not in text
    assert "o.001" not in text
    assert "<.0001" in text
    assert "<.002" in text
    assert "<.001" in text


def test_a3_ratio_sign_is_decoded_as_minus_as_the_page_shows():
    # Pages 1 and 6 render "ST/S ratio of -0.33" (a MINUS sign, not <= / >=); font AdvP4C4E74 code (cid:1).
    assert "(cid:" not in _source_text(A3)
    body = _sections(A3)[11]
    assert re.search(r"ratio\s+of\s*−\s*0\.33", body)


def test_a3_modified_sgarbossa_thresholds_are_decoded():
    # page 8 box (font AdvOT8817665d): '$' draws >= and '#' draws <=
    text = _source_text(A3)
    assert not re.search(r"STE\s*\$", text) and not re.search(r"STD\s*\$", text)
    assert re.search(r"STE\s*≥\s*1\s*mm", text)
    assert re.search(r"S-wave\s*≤\s*6\s*mm", text)
    assert "¼" not in text


# ---- 3. B3 citation superscripts ---------------------------------------------------------------

def _b3_section_with(fragment: str) -> tuple[int, str]:
    for i, body in _sections(B3).items():
        if fragment in body:
            return i, body
    raise AssertionError(f"{fragment!r} not found in any B3 section")


def test_b3_figure_number_and_citation_are_separate():
    # page 29: "... shown in Figure 9" + superscript citation 372 (set at 5.6 pt on an 8 pt body)
    text = _source_text(B3)
    assert "Figure 9372" not in text
    assert "pathological. 373" not in text
    assert re.search(r"Figure 9\s*\[372\]", text)
    assert re.search(r"pathological\.\s*\[373\]", text)
    body = _sections(B3)[111]
    assert "Figure 9372" not in body and "pathological. 373" not in body
    assert re.search(r"Figure 9\s*\[372\]", body) and re.search(r"pathological\.\s*\[373\]", body)
