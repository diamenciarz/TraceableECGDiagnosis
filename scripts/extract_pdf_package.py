#!/usr/bin/env python3
"""Free, deterministic PDF -> literature package extraction (STA-463).

No LLM, vision, OpenRouter or ``sources extract`` calls. Steps per package:

1. validate ``source.json`` (written from ``pdf_package_metadata.json`` if absent),
2. ``write_raw_from_original``  -> raw_source.docx + page_objects.json (plain pdfplumber dump),
3. column-aware pdfplumber re-extraction (``pdf_columns.page_lines``), running
   headers dropped, real section headings promoted to ATX by per-source rules
   -> source.md (``===== PAGE n =====`` markers kept, body text verbatim),
4. ``write_markdown_interface_py`` + ``build_version``.

Usage (repo root)::

    PYTHONPATH=src python scripts/extract_pdf_package.py \\
        --pdf data/literature/<id>/original.pdf --package data/literature/<id>
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from pdf_columns import page_lines  # noqa: E402

METADATA_PATH = HERE / "pdf_package_metadata.json"
PAGE_MARK = "===== PAGE {} ====="
CONNECTORS = {
    "and", "of", "in", "for", "the", "to", "with", "or", "by", "on", "a", "an",
    "at", "from", "as", "de", "da", "do", "das", "dos", "e", "em", "para", "com",
}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def join_wrapped(parts: list[str], vocabulary: set[str] | None = None) -> str:
    """Join wrapped heading lines; drop a trailing hyphen only when the glued
    word is itself attested elsewhere in the document (``SYN-``/``DROME``)."""
    out = parts[0]
    for nxt in parts[1:]:
        if out.endswith("-") and vocabulary is not None:
            head = re.search(r"([A-Za-z]+)-$", out)
            tail = re.match(r"([A-Za-z]+)", nxt)
            if head and tail and (head.group(1) + tail.group(1)).lower() in vocabulary:
                out = out[:-1] + nxt
                continue
            out = out + nxt
            continue
        out = f"{out} {nxt}"
    return re.sub(r"\s+", " ", out).strip()


def vocabulary(pages: list[list[str]]) -> set[str]:
    words: set[str] = set()
    for lines in pages:
        for line in lines:
            words.update(w.lower() for w in re.findall(r"[A-Za-z]{4,}", line))
    return words


def is_short_continuation(line: str, max_len: int = 38) -> bool:
    s = line.strip()
    return bool(s) and len(s) <= max_len and s[0].isupper() and not s.endswith((".", ":", ";"))


def continues(head: str, nxt: str, last_text: str) -> bool:
    """Does ``nxt`` continue a wrapped heading? Font weight decides when known."""
    if getattr(head, "bold", False):
        return bool(getattr(nxt, "bold", False)) and len(nxt.strip()) > 0 and not nxt.strip()[0].isdigit()
    if last_text.count("(") > last_text.count(")") or last_text.count("[") > last_text.count("]"):
        return True
    return wants_continuation(last_text) or is_short_continuation(
        nxt, 50 if len(last_text) >= 30 else 38
    )


def wants_continuation(title: str) -> bool:
    last = re.findall(r"[A-Za-z]+", title)
    return title.endswith(("-", ",")) or (bool(last) and last[-1].lower() in CONNECTORS)


# --------------------------------------------------------------------------
# per-source rules. Each takes (pages) -> list of (kind, text) per page where
# kind is "h<level>" or "t". pages are already header-cleaned line lists.
# --------------------------------------------------------------------------

# words after which a trailing number is part of the title, not a page number
_NUMBER_KEEPERS = {
    "case", "type", "types", "stage", "grade", "class", "group", "part", "step", "table",
    "figure", "fig", "phase", "lead", "leads", "level", "zone", "pattern", "mode", "no",
    "number", "version", "form", "variant", "subtype", "category", "region", "segment",
}
_FUNCTION_WORDS = {
    "por", "de", "do", "da", "dos", "das", "para", "com", "sem", "and", "or", "of", "in", "on",
    "to", "the", "with", "for", "from", "by", "as", "at", "vs", "con", "del", "en", "los", "las",
    "et", "ou", "em", "no", "na", "nos", "nas", "que", "se", "sua", "ao",
}
_LABEL = re.compile(r"^(?P<label>(?:[IVX]+\.)?\d+(?:\.\d+)*\.?)\s+(?P<title>\S.*)$")


def clean_heading_title(title: str) -> str:
    """Deterministic clean-up of PDF heading artifacts (applied to every heading)."""
    t = re.sub(r"\s+", " ", title).strip()
    # 0. superscript citation markers (``[114]``) are not part of a heading
    t = re.sub(r"(?:\s*\[[\d,\u2013\-]+\])+$", "", t)
    # 1. split word after a hyphen: ``Pre-E xcitation`` -> ``Pre-Excitation``
    t = re.sub(
        r"(?<=[A-Za-z]-)([A-Z]) ([a-z]{2,})\b",
        lambda m: m.group(0) if m.group(2) in _FUNCTION_WORDS else m.group(1) + m.group(2),
        t,
    )
    # 2. ``Non- Sustained`` -> ``Non-Sustained``
    t = re.sub(
        r"(?<=[A-Za-z0-9])- ([A-Za-z0-9]+)",
        lambda m: m.group(0) if m.group(1).lower() in _FUNCTION_WORDS else "-" + m.group(1),
        t,
    )
    # 3. stray trailing page number on a numbered heading
    m = _LABEL.match(t)
    if m:
        words = m.group("title").split()
        if (len(words) >= 2 and re.fullmatch(r"\d{1,3}", words[-1])
                and re.fullmatch(r"[A-Za-z][A-Za-z'’-]*", words[-2])
                and words[-2].lower() not in _NUMBER_KEEPERS):
            t = f"{m.group('label')} {' '.join(words[:-1])}"
    return t


@dataclass
class Out:
    page: int
    kind: str  # "t" text or "hN"
    text: str

    def __post_init__(self) -> None:
        if self.kind.startswith("h"):
            self.text = clean_heading_title(self.text)


def promote_nikus(pages: list[list[str]]) -> list[Out]:
    vocab = vocabulary(pages)
    out: list[Out] = []
    caps = re.compile(r"^[A-Z][A-Z0-9 ,/&()'’?\-–]{4,}$")
    for pno, lines in enumerate(pages, 1):
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            letters = re.sub(r"[^A-Za-z]", "", line)
            if caps.match(line) and len(letters) >= 6 and not line.startswith("FIG"):
                parts = [line]
                while i + 1 < len(lines) and len(parts) < 4:
                    nxt = lines[i + 1].strip()
                    if caps.match(nxt) and len(re.sub(r"[^A-Za-z]", "", nxt)) >= 4:
                        parts.append(nxt)
                        i += 1
                    else:
                        break
                title = join_wrapped(parts, vocab)
                level = 3 if re.match(r"^(NON-)?ST[- ]ELEVATION ACUTE CORONARY SYN", title) else 2
                out.append(Out(pno, f"h{level}", title))
            else:
                out.append(Out(pno, "t", lines[i]))
            i += 1
    return out


def promote_jacc(pages: list[list[str]]) -> list[Out]:
    out: list[Out] = []
    plain = {
        "ABSTRACT": 2,
        "LEARNING OBJECTIVES": 2,
        "FUNDING SUPPORT AND AUTHOR DISCLOSURES": 2,
    }
    for pno, lines in enumerate(pages, 1):
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            inline = re.search(r"\s(CASE [1-9]: [A-Z][A-Z ,:/\-]+?(?:[A-Z]|[A-Z] ?)[.?])(?=\s|$)", line)
            tail = re.match(r"^(.+?)\s+(CASE [1-9]|DISCUSSION)$", line)
            if line in plain:
                out.append(Out(pno, f"h{plain[line]}", line))
            elif line == "DISCUSSION":
                out.append(Out(pno, "h2", line))
            elif inline and not line.startswith("CASE"):
                if line[: inline.start()].strip():
                    out.append(Out(pno, "t", line[: inline.start()].strip()))
                out.append(Out(pno, "h2", inline.group(1)))
                if line[inline.end():].strip():
                    out.append(Out(pno, "t", line[inline.end():].strip()))
            elif tail and not line.startswith("CASE"):
                out.append(Out(pno, "t", tail.group(1)))
                out.append(Out(pno, "h2", tail.group(2)))
            elif re.fullmatch(r"R E F E R E N C E S", line):
                out.append(Out(pno, "h2", "REFERENCES"))
            elif re.fullmatch(r"CASE [1-9]", line):
                out.append(Out(pno, "h2", line))
            elif re.match(r"^CASE [1-9]: [A-Za-z]", line):
                joined = line
                used = 0
                while not re.search(r"[.?](\s|$)", joined) and used < 3 and i + 1 + used < len(lines):
                    used += 1
                    joined = f"{joined} {lines[i + used].strip()}"
                m = re.match(r"^(CASE [1-9]: .+?[.?])(?:\s+(.*))?$", joined)
                if m:
                    out.append(Out(pno, "h2", m.group(1)))
                    if m.group(2):
                        out.append(Out(pno, "t", m.group(2)))
                    i += used
                else:
                    out.append(Out(pno, "t", lines[i]))
            else:
                out.append(Out(pno, "t", lines[i]))
            i += 1
    return out


def _sequential(
    pages: list[list[str]],
    pattern: re.Pattern[str],
    *,
    level_for,
    unnumbered: dict[str, int] | None = None,
    max_gap: int = 2,
    title_ok=None,
) -> list[Out]:
    """Numbered headings accepted only when the number follows the last one."""
    out: list[Out] = []
    last: list[int] = []
    for pno, lines in enumerate(pages, 1):
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            m = pattern.match(line)
            accepted = False
            if m:
                nums = [int(x) for x in re.findall(r"\d+", m.group("num"))]
                title = m.group("title").strip()
                ok = bool(title) and title[0].isupper() and not title.endswith((".", ":"))
                if ok and title_ok is not None:
                    ok = title_ok(title)
                if ok and len(nums) <= len(last) + 1:
                    parent = last[: len(nums) - 1]
                    ok = nums[:-1] == parent
                    if ok:
                        prev = last[len(nums) - 1] if len(last) >= len(nums) else 0
                        ok = prev < nums[-1] <= prev + max_gap
                if ok:
                    parts = [title]
                    j = i
                    while (
                        j + 1 < len(lines)
                        and len(parts) < 5
                        and not pattern.match(lines[j + 1].strip())
                        and continues(lines[i], lines[j + 1], parts[-1])
                        and len(" ".join(parts)) < 160
                    ):
                        j += 1
                        parts.append(lines[j].strip())
                    last = nums
                    out.append(
                        Out(pno, f"h{level_for(nums)}", f"{m.group('num').rstrip('.')} {' '.join(parts)}")
                    )
                    i = j
                    accepted = True
            if not accepted and unnumbered and line in unnumbered:
                out.append(Out(pno, f"h{unnumbered[line]}", line))
                accepted = True
            if not accepted:
                out.append(Out(pno, "t", lines[i]))
            i += 1
    return out


def promote_jwave(pages: list[list[str]]) -> list[Out]:
    pattern = re.compile(r"^(?P<num>\d{1,2}(?:\.\d{1,2})*)\.?\s+(?P<title>[A-Z].*)$")
    return _sequential(
        pages,
        pattern,
        level_for=lambda nums: min(1 + len(nums), 6),
        unnumbered={"References": 2},
        title_ok=lambda t: len(t) <= 90 and not re.search(r"\d{3}", t),
    )


# -- JCS/JHRS ("I | PART", "1 | CHAPTER", "1.1 | Section" ...) --------------

ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5}


def promote_jcs(pages: list[list[str]]) -> list[Out]:
    vocab = vocabulary(pages)
    part_re = re.compile(r"^(?P<r>I{1,3}|IV|V) \| (?P<t>[A-Z][A-Z0-9 ,/&()'’\-–]+)$")
    num_re = re.compile(r"^(?P<n>\d{1,2}(?:\.\d{1,2}){0,3}) \| (?P<t>[A-Z\d].*)$")
    out: list[Out] = []
    part = 0  # 0 = preamble chapters, 1.. = Part I, II ...
    last: list[int] = []
    for pno, lines in enumerate(pages, 1):
        i = 0
        while i < len(lines):
            raw = lines[i].strip()
            pm = part_re.match(raw)
            nm = num_re.match(raw)
            if not nm and not pm:
                inl = re.search(r"(?<=[.!?)]) (\d{1,2}(?:\.\d{1,2}){1,3}) \| (?=[A-Z])", raw)
                if inl:
                    nn = [int(x) for x in inl.group(1).split(".")]
                    pv = last[len(nn) - 1] if len(last) >= len(nn) else 0
                    if nn[:-1] == last[: len(nn) - 1] and pv < nn[-1] <= pv + 2 and len(nn) <= len(last) + 1:
                        lines[i : i + 1] = [raw[: inl.start()], raw[inl.start() + 1 :]]
                        continue
            if pm and ROMAN[pm.group("r")] == part + 1:
                parts = [pm.group("t")]
                while i + 1 < len(lines) and len(parts) < 5 and re.fullmatch(
                    r"[A-Z][A-Z ,/&()'’\-–]+", lines[i + 1].strip()
                ) and len(lines[i + 1].strip()) > 3:
                    i += 1
                    parts.append(lines[i].strip())
                part += 1
                last = []
                out.append(Out(pno, "h2", f"{pm.group('r')}. {join_wrapped(parts, vocab)}"))
            elif nm:
                nums = [int(x) for x in nm.group("n").split(".")]
                prev = last[len(nums) - 1] if len(last) >= len(nums) else 0
                parent_ok = nums[:-1] == last[: len(nums) - 1]
                if parent_ok and prev < nums[-1] <= prev + 2 and len(nums) <= len(last) + 1:
                    title = nm.group("t")
                    head_i = i
                    chapter = len(nums) == 1
                    parts = [title]
                    while i + 1 < len(lines) and len(parts) < 5 and not num_re.match(lines[i + 1].strip()):
                        nxt = lines[i + 1].strip()
                        if chapter:
                            if re.fullmatch(r"[A-Z][A-Z ,/&()'’\-–]+", nxt) and len(nxt) > 3:
                                parts.append(nxt)
                                i += 1
                                continue
                            break
                        if continues(lines[head_i], lines[i + 1], parts[-1]) and len(" ".join(parts)) < 160:
                            parts.append(nxt)
                            i += 1
                            continue
                        break
                    last = nums
                    label = ".".join(str(x) for x in nums)
                    if part:
                        prefix = [k for k, v in ROMAN.items() if v == part][0]
                        label = f"{prefix}.{label}"
                    level = min(2 + len(nums) if part else 1 + len(nums), 6)
                    out.append(Out(pno, f"h{level}", f"{label} {join_wrapped(parts, vocab)}"))
                else:
                    out.append(Out(pno, "t", lines[i]))
            elif raw == "REFERENCES" and pno > 60:
                out.append(Out(pno, "h2", raw))
            elif re.match(r"^APPENDIX [1-3]\. ", raw):
                out.append(Out(pno, "h2", raw))
            else:
                out.append(Out(pno, "t", lines[i]))
            i += 1
    return out


# -- SBC guidelines: promote the headings listed in the document's own TOC ---

LEADER_RE = re.compile(r"\.{3,}\s*\d+\s*$")
NUM_RE = re.compile(r"^(\d+(?:\.\d+)*)\.?\s*(\S.*)$")


def parse_toc(pages: list[list[str]]) -> tuple[list[tuple[str, str, str]], set[tuple[int, int]]]:
    """Return ([(number, title, norm_key)...], consumed line coordinates)."""
    entries: list[tuple[str, str, str]] = []
    consumed: set[tuple[int, int]] = set()
    for pno, lines in enumerate(pages, 1):
        if sum(1 for l in lines if LEADER_RE.search(l)) < 3:
            continue
        for idx, line in enumerate(lines):
            if not LEADER_RE.search(line):
                continue
            text = LEADER_RE.sub("", line).strip(" .")
            rows = [(pno, idx)]
            if not NUM_RE.match(text):
                # continuation or unnumbered entry: pull the orphan lines above
                back = idx - 1
                orphans: list[int] = []
                while back >= 0 and not LEADER_RE.search(lines[back]) and len(orphans) < 3:
                    orphans.append(back)
                    if NUM_RE.match(lines[back].strip()):
                        break
                    back -= 1
                if orphans and NUM_RE.match(lines[orphans[-1]].strip()):
                    text = " ".join(lines[o].strip() for o in reversed(orphans)) + " " + text
                    rows = [(pno, o) for o in orphans] + rows
            m = NUM_RE.match(text)
            number, title = (m.group(1), m.group(2).strip()) if m else ("", text.strip())
            entries.append((number, title, norm(title)))
            consumed.update(rows)
    return entries, consumed


def promote_sbc(pages: list[list[str]], extra: dict[str, int] | None = None) -> list[Out]:
    entries, consumed = parse_toc(pages)
    out: list[Out] = []
    ptr = 0
    used: set[int] = set()
    for pno, lines in enumerate(pages, 1):
        i = 0
        while i < len(lines):
            if (pno, i) in consumed:
                out.append(Out(pno, "t", lines[i]))
                i += 1
                continue
            line = lines[i].strip()
            hit = None
            m = NUM_RE.match(line)
            if m and not LEADER_RE.search(line):
                for k in [k for k in range(max(0, ptr - 3), min(ptr + 4, len(entries))) if k not in used]:
                    number, title, key = entries[k]
                    if number == m.group(1) and number:
                        first = norm(m.group(2))
                        if first and (key.startswith(first[:14]) or first.startswith(key[:14])):
                            hit = k
                            break
            loose = False
            if hit is None and m and not LEADER_RE.search(line) and len(line) <= 110:
                # body title differs from the TOC wording: trust the number alone
                for k in [k for k in range(max(0, ptr - 3), min(ptr + 3, len(entries))) if k not in used]:
                    if entries[k][0] and entries[k][0] == m.group(1) and m.group(2)[:1].isupper():
                        hit, loose = k, True
                        break
            if hit is not None:
                used.add(hit)
            if hit is not None and loose:
                ptr = max(ptr, hit + 1)
                parts = [line]
                while (
                    i + 1 < len(lines)
                    and len(parts) < 5
                    and (pno, i + 1) not in consumed
                    and (wants_continuation(parts[-1]) or is_short_continuation(lines[i + 1]))
                    and not NUM_RE.match(lines[i + 1].strip())
                ):
                    parts.append(lines[i + 1].strip())
                    i += 1
                level = min(entries[hit][0].count(".") + 2, 6)
                label = re.sub(r"\s+", " ", " ".join(parts))
                label = re.sub(r"(?<=[^\W\d_])\d+(?:,\d+)*$", "", label)  # trailing citation numbers
                out.append(Out(pno, f"h{level}", label))
            elif hit is not None:
                number, title, key = entries[hit]
                parts = [line]
                have = norm(m.group(2))
                while have != key and len(have) < len(key) and i + 1 < len(lines) and len(parts) < 4:
                    nxt = lines[i + 1].strip()
                    if (pno, i + 1) in consumed or not nxt:
                        break
                    if not key.startswith(have + norm(nxt)[:3]):
                        break
                    parts.append(nxt)
                    have += norm(nxt)
                    i += 1
                ptr = max(ptr, hit + 1)
                level = min(1 + number.count(".") + 1, 6)
                numtok = line.split()[0]
                out.append(Out(pno, f"h{level}", f"{numtok} {title}"))
            elif extra and line in extra and pno > 1:
                out.append(Out(pno, f"h{extra[line]}", line))
            else:
                out.append(Out(pno, "t", lines[i]))
            i += 1
    return out


def promote_sbc22(pages):
    return promote_sbc(pages, {"Introdução": 2, "Referências": 2})


def promote_sbc25(pages):
    return promote_sbc(pages, {"Suplemento": 2, "Referências": 2})


# --------------------------------------------------------------------------
# running headers / footers (page furniture, never section text)
# --------------------------------------------------------------------------

DROP = {
    "Updated_ECG_Classification_of_ACS_Nikus_2014": [
        r"^Send\s+Orders\s+for\s+Reprints",
        # also the jammed form ``<running title> Current Cardiology Reviews, 2014 , Vol. 10, No. 3 231``
        r"^(\d+\s+)?(Classifying\s+ECG\s+Changes\s+in\s+ACS\s+may\s+Aid\s+in\s+Risk\s+Stratification\s+of\s+Individual\s+Patients\s+)?"
        r"Current\s+Cardiology\s+Reviews\s*,\s*2014\s*,\s*(Vol\s*\.\s*10\s*,\s*No\s*\.\s*3|10\s*,\s*229\s*-\s*236)(\s+\d+)?$",
        r"^Nikus\s+et\s+al\s*\.$",
        r"^1875-6557/14\s",
    ],
    "ECG_Critical_Care_Do_Not_Miss_MI_2022": [
        # running head: "<n> Chyu and Shah JACC: CASE REPORTS, VOL. 4, NO. 19, 2022" and its mirror
        # "JACC: CASE REPORTS, VOL. 4, NO. 19, 2022 Chyu and Shah <n>" (prefix match; digits may be spaced)
        r"^(\d+\s+)?(Chyu\s+and\s+Shah\s+)?JACC\s*:\s*CASE\s+REPORTS\s*,\s*VOL\s*\.\s*4\s*,\s*NO\s*\.\s*19\s*,\s*2\s*0\s*2\s*2",
        r"^(STEMI\s+Equivalent\s+ECGs\s+)?OCTOBER\s*5\s*,\s*2(\s*\d){3}\s*:",
        r"^(\d+\s+)?Chyu\s+and\s+Shah(\s+\d+)?$",
        r"^STEMI\s+Equivalent\s+ECGs$",
    ],
    "J_Wave_Syndromes_Expert_Consensus_2016": [
        r"^(\d+\s+)?(C\s*\.\s*Antzelevitch\s+et\s+al\s*\.\s*/\s*)?Journal\s+of\s+Arrhythmia\s+32\s*\(\s*2016\s*\)\s*315\s*[–-]\s*339(\s+\d+)?$",
    ],
    "JCS_JHRS_Arrhythmia_Diagnosis_Guideline_2022": [
        r"^(\d+\s*\|\s*)?TAKASE(\s+et)?(\s+al)?\s*\.?(\s*\|\s*\d+)?$",
        r"^REVISION$",
        r"^\|\s*\d{3}$",
        r"^\d{3}\s*\|?$",
    ],
    "SBC_ECG_Reporting_Guidelines_2022": [
        r"^Samesima et al\.$",
        r"^Diretriz da Sociedade Brasileira de Cardiologia sobre a Análise e Emissão de Laudos Eletrocardiográficos – 2022$",
        r"^Diretrizes$",
        r"Arq Bras Cardiol\. 2022; 119\(4\):638-680",
    ],
    "SBC_Chest_Pain_Emergency_Guideline_2025": [
        r"^de Barros e Silva et al\.$",
        r"^Diretriz Brasileira de Atendimento à Dor Torácica na Unidade de Emergência – 2025$",
        r"^Diretrizes?$",
        r"Arq Bras Cardiol\. 2025; 122\(9\):e20250620",
    ],
}

# --------------------------------------------------------------------------
# floats (tables / figures set as whole blocks between running text).
#
# The text layer puts a float where it was typeset, i.e. inside whichever section the page
# break happened to fall in. Each entry cuts one float out of its page (``start``..``end``
# are regexes on the page's lines; ``None`` = page start / page end) and re-emits it at a
# section boundary:
#   own   -> its own section (heading ``title``), after the text of the section it sat in
#   prev  -> appended to the previous section (before the section heading it trails)
# --------------------------------------------------------------------------

FLOATS = {
    "SBC_Chest_Pain_Emergency_Guideline_2025": [
        dict(page=23, start=r"^Tabela 10 – ", end=r"pode ser localizada\.$", mode="own",
             title="Tabela 10 – Diagnóstico diferencial entre infarto agudo do miocárdio, pericardite e repolarização precoce"),
        dict(page=24, start=None, end=r"^acordo com suspeita \(s\) diagnóstica \(s\)", mode="own",
             title="Figura 4 – Classificação inicial do eletrocardiograma no protocolo de dor torácica"),
        dict(page=24, start=r"^Tabela 11 – ", end=None, mode="own",
             title="Tabela 11 – Classificação do eletrocardiograma"),
        dict(page=35, start=None, end=r"^Figura 10 – ", mode="prev", title=None),
    ],
}

# Side boxes (set in a margin / column of the page, between or beside the running text) are
# cut out geometrically so their lines never interleave with the body, and re-emitted as
# sections of their own in front of the first heading matching ``before``.
BOXES = {
    "ECG_Critical_Care_Do_Not_Miss_MI_2022": [
        dict(page=1, bbox=(110, 565, 326, 645), skip=1, title="LEARNING OBJECTIVES",
             mode="before", before=r"CASE 1$", level=2),
        dict(page=2, bbox=(30, 88, 139, 306), skip=2, title="ABBREVIATIONS AND ACRONYMS",
             mode="before", before=r"CASE 1$", level=2),
    ],
    # Figure 30 (ARVC/ACM phenotypes) is cited in II.4.6.8 but typeset full-width under the first
    # lines of II.4.7; keep it with II.4.6.8 instead of letting it split II.4.7 / bleed into it.
    "JCS_JHRS_Arrhythmia_Diagnosis_Guideline_2022": [
        dict(page=62, bbox=(0, 495, 595, 745), skip=0, title=None,
             mode="before", before=r"^II\.4\.6\.9 ", level=None),
    ],
}

FLOAT_MARK = "\x00FLOAT"


def cut_floats(source_id: str, pages: list[list[str]]) -> list[dict]:
    """Remove each float's lines from ``pages`` (leaving a sentinel line) and return them."""
    cut: list[dict] = []
    for spec in FLOATS.get(source_id, []):
        lines = pages[spec["page"] - 1]
        a = 0 if spec["start"] is None else next(
            (i for i, l in enumerate(lines) if re.search(spec["start"], l.strip())), None)
        z = len(lines) - 1 if spec["end"] is None else next(
            (i for i, l in enumerate(lines) if i >= (a or 0) and re.search(spec["end"], l.strip())), None)
        if a is None or z is None:
            raise SystemExit(f"{source_id}: float not found on page {spec['page']}: {spec}")
        block = [str(l) for l in lines[a : z + 1]]
        # a caption line (``Figura 4 – ...``) is the heading's text; keep any footnote tail
        title = spec["title"]
        if title:
            block = [b for b in block if b.strip() != title]
        lines[a : z + 1] = [f"{FLOAT_MARK}t{len(cut)}"]
        cut.append({**spec, "lines": block})
    return cut


def cut_boxes(source_id: str, pdf: Path, pages: list[list[str]], x_tol: float) -> list[dict]:
    """Geometric side boxes: remove their words from the page flow, keep them as floats."""
    import pdfplumber

    out: list[dict] = []
    specs = BOXES.get(source_id, [])
    if not specs:
        return out
    with pdfplumber.open(str(pdf)) as doc:
        for k, spec in enumerate(specs):
            page = doc.pages[spec["page"] - 1]
            sup = SUP_RATIO.get(source_id, DEFAULT_SUP_RATIO)
            box, _ = page_lines(page.within_bbox(spec["bbox"]), x_tol, sup_ratio=sup, glyphs=GLYPHS.get(source_id),
                                 subscripts=source_id in SUBSCRIPTS,
                                 join_citations=source_id in JOIN_CITATIONS,
                                 context_ops=CONTEXT_OPS.get(source_id))
            rest, _ = page_lines(page.outside_bbox(spec["bbox"]), x_tol, sup_ratio=sup, glyphs=GLYPHS.get(source_id),
                                 subscripts=source_id in SUBSCRIPTS,
                                 join_citations=source_id in JOIN_CITATIONS,
                                 context_ops=CONTEXT_OPS.get(source_id))
            drop = [re.compile(p) for p in DROP[source_id]]
            keep = lambda ls: [l for l in ls if l.strip() and not any(r.search(l.strip()) for r in drop)]
            pages[spec["page"] - 1] = keep(rest) + [f"{FLOAT_MARK}b{k}"]
            out.append({**spec, "lines": [str(l) for l in box[spec["skip"]:]]})
    return out


def place_floats(outs: list[Out], floats: dict[str, dict]) -> list[Out]:
    """Re-insert cut floats at section boundaries (see FLOATS)."""
    marks = {i: o.text[len(FLOAT_MARK):] for i, o in enumerate(outs) if o.text.startswith(FLOAT_MARK)}
    inserts: list[tuple[int, str, list[Out]]] = []  # (position, order, outs)
    for pos, n in marks.items():
        f = floats[n]
        heads = [i for i in range(pos) if outs[i].kind != "t"]
        if f["mode"] == "before":
            at = next(i for i, o in enumerate(outs) if o.kind != "t" and re.search(f["before"], o.text))
            block = [Out(f["page"], f"h{f['level']}", f["title"])] if f["title"] else []
        elif f["mode"] == "own":
            nxt = next((i for i in range(pos + 1, len(outs)) if outs[i].kind != "t"), len(outs))
            level = min(int(outs[heads[-1]].kind[1:]) + 1, 6) if heads else 2
            block = [Out(f["page"], f"h{level}", f["title"])]
            at = nxt
        else:
            block = []
            at = heads[-1]  # in front of the section heading the float trails
        block += [Out(f["page"], "t", l) for l in f["lines"]]
        inserts.append((at, n, block))
    drop = set(marks)
    result: list[Out] = []
    for i in range(len(outs) + 1):
        for at, _, block in sorted(x for x in inserts if x[0] == i):
            result.extend(block)
        if i < len(outs) and i not in drop:
            result.append(outs[i])
    return result


# --------------------------------------------------------------------------
# deterministic sub-section splits (located by marker text, never by character offset)
#
# ``after`` = heading text prefix of the section to split; ``marker`` = text that starts the
# tail. The tail becomes its own child section (heading ``title``, one level below the head)
# so a whole-section allow-list can keep the head and cut the tail.
# --------------------------------------------------------------------------

SPLITS = {
    "SBC_Chest_Pain_Emergency_Guideline_2025": [
        {
            "after": "4.4.5.2.",
            "marker": "A RM consiste em",
            "title": "Ressonância Magnética Cardiovascular no TINOCA / MINOCA (cauda de 4.4.5.2)",
        },
    ],
}


def split_sections(source_id: str, outs: list[Out]) -> list[Out]:
    for spec in SPLITS.get(source_id, []):
        head = next((i for i, o in enumerate(outs)
                     if o.kind != "t" and o.text.startswith(spec["after"])), None)
        if head is None:
            raise SystemExit(f"split: heading {spec['after']!r} not found")
        end = next((i for i in range(head + 1, len(outs)) if outs[i].kind != "t"), len(outs))
        hit = next((i for i in range(head + 1, end) if spec["marker"] in outs[i].text), None)
        if hit is None:
            raise SystemExit(f"split: marker {spec['marker']!r} not found in {spec['after']!r}")
        o = outs[hit]
        k = o.text.index(spec["marker"])
        new = []
        if o.text[:k].strip():
            new.append(Out(o.page, "t", o.text[:k].rstrip()))
        new.append(Out(o.page, f"h{min(int(outs[head].kind[1:]) + 1, 6)}", spec["title"]))
        new.append(Out(o.page, "t", o.text[k:]))
        outs = outs[:hit] + new + outs[hit + 1:]
    return outs


PROMOTERS = {
    "Updated_ECG_Classification_of_ACS_Nikus_2014": promote_nikus,
    "ECG_Critical_Care_Do_Not_Miss_MI_2022": promote_jacc,
    "J_Wave_Syndromes_Expert_Consensus_2016": promote_jwave,
    "JCS_JHRS_Arrhythmia_Diagnosis_Guideline_2022": promote_jcs,
    "SBC_ECG_Reporting_Guidelines_2022": promote_sbc22,
    "SBC_Chest_Pain_Emergency_Guideline_2025": promote_sbc25,
}

# pdfplumber x_tolerance: the JACC / J-wave text layers omit most spaces
X_TOLERANCE = {
    "ECG_Critical_Care_Do_Not_Miss_MI_2022": 1.2,
    "J_Wave_Syndromes_Expert_Consensus_2016": 1.2,
}


# Symbol-font glyphs the text layer cannot decode (``(cid:N)``) or reports as unrelated ASCII (``Z``
# for >=, ``o`` for <, ``4`` for >). Keyed per source by (font name without subset prefix, text);
# applied ONLY to chars set in that font. Every entry was checked against the page rendered at
# 200 dpi (evidence table: docs/specs/STA-463/README.md).
GLYPHS = {
    "J_Wave_Syndromes_Expert_Consensus_2016": {
        ("AdvEls-ent5", "Z"): "\u2265",  # >=
        ("AdvEls-ent4", "o"): "<",
        ("AdvEls-ent4", "r"): "\u2264",  # <=
        ("AdvPi1", "4"): ">",
        ("AdvEls-ent7", "E"): "\u2248",  # approx.
        ("AdvMacMthSyN", "(cid:1)"): "\u2212",  # minus; lead ranges become en dash in apply_context_ops
        ("AdvMacMthSyN", "(cid:3)"): "\u2022",  # table bullet
        ("AdvMacMthSyN", "(cid:4)"): "~",
        ("AdvMacMthSyN", "\u00bc"): "=",
        ("AdvMacMthSyN", "\u00fe"): "+",
        ("AdvEls-ent3", "$"): "\u2606",  # open star (title footnote marks)
        ("AdvTA42", "n"): "*",
        ("AdvTA42", "&"): "\u00a9",
        ("Calibri", "(cid:2)"): "tt",  # 'tt' ligature in a figure label ("pattern")
    },
    "ECG_Critical_Care_Do_Not_Miss_MI_2022": {
        ("AdvP4C4E74", "(cid:1)"): "\u2212",  # minus (ST/S ratio of -0.33)
        ("AdvP4C4E74", "(cid:3)"): "\u2022",  # bullet
        ("AdvP4C4E74", "\u00bc"): "=",
        ("AdvOT8817665d", "$"): "\u2265",
        ("AdvOT8817665d", "#"): "\u2264",
        ("AdvPSSym", "\u00aa"): "\u00a9",
    },
}


# size ratio (vs the page's median char size) at or below which a raised digit run is a citation
# superscript; default 0.65. JCS sets its citations at 5.6-6.0 pt on an 8 pt body (0.70-0.75).
SUP_RATIO = {"JCS_JHRS_Arrhythmia_Diagnosis_Guideline_2022": 0.78}
DEFAULT_SUP_RATIO = 0.65
# JCS sets the comma/dash inside a citation run (``43,44``) in another font, which splits the run
JOIN_CITATIONS = {"JCS_JHRS_Arrhythmia_Diagnosis_Guideline_2022"}


# sources whose subscript digits (``V1``-``V3``) are rejoined to their base letter
SUBSCRIPTS = {"J_Wave_Syndromes_Expert_Consensus_2016", "ECG_Critical_Care_Do_Not_Miss_MI_2022"}

# Neighbour-scoped glyph fixes (``pdf_columns.apply_context_ops``). B2's body font encodes
# < / > as the letters ``o`` / ``4`` at a word boundary before a number (``o45 years``,
# ``QRS 4130%``, ``o120 ms``, glued ``90msinlead`` → ``>90 ms``, P-values ``o.0001``).
# A U+2212 between V-leads becomes an en dash in every source (the dash rule lives in
# the decoder; B2 lists body fonts here). A3 ``− 0.33`` is a minus before a numeral,
# so it is left alone.
CONTEXT_OPS = {
    "J_Wave_Syndromes_Expert_Consensus_2016": {
        "body_fonts": {"AdvOT863180fb", "AdvOTb92eb7df.I"},
        "ops": {"o": "<", "4": ">"},
    },
}


# pages where full-width tables/captions hide the real column gap (see pdf_columns._gutter)
ROBUST_GUTTER = {"SBC_ECG_Reporting_Guidelines_2022"}


def extract_pages(pdf: Path, source_id: str) -> tuple[list[list[str]], list[bool]]:
    import pdfplumber

    drop = [re.compile(p) for p in DROP[source_id]]
    pages: list[list[str]] = []
    two_col: list[bool] = []
    prev_text = ""
    with pdfplumber.open(str(pdf)) as doc:
        for page in doc.pages:
            lines, cols = page_lines(
                page, X_TOLERANCE.get(source_id, 3.0), source_id in ROBUST_GUTTER, SUP_RATIO.get(source_id, DEFAULT_SUP_RATIO),
                GLYPHS.get(source_id),
                source_id in SUBSCRIPTS,
                source_id in JOIN_CITATIONS,
                CONTEXT_OPS.get(source_id),
            )
            kept: list[str] = []
            prev_dropped = False
            for l in lines:
                t = l.strip()
                hdr = bool(t) and any(r.search(t) for r in drop)
                # JCS running head can wrap: ``TAKASE .`` then ``et al`` on its own line
                if t and not hdr and prev_dropped and t == "et al" and "TAKASE" in prev_text:
                    hdr = True
                prev_dropped, prev_text = hdr, t if hdr else prev_text
                if t and not hdr:
                    kept.append(l)
            pages.append(kept)
            two_col.append(cols)
    return pages, two_col


def render_markdown(title: str, outs: list[Out], n_pages: int) -> str:
    """Markdown in ``outs`` order. A ``===== PAGE n =====`` marker precedes any line whose page
    differs from the current one, so a relocated float (see FLOATS / BOXES) keeps its own PDF
    page (and its section's ``start_page``); markers repeat only around relocated blocks."""
    chunks: list[str] = []
    cur = 0
    run: list[str] = []

    def flush() -> None:
        nonlocal run
        if run:
            chunks.extend(run + [""])
            run = []

    def goto(page: int) -> None:
        nonlocal cur
        flush()
        if page > cur:
            for p in range(cur + 1, page + 1):
                chunks.extend([PAGE_MARK.format(p), ""])
                if p == 1:
                    chunks.extend([f"# {title}", ""])
        elif page != cur:
            chunks.extend([PAGE_MARK.format(page), ""])
        cur = page

    for o in outs:
        if o.page != cur:
            goto(o.page)
        if o.kind == "t":
            run.append(o.text.strip())
            continue
        flush()
        chunks += ["#" * int(o.kind[1:]) + " " + o.text, ""]
    flush()
    if cur < n_pages:
        goto(n_pages)
    return "\n".join(chunks).rstrip() + "\n"


def build_source_md(pdf: Path, source_id: str, title: str) -> tuple[str, list[Out], list[bool], int]:
    pages, two_col = extract_pages(pdf, source_id)
    floats = {f"t{i}": f for i, f in enumerate(cut_floats(source_id, pages))}
    floats.update({f"b{i}": f for i, f in enumerate(
        cut_boxes(source_id, pdf, pages, X_TOLERANCE.get(source_id, 3.0)))})
    outs = PROMOTERS[source_id](pages)
    if floats:
        outs = place_floats(outs, floats)
    outs = split_sections(source_id, outs)
    return render_markdown(title, outs, len(pages)), outs, two_col, len(pages)


def _force_lf(vdir: Path) -> None:
    """``src/literature`` writes some files with the platform newline; make every text file LF."""
    for f in sorted(vdir.iterdir()):
        if f.suffix in {".py", ".jsonl", ".json", ".txt", ".md"}:
            raw = f.read_bytes()
            if b"\r\n" in raw:
                f.write_bytes(raw.replace(b"\r\n", b"\n"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pdf", required=True, type=Path)
    ap.add_argument("--package", required=True, type=Path)
    args = ap.parse_args(argv)

    from literature.extractor.pdf import write_raw_from_original
    from literature.markdown_split import write_markdown_interface_py
    from literature.packages import next_version_dir
    from literature.pipeline import build_version
    from literature.source_metadata import (
        SOURCE_METADATA_FILENAME,
        load_source_metadata,
        validate_source_metadata,
    )

    pkg: Path = args.package
    source_id = pkg.name
    if source_id not in PROMOTERS:
        raise SystemExit(f"no extraction rules for {source_id}")
    meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))[source_id]
    if args.pdf.resolve() != (pkg / "original.pdf").resolve():
        raise SystemExit("--pdf must be <package>/original.pdf (it is committed, not copied)")

    source_json = pkg / SOURCE_METADATA_FILENAME
    record = {"source_id": source_id, **{k: meta[k] for k in (
        "version", "title", "authors", "year", "edition", "document_type", "publisher")}}
    validate_source_metadata(record)
    source_json.write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    load_source_metadata(pkg)  # round-trip check

    generated = pkg / "generated_documents"
    if (generated / "V1").exists():
        shutil.rmtree(generated / "V1")  # only this new package's own V1
    vdir = next_version_dir(pkg)
    write_raw_from_original(pkg / "original.pdf", vdir / "raw_source.docx")

    md, outs, two_col, n_pages = build_source_md(pkg / "original.pdf", source_id, meta["title"])
    (vdir / "source.md").write_text(md, encoding="utf-8", newline="\n")
    write_markdown_interface_py(vdir, meta["title"])
    result = build_version(vdir)
    _force_lf(vdir)
    print(
        f"{source_id}: pages={n_pages} two_column_pages={sum(two_col)} "
        f"headings={sum(1 for o in outs if o.kind != 't')} sections={result.n_book_documents}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
