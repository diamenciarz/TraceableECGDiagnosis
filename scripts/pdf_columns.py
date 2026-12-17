"""Deterministic, LLM-free column-aware text extraction with pdfplumber words."""

from __future__ import annotations

import re

LINE_TOL = 3.0  # points: words whose tops differ by less share a line


def _runs(counts: list[int], limit: float) -> tuple[int, int]:
    best: tuple[int, int] = (0, 0)
    start = None
    for i, c in enumerate(counts + [limit + 1]):
        if c <= limit and start is None:
            start = i
        elif c > limit and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    return best


NARROW_GUTTER = 6  # points: a run this thin is a table/caption artefact, not a column gap


def _gutter(words: list[dict], width: float, robust: bool = False) -> float:
    """Middle of the widest run of x (middle 20% of the page) crossed by the fewest words.

    With ``robust``: full-width tables and captions cross every x, which can leave only a sliver
    as the "emptiest" run; then the widest run crossed by well under half the typical count wins.
    """
    xs = [width * 0.4 + i for i in range(int(width * 0.2) + 1)]
    counts = [sum(1 for w in words if w["x0"] < x < w["x1"]) for x in xs]
    best = _runs(counts, min(counts))
    if robust and best[1] - best[0] < NARROW_GUTTER:
        wide = _runs(counts, 0.4 * sorted(counts)[len(counts) // 2])
        if wide[1] - wide[0] > best[1] - best[0]:
            best = wide
    return (xs[best[0]] + xs[best[1] - 1]) / 2


def _lines(words: list[dict]) -> list[list[dict]]:
    out: list[list[dict]] = []
    for w in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if out and abs(out[-1][0]["top"] - w["top"]) <= LINE_TOL:
            out[-1].append(w)
        else:
            out.append([w])
    return out


def _join(line: list[dict]) -> str:
    out = ""
    prev: dict | None = None
    for w in sorted(line, key=lambda w: w["x0"]):
        glued = prev is not None and w["x0"] - prev["x1"] < 1.0 and (  # subscript digit / its punctuation
            w.get("_snapped") or (prev.get("_snapped") and w["text"][0] in ",.;:)]")
        )
        out += w["text"] if glued or prev is None else " " + w["text"]
        prev = w
    return out


MIN_GUTTER_GAP = 8.0  # points of white space needed to call a line two-column


def _spans(line: list[dict], gutter: float) -> bool:
    """True when the line runs across the gutter (one block of text)."""
    if any(w["x0"] < gutter < w["x1"] for w in line):
        return True
    left = [w["x1"] for w in line if w["x1"] <= gutter]
    right = [w["x0"] for w in line if w["x0"] >= gutter]
    return bool(left and right and min(right) - max(left) < MIN_GUTTER_GAP)


def is_two_column(words: list[dict], gutter: float) -> bool:
    gap = span = 0
    for line in _lines(words):
        left = any(w["x1"] <= gutter for w in line)
        right = any(w["x0"] >= gutter for w in line)
        if _spans(line, gutter):
            span += 1
        elif left and right:
            gap += 1
    return gap >= 8 and gap >= span / 3


class Line(str):
    """A text line that remembers whether (almost) all of it is set in a bold font."""

    bold: bool = False


def _mk(line: list[dict]) -> Line:
    text = Line(_join(line))
    chars = sum(len(w["text"]) for w in line) or 1
    bold = sum(len(w["text"]) for w in line if "bold" in w.get("fontname", "").lower())
    text.bold = bold / chars >= 0.8
    return text


# Superscript citation digits are set much smaller than the page's median (body) size. The default
# fits most text layers; sources whose citations are set larger (JCS: 5.6-6.0 pt on 8 pt body, i.e.
# 0.70-0.75) override it per source via ``page_lines(sup_ratio=...)``.
SUP_SIZE_RATIO = 0.65
SUP_RAISE = 1.5  # points the superscript's bottom sits above the body baseline
_SUP_CHARS = set("0123456789")
_SUP_JOIN = set(",-\u2013")


def tag_superscripts(page, sup_ratio: float = SUP_SIZE_RATIO) -> None:
    """Flag raised small-digit runs (``percentil`` + superscript ``114``) with ``_sup``.

    Pure property of the char stream: a small digit whose bottom sits above the previous body
    char's baseline starts a run; ``,``/``-`` inside the run stay in it. Used as an
    ``extra_attrs`` key so the run becomes its own word and can never glue onto, or be read as,
    the digits or word it sits next to.
    """
    chars = page.chars
    if not chars:
        return
    med = sorted(c["size"] for c in chars)[len(chars) // 2]
    anchor: float | None = None
    anchor_x1 = 0.0
    in_run = False
    for c in chars:
        if c["size"] > med * sup_ratio:
            anchor, anchor_x1, in_run = c["bottom"], c["x1"], False
            c["_sup"] = False
            continue
        t = c["text"]
        raised = (
            anchor is not None
            and c["bottom"] <= anchor - SUP_RAISE
            and abs(c["x0"] - anchor_x1) < 8  # directly after a body-size char on the same line
        )
        if t in _SUP_CHARS and (raised or in_run):
            in_run = c["_sup"] = True
        elif t in _SUP_JOIN and in_run:
            c["_sup"] = True
        else:
            in_run = c["_sup"] = False


def decode_symbols(page, glyphs: dict[tuple[str, str], str] | None) -> None:
    """Replace symbol-font glyphs by the characters they draw.

    ``glyphs`` maps ``(font name without its subset prefix, extracted text)`` to the real character.
    The key includes the font, so body text set in other fonts (``Z``, ``o``, ``4``, ...) is never
    touched; the maps themselves live per source in ``extract_pdf_package.GLYPHS``.
    """
    if not glyphs:
        return
    for c in page.chars:
        repl = glyphs.get((c["fontname"].split("+", 1)[-1], c["text"]))
        if repl is not None:
            c["text"] = repl


# After a static (font, text) map, some glyphs still need a neighbour test. A U+2212 sitting
# between V-lead tokens is an en dash (V1–V3), not a minus. In B2 the body font also uses
# the letters ``o`` / ``4`` at a word boundary before a number for < / > (the same operators
# AdvEls-ent4 and AdvPi1 draw as < / >). See apply_context_ops.

_LEAD_RIGHT = re.compile(r"^V")
# 2–3 digits plus a unit distinguish `>` from a real `4` (age 45 years, table N-values).
# Do not require a word boundary after the unit: the text layer glues e.g. `90msinlead`.
_GT_UNITS = re.compile(r"^(?:\d{2,3})\s*(?:%|ms|mV|μV|µV|mm)")
_OPENERS = set("([{")
_MIN_GAP = 1.5


def _font_suffix(c: dict) -> str:
    return c["fontname"].split("+", 1)[-1]


def _prev_visible(chars: list[dict], i: int) -> int | None:
    j = i - 1
    while j >= 0 and not chars[j]["text"].strip():
        j -= 1
    return j if j >= 0 else None


def _next_visible(chars: list[dict], i: int) -> int | None:
    j = i + 1
    while j < len(chars) and not chars[j]["text"].strip():
        j += 1
    return j if j < len(chars) else None


def _is_v_lead_left(chars: list[dict], i: int) -> bool:
    """True if the char just before i ends a V-lead (``V``, ``V1``, or ``V`` + snapped ``1``)."""
    j = _prev_visible(chars, i)
    if j is None:
        return False
    t = chars[j]["text"]
    if t.isdigit() and chars[j].get("_snapped"):
        k = _prev_visible(chars, j)
        return k is not None and "V" in chars[k]["text"]
    return "V" in t


def _is_v_lead_right(chars: list[dict], i: int) -> bool:
    j = _next_visible(chars, i)
    return j is not None and _LEAD_RIGHT.match(chars[j]["text"] or "") is not None


def _word_boundary(chars: list[dict], i: int, min_gap: float = _MIN_GAP) -> bool:
    """The char at i starts a token: start of line, after an opener, or a >= min_gap space."""
    j = _prev_visible(chars, i)
    if j is None:
        return True
    prv, c = chars[j], chars[i]
    if abs(prv["top"] - c["top"]) > 8:
        return True
    if prv["text"][-1:] in _OPENERS:
        return True
    return (c["x0"] - prv["x1"]) >= min_gap


def _following_text(chars: list[dict], i: int, n: int = 10) -> str:
    base = chars[i]
    out: list[str] = []
    for c in chars[i + 1: i + 1 + n]:
        if abs(c["top"] - base["top"]) > 6:
            break
        out.append(c["text"])
    return "".join(out)


def apply_context_ops(page, context_ops: dict | None) -> None:
    """Font- and neighbour-scoped replacements; not a pass over the finished text.

    Always turns a U+2212 between V-lead tokens into an en dash (U+2013). When ``context_ops``
    has ``body_fonts`` and ``ops`` (B2), an ``o`` or ``4`` in those fonts at a word boundary
    immediately before a number becomes ``<`` / ``>``. ``o`` also matches a decimal P-value
    (``o.0001``). ``4`` also requires the following digits plus a unit (``%``, ``ms``,
    ``mV``, ``mm``), without a word boundary after the unit, so ``90msinlead`` becomes
    ``>90 ms`` while ``age 45 years`` and table N-values stay digits. Applied on the char
    stream after ``decode_symbols`` / ``snap_subscripts``.
    """
    chars = page.chars
    if not chars:
        return
    body_fonts = set(context_ops.get("body_fonts", ())) if context_ops else set()
    ops = (context_ops or {}).get("ops") or {}
    for i, c in enumerate(chars):
        if c["text"] == "\u2212" and _is_v_lead_left(chars, i) and _is_v_lead_right(chars, i):
            c["text"] = "\u2013"
            continue
        if not ops or _font_suffix(c) not in body_fonts:
            continue
        if c["text"] not in ops:
            continue
        nxt = chars[i + 1] if i + 1 < len(chars) else None
        if not nxt or abs(nxt["top"] - c["top"]) > 5:
            continue
        if nxt["text"].isdigit():
            pass
        elif (
            c["text"] == "o"
            and nxt["text"] == "."
            and re.match(r"^\.\d", _following_text(chars, i))
        ):
            pass  # P-values written ``o.0001`` (a decimal follows the o, not a digit)
        else:
            continue
        if not _word_boundary(chars, i):
            continue
        if c["text"] == "4" and not _GT_UNITS.match(_following_text(chars, i)):
            continue
        c["text"] = ops[c["text"]]


SUB_SIZE_RATIO = 0.8  # subscript digits (V1, V3) are set smaller than the body text


def snap_subscripts(page) -> None:
    """Put lowered small digits on the line of the char they follow (``V`` + ``1`` -> ``V1``).

    A subscript sits ~3.4 pt lower than its base, just beyond the line tolerance, so it would
    otherwise become a stray ``1 3`` line under the text. Only a small digit that starts at the
    right edge of a body-size char (or of another snapped digit) and hangs below that char's
    baseline is moved; raised digits (citations) and digits set at body size are untouched.
    """
    chars = page.chars
    if not chars:
        return
    for c in chars:
        c["_snapped"] = False
    med = sorted(c["size"] for c in chars)[len(chars) // 2]
    small = sorted((c for c in chars if c["text"].isdigit() and c["size"] <= med * SUB_SIZE_RATIO),
                   key=lambda c: c["x0"])
    for c in small:
        base = next((b for b in chars
                     if b is not c and abs(b["x1"] - c["x0"]) < 1.0 and abs(b["top"] - c["top"]) < 6
                     and (b["size"] > med * SUB_SIZE_RATIO or b.get("_snapped"))
                     and c["bottom"] - b["bottom"] > 0.3 and c["top"] - b["top"] > 1.0), None)
        if base is not None:
            c["top"], c["bottom"] = base["top"], base["bottom"]
            c["doctop"] = base.get("doctop", c.get("doctop"))
            c["_snapped"] = True


def join_citation_words(words: list[dict]) -> list[dict]:
    """Merge touching ``_sup`` words (``43`` ``,`` ``44``) that the font change in ``,`` split apart."""
    out: list[dict] = []
    for w in words:
        prev = out[-1] if out else None
        if (prev is not None and w.get("_sup") and prev.get("_sup")
                and abs(w["top"] - prev["top"]) < 1.0 and -0.5 <= w["x0"] - prev["x1"] < 1.0):
            out[-1] = {**prev, "text": prev["text"] + w["text"], "x1": w["x1"], "bottom": max(prev["bottom"], w["bottom"])}
        else:
            out.append(w)
    return out


def _mark_citations(words: list[dict]) -> list[dict]:
    return [{**w, "text": f"[{w['text']}]"} if w.get("_sup") else w for w in words]


def page_lines(
    page,
    x_tolerance: float = 3.0,
    robust_gutter: bool = False,
    sup_ratio: float = SUP_SIZE_RATIO,
    glyphs: dict[tuple[str, str], str] | None = None,
    subscripts: bool = False,
    join_citations: bool = False,
    context_ops: dict | None = None,
) -> tuple[list[Line], bool]:
    """Reading-order lines for one page; returns (lines, was_two_column)."""
    decode_symbols(page, glyphs)
    if subscripts:
        snap_subscripts(page)
    apply_context_ops(page, context_ops)
    tag_superscripts(page, sup_ratio)
    attrs = ["fontname", "_sup"] + (["_snapped"] if subscripts else [])
    words = page.extract_words(x_tolerance=x_tolerance, extra_attrs=attrs)
    if not words:
        return [], False
    if join_citations:
        words = join_citation_words(words)
    words = _mark_citations(words)
    gutter = _gutter(words, float(page.width), robust_gutter)
    if not is_two_column(words, gutter):
        return [_mk(l) for l in _lines(words)], False
    out: list[Line] = []
    left: list[dict] = []
    right: list[dict] = []

    def flush() -> None:
        for col in (left, right):
            out.extend(_mk(l) for l in _lines(col))
            col.clear()

    for line in _lines(words):
        if _spans(line, gutter):
            flush()
            out.append(_mk(line))
            continue
        # a line that sits wholly on one side still belongs to that column
        for w in line:
            (left if w["x1"] <= gutter else right).append(w)
    flush()
    return out, True

