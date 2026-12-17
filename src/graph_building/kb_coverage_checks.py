"""V8 coverage checks: what a source states against what the graph encodes.

Pure functions over a graph. Each takes ``spans_for(node_id, sources) -> list[str]``, the live
quote texts of one node, so the caller decides where quotes come from (the node history in a
run, plain section text in a test). Every check returns rows ``{check, item, issue, severity}``.

- ``quoted_branch_not_encoded``: a threshold, comparator or population/lead branch a cited quote
  states and the Rule formula does not encode.
- ``condition_without_tree``: a Qualifier that defines a named condition, with no Diagnosis
  citing the same sections.
- ``rule_target_generic``: a localization Rule that only ends in a generic hub Diagnosis.
- ``exact_zero_equality``: ``== 0`` / ``!= 0`` on a measured (float) ECG feature.
"""

from __future__ import annotations

import ast
import re
from typing import Any, Callable, Iterable

from graph_building.sources import coerce_sources

SpansFor = Callable[[str, list[str]], list[str]]

BRANCH_CHECK = "quoted_branch_not_encoded"
CONDITION_CHECK = "condition_without_tree"
TARGET_CHECK = "rule_target_generic"
ZERO_CHECK = "exact_zero_equality"

# ---------------------------------------------------------------------------------------------
# quoted_branch_not_encoded

_MINUS = r"[−\-]"
_PAIR = re.compile(
    rf"(?P<neg>{_MINUS}\s*)?(?P<mv>\d+(?:\.\d+)?)\s*mV\s*\(\s*(?:{_MINUS}\s*)?(?P<mm>\d+(?:\.\d+)?)\s*mm\s*\)"
)
_THRESHOLD = re.compile(
    rf"(?P<neg>{_MINUS}\s*)?(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>mV|mm|years?)\b", re.IGNORECASE
)
_CUES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ge", re.compile(r"≥|>=|at least|should be|must be|(?:is|are) required|or more|and older|or older")),
    ("gt", re.compile(r"greater than|more than|exceed\w*|>(?!=)")),
    ("le", re.compile(r"≤|<=|at most|or less")),
    ("lt", re.compile(r"less than|younger than|under age|under|below|<(?!=)")),
)
_OP_CLASS = {">=": "ge", "<=": "le", ">": "gt", "<": "lt"}
_STRICT = {"gt", "lt"}
_SPLIT = re.compile(r"(?<=[.;])\s+(?=[A-Z0-9≥<>])|\n+")
_FORMULA_CMP = re.compile(r"(?P<op>>=|<=|==|!=|>|<)\s*\(?\s*-?\s*(?P<num>\d+(?:\.\d+)?)(?![\w.])")
_FORMULA_CMP_REV = re.compile(r"(?<![\w.])(?P<num>\d+(?:\.\d+)?)\s*(?P<op>>=|<=|==|!=|>|<)")
_LEAD_FEATURE = re.compile(r"(?:lead_|_)(?P<lead>aVR|aVL|aVF|III|II|I|V[1-6])(?![A-Za-z0-9])")


def _num(value: str) -> float:
    return round(float(value), 6)


def _clauses(text: str) -> list[str]:
    flat = re.sub(r"[ \t]+", " ", str(text or ""))
    return [part.strip() for part in _SPLIT.split(flat) if part.strip()]


def _snippet(clause: str, start: int) -> str:
    left = max(0, start - 50)
    text = re.sub(r"\s+", " ", clause[left : start + 70]).strip()
    if left > 0 and " " in text:
        text = text.split(" ", 1)[1]
    return text


def _thresholds(clause: str) -> list[dict[str, Any]]:
    """Quoted threshold values of one clause, in order, with the comparator the wording gives."""
    found: list[dict[str, Any]] = []
    taken: list[tuple[int, int]] = []
    for match in _PAIR.finditer(clause):
        taken.append(match.span())
        found.append(
            {
                "start": match.start(),
                "end": match.end(),
                "values": {_num(match.group("mm")), _num(match.group("mv"))},
                "label": f"{match.group('mm')} mm",
                "unit": "mm",
            }
        )
    for match in _THRESHOLD.finditer(clause):
        if any(a <= match.start() < b for a, b in taken):
            continue
        unit = "years" if match.group("unit").lower().startswith("year") else match.group("unit")
        value = _num(match.group("val"))
        values = {value}
        if unit == "mV":
            values.add(round(value * 10, 6))
        found.append(
            {
                "start": match.start(),
                "end": match.end(),
                "values": values,
                "label": f"{match.group('val')} {unit}",
                "unit": "mm" if unit == "mV" else unit,
            }
        )
    found.sort(key=lambda row: row["start"])
    previous_end = 0
    previous_cmp = ""
    for row in found:
        window = clause[previous_end : row["start"]].lower()
        tail = clause[row["end"] : row["end"] + 24].lower()
        best = ("", -1)
        for name, pattern in _CUES:
            for hit in pattern.finditer(window):
                if hit.start() > best[1]:
                    best = (name, hit.start())
        comparator = best[0]
        if not comparator and row["unit"] == "years":
            if re.match(r"\s*(?:of age|old)?\s*(?:and|or) (?:older|over)", tail):
                comparator = "ge"
        if not comparator and not re.search(r"except|whom|however|but\b", window):
            comparator = previous_cmp
        row["comparator"] = comparator
        row["snippet"] = _snippet(clause, row["start"])
        previous_end = row["end"]
        previous_cmp = comparator
    return found


def _formula_comparisons(formula: str) -> list[tuple[str, float]]:
    rows: list[tuple[str, float]] = []
    for match in _FORMULA_CMP.finditer(formula):
        rows.append((match.group("op"), _num(match.group("num"))))
    for match in _FORMULA_CMP_REV.finditer(formula):
        rows.append((match.group("op"), _num(match.group("num"))))
    return rows


def _formula_numbers(formula: str) -> set[float]:
    return {_num(item) for item in re.findall(r"(?<![\w.])\d+(?:\.\d+)?", formula)}


def _encoded_formula(graph: Any, rule_id: str) -> str:
    """The Rule formula plus the formulas of the Rules it is built from."""
    seen: set[str] = set()
    todo = [rule_id]
    parts: list[str] = []
    while todo:
        current = todo.pop()
        if current in seen or not graph.G.has_node(current):
            continue
        seen.add(current)
        data = graph.G.nodes[current]
        if current == rule_id or str(data.get("type") or "") == "Rule":
            parts.append(str(data.get("formula") or ""))
            todo.extend(str(src) for src in graph.G.predecessors(current))
    return " \n ".join(parts)


def _lead_branches(clause: str) -> list[tuple[str, str]]:
    """(label, kind) for the lead/population branches a clause states."""
    low = clause.lower()
    rows: list[tuple[str, str]] = []
    if re.search(r"\b(?:all )?other leads\b", low):
        rows.append(("all other leads", "other_leads"))
    if re.search(r"\bv3r\b|\bv4r\b", low):
        rows.append(("V3R/V4R", "right_leads"))
    if re.search(r"\bv7\b|\bv8\b|\bv9\b", low):
        rows.append(("V7-V9", "posterior_leads"))
    if re.search(r"\bwomen\b|\bfemales?\b", low):
        rows.append(("women", "women"))
    if re.search(r"\bmen\b|\bmales?\b", low):
        rows.append(("men", "men"))
    return rows


def _branch_encoded(kind: str, formula: str) -> bool:
    if kind == "other_leads":
        leads = {m.group("lead") for m in _LEAD_FEATURE.finditer(formula)}
        return bool(leads - {"V2", "V3"})
    if kind == "right_leads":
        return bool(re.search(r"(?<![A-Za-z0-9])V[34]R(?![A-Za-z0-9])", formula))
    if kind == "posterior_leads":
        return bool(re.search(r"(?<![A-Za-z0-9])V[789](?![0-9])", formula))
    if kind == "women":
        return bool(re.search(r"['\"]F['\"]|female", formula, re.IGNORECASE))
    if kind == "men":
        return bool(re.search(r"['\"]M['\"]|(?<![a-z])male", formula, re.IGNORECASE))
    return True


def _fmt(value: float) -> str:
    return f"{value:g}"


def quoted_branch_flags(graph: Any, spans_for: SpansFor) -> list[dict[str, Any]]:
    """Quoted thresholds, comparators and branches a Rule formula does not encode."""
    rows: list[dict[str, Any]] = []
    for name, data in graph.G.nodes(data=True):
        if str(data.get("type") or "") != "Rule":
            continue
        quotes = spans_for(str(name), coerce_sources(data.get("sources")))
        if not quotes:
            continue
        formula = _encoded_formula(graph, str(name))
        numbers = _formula_numbers(formula)
        compared = _formula_comparisons(formula)
        issues: list[str] = []
        seen_values: set[tuple[str, str]] = set()
        seen_branch: set[str] = set()
        for quote in quotes:
            for clause in _clauses(quote):
                for row in _thresholds(clause):
                    label = row["label"]
                    values = row["values"]
                    in_formula = sorted(v for v in values if v in numbers)
                    key = (label, row["comparator"])
                    if key in seen_values:
                        continue
                    seen_values.add(key)
                    if not in_formula:
                        issues.append(f'quoted threshold {label} is not in the formula: "{row["snippet"]}"')
                        continue
                    expected = row["comparator"]
                    if not expected:
                        continue
                    ops = {_OP_CLASS[op] for op, num in compared if num in values and op in _OP_CLASS}
                    if not ops:
                        continue
                    wants_strict = expected in _STRICT
                    if not any((op in _STRICT) == wants_strict for op in ops):
                        symbol = {"ge": ">=", "gt": ">", "le": "<=", "lt": "<"}[expected]
                        used = ", ".join(sorted({{"ge": ">=", "gt": ">", "le": "<=", "lt": "<"}[op] for op in ops}))
                        issues.append(
                            f'quoted {label} needs {symbol} but the formula uses {used}: "{row["snippet"]}"'
                        )
                for branch, kind in _lead_branches(clause):
                    if kind in seen_branch or _branch_encoded(kind, formula):
                        continue
                    seen_branch.add(kind)
                    issues.append(
                        f'quoted branch "{branch}" has no clause in the formula: "{_snippet(clause, 0)}"'
                    )
        for issue in issues:
            rows.append({"check": BRANCH_CHECK, "item": str(name), "issue": issue, "severity": "high"})
    return rows


# ---------------------------------------------------------------------------------------------
# condition_without_tree

_CONDITION_CUE = re.compile(r"\b(?:defin(?:ed|ition|es)|criteri(?:a|on)|diagnos(?:is|ed|e|tic))\b", re.IGNORECASE)


def _condition_name(node_id: str) -> bool:
    low = node_id.lower()
    return "_definition" in low or "_criteria" in low or low.endswith("_context")


def _literature(sources: Iterable[str]) -> list[str]:
    return [sid for sid in sources if "/" in sid]


def condition_without_tree_flags(
    graph: Any, spans_for: SpansFor, title_for: Callable[[str], str]
) -> list[dict[str, Any]]:
    """Qualifiers that define a named condition while no Diagnosis cites the same sections.

    The condition cue is a definition/criteria word in a cited quote or in a cited section title.
    """
    diagnoses = [
        set(coerce_sources(data.get("sources")))
        for _name, data in graph.G.nodes(data=True)
        if str(data.get("type") or "") == "Diagnosis"
    ]
    rows: list[dict[str, Any]] = []
    for name, data in graph.G.nodes(data=True):
        if str(data.get("type") or "") != "Qualifier" or not _condition_name(str(name)):
            continue
        sources = coerce_sources(data.get("sources"))
        cited = _literature(sources)
        if not cited:
            continue
        quotes = spans_for(str(name), sources) or [str(data.get("text") or ""), str(data.get("description") or "")]
        if not any(_CONDITION_CUE.search(text) for text in [*quotes, *(title_for(sid) for sid in cited)]):
            continue
        if any(set(cited) <= covered for covered in diagnoses):
            continue
        rows.append(
            {
                "check": CONDITION_CHECK,
                "item": str(name),
                "issue": (
                    f"{name} defines a condition from {', '.join(cited)} but no Diagnosis cites those sections"
                ),
                "severity": "high",
            }
        )
    return rows


def reason_quotes_span(reason: str, quotes: Iterable[str], *, minimum: int = 20) -> bool:
    """True when the reason repeats at least ``minimum`` consecutive characters of a cited quote."""

    def norm(text: str) -> str:
        return re.sub(r"\s+", " ", str(text or "")).strip().lower()

    wanted = norm(reason)
    if len(wanted) < minimum:
        return False
    for quote in quotes:
        body = norm(quote)
        for start in range(0, len(wanted) - minimum + 1):
            if wanted[start : start + minimum] in body:
                return True
    return False


# ---------------------------------------------------------------------------------------------
# rule_target_generic

TERRITORY = re.compile(
    r"\b(?:lad|left anterior descending|anterior|inferior|rca|right coronary|circumflex|lcx|cx|"
    r"posterolateral|posterior|lateral|septal|left main|right ventricular|apical|proximal|distal|"
    r"diagonal|basal|inferobasal)\b",
    re.IGNORECASE,
)


def _words(text: str) -> str:
    return str(text or "").replace("_", " ")


def _names_territory(*texts: str) -> bool:
    return any(TERRITORY.search(_words(text)) for text in texts)


def rule_target_generic_flags(graph: Any, title_for: Callable[[str], str]) -> list[dict[str, Any]]:
    """Rules whose section/name names a territory but whose only ``results_in`` target is generic."""
    rows: list[dict[str, Any]] = []
    for name, data in graph.G.nodes(data=True):
        if str(data.get("type") or "") != "Rule":
            continue
        targets = [
            str(dst)
            for _src, dst, edge in graph.G.out_edges(name, data=True)
            if str(edge.get("relationship") or edge.get("relation") or "") == "results_in"
            and str(graph.G.nodes[dst].get("type") or "") == "Diagnosis"
        ]
        if not targets:
            continue
        titles = [title_for(sid) for sid in _literature(coerce_sources(data.get("sources")))]
        if not _names_territory(str(name), str(data.get("Name") or ""), *titles):
            continue
        if any(_names_territory(t, str(graph.G.nodes[t].get("Name") or "")) for t in targets):
            continue
        rows.append(
            {
                "check": TARGET_CHECK,
                "item": str(name),
                "issue": (
                    f"{name} names a territory but results_in only {', '.join(sorted(targets))}; "
                    "add a territory Diagnosis (subtype_of the hub) as its target"
                ),
                "severity": "high",
            }
        )
    return rows


# ---------------------------------------------------------------------------------------------
# exact_zero_equality


def _is_zero(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and not isinstance(node.value, bool) and node.value == 0


def exact_zero_equality_flags(graph: Any) -> list[dict[str, Any]]:
    """``feature == 0`` / ``!= 0`` on a measured float ECG feature never holds on real signals."""
    rows: list[dict[str, Any]] = []
    for name, data in graph.G.nodes(data=True):
        formula = str(data.get("formula") or "").strip()
        if str(data.get("type") or "") not in {"Rule", "Patient", "ECG"} or not formula:
            continue
        try:
            tree = ast.parse(formula, mode="eval")
        except SyntaxError:
            continue
        hits: list[str] = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Compare):
                continue
            sides = [node.left, *node.comparators]
            for index, op in enumerate(node.ops):
                if not isinstance(op, (ast.Eq, ast.NotEq)):
                    continue
                left, right = sides[index], sides[index + 1]
                for feature, zero in ((left, right), (right, left)):
                    if not (_is_zero(zero) and isinstance(feature, ast.Name)):
                        continue
                    target = graph.G.nodes.get(feature.id) if graph.G.has_node(feature.id) else None
                    datatype = target.get("datatype") if target is not None else None
                    kind = str(getattr(datatype, "__name__", datatype) or "").lower()
                    if target is not None and str(target.get("type") or "") == "ECG" and kind == "float":
                        hits.append(feature.id)
        for feature in sorted(set(hits)):
            rows.append(
                {
                    "check": ZERO_CHECK,
                    "item": str(name),
                    "issue": (
                        f"{name} compares measured feature {feature} with == 0 or != 0; "
                        "use a tolerance band (abs(x) <= tol) and cite or mark the tolerance"
                    ),
                    "severity": "high",
                }
            )
    return rows
