"""Constants and operators a formula uses against a named node.

``compared_constants`` is the shared parser (AnomalyDetector probing and the
V7 builder's enum checks). Do not add a second formula walker for that job.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from typing import Any

from kb.patient_datatypes import encode_allowed_values

_ORDERING_OPS = (ast.Lt, ast.LtE, ast.Gt, ast.GtE)
_EQUALITY_MEMBERSHIP_OPS = (ast.Eq, ast.NotEq, ast.In, ast.NotIn)


def _numeric_constant(node: ast.AST) -> float | None:
    """A plain number, including a unary minus. Booleans are not numbers."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _numeric_constant(node.operand)
        if inner is not None:
            return -inner
    return None


def _string_constants(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        found: list[str] = []
        for item in node.elts:
            found.extend(_string_constants(item))
        return found
    return []


def compared_constants(formula: str, name: str) -> tuple[list[float], list[str]]:
    """Numeric and string constants compared directly with ``name`` in ``formula``."""
    from symptom_detection.formula_engine import FormulaRejected, parse_formula

    try:
        tree = parse_formula(str(formula or ""))
    except (SyntaxError, FormulaRejected):
        return [], []
    numbers: list[float] = []
    strings: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare):
            continue
        parts: list[ast.AST] = [node.left, *node.comparators]
        for index, part in enumerate(parts):
            if not isinstance(part, ast.Name) or part.id != name:
                continue
            neighbors: list[ast.AST] = []
            if index > 0:
                neighbors.append(parts[index - 1])
            if index + 1 < len(parts):
                neighbors.append(parts[index + 1])
            for neighbor in neighbors:
                number = _numeric_constant(neighbor)
                if number is not None:
                    numbers.append(number)
                    continue
                strings.extend(_string_constants(neighbor))
    return numbers, strings


def enum_formula_error(
    formula: str,
    enum_nodes: Mapping[str, Sequence[str]],
) -> str | None:
    """Fixable error when ``formula`` misuses an enum Patient node, or None."""
    if not enum_nodes:
        return None
    from symptom_detection.formula_engine import FormulaRejected, parse_formula

    try:
        tree = parse_formula(str(formula or ""))
    except (SyntaxError, FormulaRejected):
        return None
    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare):
            continue
        parts: list[ast.AST] = [node.left, *node.comparators]
        hit_names = [
            part.id
            for part in parts
            if isinstance(part, ast.Name) and part.id in enum_nodes
        ]
        if not hit_names:
            continue
        for op in node.ops:
            if isinstance(op, _ORDERING_OPS):
                name = hit_names[0]
                return (
                    f"enum Patient node {name!r} can only be compared with "
                    "==, !=, in, or not in; ordering comparisons are not allowed."
                )
            if not isinstance(op, _EQUALITY_MEMBERSHIP_OPS):
                name = hit_names[0]
                return (
                    f"enum Patient node {name!r} can only be compared with "
                    "==, !=, in, or not in."
                )
    for name, allowed in enum_nodes.items():
        allowed_list = [str(item) for item in allowed]
        numbers, strings = compared_constants(formula, name)
        bad: list[Any] = [text for text in strings if text not in allowed_list]
        for number in numbers:
            shown = str(int(number)) if float(number).is_integer() else repr(number)
            if shown not in allowed_list:
                bad.append(shown)
        if bad:
            listed = encode_allowed_values(allowed_list)
            return (
                f"formula compares enum Patient node {name!r} with {bad[0]!r}, "
                f"which is not in its allowed values {listed}."
            )
    return None
