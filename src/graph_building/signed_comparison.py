"""Write-time check: a comparison of signed values between leads needs a polarity or magnitude term.

A signed per-lead measurement (builtin nodes carry ``signed=True``) is positive above its baseline and
negative below. ``A > B`` on two such values from different leads is true for two negative values, for two
values at baseline, and for a difference of 0.01 mm. A source that compares elevation or depression between
leads presupposes the state it compares ("elevated", "depressed", at least a stated size). That state is a term
of the same formula. Nothing here names a lead, a rule, a vessel or a source.
"""

from __future__ import annotations

import ast
from typing import Callable

CHECK_NAME = "signed_comparison_precondition"
_MAX_DEPTH = 8

Resolver = Callable[[str], "tuple[bool, str]"]
"""name -> (is a signed leaf, formula of that node or '')."""


def _names(node: ast.AST) -> set[str]:
    return {item.id for item in ast.walk(node) if isinstance(item, ast.Name)}


def _is_number(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _is_number(node.operand)
    return False


def _pairs(node: ast.Compare) -> list[tuple[ast.AST, ast.AST]]:
    sides = [node.left, *node.comparators]
    return list(zip(sides, sides[1:]))


def _signed(names: set[str], resolve: Resolver) -> set[str]:
    return {name for name in names if resolve(name)[0]}


def _states_a_level(tree: ast.AST, resolve: Resolver, depth: int = 0) -> bool:
    """True when the expression holds a signed value compared with a number."""
    for item in ast.walk(tree):
        if not isinstance(item, ast.Compare):
            continue
        for left, right in _pairs(item):
            if (_is_number(left) and _signed(_names(right), resolve)) or (
                _is_number(right) and _signed(_names(left), resolve)
            ):
                return True
    if depth >= _MAX_DEPTH:
        return False
    for name in _names(tree):
        is_leaf, formula = resolve(name)
        if is_leaf or not formula:
            continue
        try:
            inner = ast.parse(formula, mode="eval")
        except SyntaxError:
            continue
        if _states_a_level(inner, resolve, depth + 1):
            return True
    return False


def _conjuncts(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
        return [part for value in node.values for part in _conjuncts(value)]
    return [node]


def ungated_signed_comparisons(formula: str, resolve: Resolver) -> list[str]:
    """Source text of each between-lead comparison of signed values with no level term in its branch.

    The branch of a comparison is the ``and`` chain around it. Its level term is a comparison, in that chain, of
    one of the compared values with a number, or a node whose own formula states one.
    """
    try:
        tree = ast.parse(str(formula or "").strip(), mode="eval")
    except SyntaxError:
        return []
    found: list[str] = []

    def visit(node: ast.AST, chain: list[ast.AST]) -> None:
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
            terms = _conjuncts(node)
            for term in terms:
                visit(term, terms)
            return
        if isinstance(node, ast.BoolOp):
            for value in node.values:
                visit(value, [value])
            return
        if isinstance(node, ast.Compare):
            for left, right in _pairs(node):
                left_signed = _signed(_names(left), resolve)
                right_signed = _signed(_names(right), resolve)
                if not left_signed or not right_signed or left_signed == right_signed:
                    continue
                compared = left_signed | right_signed
                if not any(_gates(term, compared, resolve) for term in chain if term is not node):
                    found.append(ast.unparse(node))
                    break
            return
        for child in ast.iter_child_nodes(node):
            visit(child, [child])

    visit(tree.body, [tree.body])
    return found


def _gates(term: ast.AST, compared: set[str], resolve: Resolver) -> bool:
    for item in ast.walk(term):
        if not isinstance(item, ast.Compare):
            continue
        for left, right in _pairs(item):
            if _is_number(left) and _names(right) & compared:
                return True
            if _is_number(right) and _names(left) & compared:
                return True
    for name in _names(term) - compared:
        is_leaf, formula = resolve(name)
        if is_leaf or not formula:
            continue
        try:
            inner = ast.parse(formula, mode="eval")
        except SyntaxError:
            continue
        if _states_a_level(inner, resolve, 1):
            return True
    return False


def precondition_error(expressions: list[str]) -> str:
    shown = "; ".join(f"`{text}`" for text in expressions)
    return (
        f"{CHECK_NAME}: {shown} compares signed values (such as ST deviation) between leads with no polarity or "
        "magnitude term. When a source compares elevation or depression between leads, the state it presupposes "
        "(elevation or depression present, e.g. `>= threshold` in the compared leads, in the source's sense) is part "
        "of the same formula. Write it as a comparison of a compared value with that threshold, or as a parent node "
        "that states it, and `and` it into this branch, e.g. `(a > b) and (a >= threshold)`. "
        "A comparator never stands alone."
    )
