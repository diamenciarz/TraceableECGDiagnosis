"""Parse numeric cut-offs from rule formulas (shared by graph building and reasoning)."""

from __future__ import annotations

import ast

_CMP_OPS: dict[type[ast.cmpop], str] = {
    ast.Gt: ">",
    ast.GtE: ">=",
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Eq: "==",
    ast.NotEq: "!=",
}
_FLIP_OPS = {">": "<", ">=": "<=", "<": ">", "<=": ">=", "==": "==", "!=": "!="}


def expression_cutoffs(expr: str) -> list[tuple[str, str, float]]:
    if not expr:
        return []
    from symptom_detection.formula_engine import FormulaRejected, parse_formula

    try:
        tree = parse_formula(expr)
    except (SyntaxError, FormulaRejected):
        return []
    found: list[tuple[str, str, float]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            found.extend(_cutoffs_from_compare(node))
    return found


def expression_or_branches(expr: str) -> list[str]:
    """Top-level ``or`` clauses of a boolean formula, else the whole expression."""
    text = str(expr or "").strip()
    if not text:
        return []
    from symptom_detection.formula_engine import FormulaRejected, parse_formula

    try:
        tree = parse_formula(text)
    except (SyntaxError, FormulaRejected):
        return [text]
    body = tree.body
    if isinstance(body, ast.BoolOp) and isinstance(body.op, ast.Or):
        branches = [ast.unparse(value).strip() for value in body.values]
        return [item for item in branches if item]
    return [text]


def _cutoffs_from_compare(node: ast.Compare) -> list[tuple[str, str, float]]:
    found: list[tuple[str, str, float]] = []
    left: ast.AST = node.left
    for op, right in zip(node.ops, node.comparators):
        op_name = _CMP_OPS.get(type(op))
        if op_name is None:
            left = right
            continue
        left_num = _ast_number(left)
        right_num = _ast_number(right)
        if right_num is not None and left_num is None:
            found.append((_feature_text(left), op_name, right_num))
        elif left_num is not None and right_num is None:
            found.append((_feature_text(right), _FLIP_OPS[op_name], left_num))
        left = right
    return found


def _ast_number(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(
        node.value, bool
    ):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _ast_number(node.operand)
        return None if inner is None else -inner
    return None


def _feature_text(node: ast.AST) -> str:
    return ast.unparse(node)


def formula_grouping_error(formula: str) -> str | None:
    """Refuse one frame that mixes ``and`` and ``or`` without a new group.

    STRING tokens are skipped. Parentheses, brackets, and braces open a frame.
    A comma starts a new group inside the current frame, so
    ``max(a and b, c or d)`` and ``any([a or b, c and d])`` are separate
    groups. ``max(a and b or c, d)`` mixes ``and`` and ``or`` in one group.
    """
    text = str(formula or "")
    if not text.strip():
        return None
    try:
        ast.parse(text, mode="eval")
    except SyntaxError:
        return None
    import io
    import tokenize

    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except tokenize.TokenError:
        return None
    frames: list[list[set[str]]] = [[set()]]
    message = (
        "formula_grouping: put parentheses around every group when a formula "
        "combines `and` with `or`, e.g. `(a and b) or c`."
    )

    def _mixed(frame: list[set[str]]) -> bool:
        return any("and" in segment and "or" in segment for segment in frame)

    for tok in tokens:
        if tok.type in {tokenize.STRING, tokenize.COMMENT}:
            continue
        if tok.type == tokenize.OP and tok.string in "([{":
            frames.append([set()])
            continue
        if tok.type == tokenize.OP and tok.string in ")]}":
            if len(frames) == 1:
                continue
            frame = frames.pop()
            if _mixed(frame):
                return message
            continue
        if tok.type == tokenize.OP and tok.string == ",":
            frames[-1].append(set())
            continue
        if tok.type == tokenize.NAME and tok.string in {"and", "or"}:
            frames[-1][-1].add(tok.string)
    if _mixed(frames[0]):
        return message
    return None


def branch_matches_formula(formula: str, branch: str) -> bool:
    """True when ``branch`` is the formula or a contiguous same-operator run."""
    from symptom_detection.formula_engine import FormulaRejected, parse_formula

    try:
        whole = parse_formula(str(formula or ""))
        part = parse_formula(str(branch or ""))
    except (SyntaxError, FormulaRejected, ValueError):
        return False
    if isinstance(whole, ast.Expression):
        whole = whole.body
    if isinstance(part, ast.Expression):
        part = part.body
    if ast.dump(whole) == ast.dump(part):
        return True
    if not isinstance(part, ast.BoolOp) or len(part.values) < 2:
        return False
    op = type(part.op)
    wanted = [ast.dump(value) for value in part.values]
    for node in ast.walk(whole):
        if not isinstance(node, ast.BoolOp) or type(node.op) is not op:
            continue
        if len(node.values) < len(wanted):
            continue
        dumps = [ast.dump(value) for value in node.values]
        width = len(wanted)
        for index in range(len(dumps) - width + 1):
            if dumps[index : index + width] == wanted:
                return True
    return False
