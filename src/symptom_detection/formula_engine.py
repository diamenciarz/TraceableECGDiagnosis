"""Closed-grammar formula gate and in-process interpreter (STA-413).

Every knowledge-base formula is checked here and, when it is allowed, evaluated
here. Nothing on this path calls ``eval``, ``exec``, or ``compile``. A missing
operand is Kleene unknown (``None``), not false.
"""

from __future__ import annotations

import ast
import math
import operator
from typing import Any, Mapping

import numpy as np

from symptom_detection.kleene_logic import (
    is_missing_scalar,
    kleene_and_reduce,
    kleene_and_scalar,
    kleene_not_scalar,
    kleene_or_reduce,
    kleene_or_scalar,
)

MAX_CHARS = 4000
MAX_DEPTH = 64
MAX_PARTS = 1000
MAX_INT_ABS = 10**15
MAX_TEXT = 256
MAX_EXPONENT = 8

ALLOWED_GRAMMAR = (
    "Allowed formulas use numbers, text of at most 256 characters, "
    "true/false/none, node names, and/or/not, comparisons including chained "
    "comparisons, in/not in against a literal list, + - * / %, ** with a "
    "literal exponent of at most 8, a if b else c, and calls to abs, min, max, "
    "round, int, float, bool, and to any and all with one argument."
)

ALLOWED_CALLS = frozenset({"abs", "min", "max", "round", "int", "float", "bool", "any", "all"})
_LOWERCASE_LITERALS = {"true": True, "false": False, "none": None}
_CMP = {
    "Eq": operator.eq,
    "NotEq": operator.ne,
    "Lt": operator.lt,
    "LtE": operator.le,
    "Gt": operator.gt,
    "GtE": operator.ge,
}
_BIN = {
    "Add": operator.add,
    "Sub": operator.sub,
    "Mult": operator.mul,
    "Div": operator.truediv,
    "Mod": operator.mod,
}


class FormulaRejected(ValueError):
    """The formula uses a construct the closed grammar does not allow."""

    def __init__(self, construct: str):
        self.construct = str(construct)
        super().__init__(f"{self.construct} is not allowed. {ALLOWED_GRAMMAR}")


def parse_formula(formula: str) -> ast.Expression:
    """Parse one formula without ``eval``, ``exec``, or ``compile``.

    Syntax problems raise ``SyntaxError`` (with ``offset``). Constructs outside
    the closed grammar raise ``FormulaRejected``. Bracket depth is scanned
    before the recursive parser so a deep formula never grows the call stack.
    """
    text = str(formula)
    if _bracket_depth(text) > MAX_DEPTH:
        raise FormulaRejected("nesting deeper than 64")
    try:
        return _Parser(text).parse()
    except RecursionError as exc:
        raise FormulaRejected("nesting deeper than 64") from exc


def check_formula(formula: str) -> ast.Expression:
    """Raise ``FormulaRejected`` when ``formula`` is outside the grammar.

    A syntax error propagates as ``SyntaxError`` so a builder can name the
    column. ``evaluate_formula`` turns that into unknown.
    """
    if not isinstance(formula, str):
        raise FormulaRejected("a non-text formula")
    if len(formula) > MAX_CHARS:
        raise FormulaRejected("a formula longer than 4000 characters")
    if _bracket_depth(formula) > MAX_DEPTH:
        raise FormulaRejected("nesting deeper than 64")
    try:
        tree = parse_formula(formula)
    except RecursionError as exc:
        raise FormulaRejected("nesting deeper than 64") from exc
    if not isinstance(tree, ast.Expression):
        raise FormulaRejected("invalid syntax")
    stack: list[tuple[ast.AST, int, str]] = [(tree.body, 1, "expr")]
    parts = 0
    while stack:
        node, depth, role = stack.pop()
        if depth > MAX_DEPTH:
            raise FormulaRejected("nesting deeper than 64")
        parts += 1
        if parts > MAX_PARTS:
            raise FormulaRejected("more than 1000 parts")
        _check_node(node, role, stack, depth)
    return tree


def evaluate_formula(formula: str, variables: Mapping[str, Any] | None = None) -> Any:
    """Evaluate one allowed formula. Unknown is ``None``.

    ``FormulaRejected`` propagates. A syntax error, ``RecursionError``, and any
    other runtime failure become unknown rather than false.
    """
    try:
        tree = check_formula(formula)
    except SyntaxError as exc:
        raise FormulaRejected("invalid syntax") from exc
    env = {str(key): _normalize(value) for key, value in dict(variables or {}).items()}
    try:
        return _eval(tree.body, env)
    except FormulaRejected:
        raise
    except RecursionError:
        return None
    except Exception:
        return None


class _MarkedSyntax(SyntaxError):
    def __init__(self, message: str, column: int):
        super().__init__(message)
        self.offset = int(column)


def _tokenize(text: str) -> list[tuple[str, Any, int]]:
    tokens: list[tuple[str, Any, int]] = []
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char.isspace():
            index += 1
            continue
        column = index + 1
        if char in {"'", '"'}:
            value, index = _read_string(text, index)
            tokens.append(("STR", value, column))
            continue
        if char.isalpha() or char == "_":
            end = index + 1
            while end < length and (text[end].isalnum() or text[end] == "_"):
                end += 1
            word = text[index:end]
            if end < length and text[end] in {"'", '"'}:
                if "f" in word.lower():
                    raise FormulaRejected("an f-string")
                raise FormulaRejected("a string prefix")
            tokens.append(("NAME", word, column))
            index = end
            continue
        if char.isdigit() or (char == "." and index + 1 < length and text[index + 1].isdigit()):
            value, index = _read_number(text, index)
            tokens.append(("NUM", value, column))
            continue
        pair = text[index : index + 2]
        if pair == "//":
            raise FormulaRejected("floor division")
        if pair == ":=":
            raise FormulaRejected("a walrus operator")
        if pair in {"**", "==", "!=", "<=", ">="}:
            tokens.append(("OP", pair, column))
            index += 2
            continue
        if char in "+-*/%<>()[]{},:=.":
            tokens.append(("OP", char, column))
            index += 1
            continue
        if char in {"&", "|", "^", "~"}:
            raise FormulaRejected("a bitwise operator")
        if char == "@":
            raise FormulaRejected("a matrix multiply")
        raise _MarkedSyntax("invalid syntax", column)
    tokens.append(("END", "", length + 1))
    return tokens


def _read_string(text: str, index: int) -> tuple[str, int]:
    quote = text[index]
    column = index + 1
    index += 1
    chars: list[str] = []
    escapes = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", "'": "'", '"': '"'}
    while index < len(text):
        char = text[index]
        if char == "\\":
            if index + 1 >= len(text):
                raise _MarkedSyntax("unterminated string literal", column)
            chars.append(escapes.get(text[index + 1], text[index + 1]))
            index += 2
            continue
        if char == quote:
            return "".join(chars), index + 1
        if char == "\n":
            raise _MarkedSyntax("unterminated string literal", column)
        chars.append(char)
        index += 1
    raise _MarkedSyntax("unterminated string literal", column)


def _read_number(text: str, index: int) -> tuple[int | float, int]:
    start = index
    length = len(text)
    saw_dot = False
    saw_exp = False
    while index < length:
        char = text[index]
        if char == "_":
            index += 1
            continue
        if char.isdigit():
            index += 1
            continue
        if char == "." and not saw_dot and not saw_exp:
            saw_dot = True
            index += 1
            continue
        if char in {"e", "E"} and not saw_exp:
            saw_exp = True
            index += 1
            if index < length and text[index] in {"+", "-"}:
                index += 1
            continue
        break
    raw = text[start:index].replace("_", "")
    if raw in {"", ".", "+", "-"} or raw.endswith(("e", "E", "+", "-")):
        raise _MarkedSyntax("invalid syntax", start + 1)
    if any(mark in raw for mark in (".", "e", "E")):
        try:
            return float(raw), index
        except ValueError as exc:
            raise _MarkedSyntax("invalid syntax", start + 1) from exc
    return int(raw), index


def _keyword_at(text: str, index: int, word: str) -> bool:
    if not text.startswith(word, index):
        return False
    before = text[index - 1] if index else ""
    after_at = index + len(word)
    after = text[after_at] if after_at < len(text) else ""
    return not (before.isalnum() or before == "_") and not (after.isalnum() or after == "_")


class _Parser:
    """Recursive-descent parser for the closed formula grammar."""

    def __init__(self, text: str):
        self.text = text
        self.tokens = _tokenize(text)
        self.index = 0

    def parse(self) -> ast.Expression:
        if self._at("END"):
            raise _MarkedSyntax("invalid syntax", 1)
        body = self._test()
        if not self._at("END"):
            raise _MarkedSyntax("invalid syntax", self._peek()[2])
        return ast.fix_missing_locations(ast.Expression(body=body))

    def _peek(self) -> tuple[str, Any, int]:
        return self.tokens[self.index]

    def _at(self, kind: str, value: str | None = None) -> bool:
        token = self._peek()
        if token[0] != kind:
            return False
        return value is None or token[1] == value

    def _take(self, kind: str, value: str | None = None) -> tuple[str, Any, int]:
        if not self._at(kind, value):
            token = self._peek()
            if token[0] == "END" and value == ")":
                raise _MarkedSyntax("'(' was never closed", token[2])
            raise _MarkedSyntax("invalid syntax", token[2])
        token = self._peek()
        self.index += 1
        return token

    def _next_is_name(self, word: str) -> bool:
        if self.index + 1 >= len(self.tokens):
            return False
        kind, value, _column = self.tokens[self.index + 1]
        return kind == "NAME" and value == word

    def _test(self) -> ast.AST:
        body = self._or()
        if self._at("NAME", "if"):
            self.index += 1
            test = self._or()
            if not self._at("NAME", "else"):
                raise _MarkedSyntax("invalid syntax", self._peek()[2])
            self.index += 1
            return ast.IfExp(test=test, body=body, orelse=self._test())
        return body

    def _or(self) -> ast.AST:
        return self._fold("or", ast.Or, self._and)

    def _and(self) -> ast.AST:
        return self._fold("and", ast.And, self._not)

    def _fold(self, word: str, op: type, lower) -> ast.AST:
        values = [lower()]
        while self._at("NAME", word):
            self.index += 1
            values.append(lower())
        if len(values) == 1:
            return values[0]
        return ast.BoolOp(op=op(), values=values)

    def _not(self) -> ast.AST:
        if self._at("NAME", "not") and not self._next_is_name("in"):
            self.index += 1
            return ast.UnaryOp(op=ast.Not(), operand=self._not())
        return self._comparison()

    def _comparison(self) -> ast.AST:
        left = self._arith()
        ops: list[ast.cmpop] = []
        comparators: list[ast.AST] = []
        while True:
            op = self._comparison_op()
            if op is None:
                break
            ops.append(op)
            comparators.append(self._arith())
        if not ops:
            return left
        return ast.Compare(left=left, ops=ops, comparators=comparators)

    def _comparison_op(self) -> ast.cmpop | None:
        mapping = {
            "==": ast.Eq,
            "!=": ast.NotEq,
            "<": ast.Lt,
            "<=": ast.LtE,
            ">": ast.Gt,
            ">=": ast.GtE,
        }
        if self._at("OP") and self._peek()[1] in mapping:
            op = mapping[self._peek()[1]]()
            self.index += 1
            return op
        if self._at("NAME", "in"):
            self.index += 1
            return ast.In()
        if self._at("NAME", "not") and self._next_is_name("in"):
            self.index += 2
            return ast.NotIn()
        if self._at("NAME", "is"):
            raise FormulaRejected("an identity comparison")
        return None

    def _arith(self) -> ast.AST:
        return self._binary(self._term, {"+": ast.Add, "-": ast.Sub})

    def _term(self) -> ast.AST:
        return self._binary(self._factor, {"*": ast.Mult, "/": ast.Div, "%": ast.Mod})

    def _binary(self, lower, ops: dict[str, type]) -> ast.AST:
        left = lower()
        while self._at("OP") and self._peek()[1] in ops:
            op = ops[self._peek()[1]]()
            self.index += 1
            left = ast.BinOp(left=left, op=op, right=lower())
        return left

    def _factor(self) -> ast.AST:
        if self._at("OP", "+"):
            self.index += 1
            return ast.UnaryOp(op=ast.UAdd(), operand=self._factor())
        if self._at("OP", "-"):
            self.index += 1
            return ast.UnaryOp(op=ast.USub(), operand=self._factor())
        return self._power()

    def _power(self) -> ast.AST:
        left = self._primary()
        if self._at("OP", "**"):
            self.index += 1
            return ast.BinOp(left=left, op=ast.Pow(), right=self._factor())
        return left

    def _primary(self) -> ast.AST:
        node = self._atom()
        while True:
            if self._at("OP", "."):
                raise FormulaRejected("an attribute")
            if self._at("OP", "["):
                raise FormulaRejected("a subscript")
            if self._at("OP", "("):
                node = self._call(node)
                continue
            return node

    def _atom(self) -> ast.AST:
        if self._at("OP", "("):
            return self._group()
        if self._at("OP", "["):
            return self._list()
        if self._at("OP", "{"):
            self._brace()
        if self._at("NUM"):
            token = self._take("NUM")
            return ast.Constant(value=token[1])
        if self._at("STR"):
            token = self._take("STR")
            return ast.Constant(value=token[1])
        if self._at("NAME"):
            word = str(self._peek()[1])
            if word == "lambda":
                raise FormulaRejected("a lambda")
            if word in {"await", "yield"}:
                raise FormulaRejected(word)
            self.index += 1
            if word == "True":
                return ast.Constant(value=True)
            if word == "False":
                return ast.Constant(value=False)
            if word == "None":
                return ast.Constant(value=None)
            return ast.Name(id=word, ctx=ast.Load())
        raise _MarkedSyntax("invalid syntax", self._peek()[2])

    def _group(self) -> ast.AST:
        opener = self._take("OP", "(")
        if self._has_word("for", opener[2] - 1, "(", ")"):
            raise FormulaRejected("a generator")
        if self._at("OP", ")"):
            self.index += 1
            return ast.Tuple(elts=[], ctx=ast.Load())
        expr = self._test()
        if self._at("OP", ","):
            raise FormulaRejected("a tuple")
        if self._at("END"):
            raise _MarkedSyntax("'(' was never closed", opener[2])
        self._take("OP", ")")
        return expr

    def _list(self) -> ast.AST:
        opener = self._take("OP", "[")
        if self._has_word("for", opener[2] - 1, "[", "]"):
            raise FormulaRejected("a comprehension")
        elements: list[ast.AST] = []
        if not self._at("OP", "]"):
            while True:
                elements.append(self._test())
                if not self._at("OP", ","):
                    break
                self.index += 1
                if self._at("OP", "]"):
                    break
        if self._at("END"):
            raise _MarkedSyntax("'[' was never closed", opener[2])
        self._take("OP", "]")
        return ast.List(elts=elements, ctx=ast.Load())

    def _brace(self) -> None:
        opener = self._take("OP", "{")
        start = opener[2] - 1
        if self._at("OP", "}"):
            raise FormulaRejected("a dict literal")
        if self._has_word("for", start, "{", "}"):
            raise FormulaRejected("a comprehension")
        if self._has_colon(start):
            raise FormulaRejected("a dict literal")
        raise FormulaRejected("a set literal")

    def _call(self, func: ast.AST) -> ast.AST:
        self._take("OP", "(")
        args: list[ast.AST] = []
        if not self._at("OP", ")"):
            while True:
                if self._at("OP", "*") or self._at("OP", "**"):
                    raise FormulaRejected("a starred argument")
                if self._at("NAME") and self._next_is_op("="):
                    raise FormulaRejected("a keyword argument")
                args.append(self._test())
                if not self._at("OP", ","):
                    break
                self.index += 1
                if self._at("OP", ")"):
                    break
        if self._at("END"):
            raise _MarkedSyntax("'(' was never closed", self._peek()[2])
        self._take("OP", ")")
        return ast.Call(func=func, args=args, keywords=[])

    def _next_is_op(self, value: str) -> bool:
        if self.index + 1 >= len(self.tokens):
            return False
        kind, found, _column = self.tokens[self.index + 1]
        return kind == "OP" and found == value

    def _has_word(self, word: str, start: int, open_char: str, close_char: str) -> bool:
        return self._scan(start, open_char, close_char, word=word)

    def _has_colon(self, start: int) -> bool:
        return self._scan(start, "{", "}", colon=True)

    def _scan(self, start: int, open_char: str, close_char: str, *, word: str = "", colon: bool = False) -> bool:
        depth = 0
        quote = ""
        escaped = False
        index = start
        while index < len(self.text):
            char = self.text[index]
            if quote:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == quote:
                    quote = ""
                index += 1
                continue
            if char in {"'", '"'}:
                quote = char
                index += 1
                continue
            if char == open_char:
                depth += 1
            elif char == close_char:
                depth -= 1
                if depth == 0:
                    return False
            elif depth == 1 and colon and char == ":":
                return True
            elif depth == 1 and word and _keyword_at(self.text, index, word):
                return True
            index += 1
        return False


def _bracket_depth(text: str) -> int:
    depth = 0
    maximum = 0
    quote = ""
    escaped = False
    for char in text:
        if quote:
            if escaped:
                escaped = False
                continue
            if char == "\\":
                escaped = True
                continue
            if char == quote:
                quote = ""
            continue
        if char in {"'", '"'}:
            quote = char
            continue
        if char in "([{":
            depth += 1
            if depth > maximum:
                maximum = depth
        elif char in ")]}":
            depth = max(0, depth - 1)
    return maximum


def _check_node(node: ast.AST, role: str, stack: list[tuple[ast.AST, int, str]], depth: int) -> None:
    def push(child: ast.AST, child_role: str = "expr") -> None:
        stack.append((child, depth + 1, child_role))

    if isinstance(node, ast.Name):
        if node.id.startswith("__") and node.id.endswith("__"):
            raise FormulaRejected("a dunder name")
        return
    if isinstance(node, ast.Constant):
        _check_constant(node)
        return
    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.Not, ast.UAdd, ast.USub)):
            raise FormulaRejected("a bitwise operator")
        push(node.operand)
        return
    if isinstance(node, ast.BoolOp):
        if not isinstance(node.op, (ast.And, ast.Or)):
            raise FormulaRejected("a boolean operator")
        for value in node.values:
            push(value)
        return
    if isinstance(node, ast.BinOp):
        _check_binop(node)
        push(node.left)
        push(node.right)
        return
    if isinstance(node, ast.Compare):
        _check_compare(node, push)
        return
    if isinstance(node, ast.IfExp):
        push(node.test)
        push(node.body)
        push(node.orelse)
        return
    if isinstance(node, ast.Call):
        _check_call(node, push)
        return
    if isinstance(node, ast.List):
        if role == "in_list":
            for elt in node.elts:
                if not isinstance(elt, ast.Constant):
                    raise FormulaRejected("in against a non-literal list")
                push(elt)
            return
        if role == "call_list":
            for elt in node.elts:
                push(elt)
            return
        raise FormulaRejected("a list literal")
    if isinstance(node, ast.Tuple):
        raise FormulaRejected("a tuple")
    if isinstance(node, ast.Dict):
        raise FormulaRejected("a dict literal")
    if isinstance(node, ast.Set):
        raise FormulaRejected("a set literal")
    if isinstance(node, ast.Attribute):
        raise FormulaRejected("an attribute")
    if isinstance(node, ast.Subscript):
        raise FormulaRejected("a subscript")
    if isinstance(node, ast.Lambda):
        raise FormulaRejected("a lambda")
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp)):
        raise FormulaRejected("a comprehension")
    if isinstance(node, ast.GeneratorExp):
        raise FormulaRejected("a generator")
    if isinstance(node, ast.JoinedStr):
        raise FormulaRejected("an f-string")
    if isinstance(node, ast.NamedExpr):
        raise FormulaRejected("a walrus operator")
    if isinstance(node, ast.Starred):
        raise FormulaRejected("a starred argument")
    if isinstance(node, ast.keyword):
        raise FormulaRejected("a keyword argument")
    raise FormulaRejected(f"a {type(node).__name__}")


def _check_constant(node: ast.Constant) -> None:
    value = node.value
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, str):
        if len(value) > MAX_TEXT:
            raise FormulaRejected("a text literal longer than 256 characters")
        return
    if isinstance(value, int):
        if abs(value) > MAX_INT_ABS:
            raise FormulaRejected("an integer literal above 1e15")
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise FormulaRejected("a non-finite number")
        return
    raise FormulaRejected("a literal")


def _check_binop(node: ast.BinOp) -> None:
    if isinstance(node.op, ast.Pow):
        exponent = _exponent_literal(node.right)
        if exponent is None or abs(exponent) > MAX_EXPONENT:
            raise FormulaRejected("a power whose exponent is not a literal of at most 8")
    elif not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod)):
        raise FormulaRejected("a bitwise operator")
    if _contains_text_constant(node.left) or _contains_text_constant(node.right):
        raise FormulaRejected("text in arithmetic")


def _contains_text_constant(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _contains_text_constant(node.operand)
    return False


def _exponent_literal(node: ast.AST) -> float | None:
    sign = 1.0
    current = node
    if isinstance(current, ast.UnaryOp) and isinstance(current.op, (ast.UAdd, ast.USub)):
        if isinstance(current.op, ast.USub):
            sign = -1.0
        current = current.operand
    if isinstance(current, ast.Constant) and isinstance(current.value, (int, float)) and not isinstance(current.value, bool):
        if isinstance(current.value, float) and not math.isfinite(current.value):
            return None
        return sign * float(current.value)
    return None


def _check_compare(node: ast.Compare, push) -> None:
    push(node.left)
    for op, comparator in zip(node.ops, node.comparators):
        if isinstance(op, (ast.Is, ast.IsNot)):
            raise FormulaRejected("an identity comparison")
        if isinstance(op, (ast.In, ast.NotIn)):
            if not isinstance(comparator, ast.List):
                raise FormulaRejected("in against a non-literal list")
            push(comparator, "in_list")
            continue
        if not isinstance(op, (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
            raise FormulaRejected("a comparison")
        push(comparator)


def _check_call(node: ast.Call, push) -> None:
    if node.keywords:
        raise FormulaRejected("a keyword argument")
    if any(isinstance(arg, ast.Starred) for arg in node.args):
        raise FormulaRejected("a starred argument")
    if isinstance(node.func, ast.Attribute):
        raise FormulaRejected("an attribute")
    if not isinstance(node.func, ast.Name):
        raise FormulaRejected("a call")
    name = node.func.id
    if name not in ALLOWED_CALLS:
        raise FormulaRejected(f"a call to {name}")
    argc = len(node.args)
    if name in {"any", "all"} and argc != 1:
        raise FormulaRejected(f"a call to {name} with {argc} arguments")
    if name in {"abs", "int", "float", "bool"} and argc != 1:
        raise FormulaRejected(f"a call to {name} with {argc} arguments")
    if name == "round" and argc not in {1, 2}:
        raise FormulaRejected(f"a call to round with {argc} arguments")
    if name in {"min", "max"} and argc < 1:
        raise FormulaRejected(f"a call to {name} with {argc} arguments")
    push(node.func)
    if name in {"any", "all", "min", "max"} and argc == 1 and isinstance(node.args[0], ast.List):
        push(node.args[0], "call_list")
        return
    for arg in node.args:
        push(arg)


def _eval(node: ast.AST, env: dict[str, Any]) -> Any:
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        return _LOWERCASE_LITERALS.get(node.id)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or node.value is None or isinstance(node.value, str):
            return node.value
        if isinstance(node.value, (int, float)):
            return node.value
        return None
    if isinstance(node, ast.UnaryOp):
        value = _eval(node.operand, env)
        if isinstance(node.op, ast.Not):
            return _apply_unary(kleene_not_scalar, value)
        if isinstance(node.op, ast.UAdd):
            return _apply_unary(_unary_plus, value)
        if isinstance(node.op, ast.USub):
            return _apply_unary(_unary_minus, value)
        return None
    if isinstance(node, ast.BoolOp):
        values = [_eval(item, env) for item in node.values]
        if not values:
            return None
        fold = _and if isinstance(node.op, ast.And) else _or
        acc = values[0]
        for item in values[1:]:
            acc = fold(acc, item)
        return acc
    if isinstance(node, ast.BinOp):
        left = _eval(node.left, env)
        right = _eval(node.right, env)
        name = type(node.op).__name__
        if name == "Pow":
            return _apply_binary(_pow, left, right)
        if name not in _BIN:
            return None
        return _apply_binary(lambda a, b, op=name: _arith(op, a, b), left, right)
    if isinstance(node, ast.Compare):
        return _compare(node, env)
    if isinstance(node, ast.IfExp):
        test = _eval(node.test, env)
        body = _eval(node.body, env)
        orelse = _eval(node.orelse, env)
        return _where(test, body, orelse)
    if isinstance(node, ast.Call):
        args = [_eval(arg, env) for arg in node.args]
        if not isinstance(node.func, ast.Name):
            return None
        return _call(node.func.id, args)
    if isinstance(node, ast.List):
        return [_eval(elt, env) for elt in node.elts]
    return None


def _compare(node: ast.Compare, env: dict[str, Any]) -> Any:
    left = _eval(node.left, env)
    flags: list[Any] = []
    for op, comparator in zip(node.ops, node.comparators):
        right = _eval(comparator, env)
        name = type(op).__name__
        if name in {"In", "NotIn"}:
            flags.append(_membership(left, right, negate=name == "NotIn"))
        else:
            flags.append(_apply_binary(lambda a, b, op=name: _cmp_scalar(a, op, b), left, right))
        left = right
    acc = flags[0] if flags else None
    for flag in flags[1:]:
        acc = _and(acc, flag)
    return acc


def _call(name: str, args: list[Any]) -> Any:
    if name == "abs":
        return _apply_unary(_abs, args[0])
    if name == "bool":
        return _apply_unary(_as_bool, args[0])
    if name == "int":
        return _apply_unary(_as_int, args[0])
    if name == "float":
        return _apply_unary(_num, args[0])
    if name == "round":
        digits = args[1] if len(args) == 2 else None
        if _is_arr(args[0]) or _is_arr(digits):
            return _apply_binary(lambda value, places: _round(value, places), args[0], 0 if digits is None else digits)
        return _round(args[0], digits)
    if name == "any":
        return _any(args[0])
    if name == "all":
        return _all(args[0])
    if name in {"min", "max"}:
        return _minmax(args, prefer_low=name == "min")
    return None


def _where(test: Any, body: Any, orelse: Any) -> Any:
    if _is_arr(test):
        test_arr = np.asarray(test, dtype=object)
        body_arr = np.asarray(body, dtype=object)
        else_arr = np.asarray(orelse, dtype=object)
        tests, bodies, elses = np.broadcast_arrays(test_arr, body_arr, else_arr)
        out: list[Any] = []
        for flag, taken, skipped in zip(tests.ravel().tolist(), bodies.ravel().tolist(), elses.ravel().tolist()):
            if is_missing_scalar(flag):
                out.append(None)
            else:
                out.append(taken if flag else skipped)
        return _pack(out, tuple(int(n) for n in tests.shape))
    if is_missing_scalar(test):
        return None
    return body if test else orelse


def _and(left: Any, right: Any) -> Any:
    return _apply_binary(kleene_and_scalar, left, right)


def _or(left: Any, right: Any) -> Any:
    return _apply_binary(kleene_or_scalar, left, right)


def _any(obj: Any) -> Any:
    if _is_arr(obj):
        return kleene_or_reduce([_truth(item) for item in np.asarray(obj, dtype=object).ravel().tolist()])
    if isinstance(obj, list):
        if not obj:
            return False
        if any(_is_arr(item) for item in obj):
            acc = obj[0]
            for item in obj[1:]:
                acc = _or(acc, item)
            return acc
        return kleene_or_reduce([_truth(item) for item in obj])
    return None


def _all(obj: Any) -> Any:
    if _is_arr(obj):
        return kleene_and_reduce([_truth(item) for item in np.asarray(obj, dtype=object).ravel().tolist()])
    if isinstance(obj, list):
        if not obj:
            return True
        if any(_is_arr(item) for item in obj):
            acc = obj[0]
            for item in obj[1:]:
                acc = _and(acc, item)
            return acc
        return kleene_and_reduce([_truth(item) for item in obj])
    return None


def _minmax(args: list[Any], *, prefer_low: bool) -> Any:
    values = list(args)
    if len(values) == 1 and isinstance(values[0], list):
        values = list(values[0])
        if not values:
            return None
    if len(values) == 1 and _is_arr(values[0]):
        items = [_normalize_scalar(item) for item in np.asarray(values[0], dtype=object).ravel().tolist()]
        if not items:
            return None
        acc: Any = items[0]
        for item in items[1:]:
            acc = _minmax_scalar(acc, item, prefer_low=prefer_low)
        return acc
    acc = values[0]
    for item in values[1:]:
        acc = _apply_binary(lambda a, b: _minmax_scalar(a, b, prefer_low=prefer_low), acc, item)
    return acc


def _minmax_scalar(left: Any, right: Any, *, prefer_low: bool) -> float | None:
    a = _num(left)
    b = _num(right)
    if a is None or b is None:
        return None
    if prefer_low:
        return a if a <= b else b
    return a if a >= b else b


def _membership(needle: Any, options: Any, *, negate: bool) -> Any:
    if not isinstance(options, (list, tuple)):
        return None
    if _is_arr(needle):
        items = [
            _membership_scalar(item, options, negate=negate)
            for item in np.asarray(needle, dtype=object).ravel().tolist()
        ]
        return _pack(items, tuple(int(n) for n in np.asarray(needle).shape))
    return _membership_scalar(needle, options, negate=negate)


def _membership_scalar(needle: Any, options: list[Any] | tuple[Any, ...], *, negate: bool) -> bool | None:
    if is_missing_scalar(needle) or _is_arr(needle):
        return None
    unknown = False
    for option in options:
        if is_missing_scalar(option):
            unknown = True
            continue
        try:
            matched = needle == option
        except Exception:
            unknown = True
            continue
        if matched is True or matched == True:  # noqa: E712 — numpy scalars compare equal, not identical
            return False if negate else True
    if unknown:
        return None
    return True if negate else False


def _cmp_scalar(left: Any, op: str, right: Any) -> bool | None:
    if is_missing_scalar(left) or is_missing_scalar(right):
        return None
    func = _CMP.get(op)
    if func is None:
        return None
    try:
        return bool(func(left, right))
    except (TypeError, ValueError):
        return None


def _arith(op: str, left: Any, right: Any) -> float | None:
    a = _num(left)
    b = _num(right)
    if a is None or b is None:
        return None
    if op in {"Div", "Mod"} and b == 0:
        return None
    try:
        result = float(_BIN[op](a, b))
    except (OverflowError, ZeroDivisionError, ValueError, ArithmeticError):
        return None
    if not math.isfinite(result):
        return None
    return result


def _pow(left: Any, right: Any) -> float | None:
    a = _num(left)
    b = _num(right)
    if a is None or b is None:
        return None
    if a < 0 and not float(b).is_integer():
        return None
    try:
        result = a ** b
    except (OverflowError, ZeroDivisionError, ValueError, ArithmeticError):
        return None
    if isinstance(result, complex):
        return None
    try:
        result = float(result)
    except (OverflowError, ValueError, TypeError):
        return None
    if not math.isfinite(result):
        return None
    return result


def _abs(value: Any) -> float | None:
    number = _num(value)
    if number is None:
        return None
    return abs(number)


def _unary_plus(value: Any) -> float | None:
    return _num(value)


def _unary_minus(value: Any) -> float | None:
    number = _num(value)
    if number is None:
        return None
    return -number


def _as_int(value: Any) -> float | None:
    number = _num(value)
    if number is None:
        return None
    try:
        return float(int(number))
    except (OverflowError, ValueError):
        return None


def _round(value: Any, digits: Any) -> float | None:
    number = _num(value)
    if number is None:
        return None
    if digits is None:
        try:
            return float(round(number))
        except (OverflowError, ValueError):
            return None
    places = _num(digits)
    if places is None:
        return None
    try:
        return float(round(number, int(places)))
    except (OverflowError, ValueError):
        return None


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if is_missing_scalar(value):
        return None
    if isinstance(value, str):
        return bool(value)
    number = _num(value)
    if number is None:
        return None
    return bool(number)


def _truth(value: Any) -> bool | None:
    return _as_bool(value)


def _num(value: Any) -> float | None:
    if isinstance(value, (bool, np.bool_)):
        return 1.0 if bool(value) else 0.0
    if value is None or isinstance(value, str):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        try:
            number = float(value)
        except (OverflowError, TypeError, ValueError):
            return None
        if not math.isfinite(number):
            return None
        return number
    return None


def _normalize(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            try:
                return _normalize_scalar(value.item())
            except ValueError:
                return None
        items = [_normalize_scalar(item) for item in np.asarray(value, dtype=object).ravel().tolist()]
        return _pack(items, tuple(int(n) for n in value.shape))
    if isinstance(value, (list, tuple)) and not isinstance(value, str):
        return [_normalize(item) for item in value]
    return _normalize_scalar(value)


def _normalize_scalar(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, np.integer, np.floating)):
        try:
            number = float(value)
        except (OverflowError, TypeError, ValueError):
            return None
        if not math.isfinite(number):
            return None
        return number
    return None


def _is_arr(value: Any) -> bool:
    return isinstance(value, np.ndarray) and getattr(value, "ndim", 0) > 0


def _apply_unary(fn, value: Any) -> Any:
    if not _is_arr(value):
        return fn(_normalize_scalar(value) if not isinstance(value, (list, tuple)) else value)
    items = [_normalize_scalar(item) for item in np.asarray(value, dtype=object).ravel().tolist()]
    return _pack([fn(item) for item in items], tuple(int(n) for n in np.asarray(value).shape))


def _apply_binary(fn, left: Any, right: Any) -> Any:
    if not _is_arr(left) and not _is_arr(right):
        return fn(left, right)
    pairs, shape = _pairs(left, right)
    return _pack([fn(a, b) for a, b in pairs], shape)


def _pairs(left: Any, right: Any) -> tuple[list[tuple[Any, Any]], tuple[int, ...]]:
    lhs, rhs = np.broadcast_arrays(np.asarray(left, dtype=object), np.asarray(right, dtype=object))
    return list(zip(lhs.ravel().tolist(), rhs.ravel().tolist())), tuple(int(n) for n in lhs.shape)


def _pack(items: list[Any], shape: tuple[int, ...]) -> Any:
    if not items:
        return np.array([], dtype=object).reshape(shape) if shape else np.array([], dtype=object)
    if any(item is None for item in items):
        return np.array(items, dtype=object).reshape(shape)
    if all(isinstance(item, (bool, np.bool_)) for item in items):
        return np.asarray([bool(item) for item in items], dtype=bool).reshape(shape)
    try:
        numeric = np.asarray(items, dtype=np.float64).reshape(shape)
    except (TypeError, ValueError):
        return np.array(items, dtype=object).reshape(shape)
    if not np.isfinite(numeric).all():
        cleaned = [None if isinstance(item, (int, float)) and not isinstance(item, bool) and not math.isfinite(float(item)) else item for item in items]
        return np.array(cleaned, dtype=object).reshape(shape)
    return numeric
