/** Color Python-subset formula clauses from live child-card values. */

export type FormulaBinding = {
  value: unknown;
  beatIds?: number[];
};

export type FormulaEnv = Record<string, FormulaBinding>;

export type FormulaSpanKind = "compare" | "name" | "and" | "or" | "not" | "bool" | "expr";

export type FormulaSpan = {
  start: number;
  end: number;
  truth: boolean;
  /** Every value of this name is null. The span is not painted false. */
  missing?: boolean;
  kind: FormulaSpanKind;
};

type TraceLike = {
  node_name: string;
  value: unknown;
  beat_ids?: number[];
  components?: TraceLike[];
};

type TokenKind =
  | "name"
  | "number"
  | "true"
  | "false"
  | "and"
  | "or"
  | "not"
  | "op"
  | "lparen"
  | "rparen"
  | "comma"
  | "eof";

type Token = {
  kind: TokenKind;
  text: string;
  start: number;
  end: number;
};

type AstNode =
  | { kind: "name"; name: string; start: number; end: number }
  | { kind: "number"; value: number; start: number; end: number }
  | { kind: "bool"; value: boolean; start: number; end: number }
  | {
    kind: "unary";
    op: "+" | "-" | "not";
    operand: AstNode;
    start: number;
    end: number;
    opStart: number;
    opEnd: number;
  }
  | {
    kind: "bin";
    op: "+" | "-" | "*" | "/" | "//" | "%" | "**";
    left: AstNode;
    right: AstNode;
    start: number;
    end: number;
  }
  | {
    kind: "compare";
    left: AstNode;
    ops: Array<{ op: string; right: AstNode; opStart: number; opEnd: number }>;
    start: number;
    end: number;
  }
  | {
    kind: "boolop";
    op: "and" | "or";
    values: AstNode[];
    opSpans: Array<{ start: number; end: number }>;
    start: number;
    end: number;
  }
  | {
    kind: "call";
    name: string;
    args: AstNode[];
    start: number;
    end: number;
  }
  | { kind: "paren"; inner: AstNode; start: number; end: number };

type Runtime = {
  values: unknown;
  beatIds?: number[];
  missing?: boolean;
};

const COMPARE_OPS = new Set(["<", ">", "<=", ">=", "==", "!="]);
const ADD_OPS = new Set(["+", "-"]);
const MUL_OPS = new Set(["*", "/", "//", "%"]);

export function collectFormulaEnv(nodes: TraceLike[] | undefined): FormulaEnv {
  const env: FormulaEnv = {};
  const depthByName = new Map<string, number>();

  function walk(node: TraceLike, depth: number): void {
    const previous = depthByName.get(node.node_name);
    if (previous === undefined || depth < previous) {
      env[node.node_name] = { value: node.value, beatIds: node.beat_ids };
      depthByName.set(node.node_name, depth);
    }
    for (const child of node.components ?? []) {
      walk(child, depth + 1);
    }
  }

  for (const node of nodes ?? []) {
    walk(node, 0);
  }
  return env;
}

export function formulaHighlightSpans(formula: string, env: FormulaEnv): FormulaSpan[] | null {
  const text = formula.trim();
  if (!text) {
    return null;
  }
  let ast: AstNode;
  try {
    ast = parseFormula(text);
  } catch {
    return null;
  }
  const cache = new Map<AstNode, Runtime>();
  return collectSpans(ast, env, cache, true).sort((left, right) => left.start - right.start || left.end - right.end);
}

function tokenize(source: string): Token[] {
  const tokens: Token[] = [];
  let index = 0;

  const push = (kind: TokenKind, start: number, end: number) => {
    tokens.push({ kind, text: source.slice(start, end), start, end });
  };

  while (index < source.length) {
    const char = source[index];
    if (/\s/.test(char)) {
      index += 1;
      continue;
    }
    if (/[A-Za-z_]/.test(char)) {
      const start = index;
      index += 1;
      while (index < source.length && /[A-Za-z0-9_]/.test(source[index])) {
        index += 1;
      }
      const text = source.slice(start, index);
      if (text === "and") {
        push("and", start, index);
      } else if (text === "or") {
        push("or", start, index);
      } else if (text === "not") {
        push("not", start, index);
      } else if (text === "True") {
        push("true", start, index);
      } else if (text === "False") {
        push("false", start, index);
      } else {
        push("name", start, index);
      }
      continue;
    }
    if (/[0-9]/.test(char) || (char === "." && index + 1 < source.length && /[0-9]/.test(source[index + 1]))) {
      const start = index;
      index += 1;
      while (index < source.length && /[0-9]/.test(source[index])) {
        index += 1;
      }
      if (source[index] === ".") {
        index += 1;
        while (index < source.length && /[0-9]/.test(source[index])) {
          index += 1;
        }
      }
      if (source[index] === "e" || source[index] === "E") {
        index += 1;
        if (source[index] === "+" || source[index] === "-") {
          index += 1;
        }
        while (index < source.length && /[0-9]/.test(source[index])) {
          index += 1;
        }
      }
      push("number", start, index);
      continue;
    }
    const two = source.slice(index, index + 2);
    if (two === "**" || two === "//" || two === "<=" || two === ">=" || two === "==" || two === "!=") {
      push("op", index, index + 2);
      index += 2;
      continue;
    }
    if ("+-*/%<>=!".includes(char)) {
      push("op", index, index + 1);
      index += 1;
      continue;
    }
    if (char === "(") {
      push("lparen", index, index + 1);
      index += 1;
      continue;
    }
    if (char === ")") {
      push("rparen", index, index + 1);
      index += 1;
      continue;
    }
    if (char === ",") {
      push("comma", index, index + 1);
      index += 1;
      continue;
    }
    throw new Error(`Unexpected character ${JSON.stringify(char)} in formula`);
  }
  tokens.push({ kind: "eof", text: "", start: source.length, end: source.length });
  return tokens;
}

function parseFormula(source: string): AstNode {
  const tokens = tokenize(source);
  let cursor = 0;

  const peek = () => tokens[cursor];
  const take = () => {
    const token = tokens[cursor];
    cursor += 1;
    return token;
  };
  const expect = (kind: TokenKind, text?: string) => {
    const token = take();
    if (token.kind !== kind || (text !== undefined && token.text !== text)) {
      throw new Error(`Expected ${text ?? kind}`);
    }
    return token;
  };

  const parseOr = (): AstNode => {
    const first = parseAnd();
    if (peek().kind !== "or") {
      return first;
    }
    const values = [first];
    const opSpans: Array<{ start: number; end: number }> = [];
    while (peek().kind === "or") {
      const op = take();
      opSpans.push({ start: op.start, end: op.end });
      values.push(parseAnd());
    }
    return {
      kind: "boolop",
      op: "or",
      values,
      opSpans,
      start: first.start,
      end: values[values.length - 1].end,
    };
  };

  const parseAnd = (): AstNode => {
    const first = parseNot();
    if (peek().kind !== "and") {
      return first;
    }
    const values = [first];
    const opSpans: Array<{ start: number; end: number }> = [];
    while (peek().kind === "and") {
      const op = take();
      opSpans.push({ start: op.start, end: op.end });
      values.push(parseNot());
    }
    return {
      kind: "boolop",
      op: "and",
      values,
      opSpans,
      start: first.start,
      end: values[values.length - 1].end,
    };
  };

  const parseNot = (): AstNode => {
    if (peek().kind === "not") {
      const op = take();
      const operand = parseNot();
      return {
        kind: "unary",
        op: "not",
        operand,
        start: op.start,
        end: operand.end,
        opStart: op.start,
        opEnd: op.end,
      };
    }
    return parseComparison();
  };

  const parseComparison = (): AstNode => {
    const left = parseAdd();
    if (peek().kind !== "op" || !COMPARE_OPS.has(peek().text)) {
      return left;
    }
    const ops: Array<{ op: string; right: AstNode; opStart: number; opEnd: number }> = [];
    while (peek().kind === "op" && COMPARE_OPS.has(peek().text)) {
      const op = take();
      const right = parseAdd();
      ops.push({ op: op.text, right, opStart: op.start, opEnd: op.end });
    }
    return {
      kind: "compare",
      left,
      ops,
      start: left.start,
      end: ops[ops.length - 1].right.end,
    };
  };

  const parseAdd = (): AstNode => {
    let node = parseMul();
    while (peek().kind === "op" && ADD_OPS.has(peek().text)) {
      const op = take();
      const right = parseMul();
      node = {
        kind: "bin",
        op: op.text as "+" | "-",
        left: node,
        right,
        start: node.start,
        end: right.end,
      };
    }
    return node;
  };

  const parseMul = (): AstNode => {
    let node = parseUnarySign();
    while (peek().kind === "op" && MUL_OPS.has(peek().text)) {
      const op = take();
      const right = parseUnarySign();
      node = {
        kind: "bin",
        op: op.text as "*" | "/" | "//" | "%",
        left: node,
        right,
        start: node.start,
        end: right.end,
      };
    }
    return node;
  };

  const parseUnarySign = (): AstNode => {
    if (peek().kind === "op" && (peek().text === "+" || peek().text === "-")) {
      const op = take();
      const operand = parseUnarySign();
      return {
        kind: "unary",
        op: op.text as "+" | "-",
        operand,
        start: op.start,
        end: operand.end,
        opStart: op.start,
        opEnd: op.end,
      };
    }
    return parsePower();
  };

  const parsePower = (): AstNode => {
    const left = parsePrimary();
    if (peek().kind === "op" && peek().text === "**") {
      take();
      const right = parseUnarySign();
      return {
        kind: "bin",
        op: "**",
        left,
        right,
        start: left.start,
        end: right.end,
      };
    }
    return left;
  };

  const parsePrimary = (): AstNode => {
    const token = peek();
    if (token.kind === "number") {
      take();
      return { kind: "number", value: Number(token.text), start: token.start, end: token.end };
    }
    if (token.kind === "true" || token.kind === "false") {
      take();
      return { kind: "bool", value: token.kind === "true", start: token.start, end: token.end };
    }
    if (token.kind === "name") {
      take();
      if (peek().kind === "lparen") {
        take();
        const args: AstNode[] = [];
        if (peek().kind !== "rparen") {
          args.push(parseOr());
          while (peek().kind === "comma") {
            take();
            args.push(parseOr());
          }
        }
        const close = expect("rparen");
        return { kind: "call", name: token.text, args, start: token.start, end: close.end };
      }
      return { kind: "name", name: token.text, start: token.start, end: token.end };
    }
    if (token.kind === "lparen") {
      take();
      const inner = parseOr();
      const close = expect("rparen");
      return { kind: "paren", inner, start: token.start, end: close.end };
    }
    throw new Error("Unexpected token in formula");
  };

  const ast = parseOr();
  if (peek().kind !== "eof") {
    throw new Error("Unexpected trailing formula tokens");
  }
  return ast;
}

function lookupName(name: string, env: FormulaEnv): Runtime {
  const binding = env[name];
  if (!binding) {
    return { values: false, missing: true };
  }
  return { values: binding.value, beatIds: binding.beatIds };
}

function isArrayValue(value: unknown): value is unknown[] {
  return Array.isArray(value);
}

function usableBeats(runtime: Runtime): boolean {
  if (!isArrayValue(runtime.values) || runtime.beatIds === undefined) {
    return false;
  }
  if (runtime.values.length === 0 && runtime.beatIds.length === 0) {
    return true;
  }
  return runtime.beatIds.length === runtime.values.length;
}

function itemTruthy(value: unknown): boolean {
  if (value === false || value == null) {
    return false;
  }
  if (typeof value === "number") {
    return value !== 0 && !Number.isNaN(value);
  }
  if (typeof value === "string") {
    return value.length > 0;
  }
  if (Array.isArray(value)) {
    return value.some(itemTruthy);
  }
  return Boolean(value);
}

export function formulaValueIsTrue(value: unknown): boolean {
  if (Array.isArray(value)) {
    return value.some(itemTruthy);
  }
  return itemTruthy(value);
}

function runtimeIsTrue(runtime: Runtime): boolean {
  if (runtime.missing) {
    return false;
  }
  return formulaValueIsTrue(runtime.values);
}

function runtimeIsMissing(runtime: Runtime): boolean {
  if (runtime.missing) {
    return true;
  }
  if (Array.isArray(runtime.values)) {
    return runtime.values.length > 0 && runtime.values.every((item) => item == null);
  }
  return runtime.values == null;
}

function scalarRuntime(value: unknown, missing = false): Runtime {
  return { values: value, missing };
}

function alignPair(left: Runtime, right: Runtime): {
  left: unknown[];
  right: unknown[];
  beatIds?: number[];
  scalar: boolean;
  missing: boolean;
} {
  if (left.missing || right.missing) {
    return { left: [], right: [], scalar: true, missing: true };
  }
  const leftArr = isArrayValue(left.values) ? left.values : null;
  const rightArr = isArrayValue(right.values) ? right.values : null;
  if (!leftArr && !rightArr) {
    return { left: [left.values], right: [right.values], scalar: true, missing: false };
  }
  if (!leftArr && rightArr) {
    return {
      left: rightArr.map(() => left.values),
      right: rightArr,
      beatIds: right.beatIds,
      scalar: false,
      missing: false,
    };
  }
  if (leftArr && !rightArr) {
    return {
      left: leftArr,
      right: leftArr.map(() => right.values),
      beatIds: left.beatIds,
      scalar: false,
      missing: false,
    };
  }
  if (!leftArr || !rightArr) {
    return { left: [], right: [], scalar: true, missing: true };
  }
  if (usableBeats(left) && usableBeats(right) && left.beatIds && right.beatIds) {
    const rightIndex = new Map(right.beatIds.map((id, index) => [id, index]));
    const common: number[] = [];
    const alignedLeft: unknown[] = [];
    const alignedRight: unknown[] = [];
    for (let index = 0; index < left.beatIds.length; index += 1) {
      const beatId = left.beatIds[index];
      const other = rightIndex.get(beatId);
      if (other === undefined) {
        continue;
      }
      common.push(beatId);
      alignedLeft.push(leftArr[index]);
      alignedRight.push(rightArr[other]);
    }
    return { left: alignedLeft, right: alignedRight, beatIds: common, scalar: false, missing: false };
  }
  if (leftArr.length === 0 || rightArr.length === 0) {
    return { left: [], right: [], beatIds: [], scalar: false, missing: false };
  }
  const length = Math.min(leftArr.length, rightArr.length);
  return {
    left: leftArr.slice(0, length),
    right: rightArr.slice(0, length),
    scalar: false,
    missing: false,
  };
}

function zipResult(items: unknown[], beatIds: number[] | undefined, scalar: boolean): Runtime {
  if (scalar) {
    return scalarRuntime(items[0]);
  }
  return { values: items, beatIds };
}

function elementwise(
  left: Runtime,
  right: Runtime,
  combine: (a: unknown, b: unknown) => unknown,
): Runtime {
  const aligned = alignPair(left, right);
  if (aligned.missing) {
    return { values: false, missing: true };
  }
  const items = aligned.left.map((value, index) => combine(value, aligned.right[index]));
  return zipResult(items, aligned.beatIds, aligned.scalar);
}

function compareItems(op: string, left: unknown, right: unknown): boolean {
  const a = Number(left);
  const b = Number(right);
  if (typeof left === "boolean" && typeof right === "boolean") {
    switch (op) {
      case "==":
        return left === right;
      case "!=":
        return left !== right;
      default:
        break;
    }
  }
  if (Number.isNaN(a) || Number.isNaN(b)) {
    if (op === "==") {
      return left === right;
    }
    if (op === "!=") {
      return left !== right;
    }
    return false;
  }
  switch (op) {
    case "<":
      return a < b;
    case ">":
      return a > b;
    case "<=":
      return a <= b;
    case ">=":
      return a >= b;
    case "==":
      return a === b;
    case "!=":
      return a !== b;
    default:
      return false;
  }
}

function asNumber(value: unknown): number {
  if (typeof value === "boolean") {
    return value ? 1 : 0;
  }
  const number = Number(value);
  return Number.isFinite(number) ? number : Number.NaN;
}

function arithmetic(op: string, left: unknown, right: unknown): number {
  const a = asNumber(left);
  const b = asNumber(right);
  switch (op) {
    case "+":
      return a + b;
    case "-":
      return a - b;
    case "*":
      return a * b;
    case "/":
      return b === 0 ? Number.NaN : a / b;
    case "//":
      return b === 0 ? Number.NaN : Math.floor(a / b);
    case "%":
      return b === 0 ? Number.NaN : ((a % b) + b) % b;
    case "**":
      return a ** b;
    default:
      return Number.NaN;
  }
}

function mapUnary(runtime: Runtime, map: (value: unknown) => unknown): Runtime {
  if (runtime.missing) {
    return runtime;
  }
  if (isArrayValue(runtime.values)) {
    return { values: runtime.values.map(map), beatIds: runtime.beatIds };
  }
  return scalarRuntime(map(runtime.values));
}

function evaluate(node: AstNode, env: FormulaEnv, cache: Map<AstNode, Runtime>): Runtime {
  const cached = cache.get(node);
  if (cached) {
    return cached;
  }
  let result: Runtime;
  switch (node.kind) {
    case "name":
      result = lookupName(node.name, env);
      break;
    case "number":
      result = scalarRuntime(node.value);
      break;
    case "bool":
      result = scalarRuntime(node.value);
      break;
    case "paren":
      result = evaluate(node.inner, env, cache);
      break;
    case "unary": {
      const operand = evaluate(node.operand, env, cache);
      if (node.op === "not") {
        result = mapUnary(operand, (value) => !itemTruthy(value));
        break;
      }
      if (node.op === "-") {
        result = mapUnary(operand, (value) => -asNumber(value));
        break;
      }
      result = mapUnary(operand, (value) => asNumber(value));
      break;
    }
    case "bin":
      result = elementwise(
        evaluate(node.left, env, cache),
        evaluate(node.right, env, cache),
        (left, right) => arithmetic(node.op, left, right),
      );
      break;
    case "compare": {
      let acc: Runtime | null = null;
      let current = evaluate(node.left, env, cache);
      for (const step of node.ops) {
        const right = evaluate(step.right, env, cache);
        const compared = elementwise(current, right, (left, next) => compareItems(step.op, left, next));
        acc = acc ? elementwise(acc, compared, (left, next) => itemTruthy(left) && itemTruthy(next)) : compared;
        current = right;
      }
      result = acc ?? scalarRuntime(false);
      break;
    }
    case "boolop": {
      result = evaluate(node.values[0], env, cache);
      for (let index = 1; index < node.values.length; index += 1) {
        const next = evaluate(node.values[index], env, cache);
        result = elementwise(result, next, (left, right) => (
          node.op === "and"
            ? itemTruthy(left) && itemTruthy(right)
            : itemTruthy(left) || itemTruthy(right)
        ));
      }
      break;
    }
    case "call": {
      const args = node.args.map((arg) => evaluate(arg, env, cache));
      result = evaluateCall(node.name, args);
      break;
    }
  }
  cache.set(node, result);
  return result;
}

function evaluateCall(name: string, args: Runtime[]): Runtime {
  const first = args[0] ?? scalarRuntime(false, true);
  switch (name) {
    case "abs":
      return mapUnary(first, (value) => Math.abs(asNumber(value)));
    case "int":
      return mapUnary(first, (value) => Math.trunc(asNumber(value)));
    case "float":
      return mapUnary(first, (value) => asNumber(value));
    case "bool":
      return mapUnary(first, (value) => itemTruthy(value));
    case "round":
      return mapUnary(first, (value) => Math.round(asNumber(value)));
    case "len":
      return scalarRuntime(isArrayValue(first.values) ? first.values.length : 1);
    case "sum":
      if (args.length === 1 && isArrayValue(first.values)) {
        return scalarRuntime(first.values.reduce<number>((total, item) => total + asNumber(item), 0));
      }
      return scalarRuntime(args.reduce((total, arg) => total + asNumber(isArrayValue(arg.values) ? arg.values[0] : arg.values), 0));
    case "min":
    case "max": {
      if (args.length === 1 && isArrayValue(first.values)) {
        const numbers = first.values.map(asNumber);
        return scalarRuntime(name === "min" ? Math.min(...numbers) : Math.max(...numbers));
      }
      let acc = first;
      for (let index = 1; index < args.length; index += 1) {
        acc = elementwise(acc, args[index], (left, right) => (
          name === "min"
            ? Math.min(asNumber(left), asNumber(right))
            : Math.max(asNumber(left), asNumber(right))
        ));
      }
      return acc;
    }
    case "pow":
      if (args.length < 2) {
        return { values: false, missing: true };
      }
      return elementwise(args[0], args[1], (left, right) => asNumber(left) ** asNumber(right));
    case "any":
      return scalarRuntime(runtimeIsTrue(first));
    case "all":
      if (isArrayValue(first.values)) {
        return scalarRuntime(first.values.length > 0 && first.values.every(itemTruthy));
      }
      return scalarRuntime(itemTruthy(first.values));
    default:
      return { values: false, missing: true };
  }
}

function collectSpans(
  node: AstNode,
  env: FormulaEnv,
  cache: Map<AstNode, Runtime>,
  booleanContext: boolean,
): FormulaSpan[] {
  const truth = runtimeIsTrue(evaluate(node, env, cache));
  switch (node.kind) {
    case "boolop": {
      const spans: FormulaSpan[] = node.opSpans.map((span) => ({
        start: span.start,
        end: span.end,
        truth,
        kind: node.op,
      }));
      for (const value of node.values) {
        spans.push(...collectSpans(value, env, cache, true));
      }
      return spans;
    }
    case "unary":
      if (node.op === "not") {
        return [
          { start: node.opStart, end: node.opEnd, truth, kind: "not" },
          ...collectSpans(node.operand, env, cache, true),
        ];
      }
      if (booleanContext) {
        return [{ start: node.start, end: node.end, truth, kind: "expr" }];
      }
      return [];
    case "paren":
      return collectSpans(node.inner, env, cache, booleanContext);
    case "compare":
      return booleanContext
        ? [{ start: node.start, end: node.end, truth, kind: "compare" }]
        : [];
    case "name": {
      if (!booleanContext) {
        return [];
      }
      const runtime = evaluate(node, env, cache);
      const missing = runtimeIsMissing(runtime);
      return [{
        start: node.start,
        end: node.end,
        truth: missing ? false : runtimeIsTrue(runtime),
        missing,
        kind: "name",
      }];
    }
    case "bool":
      return booleanContext
        ? [{ start: node.start, end: node.end, truth: node.value, kind: "bool" }]
        : [];
    case "call":
    case "bin":
    case "number":
      return booleanContext
        ? [{ start: node.start, end: node.end, truth, kind: "expr" }]
        : [];
  }
}

/** Accepted, rejected, or unavailable for one subject of a parent formula. */
export type FormulaAcceptance = "used" | "unused" | "missing";

/**
 * Status of `name` under the clauses that mention it.
 * A clause that names only this subject stays whole, so `age > 65 or age < 10`
 * is one constraint. A boolean operator that also names other subjects is
 * opened, and only the parts that mention `name` are kept. Those parts are
 * combined element-wise: any rejection wins, then any gap, otherwise accepted.
 * Returns null when the formula does not constrain this name or cannot be parsed.
 */
export function formulaSubjectStatuses(
  formula: string,
  env: FormulaEnv,
  name: string,
): FormulaAcceptance[] | null {
  const text = formula.trim();
  const binding = env[name];
  if (!text || !binding || binding.value == null) {
    return null;
  }
  if (Array.isArray(binding.value) && binding.value.length === 0) {
    return null;
  }
  let ast: AstNode;
  try {
    ast = parseFormula(text);
  } catch {
    return null;
  }
  const constraints = constraintsFor(ast, name);
  if (constraints.length === 0) {
    return null;
  }
  const cache = new Map<AstNode, Runtime>();
  const subjectValues = Array.isArray(binding.value) ? binding.value : [binding.value];
  const scalar = !Array.isArray(binding.value);
  const parts = constraints.map((node) => alignRuntimeToSubject(
    evaluate(node, env, cache),
    subjectValues,
    binding.beatIds,
    scalar,
  ));
  return andAcceptance(parts).map((status, index) => (
    subjectValues[index] == null ? "missing" : status
  ));
}

function namesIn(node: AstNode, into = new Set<string>()): Set<string> {
  switch (node.kind) {
    case "name":
      into.add(node.name);
      break;
    case "number":
    case "bool":
      break;
    case "unary":
      namesIn(node.operand, into);
      break;
    case "paren":
      namesIn(node.inner, into);
      break;
    case "bin":
      namesIn(node.left, into);
      namesIn(node.right, into);
      break;
    case "compare":
      namesIn(node.left, into);
      for (const step of node.ops) {
        namesIn(step.right, into);
      }
      break;
    case "boolop":
      for (const value of node.values) {
        namesIn(value, into);
      }
      break;
    case "call":
      for (const arg of node.args) {
        namesIn(arg, into);
      }
      break;
    default:
      break;
  }
  return into;
}

function constraintsFor(node: AstNode, name: string): AstNode[] {
  const names = namesIn(node);
  if (!names.has(name)) {
    return [];
  }
  const mixed = names.size > 1;
  if (node.kind === "boolop" && mixed) {
    return node.values.flatMap((value) => constraintsFor(value, name));
  }
  if (node.kind === "paren" && mixed) {
    return constraintsFor(node.inner, name);
  }
  if (node.kind === "unary" && node.op === "not" && mixed) {
    return constraintsFor(node.operand, name);
  }
  return [node];
}

function acceptanceFromValue(value: unknown): FormulaAcceptance {
  if (value == null) {
    return "missing";
  }
  return itemTruthy(value) ? "used" : "unused";
}

function alignRuntimeToSubject(
  runtime: Runtime,
  subjectValues: unknown[],
  subjectBeatIds: number[] | undefined,
  scalar: boolean,
): FormulaAcceptance[] {
  const length = subjectValues.length;
  if (runtime.missing) {
    return Array.from({ length }, () => "missing" as const);
  }
  const flags = Array.isArray(runtime.values) ? runtime.values : null;
  if (!flags) {
    const status = acceptanceFromValue(runtime.values);
    return Array.from({ length }, () => status);
  }
  if (scalar) {
    let missing = false;
    for (const flag of flags) {
      const status = acceptanceFromValue(flag);
      if (status === "unused") {
        return ["unused"];
      }
      if (status === "missing") {
        missing = true;
      }
    }
    return [flags.length === 0 || missing ? "missing" : "used"];
  }
  if (
    runtime.beatIds
    && subjectBeatIds
    && runtime.beatIds.length === flags.length
    && subjectBeatIds.length === length
  ) {
    const byBeat = new Map(runtime.beatIds.map((id, index) => [id, flags[index]]));
    return subjectBeatIds.map((id) => (
      byBeat.has(id) ? acceptanceFromValue(byBeat.get(id)) : "missing"
    ));
  }
  return Array.from({ length }, (_, index) => (
    index < flags.length ? acceptanceFromValue(flags[index]) : "missing"
  ));
}

function andAcceptance(parts: FormulaAcceptance[][]): FormulaAcceptance[] {
  const length = parts[0]?.length ?? 0;
  const result: FormulaAcceptance[] = [];
  for (let index = 0; index < length; index += 1) {
    let missing = false;
    let unused = false;
    for (const part of parts) {
      const status = part[index] ?? "missing";
      if (status === "unused") {
        unused = true;
      } else if (status === "missing") {
        missing = true;
      }
    }
    if (unused) {
      result.push("unused");
    } else if (missing) {
      result.push("missing");
    } else {
      result.push("used");
    }
  }
  return result;
}
