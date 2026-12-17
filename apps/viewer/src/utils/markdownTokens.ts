import { ALLOWED_SCHEMES } from "./citationGrammar";

export type Inline =
  | { kind: "text"; text: string; offset: number }
  | { kind: "strong" | "em"; children: Inline[]; raw: string; offset: number }
  | { kind: "code"; text: string; raw: string; offset: number }
  | { kind: "link"; label: Inline[]; href: string; raw: string; offset: number }
  | { kind: "brace"; body: string; raw: string; offset: number }
  | { kind: "cite"; ids: { id: string; offset: number }[]; raw: string; offset: number }
  | { kind: "article"; id: string; raw: string; offset: number };

/** raw is the exact source text of the line or cell. */
export type Span = { raw: string; offset: number; inline: Inline[] };

export type Block =
  | { kind: "heading"; level: 1 | 2 | 3 | 4 | 5 | 6; span: Span }
  | { kind: "paragraph"; lines: Span[] }
  | { kind: "list"; ordered: boolean; items: Span[] }
  | { kind: "table"; header: Span[]; rows: Span[][] }
  | { kind: "fence"; lang: string; lines: { text: string; offset: number }[] }
  | { kind: "rule" };

const BASIC_SCHEMES = new Set(["http", "https", "mailto"]);
const ESCAPABLE = new Set(["\\", "`", "*", "[", "]", "(", ")", "{", "}", "|", "#"]);

type ParseOptions = { escapes?: boolean };

export function normalizeMarkdown(source: string): string {
  return (source || "").replace(/\r\n/g, "\n").replace(/\r/g, "\n");
}

export function isTableSeparator(line: string): boolean {
  return /^\s*\|?[\s:|-]+\|[\s:|-]+\|?\s*$/.test(line) && line.includes("-");
}

/**
 * Allow http(s), mailto, and relative URLs.
 * Grammar schemes from ALLOWED_SCHEMES pass only when `opts.grammar` is set.
 * Returns the trimmed href, or null when the href is unsafe or will not decode.
 */
export function safeMarkdownHref(raw: string, opts?: { grammar?: boolean }): string | null {
  const trimmed = raw.trim();
  if (!trimmed) {
    return null;
  }
  let decoded: string;
  try {
    decoded = decodeURIComponent(trimmed);
  } catch {
    return null;
  }
  const compact = decoded.replace(/[\u0000-\u0020]+/g, "").toLowerCase();
  if (compact.startsWith("//") || compact.startsWith("/\\") || compact.startsWith("\\")) {
    return null;
  }
  const scheme = schemeBeforeDelimiter(compact);
  if (scheme == null) {
    return trimmed;
  }
  if (BASIC_SCHEMES.has(scheme)) {
    return trimmed;
  }
  if (opts?.grammar === true && ALLOWED_SCHEMES.has(scheme)) {
    return trimmed;
  }
  return null;
}

export function parseBlocks(source: string, opts?: ParseOptions): Block[] {
  const normalized = normalizeMarkdown(source);
  const escapes = opts?.escapes !== false;
  const lines = normalized.split("\n");
  const starts = offsetsOf(lines);
  const blocks: Block[] = [];
  let index = 0;
  while (index < lines.length) {
    const line = lines[index] ?? "";
    const lineStart = starts[index] ?? 0;
    if (!line.trim()) {
      index += 1;
      continue;
    }
    if (line.trim() === "---" || line.trim() === "***") {
      blocks.push({ kind: "rule" });
      index += 1;
      continue;
    }
    if (line.trimStart().startsWith("```")) {
      const lang = line.trim().slice(3).trim();
      const body: { text: string; offset: number }[] = [];
      index += 1;
      while (index < lines.length && !(lines[index] ?? "").trimStart().startsWith("```")) {
        body.push({ text: lines[index] ?? "", offset: starts[index] ?? 0 });
        index += 1;
      }
      if (index < lines.length) {
        index += 1;
      }
      blocks.push({ kind: "fence", lang, lines: body });
      continue;
    }
    const heading = /^(#{1,6})(\s+)(.*)$/.exec(line);
    if (heading) {
      const level = heading[1].length as 1 | 2 | 3 | 4 | 5 | 6;
      const titleOffset = lineStart + heading[1].length + heading[2].length;
      blocks.push({
        kind: "heading",
        level,
        span: makeSpan(heading[3], titleOffset, escapes),
      });
      index += 1;
      continue;
    }
    if (line.includes("|") && index + 1 < lines.length && isTableSeparator(lines[index + 1] ?? "")) {
      const header = tableRow(line, lineStart, escapes);
      const width = header.length;
      index += 2;
      const rows: Span[][] = [];
      while (index < lines.length && (lines[index] ?? "").includes("|") && (lines[index] ?? "").trim()) {
        rows.push(fitWidth(tableRow(lines[index] ?? "", starts[index] ?? 0, escapes), width));
        index += 1;
      }
      blocks.push({ kind: "table", header, rows });
      continue;
    }
    const bullet = /^(\s*[-*]\s+)(.*)$/.exec(line);
    if (bullet) {
      const items: Span[] = [];
      while (index < lines.length) {
        const item = /^(\s*[-*]\s+)(.*)$/.exec(lines[index] ?? "");
        if (!item) {
          break;
        }
        items.push(makeSpan(item[2], (starts[index] ?? 0) + item[1].length, escapes));
        index += 1;
      }
      blocks.push({ kind: "list", ordered: false, items });
      continue;
    }
    const ordered = /^(\s*\d+\.\s+)(.*)$/.exec(line);
    if (ordered) {
      const items: Span[] = [];
      while (index < lines.length) {
        const item = /^(\s*\d+\.\s+)(.*)$/.exec(lines[index] ?? "");
        if (!item) {
          break;
        }
        items.push(makeSpan(item[2], (starts[index] ?? 0) + item[1].length, escapes));
        index += 1;
      }
      blocks.push({ kind: "list", ordered: true, items });
      continue;
    }
    const paragraph: Span[] = [makeSpan(line, lineStart, escapes)];
    index += 1;
    while (index < lines.length && !paragraphEnds(lines, index)) {
      paragraph.push(makeSpan(lines[index] ?? "", starts[index] ?? 0, escapes));
      index += 1;
    }
    blocks.push({ kind: "paragraph", lines: paragraph });
  }
  return blocks;
}

export function parseInline(text: string, offset = 0, opts?: ParseOptions): Inline[] {
  return parseInlines(text || "", offset, opts?.escapes !== false);
}

function schemeBeforeDelimiter(compact: string): string | null {
  let limit = compact.length;
  const slash = compact.indexOf("/");
  const question = compact.indexOf("?");
  let hash = -1;
  for (let index = 0; index < compact.length; index += 1) {
    // `&#` starts a character reference, not a fragment. `&#106;avascript:` is a scheme.
    if (compact[index] === "#" && compact[index - 1] !== "&") {
      hash = index;
      break;
    }
  }
  for (const at of [slash, question, hash]) {
    if (at >= 0 && at < limit) {
      limit = at;
    }
  }
  const colon = compact.indexOf(":");
  if (colon < 0 || colon >= limit) {
    return null;
  }
  return compact.slice(0, colon);
}

function offsetsOf(lines: string[]): number[] {
  const starts: number[] = [];
  let cursor = 0;
  for (let index = 0; index < lines.length; index += 1) {
    starts.push(cursor);
    cursor += (lines[index] ?? "").length;
    if (index < lines.length - 1) {
      cursor += 1;
    }
  }
  return starts;
}

function makeSpan(raw: string, offset: number, escapes: boolean): Span {
  return { raw, offset, inline: parseInline(raw, offset, { escapes }) };
}

function paragraphEnds(lines: string[], index: number): boolean {
  const line = lines[index] ?? "";
  if (!line.trim()) {
    return true;
  }
  if (/^(#{1,6})\s+/.test(line)) {
    return true;
  }
  if (line.trimStart().startsWith("```")) {
    return true;
  }
  if (line.trim() === "---" || line.trim() === "***") {
    return true;
  }
  if (/^\s*[-*]\s+/.test(line) || /^\s*\d+\.\s+/.test(line)) {
    return true;
  }
  return line.includes("|") && index + 1 < lines.length && isTableSeparator(lines[index + 1] ?? "");
}

function fitWidth(cells: Span[], width: number): Span[] {
  const fitted = cells.slice(0, width);
  while (fitted.length < width) {
    fitted.push({ raw: "", offset: 0, inline: [] });
  }
  return fitted;
}

function pipeIsEscaped(line: string, pipeIndex: number): boolean {
  let slashes = 0;
  for (let index = pipeIndex - 1; index >= 0 && line[index] === "\\"; index -= 1) {
    slashes += 1;
  }
  return slashes % 2 === 1;
}

function splitTableCells(line: string, lineOffset: number): { raw: string; offset: number }[] {
  const startInLine = line.search(/\S/);
  if (startInLine < 0) {
    return [];
  }
  let from = startInLine;
  let to = line.trimEnd().length;
  if (from < to && line[from] === "|") {
    from += 1;
  }
  if (to > from && line[to - 1] === "|" && !pipeIsEscaped(line, to - 1)) {
    to -= 1;
  }
  const parts: { from: number; to: number }[] = [];
  let cellFrom = from;
  let braces = 0;
  for (let index = from; index < to; index += 1) {
    if (line.startsWith("{{", index)) {
      braces += 1;
      index += 1;
      continue;
    }
    if (braces > 0 && line.startsWith("}}", index)) {
      braces -= 1;
      index += 1;
      continue;
    }
    if (line[index] === "|" && braces === 0 && !pipeIsEscaped(line, index)) {
      parts.push({ from: cellFrom, to: index });
      cellFrom = index + 1;
    }
  }
  parts.push({ from: cellFrom, to });
  return parts.map((part) => {
    const slice = line.slice(part.from, part.to);
    const lead = slice.length - slice.trimStart().length;
    return { raw: slice.trim(), offset: lineOffset + part.from + lead };
  });
}

function parseCellInline(raw: string, offset: number, escapes: boolean): Inline[] {
  const nodes: Inline[] = [];
  let segmentStart = 0;
  for (let index = 0; index < raw.length; index += 1) {
    if (raw[index] === "\\" && raw[index + 1] === "|" && pipeIsEscaped(raw, index + 1)) {
      if (index > segmentStart) {
        nodes.push(...parseInline(raw.slice(segmentStart, index), offset + segmentStart, { escapes }));
      }
      nodes.push({ kind: "text", text: "|", offset: offset + index + 1 });
      index += 1;
      segmentStart = index + 1;
    }
  }
  if (segmentStart < raw.length) {
    nodes.push(...parseInline(raw.slice(segmentStart), offset + segmentStart, { escapes }));
  }
  return nodes;
}

function tableRow(line: string, lineOffset: number, escapes: boolean): Span[] {
  return splitTableCells(line, lineOffset).map((cell) => ({
    raw: cell.raw,
    offset: cell.offset,
    inline: cell.raw ? parseCellInline(cell.raw, cell.offset, escapes) : [],
  }));
}

type EmphasisInline = Extract<Inline, { kind: "strong" | "em" }>;

type InlineFrame = {
  limit: number;
  index: number;
  nodes: Inline[];
  textStart: number;
  pending?: { node: EmphasisInline; next: number };
};

// Each asterisk is classified once, from the right, so a long run stays linear.
function parseInlines(text: string, baseOffset: number, escapes: boolean): Inline[] {
  const end = text.length;
  const matchLinkAt = prepareLinkScan(text, end);
  const atomNext = new Int32Array(end);
  atomNext.fill(-1);
  const opaque = new Uint8Array(end);
  const atomNodes: Array<Inline | undefined> = new Array(end);
  let cursor = 0;
  while (cursor < end) {
    if (text[cursor] === "*") {
      cursor += 1;
      continue;
    }
    const token = takeToken(text, cursor, end, baseOffset, escapes, matchLinkAt);
    if (token) {
      atomNext[cursor] = token.next;
      atomNodes[cursor] = token.node;
      for (let mark = cursor; mark < token.next; mark += 1) {
        opaque[mark] = 1;
      }
      cursor = token.next;
      continue;
    }
    cursor += 1;
  }

  const runLen = new Int32Array(end);
  for (let index = end - 1; index >= 0; index -= 1) {
    if (text[index] === "*" && opaque[index] === 0) {
      const next = index + 1;
      const continues = next < end && text[next] === "*" && opaque[next] === 0;
      runLen[index] = 1 + (continues ? runLen[next] ?? 0 : 0);
    }
  }

  const nextRel = new Int32Array(end + 1);
  nextRel[end] = end;
  for (let index = end - 1; index >= 0; index -= 1) {
    if ((text[index] === "*" && opaque[index] === 0) || (atomNext[index] ?? -1) >= 0) {
      nextRel[index] = index;
    } else {
      nextRel[index] = nextRel[index + 1] ?? end;
    }
  }

  const strongClose = new Int32Array(end);
  const emClose = new Int32Array(end);
  strongClose.fill(-1);
  emClose.fill(-1);
  const nextOpen = new Int32Array(end);
  const scanStrong = new Int32Array(end + 1);
  const scanEm = new Int32Array(end + 1);
  scanStrong.fill(-1);
  scanEm.fill(-1);

  const openedEnd = (index: number): number => {
    const strong = strongClose[index] ?? -1;
    return strong >= 0 ? strong : emClose[index] ?? -1;
  };

  const finish = (opener: number, markerLen: number, scan: Int32Array): number => {
    const start = opener + markerLen;
    if (start > end) {
      return -1;
    }
    const closerAt = scan[start] ?? -1;
    if (closerAt <= start) {
      return -1;
    }
    return closerAt + markerLen;
  };

  const searchFrom = (index: number, markerLen: number, scan: Int32Array): number => {
    if (index >= end) {
      return -1;
    }
    if (text[index] === "*" && opaque[index] === 0) {
      const run = runLen[index] ?? 0;
      if (run >= markerLen) {
        const nested = openedEnd(index);
        if (run > markerLen && nested > index) {
          return nested <= end ? scan[nested] ?? -1 : -1;
        }
        return index;
      }
      const runEnd = index + run;
      const hop = nextOpen[index] ?? runEnd;
      const nested = hop < runEnd ? openedEnd(hop) : -1;
      if (hop < runEnd && nested > index) {
        return nested <= end ? scan[nested] ?? -1 : -1;
      }
      return runEnd <= end ? scan[runEnd] ?? -1 : -1;
    }
    const atom = atomNext[index] ?? -1;
    if (atom >= 0) {
      return atom <= end ? scan[atom] ?? -1 : -1;
    }
    const jumped = nextRel[index] ?? end;
    const next = jumped === index ? index + 1 : jumped;
    return next <= end ? scan[next] ?? -1 : -1;
  };

  for (let index = end - 1; index >= 0; index -= 1) {
    if (text[index] === "*" && opaque[index] === 0) {
      const run = runLen[index] ?? 0;
      strongClose[index] = run >= 2 ? finish(index, 2, scanStrong) : -1;
      emClose[index] = run >= 1 ? finish(index, 1, scanEm) : -1;
      if ((strongClose[index] ?? -1) >= 0 || (emClose[index] ?? -1) >= 0) {
        nextOpen[index] = index;
      } else if ((runLen[index] ?? 0) > 1) {
        nextOpen[index] = nextOpen[index + 1] ?? index + 1;
      } else {
        nextOpen[index] = index + 1;
      }
    }
    scanStrong[index] = searchFrom(index, 2, scanStrong);
    scanEm[index] = searchFrom(index, 1, scanEm);
  }

  const flush = (frame: InlineFrame, to: number) => {
    if (to > frame.textStart) {
      frame.nodes.push({
        kind: "text",
        text: text.slice(frame.textStart, to),
        offset: baseOffset + frame.textStart,
      });
    }
    frame.textStart = to;
  };

  const matchAt = (index: number, limit: number): { marker: number; next: number } | null => {
    const strong = strongClose[index] ?? -1;
    if (strong >= 0 && strong <= limit) {
      return { marker: 2, next: strong };
    }
    const em = emClose[index] ?? -1;
    if (em >= 0 && em <= limit) {
      return { marker: 1, next: em };
    }
    return null;
  };

  const root: InlineFrame = { limit: end, index: 0, nodes: [], textStart: 0 };
  const stack: InlineFrame[] = [root];
  while (stack.length > 0) {
    const frame = stack[stack.length - 1];
    if (!frame) {
      break;
    }
    if (frame.index >= frame.limit) {
      flush(frame, frame.limit);
      stack.pop();
      const parent = stack[stack.length - 1];
      if (parent?.pending) {
        const pending = parent.pending;
        parent.pending = undefined;
        pending.node.children = frame.nodes;
        parent.nodes.push(pending.node);
        parent.index = pending.next;
        parent.textStart = pending.next;
      }
      continue;
    }

    const index = frame.index;
    if (text[index] === "*" && opaque[index] === 0) {
      const matched = matchAt(index, frame.limit);
      // The root frame is not a level. 32 is a safety margin: renderers handle
      // about 2000 levels, and a link label gives an effective depth of about 65.
      if (matched && matched.next > index && stack.length <= 32) {
        flush(frame, index);
        const kind: "strong" | "em" = matched.marker === 2 ? "strong" : "em";
        const node: EmphasisInline = {
          kind,
          children: [],
          raw: text.slice(index, matched.next),
          offset: baseOffset + index,
        };
        frame.pending = { node, next: matched.next };
        stack.push({
          limit: matched.next - matched.marker,
          index: index + matched.marker,
          nodes: [],
          textStart: index + matched.marker,
        });
        continue;
      }
      frame.index = index + 1;
      continue;
    }

    const atomEnd = atomNext[index] ?? -1;
    if (atomEnd >= 0 && atomEnd <= frame.limit) {
      flush(frame, index);
      const atom = atomNodes[index];
      if (atom) {
        frame.nodes.push(atom);
      }
      frame.index = atomEnd;
      frame.textStart = atomEnd;
      continue;
    }
    frame.index = index + 1;
  }
  return root.nodes;
}

function takeToken(
  text: string,
  index: number,
  end: number,
  baseOffset: number,
  escapes: boolean,
  matchLinkAt: (index: number) => LinkMatch | null,
): { node: Inline; next: number } | null {
  if (text.startsWith("\\cite{", index)) {
    const bodyStart = index + "\\cite{".length;
    const close = text.indexOf("}", bodyStart);
    if (close !== -1 && close < end) {
      const body = text.slice(bodyStart, close);
      const next = close + 1;
      return {
        node: {
          kind: "cite",
          ids: citeIds(body, baseOffset + bodyStart),
          raw: text.slice(index, next),
          offset: baseOffset + index,
        },
        next,
      };
    }
  }
  if (text.startsWith("\\article{", index)) {
    const bodyStart = index + "\\article{".length;
    const close = text.indexOf("}", bodyStart);
    if (close !== -1 && close < end && /^\d+$/.test(text.slice(bodyStart, close))) {
      const next = close + 1;
      return {
        node: {
          kind: "article",
          id: text.slice(bodyStart, close),
          raw: text.slice(index, next),
          offset: baseOffset + index,
        },
        next,
      };
    }
  }
  if (escapes && text[index] === "\\" && index + 1 < end && ESCAPABLE.has(text[index + 1] ?? "")) {
    return {
      node: { kind: "text", text: text[index + 1] ?? "", offset: baseOffset + index + 1 },
      next: index + 2,
    };
  }
  const code = matchCode(text, index, end);
  if (code) {
    return {
      node: {
        kind: "code",
        text: code.text,
        raw: text.slice(index, code.next),
        offset: baseOffset + index,
      },
      next: code.next,
    };
  }
  const link = matchLinkAt(index);
  if (link) {
    const label = text.slice(link.labelStart, link.labelEnd);
    return {
      node: {
        kind: "link",
        label: parseInline(label, baseOffset + link.labelStart, { escapes }),
        href: link.href,
        raw: text.slice(index, link.next),
        offset: baseOffset + index,
      },
      next: link.next,
    };
  }
  const brace = matchBrace(text, index, end);
  if (brace) {
    return {
      node: {
        kind: "brace",
        body: brace.body,
        raw: text.slice(index, brace.next),
        offset: baseOffset + index,
      },
      next: brace.next,
    };
  }
  return null;
}

function citeIds(body: string, bodyOffset: number): { id: string; offset: number }[] {
  const ids = body.split(",").map((part) => part.trim()).filter(Boolean);
  let searchFrom = 0;
  return ids.map((id) => {
    const at = body.indexOf(id, searchFrom);
    const used = at < 0 ? searchFrom : at;
    searchFrom = used + id.length;
    return { id, offset: bodyOffset + used };
  });
}

function matchCode(text: string, index: number, end: number): { text: string; next: number } | null {
  if (text[index] !== "`") {
    return null;
  }
  const close = text.indexOf("`", index + 1);
  if (close === -1 || close >= end || close === index + 1) {
    return null;
  }
  return { text: text.slice(index + 1, close), next: close + 1 };
}

type LinkMatch = { labelStart: number; labelEnd: number; href: string; next: number };

// -2 means this href start has not been scanned yet. -1 means it does not close.
const HREF_UNKNOWN = -2;
const HREF_FAIL = -1;

// The next ']' is stored for every index, and each depth-0 href start records
// the ')' that closes it (or that none does). A run of '[' is not rescanned.
function prepareLinkScan(text: string, end: number): (index: number) => LinkMatch | null {
  const nextClose = new Int32Array(end + 1);
  nextClose[end] = end;
  for (let index = end - 1; index >= 0; index -= 1) {
    nextClose[index] = text[index] === "]" ? index : nextClose[index + 1] ?? end;
  }

  const hrefClose = new Int32Array(end + 1);
  hrefClose.fill(HREF_UNKNOWN);

  const resolveHref = (start: number): number => {
    if (start >= end) {
      return HREF_FAIL;
    }
    const known = hrefClose[start] ?? HREF_UNKNOWN;
    if (known !== HREF_UNKNOWN) {
      return known;
    }
    let cursor = start;
    let depth = 0;
    const depth0Starts: number[] = [];
    const remember = (value: number): number => {
      for (const at of depth0Starts) {
        hrefClose[at] = value;
      }
      return value;
    };
    while (cursor < end) {
      if (depth === 0) {
        const cached = hrefClose[cursor] ?? HREF_UNKNOWN;
        if (cached !== HREF_UNKNOWN) {
          return remember(cached);
        }
        depth0Starts.push(cursor);
      }
      const ch = text[cursor];
      if (ch === "(") {
        if (depth >= 1) {
          return remember(HREF_FAIL);
        }
        depth = 1;
        cursor += 1;
        continue;
      }
      if (ch === ")") {
        if (depth === 1) {
          depth = 0;
          cursor += 1;
          continue;
        }
        return remember(cursor);
      }
      cursor += 1;
    }
    return remember(HREF_FAIL);
  };

  return (index: number): LinkMatch | null => {
    if (text[index] !== "[") {
      return null;
    }
    const close = nextClose[index + 1] ?? end;
    if (close >= end || close === index + 1) {
      return null;
    }
    if (close + 1 >= end || text[close + 1] !== "(") {
      return null;
    }
    const hrefStart = close + 2;
    const hrefEnd = resolveHref(hrefStart);
    if (hrefEnd < 0) {
      return null;
    }
    return {
      labelStart: index + 1,
      labelEnd: close,
      href: text.slice(hrefStart, hrefEnd),
      next: hrefEnd + 1,
    };
  };
}

function matchBrace(text: string, index: number, end: number): { body: string; next: number } | null {
  if (text[index] !== "{") {
    return null;
  }
  let cursor = index + 1;
  if (cursor >= end || text[cursor] === "{" || text[cursor] === "}") {
    return null;
  }
  while (cursor < end && text[cursor] !== "{" && text[cursor] !== "}") {
    cursor += 1;
  }
  if (cursor >= end || text[cursor] !== "}" || cursor === index + 1) {
    return null;
  }
  return { body: text.slice(index + 1, cursor), next: cursor + 1 };
}
