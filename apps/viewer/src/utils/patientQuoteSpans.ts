export type QuoteHighlightRange = {
  start: number;
  end: number;
};

export type QuoteSpanHint = {
  start: number;
  end: number;
};

const WS_PATTERN = /\s+/y;

export function normalizePatientQuoteWs(text: string): string {
  return String(text ?? "")
    .replace(/\r\n/g, "\n")
    .replace(/\r/g, "\n")
    .replace(/\s+/g, " ")
    .trim();
}

export function normalizePatientQuoteWsMap(text: string): {
  normalized: string;
  mapping: Array<[number, number]>;
} {
  const raw = String(text ?? "")
    .replace(/\r\n/g, "\n")
    .replace(/\r/g, "\n");
  const chars: string[] = [];
  const mapping: Array<[number, number]> = [];
  let index = 0;
  while (index < raw.length) {
    WS_PATTERN.lastIndex = index;
    const ws = WS_PATTERN.exec(raw);
    if (ws && ws.index === index) {
      const start = index;
      index = ws.index + ws[0].length;
      if (chars.length > 0 && chars[chars.length - 1] !== " ") {
        chars.push(" ");
        mapping.push([start, index]);
      }
      continue;
    }
    const start = index;
    index += 1;
    chars.push(raw[start]);
    mapping.push([start, index]);
  }
  while (chars.length > 0 && chars[0] === " ") {
    chars.shift();
    mapping.shift();
  }
  while (chars.length > 0 && chars[chars.length - 1] === " ") {
    chars.pop();
    mapping.pop();
  }
  return { normalized: chars.join(""), mapping };
}

export function rangesFromStoredSpans(
  spans: ReadonlyArray<{ start?: number; end?: number } | null | undefined>,
  textLength: number,
): QuoteHighlightRange[] {
  const limit = Number.isFinite(textLength) ? Math.max(0, textLength) : 0;
  const ranges: QuoteHighlightRange[] = [];
  for (const span of spans) {
    if (span == null || typeof span !== "object") {
      continue;
    }
    const start = span.start;
    const end = span.end;
    if (typeof start !== "number" || typeof end !== "number" || !Number.isInteger(start) || !Number.isInteger(end) || end <= start) {
      continue;
    }
    const clippedStart = Math.max(0, Math.min(limit, start));
    const clippedEnd = Math.max(clippedStart, Math.min(limit, end));
    if (clippedEnd > clippedStart) {
      ranges.push({ start: clippedStart, end: clippedEnd });
    }
  }
  ranges.sort((left, right) => left.start - right.start || left.end - right.end);
  return ranges;
}

export function findQuoteHighlightRange(
  text: string,
  quote: string,
  spanHint?: QuoteSpanHint | null,
): QuoteHighlightRange | null {
  const needle = normalizePatientQuoteWs(quote);
  if (!needle) {
    return null;
  }
  const { normalized: haystack, mapping } = normalizePatientQuoteWsMap(text);
  if (!haystack || mapping.length === 0) {
    return null;
  }
  const hits: number[] = [];
  let at = haystack.indexOf(needle);
  while (at >= 0) {
    hits.push(at);
    at = haystack.indexOf(needle, at + 1);
  }
  if (hits.length === 0) {
    return null;
  }
  const pick = spanHint == null
    ? hits[0]
    : hits.reduce((best, candidate) => {
      const bestStart = mapping[best]?.[0] ?? 0;
      const candidateStart = mapping[candidate]?.[0] ?? 0;
      const bestDistance = Math.abs(bestStart - spanHint.start);
      const candidateDistance = Math.abs(candidateStart - spanHint.start);
      if (candidateDistance < bestDistance) {
        return candidate;
      }
      if (candidateDistance > bestDistance) {
        return best;
      }
      return candidateStart < bestStart ? candidate : best;
    });
  const rawStart = mapping[pick]?.[0];
  const rawEnd = mapping[pick + needle.length - 1]?.[1];
  if (rawStart == null || rawEnd == null || rawStart >= rawEnd) {
    return null;
  }
  return { start: rawStart, end: rawEnd };
}

export function scrollQuoteMarkIntoScroller(scroller: HTMLElement, mark: HTMLElement): void {
  const markTop = mark.getBoundingClientRect().top;
  const scrollerTop = scroller.getBoundingClientRect().top;
  scroller.scrollTop += markTop - scrollerTop;
}

export function documentLinkForQuoteSpan(
  documents: ReadonlyArray<{ link: string; name: string }>,
  docId: string,
): string | null {
  const wanted = docId.trim();
  if (!wanted) {
    return null;
  }
  const exact = documents.find((item) => item.link === wanted);
  if (exact) {
    return exact.link;
  }
  const byName = documents.find((item) => item.name === wanted);
  if (byName) {
    return byName.link;
  }
  const suffix = documents.find((item) => wanted.endsWith(item.link) || wanted.endsWith(`/${item.link}`));
  if (suffix) {
    return suffix.link;
  }
  const nameSuffix = documents.find((item) => wanted.endsWith(item.name) || wanted.endsWith(`/${item.name}`));
  return nameSuffix?.link ?? null;
}
