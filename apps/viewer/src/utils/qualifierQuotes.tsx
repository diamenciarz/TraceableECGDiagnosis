import type { ReactNode } from "react";

import type { SourcePayload } from "../types";
import { parseBookMarkup } from "./bookCitations";
import { escapeRegExp, normalizeBookNewlines, type TextMark } from "./bookText";

function neverMatches(): RegExp {
  return /(?!)/;
}

export function excerptPattern(excerpt: string): RegExp {
  const trimmed = excerpt.trim();
  if (!trimmed) {
    return neverMatches();
  }
  const tokens = trimmed.split(/\s+/).filter(Boolean).map(escapeRegExp);
  if (!tokens.length) {
    return neverMatches();
  }
  return new RegExp(tokens.join("\\s+"), "gi");
}

function parseStructured(value: string): unknown {
  const trimmed = value.trim();
  if (!trimmed || (trimmed[0] !== "{" && trimmed[0] !== "[")) {
    return value;
  }
  try {
    return JSON.parse(trimmed);
  } catch {
    // GraphML / Python repr often uses single quotes.
  }
  if (!trimmed.includes("'")) {
    return value;
  }
  try {
    return JSON.parse(
      trimmed
        .replace(/\bNone\b/g, "null")
        .replace(/\bTrue\b/g, "true")
        .replace(/\bFalse\b/g, "false")
        .replace(/'/g, '"'),
    );
  } catch {
    return value;
  }
}

function asQuoteList(value: unknown): string[] {
  if (typeof value === "string") {
    const parsed = parseStructured(value);
    if (parsed !== value) {
      return asQuoteList(parsed);
    }
    const normalized = normalizeBookNewlines(value).trim();
    return normalized ? [normalized] : [];
  }
  if (Array.isArray(value)) {
    return value.flatMap(asQuoteList);
  }
  if (value && typeof value === "object") {
    const text = (value as { text?: unknown }).text;
    if (typeof text === "string") {
      const normalized = normalizeBookNewlines(text).trim();
      return normalized ? [normalized] : [];
    }
  }
  return [];
}

function uniqueQuotes(quotes: string[]): string[] {
  const seen = new Set<string>();
  const next: string[] = [];
  for (const quote of quotes) {
    const key = quote.trim().toLowerCase();
    if (!key || seen.has(key)) {
      continue;
    }
    seen.add(key);
    next.push(quote);
  }
  return next;
}

export function sourceKeyMatches(key: string, sourceId: string): boolean {
  if (key === sourceId) {
    return true;
  }
  const keyTail = key.split("/").pop() ?? key;
  const idTail = sourceId.split("/").pop() ?? sourceId;
  return keyTail === sourceId || key === idTail || keyTail === idTail;
}

function contentContainsExcerpt(content: string, excerpt: string): boolean {
  const trimmed = excerpt.trim();
  if (!trimmed || !content) {
    return false;
  }
  return excerptPattern(trimmed).test(content);
}

export function resolveSourceQuotes(
  quoteAttr: unknown,
  sourceIds: string[],
  sources: Record<string, Pick<SourcePayload, "page_content">>,
): Record<string, string[]> {
  const result: Record<string, string[]> = {};
  if (quoteAttr == null || quoteAttr === "") {
    return result;
  }

  let value: unknown = quoteAttr;
  if (typeof value === "string") {
    value = parseStructured(value);
  }

  if (value && typeof value === "object" && !Array.isArray(value)) {
    const dict = value as Record<string, unknown>;
    for (const sourceId of sourceIds) {
      const quotes: string[] = [];
      for (const [key, raw] of Object.entries(dict)) {
        if (sourceKeyMatches(key, sourceId)) {
          quotes.push(...asQuoteList(raw));
        }
      }
      const unique = uniqueQuotes(quotes);
      if (unique.length) {
        result[sourceId] = unique;
      }
    }
    return result;
  }

  const quotes = uniqueQuotes(asQuoteList(value));
  if (!quotes.length) {
    return result;
  }
  for (const sourceId of sourceIds) {
    const content = normalizeBookNewlines(sources[sourceId]?.page_content ?? "");
    const matching = quotes.filter((quote) => contentContainsExcerpt(content, quote));
    if (matching.length) {
      result[sourceId] = matching;
    }
  }
  return result;
}

type TextRange = { start: number; end: number };

function findExcerptRanges(text: string, excerpts: string[]): TextRange[] {
  const ranges: TextRange[] = [];
  for (const excerpt of excerpts) {
    const trimmed = excerpt.trim();
    if (!trimmed) {
      continue;
    }
    const pattern = excerptPattern(trimmed);
    for (const match of text.matchAll(pattern)) {
      if (match.index == null || !match[0]) {
        continue;
      }
      ranges.push({ start: match.index, end: match.index + match[0].length });
    }
  }
  ranges.sort((left, right) => left.start - right.start || right.end - left.end);
  const merged: TextRange[] = [];
  for (const range of ranges) {
    const last = merged[merged.length - 1];
    if (last && range.start <= last.end) {
      last.end = Math.max(last.end, range.end);
    } else {
      merged.push({ ...range });
    }
  }
  return merged;
}

export function quoteTextMarks(
  text: string,
  excerpts: string[],
  className: string,
  testIdPrefix: string,
): TextMark[] {
  return findExcerptRanges(text, excerpts).map((range, index) => ({
    start: range.start,
    end: range.end,
    className,
    testId: `${testIdPrefix}-${index}`,
  }));
}

function renderHighlightedSlice(
  text: string,
  globalStart: number,
  ranges: TextRange[],
  className: string,
  testIdPrefix: string,
  nextMarkIndex: { value: number },
): ReactNode {
  if (!text) {
    return null;
  }

  const hits: TextRange[] = [];
  for (const range of ranges) {
    const start = Math.max(range.start, globalStart) - globalStart;
    const end = Math.min(range.end, globalStart + text.length) - globalStart;
    if (start < end) {
      hits.push({ start, end });
    }
  }
  if (!hits.length) {
    return text;
  }

  const parts: ReactNode[] = [];
  let cursor = 0;
  for (const hit of hits) {
    if (hit.start > cursor) {
      parts.push(text.slice(cursor, hit.start));
    }
    const index = nextMarkIndex.value;
    nextMarkIndex.value += 1;
    parts.push(
      <mark
        key={`${testIdPrefix}-${index}`}
        className={className}
        data-testid={`${testIdPrefix}-${index}`}
      >
        {text.slice(hit.start, hit.end)}
      </mark>,
    );
    cursor = hit.end;
  }
  if (cursor < text.length) {
    parts.push(text.slice(cursor));
  }
  return parts;
}

export function highlightExcerpts(
  text: string,
  excerpts: string[],
  className = "source-quote-highlight",
  testIdPrefix = "source-quote-highlight",
): ReactNode {
  return renderSourcePageContent(text, excerpts, { testIdPrefix, className });
}

export type SourceCitationHandlers = {
  sourceId: string;
  onCiteClick?: (articleId: string, sourceId: string) => void;
  onArticleClick?: (articleId: string, sourceId: string) => void;
};

export function renderSourcePageContent(
  text: string,
  excerpts: string[],
  options: {
    testIdPrefix?: string;
    className?: string;
    citations?: SourceCitationHandlers;
  } = {},
): ReactNode {
  const className = options.className ?? "source-quote-highlight";
  const testIdPrefix = options.testIdPrefix ?? "source-quote-highlight";
  const ranges = findExcerptRanges(text, excerpts);
  const markup = parseBookMarkup(text);
  const hasMarkup = markup.some((part) => part.kind !== "text");
  if (!hasMarkup && !ranges.length) {
    return text;
  }

  const nextMarkIndex = { value: 0 };
  const nodes: ReactNode[] = [];
  let cursor = 0;

  markup.forEach((part, partIndex) => {
    if (part.kind === "text") {
      nodes.push(
        <span key={`${testIdPrefix}-text-${partIndex}`}>
          {renderHighlightedSlice(part.text, cursor, ranges, className, testIdPrefix, nextMarkIndex)}
        </span>,
      );
      cursor += part.text.length;
      return;
    }

    const rawLength = part.raw.length;
    if (part.kind === "cite") {
      nodes.push(
        <span key={`${testIdPrefix}-cite-${partIndex}`} className="book-cite-group">
          {part.ids.map((id, idIndex) => (
            <span key={`${testIdPrefix}-cite-${partIndex}-${id}-${idIndex}`}>
              {idIndex > 0 ? <span className="book-cite-sep">,</span> : null}
              <button
                type="button"
                className="book-cite-link"
                data-testid={`source-cite-${options.citations?.sourceId ?? "source"}-${id}`}
                onClick={(event) => {
                  event.stopPropagation();
                  options.citations?.onCiteClick?.(id, options.citations.sourceId);
                }}
              >
                {id}
              </button>
            </span>
          ))}
        </span>,
      );
    } else {
      nodes.push(
        <button
          key={`${testIdPrefix}-article-${partIndex}-${part.id}`}
          type="button"
          className="book-article-link"
          data-testid={`source-article-${options.citations?.sourceId ?? "source"}-${part.id}`}
          onClick={(event) => {
            event.stopPropagation();
            const sourceId = options.citations?.sourceId ?? "";
            (options.citations?.onArticleClick ?? options.citations?.onCiteClick)?.(part.id, sourceId);
          }}
        >
          [{part.id}]
        </button>,
      );
    }
    cursor += rawLength;
  });

  return nodes;
}
