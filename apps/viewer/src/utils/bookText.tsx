import type { MouseEvent, ReactNode } from "react";

import { articleAnchorId, parseBookMarkup } from "./bookCitations";

const SEARCH_CONTEXT_WORD_RADIUS = 4;

export function normalizeBookNewlines(text: string): string {
  return String(text ?? "")
    .replace(/\r\n/g, "\n")
    .replace(/\r/g, "\n")
    .replace(/\\n/g, "\n");
}

export function sectionParagraphs(text: string): string[] {
  return normalizeBookNewlines(text)
    .split(/\n\s*\n/)
    .map((part) => part.replace(/^\s+|\s+$/g, ""))
    .filter(Boolean);
}

export type TextMark = {
  start: number;
  end: number;
  className: string;
  anchor?: string;
  testId?: string;
};

/** Trimmed paragraph slices of `text`, with starts in that same string. */
export function paragraphSourceRanges(text: string): { start: number; text: string }[] {
  const ranges: { start: number; text: string }[] = [];
  const splitter = /\n\s*\n/g;
  let last = 0;
  let match: RegExpExecArray | null;
  const push = (from: number, to: number) => {
    const raw = text.slice(from, to);
    const lead = raw.length - raw.trimStart().length;
    const trail = raw.length - raw.trimEnd().length;
    const body = trail === 0 ? raw.slice(lead) : raw.slice(lead, raw.length - trail);
    if (!body) {
      return;
    }
    ranges.push({ start: from + lead, text: body });
  };
  while ((match = splitter.exec(text)) !== null) {
    push(last, match.index);
    last = match.index + match[0].length;
  }
  push(last, text.length);
  return ranges;
}

/** Search highlights whose anchors match the plain-text section search keys. */
export function markdownSearchMarks(sectionId: string, text: string, query: string): TextMark[] {
  const needle = query.trim();
  if (!needle) {
    return [];
  }
  const normalized = normalizeBookNewlines(text);
  const expression = new RegExp(`(${escapeRegExp(needle)})`, "ig");
  const marks: TextMark[] = [];
  paragraphSourceRanges(normalized).forEach((paragraph, paragraphIndex) => {
    for (const match of paragraph.text.matchAll(expression)) {
      if (match.index == null || !match[0]) {
        continue;
      }
      marks.push({
        start: paragraph.start + match.index,
        end: paragraph.start + match.index + match[0].length,
        className: "book-search-highlight",
        anchor: `${sectionId}-content-${paragraphIndex}-${match.index}`,
      });
    }
  });
  return marks;
}

export function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export type BookCitationHandlers = {
  fileName: string;
  version: string;
  onCiteClick: (articleId: string, event: MouseEvent<HTMLButtonElement>) => void;
  onArticleClick: (articleId: string, event: MouseEvent<HTMLButtonElement>) => void;
};

export function renderBookContent(
  text: string,
  normalizedQuery: string,
  anchorBase: string | undefined,
  citations?: BookCitationHandlers,
): ReactNode {
  if (!citations) {
    return renderHighlightedText(text, normalizedQuery, anchorBase);
  }
  const parts = parseBookMarkup(text);
  if (parts.length === 1 && parts[0]?.kind === "text") {
    return renderHighlightedText(text, normalizedQuery, anchorBase);
  }
  return parts.map((part, index) => {
    if (part.kind === "text") {
      return (
        <span key={`${anchorBase ?? "book"}-text-${index}`}>
          {renderHighlightedText(part.text, normalizedQuery, anchorBase ? `${anchorBase}-t${index}` : undefined)}
        </span>
      );
    }
    if (part.kind === "cite") {
      return (
        <span key={`${anchorBase ?? "book"}-cite-${index}`} className="book-cite-group">
          {part.ids.map((id, idIndex) => (
            <span key={`${anchorBase ?? "book"}-cite-${index}-${id}`}>
              {idIndex > 0 ? <span className="book-cite-sep">,</span> : null}
              <button
                type="button"
                className="book-cite-link"
                data-testid={`book-cite-${id}`}
                onClick={(event) => citations.onCiteClick(id, event)}
              >
                {id}
              </button>
            </span>
          ))}
        </span>
      );
    }
    return (
      <button
        key={`${anchorBase ?? "book"}-article-${index}-${part.id}`}
        type="button"
        className="book-article-link"
        id={articleAnchorId(citations.fileName, citations.version, part.id)}
        data-testid={`book-article-${part.id}`}
        onClick={(event) => citations.onArticleClick(part.id, event)}
      >
        [{part.id}]
      </button>
    );
  });
}

export function renderHighlightedRanges(
  text: string,
  ranges: Array<{ start: number; length: number }>,
  anchorBase?: string,
): ReactNode {
  if (!text) {
    return text;
  }
  const sorted = [...ranges]
    .map((range) => {
      const start = Math.max(0, range.start);
      const end = Math.min(text.length, start + Math.max(0, range.length));
      return { start, length: end - start };
    })
    .filter((range) => range.length > 0)
    .sort((left, right) => left.start - right.start);

  if (sorted.length === 0) {
    return text;
  }

  const parts: ReactNode[] = [];
  let cursor = 0;
  sorted.forEach((range, index) => {
    if (range.start < cursor) {
      return;
    }
    if (range.start > cursor) {
      parts.push(text.slice(cursor, range.start));
    }
    const slice = text.slice(range.start, range.start + range.length);
    parts.push(
      <mark
        key={`highlight-${index}-${range.start}`}
        className="book-search-highlight"
        data-search-anchor={anchorBase ? `${anchorBase}-${range.start}` : undefined}
      >
        {slice}
      </mark>,
    );
    cursor = range.start + range.length;
  });
  if (cursor < text.length) {
    parts.push(text.slice(cursor));
  }
  return parts;
}

export function renderHighlightedText(text: string, normalizedQuery: string, anchorBase?: string): ReactNode {
  if (!normalizedQuery) {
    return text;
  }

  const expression = new RegExp(`(${escapeRegExp(normalizedQuery)})`, "ig");
  const parts = text.split(expression);
  const lowerText = text.toLowerCase();
  let fromIndex = 0;

  return parts.map((part, index) => {
    if (part.toLowerCase() !== normalizedQuery) {
      return part;
    }

    const matchStart = lowerText.indexOf(part.toLowerCase(), fromIndex);
    const nextFromIndex = matchStart === -1 ? fromIndex : matchStart + part.length;
    fromIndex = nextFromIndex;

    const anchorId = anchorBase && matchStart !== -1
      ? `${anchorBase}-${matchStart}`
      : undefined;

    return (
      <mark
        key={`highlight-${index}-${part}`}
        className="book-search-highlight"
        data-search-anchor={anchorId}
      >
        {part}
      </mark>
    );
  });
}

export function buildSearchSnippet(text: string, matchStart: number, queryLength: number): string {
  const normalized = text.replace(/\s+/g, " ").trim();
  if (!normalized) {
    return "";
  }

  const safeStart = Math.max(0, matchStart);
  const safeEnd = Math.min(normalized.length, safeStart + queryLength);
  const words = Array.from(normalized.matchAll(/\S+/g)).map((match) => ({
    start: match.index ?? 0,
    end: (match.index ?? 0) + match[0].length,
  }));

  if (!words.length) {
    return normalized;
  }

  let startWordIndex = words.findIndex((word) => word.end > safeStart);
  if (startWordIndex === -1) {
    startWordIndex = Math.max(0, words.length - 1);
  }

  let endWordIndex = words.findIndex((word) => word.start >= safeEnd);
  endWordIndex = endWordIndex === -1 ? words.length - 1 : Math.max(startWordIndex, endWordIndex);

  const snippetStartWord = Math.max(0, startWordIndex - SEARCH_CONTEXT_WORD_RADIUS);
  const snippetEndWord = Math.min(words.length - 1, endWordIndex + SEARCH_CONTEXT_WORD_RADIUS);
  const snippetStart = words[snippetStartWord].start;
  const snippetEnd = words[snippetEndWord].end;
  const prefix = snippetStart > 0 ? "..." : "";
  const suffix = snippetEnd < normalized.length ? "..." : "";

  return `${prefix}${normalized.slice(snippetStart, snippetEnd)}${suffix}`;
}

export function toRoleLabel(role: string): string {
  const normalized = (role || "message").replace(/[_-]+/g, " ").trim();
  if (!normalized) {
    return "Message";
  }

  return normalized.charAt(0).toUpperCase() + normalized.slice(1);
}

export function stringifyDetails(details: Record<string, unknown>): string {
  const entries = Object.entries(details ?? {});
  if (!entries.length) {
    return "";
  }

  return JSON.stringify(details, null, 2);
}
