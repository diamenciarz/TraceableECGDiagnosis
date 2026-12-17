import { useLayoutEffect, useMemo, useRef, type ReactNode } from "react";

import { MarkdownView } from "../MarkdownView";
import type { TextMark } from "../../utils/bookText";
import {
  findQuoteHighlightRange,
  rangesFromStoredSpans,
  scrollQuoteMarkIntoScroller,
  type QuoteHighlightRange,
} from "../../utils/patientQuoteSpans";

export type ContextTextHighlight = {
  quote: string;
  span?: { start: number; end: number } | null;
};

type ContextTextPreviewProps = {
  text: string;
  format?: string | null;
  testId: string;
  highlight?: ContextTextHighlight | null;
  /** Stored offsets only. When set, the preview does not re-search the text. */
  highlights?: ReadonlyArray<{ start: number; end: number }> | null;
};

const HIGHLIGHT_CLASS = "patient-quote-highlight";

function scrollMarkIntoPreviewScroller(scroller: HTMLElement, mark: HTMLElement): void {
  scrollQuoteMarkIntoScroller(scroller, mark);
}

function mergeStoredRanges(ranges: QuoteHighlightRange[]): QuoteHighlightRange[] {
  if (ranges.length === 0) {
    return [];
  }
  const sorted = [...ranges].sort((left, right) => left.start - right.start || left.end - right.end);
  const merged: QuoteHighlightRange[] = [{ ...sorted[0] }];
  for (const range of sorted.slice(1)) {
    const last = merged[merged.length - 1];
    if (range.start <= last.end) {
      last.end = Math.max(last.end, range.end);
      continue;
    }
    merged.push({ ...range });
  }
  return merged;
}

function resolveHighlightRanges(
  text: string,
  highlight?: ContextTextHighlight | null,
  highlights?: ReadonlyArray<{ start: number; end: number }> | null,
): QuoteHighlightRange[] {
  if (highlights && highlights.length > 0) {
    return mergeStoredRanges(rangesFromStoredSpans(highlights, text.length));
  }
  if (highlight?.span && Number.isInteger(highlight.span.start) && Number.isInteger(highlight.span.end)) {
    return mergeStoredRanges(rangesFromStoredSpans([highlight.span], text.length));
  }
  if (!highlight) {
    return [];
  }
  const found = findQuoteHighlightRange(text, highlight.quote, highlight.span ?? null);
  return found ? [found] : [];
}

function renderPlainHighlights(
  text: string,
  ranges: QuoteHighlightRange[],
  markRef: (node: HTMLElement | null) => void,
): ReactNode {
  if (ranges.length === 0) {
    return text;
  }
  const parts: ReactNode[] = [];
  let cursor = 0;
  ranges.forEach((range, index) => {
    const start = Math.max(0, Math.min(text.length, range.start));
    const end = Math.max(start, Math.min(text.length, range.end));
    if (start > cursor) {
      parts.push(text.slice(cursor, start));
    }
    if (end > start) {
      parts.push(
        <mark
          key={`hl-${index}`}
          ref={index === 0 ? markRef : undefined}
          className={HIGHLIGHT_CLASS}
          data-testid="patient-quote-mark"
        >
          {text.slice(start, end)}
        </mark>,
      );
    }
    cursor = Math.max(cursor, end);
  });
  if (cursor < text.length) {
    parts.push(text.slice(cursor));
  }
  return parts;
}

export function ContextTextPreview({
  text,
  format,
  testId,
  highlight,
  highlights,
}: ContextTextPreviewProps) {
  const scrollerRef = useRef<HTMLDivElement | null>(null);
  const markRef = useRef<HTMLElement | null>(null);
  const ranges = useMemo(
    () => resolveHighlightRanges(text, highlight, highlights),
    [highlight, highlights, text],
  );
  const marks: TextMark[] = useMemo(
    () => ranges.map((range) => ({
      start: range.start,
      end: range.end,
      className: HIGHLIGHT_CLASS,
      testId: "patient-quote-mark",
    })),
    [ranges],
  );
  const rangeKey = ranges.map((range) => `${range.start}:${range.end}`).join("|");

  useLayoutEffect(() => {
    if (ranges.length === 0 || !scrollerRef.current) {
      return;
    }
    const mark = markRef.current ?? scrollerRef.current.querySelector('[data-testid="patient-quote-mark"]');
    if (mark instanceof HTMLElement) {
      scrollMarkIntoPreviewScroller(scrollerRef.current, mark);
    }
  }, [rangeKey, ranges.length, text, format, highlight?.quote, highlight?.span?.start, highlight?.span?.end]);

  const assignMarkRef = (node: HTMLElement | null) => {
    markRef.current = node;
  };

  if (format === "markdown") {
    return (
      <div
        ref={scrollerRef}
        className="patient-document-preview-scroller"
        data-testid={testId}
      >
        <div className="patient-document-preview is-markdown">
          <MarkdownView source={text} marks={marks} testId={`${testId}-markdown`} />
        </div>
      </div>
    );
  }
  return (
    <div
      ref={scrollerRef}
      className="patient-document-preview-scroller"
      data-testid={testId}
    >
      <pre className="patient-document-preview is-text">
        {renderPlainHighlights(text, ranges, assignMarkRef)}
      </pre>
    </div>
  );
}
