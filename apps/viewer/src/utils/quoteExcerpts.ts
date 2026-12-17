import type { GraphResponse, NodeHistoryEvent, SourceConflictKept, SourceConflictOutcome, SourcePayload } from "../types";
import { isQuoteSpan, quoteRows, type QuoteSpan } from "./quoteDisplay";
import { sectionTitleForSource } from "./sourceTitle";

export type QuoteExcerpt = {
  node: string;
  sourceId: string;
  sentence: string;
};

export function collectQuoteExcerpts(
  history: NodeHistoryEvent[] | undefined,
  sourceId: string,
  nodeFilter?: string,
): QuoteExcerpt[] {
  const needle = sourceId.trim();
  if (!needle) {
    return [];
  }
  const nodeNeedle = (nodeFilter || "").trim().toLowerCase();
  const rows: QuoteExcerpt[] = [];
  const seen = new Set<string>();
  for (const event of history ?? []) {
    const node = String(event.node || "");
    if (nodeNeedle && node.toLowerCase() !== nodeNeedle && node.toLowerCase().replace(/[\s-]+/g, "_") !== nodeNeedle) {
      continue;
    }
    for (const row of quoteRows(event.quotes)) {
      if (row.sourceId !== needle) {
        continue;
      }
      const sentence = row.display;
      const key = `${node}|${row.sourceId}|${sentence}`;
      if (seen.has(key)) {
        continue;
      }
      seen.add(key);
      rows.push({ node, sourceId: row.sourceId, sentence });
    }
  }
  return rows;
}

export function storedQuotesForNode(
  graph: GraphResponse | null | undefined,
  nodeId: string,
  sourceId?: string,
): QuoteExcerpt[] {
  const needle = nodeId.trim().toLowerCase();
  const source = (sourceId || "").trim();
  if (!needle) {
    return [];
  }
  const rows: QuoteExcerpt[] = [];
  const seen = new Set<string>();

  function push(node: string, row: { sourceId: string; display: string }) {
    if (source && row.sourceId !== source) {
      return;
    }
    const key = `${node}|${row.sourceId}|${row.display}`;
    if (seen.has(key)) {
      return;
    }
    seen.add(key);
    rows.push({ node, sourceId: row.sourceId, sentence: row.display });
  }

  for (const event of graph?.node_history ?? []) {
    if (event.op === "source_conflict_resolved") {
      continue;
    }
    const node = String(event.node || "");
    if (node.toLowerCase() !== needle) {
      continue;
    }
    for (const row of quoteRows(event.quotes)) {
      push(node, row);
    }
  }
  for (const node of graph?.nodes ?? []) {
    const id = node.id || node.label;
    if (id.toLowerCase() !== needle && node.label.toLowerCase() !== needle) {
      continue;
    }
    for (const row of quoteRows(node.attrs?.quote)) {
      push(id, row);
    }
  }
  return rows;
}

export type SourceConflictKind = "one_kept" | "several_kept" | "unspecified";

export type SourceConflictQuote = {
  quoteIndex: number;
  sentence: string;
  sourceId: string;
  sourceTitle: string;
  /** Empty unless this quote was kept. */
  decisionLine: string;
  /** Null when the event has no outcome, so kept and rejected cannot be told apart. */
  kept: boolean | null;
};

export type SourceConflictView = {
  eventId: string;
  reason: string;
  kind: SourceConflictKind;
  quotes: SourceConflictQuote[];
};

function textField(span: QuoteSpan, key: string): string {
  const value = (span as Record<string, unknown>)[key];
  return typeof value === "string" ? value.trim() : "";
}

function spansOnEvent(quotes: unknown): QuoteSpan[] {
  if (Array.isArray(quotes)) {
    return quotes.filter(isQuoteSpan);
  }
  return isQuoteSpan(quotes) ? [quotes] : [];
}

/** Section title, then the literature source name when the quote stores one. */
export function conflictSourceTitle(
  span: QuoteSpan,
  sources?: Record<string, SourcePayload> | null,
): string {
  const sectionId = String(span.section_id || "").trim();
  const book = String(span.source_id || "").trim();
  const storedSection = textField(span, "section");
  const catalog = sectionId ? sources?.[sectionId] : undefined;
  const catalogTitle = catalog?.title?.trim()
    || (catalog ? sectionTitleForSource(catalog, "").trim() : "");
  const heading = catalogTitle || storedSection;
  const bookLabel = book && book !== sectionId ? book : "";
  if (heading && bookLabel && heading !== bookLabel) {
    return `${heading} · ${bookLabel}`;
  }
  return heading || bookLabel || sectionId || book;
}

function quoteView(span: QuoteSpan, quoteIndex: number, sources?: Record<string, SourcePayload> | null): SourceConflictQuote {
  const row = quoteRows([span])[0];
  return {
    quoteIndex,
    sentence: row?.display || "",
    sourceId: row?.sourceId || String(span.section_id || span.source_id || ""),
    sourceTitle: conflictSourceTitle(span, sources),
    decisionLine: "",
    kept: null,
  };
}

function formatWhen(criterion: string, conditions: string): string {
  if (criterion && conditions) {
    return `${criterion} when ${conditions}`;
  }
  if (conditions) {
    return `when ${conditions}`;
  }
  return criterion;
}

export function readSourceConflictOutcome(
  details: Record<string, unknown> | null | undefined,
): SourceConflictOutcome | null {
  const outcome = details?.outcome;
  if (!outcome || typeof outcome !== "object" || Array.isArray(outcome)) {
    return null;
  }
  const record = outcome as Record<string, unknown>;
  if (record.kind === "one_kept") {
    const quoteIndex = record.quote_index;
    if (typeof quoteIndex !== "number" || !Number.isInteger(quoteIndex) || quoteIndex < 0) {
      return null;
    }
    const criterion = typeof record.criterion === "string" ? record.criterion.trim() : "";
    return { kind: "one_kept", criterion, quote_index: quoteIndex };
  }
  if (record.kind !== "several_kept" || !Array.isArray(record.kept) || record.kept.length < 2) {
    return null;
  }
  const kept: SourceConflictKept[] = [];
  for (const item of record.kept) {
    if (!item || typeof item !== "object" || Array.isArray(item)) {
      return null;
    }
    const row = item as Record<string, unknown>;
    const quoteIndex = row.quote_index;
    if (typeof quoteIndex !== "number" || !Number.isInteger(quoteIndex) || quoteIndex < 0) {
      return null;
    }
    if (kept.some((existing) => existing.quote_index === quoteIndex)) {
      return null;
    }
    kept.push({
      criterion: typeof row.criterion === "string" ? row.criterion.trim() : "",
      conditions: typeof row.conditions === "string" ? row.conditions.trim() : "",
      quote_index: quoteIndex,
    });
  }
  return { kind: "several_kept", kept };
}

export function sourceConflictView(
  event: NodeHistoryEvent,
  sources?: Record<string, SourcePayload> | null,
): SourceConflictView | null {
  if (event.op !== "source_conflict_resolved") {
    return null;
  }
  const spans = spansOnEvent(event.quotes);
  const quotes = spans.map((span, quoteIndex) => quoteView(span, quoteIndex, sources));
  const reason = String(event.thoughts || "").trim();
  const unspecified: SourceConflictView = {
    eventId: event.event_id,
    reason,
    kind: "unspecified",
    quotes,
  };
  const outcome = readSourceConflictOutcome(event.details);
  if (!outcome) {
    return unspecified;
  }
  if (outcome.kind === "one_kept") {
    if (outcome.quote_index >= quotes.length) {
      return unspecified;
    }
    const decided = quotes.map((quote) => {
      const kept = quote.quoteIndex === outcome.quote_index;
      return {
        ...quote,
        kept,
        decisionLine: kept && outcome.criterion ? `Criterion: ${outcome.criterion}` : "",
      };
    });
    return {
      eventId: event.event_id,
      reason,
      kind: "one_kept",
      quotes: [...decided.filter((quote) => quote.kept), ...decided.filter((quote) => !quote.kept)],
    };
  }
  if (outcome.kept.some((item) => item.quote_index >= quotes.length)) {
    return unspecified;
  }
  const byIndex = new Map(outcome.kept.map((item) => [item.quote_index, item]));
  const keptQuotes = outcome.kept.map((item) => {
    const quote = quotes[item.quote_index];
    return {
      ...quote,
      kept: true,
      decisionLine: formatWhen(item.criterion, item.conditions),
    };
  });
  const dropped = quotes
    .filter((quote) => !byIndex.has(quote.quoteIndex))
    .map((quote) => ({ ...quote, kept: false }));
  return {
    eventId: event.event_id,
    reason,
    kind: "several_kept",
    quotes: [...keptQuotes, ...dropped],
  };
}

export function sourceConflictViews(
  graph: GraphResponse | null | undefined,
  nodeId: string,
  sources?: Record<string, SourcePayload> | null,
): SourceConflictView[] {
  const needle = nodeId.trim();
  if (!needle) {
    return [];
  }
  const views: SourceConflictView[] = [];
  for (const event of graph?.node_history ?? []) {
    if (event.node !== needle) {
      continue;
    }
    const view = sourceConflictView(event, sources);
    if (view) {
      views.push(view);
    }
  }
  return views;
}

export function collectNodeQuoteExcerpts(
  graph: GraphResponse | null | undefined,
  sourceId: string,
  nodeFilter?: string,
): QuoteExcerpt[] {
  const fromHistory = collectQuoteExcerpts(graph?.node_history, sourceId, nodeFilter);
  if (fromHistory.length) {
    return fromHistory;
  }
  const needle = sourceId.trim();
  const nodeNeedle = (nodeFilter || "").trim().toLowerCase();
  const rows: QuoteExcerpt[] = [];
  for (const node of graph?.nodes ?? []) {
    const id = node.id || node.label;
    if (nodeNeedle && id.toLowerCase() !== nodeNeedle && node.label.toLowerCase() !== nodeNeedle) {
      continue;
    }
    for (const row of quoteRows(node.attrs?.quote)) {
      if (row.sourceId !== needle) {
        continue;
      }
      rows.push({ node: id, sourceId: needle, sentence: row.display });
    }
  }
  return rows;
}
