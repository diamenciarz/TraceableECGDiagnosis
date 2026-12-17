export type QuoteSpan = {
  section_id?: string;
  source_id?: string;
  text?: string;
  span_kind?: string;
  page?: number | string | null;
  table_number?: string | null;
  figure_number?: string | null;
  start?: number;
  end?: number;
};

export function isQuoteSpan(value: unknown): value is QuoteSpan {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    return false;
  }
  const record = value as Record<string, unknown>;
  return "span_kind" in record || ("section_id" in record && ("start" in record || "text" in record));
}

function attribution(verb: string, noun: string, title: string, label: unknown, page: unknown): string {
  const name = typeof label === "string" ? label.trim() : "";
  const pageText = page === null || page === undefined || page === "" ? "" : String(page);
  if (name && pageText) {
    return `${verb} from ${title} ${name}, p. ${pageText}`;
  }
  if (pageText) {
    return `${verb} from a ${noun}, p. ${pageText}`;
  }
  if (name) {
    return `${verb} from ${title} ${name}`;
  }
  return `${verb} from a ${noun}`;
}

export function formatSpanDisplay(span: QuoteSpan): string {
  const kind = String(span.span_kind || "");
  if (kind === "page_transcription") {
    const page = span.page;
    const pageText = page === null || page === undefined || page === "" ? "" : String(page);
    return pageText ? `transcribed from p. ${pageText}` : "transcribed from a page";
  }
  if (kind === "table_transcription") {
    return attribution("transcribed", "table", "Table", span.table_number, span.page);
  }
  if (kind === "figure_description") {
    return attribution("described", "figure", "Figure", span.figure_number, span.page);
  }
  return `"${span.text || ""}"`;
}

export type QuoteRow = {
  sourceId: string;
  display: string;
  highlight: string;
};

export function quoteRows(quotes: unknown): QuoteRow[] {
  const items = Array.isArray(quotes) ? quotes : isQuoteSpan(quotes) ? [quotes] : [];
  return items.flatMap((item) => {
    if (!isQuoteSpan(item)) {
      return [];
    }
    const sourceId = String(item.section_id || item.source_id || "");
    return [{
      sourceId,
      display: formatSpanDisplay(item),
      highlight: String(item.text || ""),
    }];
  });
}

export type QuoteGroup = {
  sourceId: string;
  displays: string[];
  highlights: string[];
};

export function quoteGroups(quotes: unknown): QuoteGroup[] {
  const groups: QuoteGroup[] = [];
  const index = new Map<string, number>();
  for (const row of quoteRows(quotes)) {
    const existing = index.get(row.sourceId);
    if (existing === undefined) {
      index.set(row.sourceId, groups.length);
      groups.push({ sourceId: row.sourceId, displays: [row.display], highlights: [row.highlight] });
    } else {
      groups[existing].displays.push(row.display);
      groups[existing].highlights.push(row.highlight);
    }
  }
  return groups;
}
