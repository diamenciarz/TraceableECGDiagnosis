import type { AgentReasoningMessage } from "../types";
import { formatSpanDisplay, isQuoteSpan } from "./quoteDisplay";

const INTERNAL_GRAPH_WRITES = new Set(["add_or_update_edge"]);

export type SectionVisit = {
  visitId: string;
  agent: string;
  subagent: string;
  trigger: string;
  purpose: string;
  summary: string;
  graphWrites: string[];
  notes: string[];
  quotes: string[];
  status: string;
  updatedAt: string;
};

function asString(value: unknown): string {
  return typeof value === "string" ? value.trim() : "";
}

function asStringList(value: unknown): string[] {
  if (!Array.isArray(value)) {
    return [];
  }
  const seen = new Set<string>();
  const items: string[] = [];
  for (const entry of value) {
    const text = asString(entry);
    if (!text || seen.has(text)) {
      continue;
    }
    seen.add(text);
    items.push(text);
  }
  return items;
}

export function isInternalGraphWrite(name: string): boolean {
  const text = name.trim();
  if (!text) {
    return true;
  }
  const lower = text.toLowerCase();
  if (INTERNAL_GRAPH_WRITES.has(lower)) {
    return true;
  }
  return text.startsWith("_") || lower.startsWith("probe_") || lower.includes("quote_probe");
}

export function visibleGraphWrites(names: unknown): string[] {
  return asStringList(names).filter((name) => !isInternalGraphWrite(name));
}

function quoteText(value: unknown): string[] {
  if (Array.isArray(value)) {
    return value.flatMap(quoteText);
  }
  if (isQuoteSpan(value)) {
    const display = formatSpanDisplay(value);
    return display ? [display] : [];
  }
  return [];
}

function quoteSpansFromDetails(details: Record<string, unknown>): string[] {
  const fromList = asStringList(details.quote_spans);
  if (fromList.length) {
    return fromList;
  }
  const quotes = details.quotes;
  if (Array.isArray(quotes) || isQuoteSpan(quotes)) {
    return quoteText(quotes);
  }
  return [];
}

export function isVisitMessage(message: AgentReasoningMessage): boolean {
  const details = message.details ?? {};
  return Boolean(
    details.kind === "section_visit"
    || details.kind === "node_history"
    || details.visit_id
    || details.subagent
    || details.purpose
    || details.graph_writes
    || details.updated_at,
  );
}

export function isNodeHistoryMessage(message: AgentReasoningMessage): boolean {
  return (message.details ?? {}).kind === "node_history";
}

export function visitFromMessage(message: AgentReasoningMessage): SectionVisit {
  const details = message.details ?? {};
  return {
    visitId: asString(details.visit_id),
    agent: asString(details.agent),
    subagent: asString(details.subagent) || asString(details.op) || message.role || "assistant",
    trigger: asString(details.trigger),
    purpose: asString(details.purpose),
    summary: (message.content || "").trim(),
    graphWrites: visibleGraphWrites(details.graph_writes),
    notes: asStringList(details.notes),
    quotes: quoteSpansFromDetails(details),
    status: asString(details.status),
    updatedAt: asString(details.updated_at),
  };
}

export function formatVisitTime(iso: string): string {
  if (!iso) {
    return "";
  }
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return iso;
  }
  return date.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function visitRoleLabel(subagent: string): string {
  const normalized = (subagent || "visit").replace(/[_-]+/g, " ").trim();
  if (!normalized) {
    return "Visit";
  }
  return normalized.charAt(0).toUpperCase() + normalized.slice(1);
}

export type VisitSearchFieldKind = "role" | "write" | "quote";

export type VisitSearchField = {
  kind: VisitSearchFieldKind;
  text: string;
  quoteIndex?: number;
  writeName?: string;
};

export const VISIT_SEARCH_FIELD_ORDER: Record<VisitSearchFieldKind, number> = {
  role: 0,
  write: 1,
  quote: 2,
};

export function visitSearchFields(visit: SectionVisit): VisitSearchField[] {
  const fields: VisitSearchField[] = [];
  const role = visitRoleLabel(visit.subagent);
  if (role) {
    fields.push({ kind: "role", text: role });
  }
  visit.graphWrites.forEach((name) => {
    if (name) {
      fields.push({ kind: "write", text: name, writeName: name });
    }
  });
  visit.quotes.forEach((quote, quoteIndex) => {
    if (quote) {
      fields.push({ kind: "quote", text: quote, quoteIndex });
    }
  });
  return fields;
}

export function joinVisitSearchFields(fields: VisitSearchField[]): {
  haystack: string;
  ranges: Array<{ start: number; end: number; field: VisitSearchField }>;
} {
  let haystack = "";
  const ranges: Array<{ start: number; end: number; field: VisitSearchField }> = [];
  for (const field of fields) {
    if (haystack.length > 0) {
      haystack += " ";
    }
    const start = haystack.length;
    haystack += field.text;
    ranges.push({ start, end: haystack.length, field });
  }
  return { haystack, ranges };
}

export function visitFieldAnchorBase(
  sectionId: string,
  visitIndex: number,
  field: VisitSearchField,
): string {
  switch (field.kind) {
    case "role":
      return `${sectionId}-reasoning-${visitIndex}-role`;
    case "write":
      return `${sectionId}-reasoning-${visitIndex}-write-${field.writeName ?? ""}`;
    case "quote":
      return `${sectionId}-reasoning-${visitIndex}-quote-${field.quoteIndex ?? 0}`;
  }
}

export function visitDetailsSearchText(message: AgentReasoningMessage): string {
  if (!isVisitMessage(message)) {
    return "";
  }
  return joinVisitSearchFields(visitSearchFields(visitFromMessage(message))).haystack;
}

export function visitSearchText(message: AgentReasoningMessage): string {
  return visitDetailsSearchText(message);
}
