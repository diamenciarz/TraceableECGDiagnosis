import { describe, expect, it } from "vitest";

import type { GraphResponse, NodeHistoryEvent } from "../src/types";
import type { QuoteSpan } from "../src/utils/quoteDisplay";
import {
  collectNodeQuoteExcerpts,
  collectQuoteExcerpts,
  readSourceConflictOutcome,
  sourceConflictView,
} from "../src/utils/quoteExcerpts";

function span(sectionId: string, text: string): QuoteSpan {
  return {
    text,
    source_id: "Book",
    section_id: sectionId,
    start: 0,
    end: text.length,
    span_kind: "verbatim",
  };
}

const graph: GraphResponse = {
  meta: { path: "g.graphml", node_count: 1, edge_count: 0 },
  nodes: [
    {
      id: "STEMI",
      label: "STEMI",
      type: "Diagnosis",
      sources: ["Book/V2/8"],
      attrs: { quote: [span("Book/V2/8", "Fallback quote on the node.")] },
    },
  ],
  edges: [],
  source_to_nodes: {},
  source_to_edges: {},
  node_history: [
    {
      event_id: "e1",
      op: "created",
      node: "STEMI",
      tool: "define_diagnosis_node",
      at: "",
      agent: "",
      thoughts: "",
      quotes: [span("Book/V2/8", "Age-adjusted STE cutoffs rise after 40.")],
      sources: ["Book/V2/8"],
      details: {},
    },
  ],
};

describe("collectQuoteExcerpts", () => {
  it("returns matching node-history sentences", () => {
    const rows = collectQuoteExcerpts(graph.node_history, "Book/V2/8", "STEMI");
    expect(rows.map((row) => row.sentence)).toEqual(['"Age-adjusted STE cutoffs rise after 40."']);
  });
});

describe("collectNodeQuoteExcerpts", () => {
  it("prefers node history over attrs.quote", () => {
    const rows = collectNodeQuoteExcerpts(graph, "Book/V2/8");
    expect(rows.map((row) => row.sentence)).toEqual(['"Age-adjusted STE cutoffs rise after 40."']);
  });

  it("falls back to node attrs.quote when history is empty", () => {
    const rows = collectNodeQuoteExcerpts({ ...graph, node_history: [] }, "Book/V2/8", "STEMI");
    expect(rows.map((row) => row.sentence)).toEqual(['"Fallback quote on the node."']);
  });
});

describe("source conflict decision", () => {
  const event: NodeHistoryEvent = {
    event_id: "h1",
    op: "source_conflict_resolved",
    node: "STEMI",
    tool: "resolve_conflict",
    at: "",
    agent: "",
    thoughts: "Kept the age split.",
    quotes: [
      span("Guide/V1/1", "Men under 40 need 2.5 mm."),
      span("Guide/V1/2", "Use 1 mm everywhere."),
    ],
    sources: ["Guide/V1/1", "Guide/V1/2"],
    details: {
      outcome: { kind: "one_kept", criterion: "2.5 mm under 40", quote_index: 0 },
    },
  };

  it("reads a one_kept outcome and marks the other quote not kept", () => {
    const view = sourceConflictView(event);
    expect(view?.kind).toBe("one_kept");
    expect(view?.quotes.map((quote) => quote.kept)).toEqual([true, false]);
    expect(view?.quotes[0].decisionLine).toBe("Criterion: 2.5 mm under 40");
    expect(view?.reason).toBe("Kept the age split.");
  });

  it("leaves quotes unlabeled when the outcome index does not resolve", () => {
    const view = sourceConflictView({
      ...event,
      details: { outcome: { kind: "one_kept", criterion: "missing", quote_index: 4 } },
    });
    expect(view?.kind).toBe("unspecified");
    expect(view?.quotes.every((quote) => quote.kept === null)).toBe(true);
    expect(readSourceConflictOutcome({ outcome: { kind: "rejected" } })).toBeNull();
  });
});
