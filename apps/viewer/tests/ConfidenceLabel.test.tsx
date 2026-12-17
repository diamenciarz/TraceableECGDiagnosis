import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { ConfidenceLabel } from "../src/components/report/ConfidenceLabel";
import type { GraphResponse } from "../src/types";
import type { QuoteSpan } from "../src/utils/quoteDisplay";

function span(sectionId: string, text: string): QuoteSpan {
  return {
    text,
    source_id: "Synthetic",
    section_id: sectionId,
    start: 0,
    end: text.length,
    span_kind: "verbatim",
  };
}

function graphWithQuote(sectionId: string, text: string): GraphResponse {
  return {
    meta: { path: "g.graphml", node_count: 1, edge_count: 0 },
    nodes: [
      {
        id: "STEMI",
        label: "STEMI",
        type: "Diagnosis",
        sources: [sectionId],
        attrs: { quote: span(sectionId, text) },
      },
    ],
    edges: [],
    source_to_nodes: {},
    source_to_edges: {},
  };
}

describe("ConfidenceLabel", () => {
  afterEach(() => {
    cleanup();
  });

  it("shows label: value for each stated figure next to its quote", () => {
    const sourceId = "Synthetic/V1/2";
    render(
      <ConfidenceLabel
        block={{
          type: "confidence",
          node: "STEMI",
          source: "q_1",
          value: "Class IIa",
          stated_figures: [{ label: "sensitivity", value: "83%" }],
        }}
        graph={graphWithQuote(sourceId, "Synthetic sensitivity 83% for this pattern.")}
      />,
    );
    const widget = screen.getByTestId("report-confidence");
    expect(within(widget).getByText("sensitivity: 83%")).toBeInTheDocument();
    expect(widget).toHaveTextContent("Synthetic sensitivity 83% for this pattern.");
    expect(within(widget).queryByText("Class IIa")).toBeNull();
  });

  it("shows only the quote when there are no stated figures", () => {
    const sourceId = "Synthetic/V1/1";
    render(
      <ConfidenceLabel
        block={{
          type: "confidence",
          node: "STEMI",
          source: sourceId,
        }}
        graph={graphWithQuote(sourceId, "Synthetic certainty excerpt for tests.")}
      />,
    );
    const widget = screen.getByTestId("report-confidence");
    expect(widget).toHaveTextContent("Synthetic certainty excerpt for tests.");
    expect(widget.querySelector(".report-confidence-figure")).toBeNull();
    expect(within(widget).queryByText("Class IIa")).toBeNull();
  });

  it("opens the quote's source, not the case quote id", () => {
    const onOpenSource = vi.fn();
    const sourceId = "Synthetic/V1/1";
    render(
      <ConfidenceLabel
        block={{
          type: "confidence",
          node: "STEMI",
          source: "q_1",
        }}
        graph={graphWithQuote(sourceId, "Synthetic certainty excerpt for tests.")}
        onOpenSource={onOpenSource}
      />,
    );
    fireEvent.click(within(screen.getByTestId("report-confidence")).getByRole("button", { name: "Open in Source" }));
    expect(onOpenSource).toHaveBeenCalledWith(sourceId);
  });
});
