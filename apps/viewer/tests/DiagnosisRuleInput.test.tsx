import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { OrderedDiagnosisPanel } from "../src/components/signal/OrderedDiagnosisPanel";
import type { RuleVisualization } from "../src/types";

const emptyIndexes = { kind: "points" as const, points: [], ranges: [] as [number, number][] };

const rule: RuleVisualization = {
  rule_name: "specific",
  formula: "stemi and quiet",
  satisfied: true,
  value: [true, false, null],
  beat_ids: [0, 1, 2],
  resulting_diagnoses: ["anterior"],
  aggregated: [],
  per_hit: [],
  triggered_symptoms: [
    {
      node_name: "stemi",
      source: "diagnosis",
      formula: null,
      lead: null,
      metric_name: null,
      value: [true, false, null],
      beat_ids: [0, 1, 2],
      available: true,
      indexes: emptyIndexes,
      components: [],
    },
    {
      node_name: "quiet",
      source: "diagnosis",
      formula: null,
      lead: null,
      metric_name: null,
      value: [null, null, null],
      beat_ids: [0, 1, 2],
      available: false,
      indexes: emptyIndexes,
      components: [],
    },
  ],
};

function renderPanel() {
  const props = {
    ruleViews: [rule],
    selectedRuleName: "specific",
    onSelectedRuleNameChange: vi.fn(),
    pinnedCardSelection: null,
    onTraceNodeHover: vi.fn(),
    onTraceIndexesHover: vi.fn(),
    onTraceIndexesHoverEnd: vi.fn(),
    onTraceNodeHoverEnd: vi.fn(),
    onTraceNodePin: vi.fn(),
    onRuleNameClick: vi.fn(),
    onChildrenSearch: vi.fn(),
    onClearPinnedTrace: vi.fn(),
    expectedBeatCount: 3,
    heartbeatIntervals: [[0, 10], [10, 20], [20, 30]] as [number, number][],
    graph: {
      meta: { path: "g.graphml", node_count: 4, edge_count: 0 },
      nodes: [
        { id: "anterior", label: "Anterior", type: "Diagnosis", sources: [], attrs: {} },
        { id: "stemi", label: "STEMI", type: "Diagnosis", sources: [], attrs: {} },
        { id: "quiet", label: "Quiet", type: "Diagnosis", sources: [], attrs: {} },
        { id: "specific", label: "Rule Specific", type: "Rule", sources: [], attrs: {} },
      ],
      edges: [],
      source_to_nodes: {},
      source_to_edges: {},
    },
  };
  return { ...render(<OrderedDiagnosisPanel {...props} />), props };
}

describe("diagnosis inputs on a rule card", () => {
  afterEach(() => {
    cleanup();
  });

  it("shows per-beat values, hover, and an undecided input as missing", () => {
    const { props } = renderPanel();
    fireEvent.click(screen.getByTestId("signal-diagnosis-unfold-all"));

    const stemi = screen.getByTestId("signal-trace-node-stemi");
    expect(stemi).toHaveAttribute("data-node-kind", "Diagnosis");
    expect(stemi).toHaveAttribute("data-node-inactive", "false");
    const values = screen.getByTestId("signal-trace-values-stemi");
    expect(values).toHaveClass("signal-trace-chip-hover-target");
    expect(values).toHaveTextContent("True");
    expect(values).toHaveTextContent("False");
    expect(values.querySelector('[data-beat-status="missing"]')).toHaveTextContent("-");

    fireEvent.mouseEnter(values);
    expect(props.onTraceIndexesHover).toHaveBeenCalledWith(
      expect.objectContaining({ node_name: "stemi" }),
      "areas",
    );
    fireEvent.click(stemi);
    expect(props.onTraceNodePin).toHaveBeenCalled();

    const card = screen.getByTestId("signal-rule-card-specific");
    const stemiSpan = within(card).getAllByText("stemi").find((node) => node.getAttribute("data-formula-truth"));
    const quietSpan = within(card).getAllByText("quiet").find((node) => node.getAttribute("data-formula-truth"));
    expect(stemiSpan).toHaveAttribute("data-formula-truth", "true");
    expect(stemiSpan).toHaveClass("signal-formula-true");
    expect(quietSpan).toHaveAttribute("data-formula-truth", "missing");
    expect(quietSpan).toHaveClass("signal-formula-missing");

    const quiet = screen.getByTestId("signal-trace-node-quiet");
    expect(quiet).toHaveAttribute("data-node-kind", "Diagnosis");
    expect(quiet).toHaveAttribute("data-node-inactive", "true");
    const quietValues = screen.getByTestId("signal-trace-values-quiet");
    expect(quietValues.querySelectorAll('[data-beat-status="missing"]')).toHaveLength(3);
  });
});
