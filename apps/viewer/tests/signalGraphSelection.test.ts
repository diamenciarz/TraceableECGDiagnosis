import { describe, expect, it } from "vitest";

import { buildSignalGraphSelection } from "../src/utils/signalGraphSelection";
import type { GraphResponse, RuleVisualization, SignalTraceNode } from "../src/types";

const graphFixture: GraphResponse = {
  meta: {
    path: "fixture.graphml",
    node_count: 4,
    edge_count: 3,
  },
  nodes: [
    { id: "metric_v2", label: "metric_v2", type: "ECG", sources: [], attrs: {} },
    { id: "ST_deviation_J_point_lead_V2_above_0", label: "ST_deviation_J_point_lead_V2_above_0", type: "ECG", sources: [], attrs: {} },
    { id: "STEMI_rule", label: "STEMI rule", type: "Rule", sources: [], attrs: {} },
    { id: "diagnosis_stemi", label: "STEMI", type: "Diagnosis", sources: [], attrs: {} },
  ],
  edges: [
    { id: "e1", from: "metric_v2", to: "ST_deviation_J_point_lead_V2_above_0", sources: [], attrs: {} },
    { id: "e2", from: "ST_deviation_J_point_lead_V2_above_0", to: "STEMI_rule", sources: [], attrs: {} },
    { id: "e3", from: "STEMI_rule", to: "diagnosis_stemi", sources: [], attrs: {} },
  ],
  source_to_nodes: {},
  source_to_edges: {},
};

const pinnedTraceNode: SignalTraceNode = {
  node_name: "ST_deviation_J_point_lead_V2_above_0",
  source: "formula",
  formula: null,
  lead: "derived",
  metric_name: null,
  value: true,
  indexes: { kind: "points", points: [10], ranges: [] },
  components: [
    {
      node_name: "metric_v2",
      source: "metric",
      formula: null,
      lead: "V2",
      metric_name: "ST_deviation_J_point",
      value: 0.12,
      indexes: { kind: "points", points: [10], ranges: [] },
      components: [],
    },
  ],
};

const selectedRule: RuleVisualization = {
  rule_name: "STEMI_rule",
  resulting_diagnoses: ["STEMI"],
  aggregated: [],
  per_hit: [],
  triggered_symptoms: [pinnedTraceNode],
};

describe("buildSignalGraphSelection", () => {
  it("focuses the pinned trace node without auto-highlighting dependents", () => {
    const selection = buildSignalGraphSelection(graphFixture, selectedRule, pinnedTraceNode);

    expect(Array.from(selection.highlightedNodeIds)).toEqual([]);
    expect(Array.from(selection.highlightedEdgeIds)).toEqual([]);
    expect(selection.focusNodeIds).toEqual(["ST_deviation_J_point_lead_V2_above_0"]);
  });

  it("focuses only the selected rule when no trace is pinned", () => {
    const selection = buildSignalGraphSelection(graphFixture, selectedRule, null);

    expect(Array.from(selection.highlightedNodeIds)).toEqual([]);
    expect(Array.from(selection.highlightedEdgeIds)).toEqual([]);
    expect(selection.focusNodeIds).toEqual(["STEMI_rule"]);
  });
});