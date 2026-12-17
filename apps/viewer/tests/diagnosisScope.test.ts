import { describe, expect, it } from "vitest";

import {
  collectFormulaLeads,
  collectPatientsFeedingRules,
  collectQualifiersForTargets,
  emptyDisplayGraph,
  filterGraphToChildren,
  findAllRuleDivMatches,
  findGraphNodeByName,
  findRuleDivForGraphNode,
  pickRuleDivMatch,
} from "../src/utils/diagnosisScope";
import type { GraphResponse, RuleVisualization } from "../src/types";

const graphFixture: GraphResponse = {
  meta: {
    path: "fixture.graphml",
    node_count: 6,
    edge_count: 5,
  },
  nodes: [
    { id: "metric_v2", label: "metric_v2", type: "ECG", sources: ["1"], attrs: {} },
    { id: "ST_deviation_J_point_lead_V2_above_0", label: "ST_deviation_J_point_lead_V2_above_0", type: "ECG", sources: [], attrs: {} },
    { id: "STEMI_rule", label: "STEMI rule", type: "Rule", sources: [], attrs: {} },
    { id: "diagnosis_stemi", label: "STEMI", type: "Diagnosis", sources: [], attrs: {} },
    { id: "unrelated_rule", label: "Unrelated rule", type: "Rule", sources: [], attrs: {} },
    { id: "unrelated_dx", label: "Unrelated", type: "Diagnosis", sources: [], attrs: {} },
    { id: "orphan_dx", label: "Orphan", type: "Diagnosis", sources: [], attrs: {} },
  ],
  edges: [
    { id: "e1", from: "metric_v2", to: "ST_deviation_J_point_lead_V2_above_0", sources: [], attrs: {} },
    { id: "e2", from: "ST_deviation_J_point_lead_V2_above_0", to: "STEMI_rule", sources: [], attrs: {} },
    { id: "e3", from: "STEMI_rule", to: "diagnosis_stemi", sources: [], attrs: {} },
    { id: "e4", from: "unrelated_rule", to: "unrelated_dx", sources: [], attrs: {} },
    { id: "e5", from: "metric_v2", to: "unrelated_rule", sources: [], attrs: {} },
  ],
  source_to_nodes: {
    "1": ["metric_v2", "unrelated_rule"],
  },
  source_to_edges: {},
};

const ruleViews: RuleVisualization[] = [
  {
    rule_name: "STEMI_rule",
    resulting_diagnoses: ["STEMI"],
    aggregated: [],
    per_hit: [],
    triggered_symptoms: [
      {
        node_name: "ST_deviation_J_point_lead_V2_above_0",
        source: "formula",
        formula: null,
        lead: "derived",
        metric_name: null,
        value: [true],
        indexes: { kind: "points", points: [10], ranges: [] },
        components: [
          {
            node_name: "metric_v2",
            source: "metric",
            formula: null,
            lead: "V2",
            metric_name: "ST_deviation_J_point",
            value: [0.12],
            indexes: { kind: "points", points: [10], ranges: [] },
            components: [],
          },
          {
            node_name: "metric_ii",
            source: "metric",
            formula: null,
            lead: "II",
            metric_name: "ST_deviation_J_point",
            value: [0.08],
            indexes: { kind: "points", points: [12], ranges: [] },
            components: [],
          },
        ],
      },
    ],
  },
];

describe("filterGraphToChildren", () => {
  it("keeps the diagnosis and its incoming children, not unrelated nodes", () => {
    const subgraph = filterGraphToChildren(graphFixture, "STEMI");
    const ids = subgraph?.nodes.map((node) => node.id).sort() ?? [];

    expect(ids).toEqual([
      "STEMI_rule",
      "ST_deviation_J_point_lead_V2_above_0",
      "diagnosis_stemi",
      "metric_v2",
      "orphan_dx",
    ]);
    expect(subgraph?.edges.map((edge) => edge.id).sort()).toEqual(["e1", "e2", "e3"]);
    expect(subgraph?.source_to_nodes["1"]).toEqual(["metric_v2"]);
  });

  it("returns the full graph when no diagnosis is selected", () => {
    const subgraph = filterGraphToChildren(graphFixture, null);
    expect(subgraph?.nodes).toEqual(graphFixture.nodes);
    expect(subgraph?.edges).toEqual(graphFixture.edges);
  });

  it("keeps the full graph when the diagnosis is not in the graph", () => {
    const subgraph = filterGraphToChildren(graphFixture, "MINOCA");
    expect(subgraph?.nodes).toEqual(graphFixture.nodes);
    expect(subgraph?.edges).toEqual(graphFixture.edges);
  });

  it("builds an empty display graph that keeps catalog metadata", () => {
    const empty = emptyDisplayGraph(graphFixture);
    expect(empty.nodes).toEqual([]);
    expect(empty.edges).toEqual([]);
    expect(empty.meta.path).toBe(graphFixture.meta.path);
  });

  it("keeps diagnosis nodes that have no rules on the scoped canvas", () => {
    const subgraph = filterGraphToChildren(graphFixture, "STEMI");
    const ids = subgraph?.nodes.map((node) => node.id) ?? [];
    expect(ids).toContain("orphan_dx");
    expect(ids).not.toContain("unrelated_dx");
    expect(ids).not.toContain("unrelated_rule");
  });

  it("does not treat subtype_of as a ruled diagnosis", () => {
    const graph: GraphResponse = {
      ...graphFixture,
      nodes: [
        ...graphFixture.nodes,
        { id: "specific_dx", label: "Specific", type: "Diagnosis", sources: [], attrs: {} },
        { id: "broad_only", label: "Broad Only", type: "Diagnosis", sources: [], attrs: {} },
      ],
      edges: [
        ...graphFixture.edges,
        {
          id: "sub1",
          from: "specific_dx",
          to: "broad_only",
          relation: "subtype_of",
          sources: [],
          attrs: { relationship: "subtype_of" },
        },
        {
          id: "sub_rule",
          from: "STEMI_rule",
          to: "orphan_dx",
          relation: "subtype_of",
          sources: [],
          attrs: { relationship: "subtype_of" },
        },
      ],
    };
    const scoped = filterGraphToChildren(graph, "STEMI");
    const ids = scoped?.nodes.map((node) => node.id) ?? [];
    expect(ids).toContain("orphan_dx");
    expect(ids).toContain("specific_dx");
    expect(ids).toContain("broad_only");
    expect(ids).not.toContain("unrelated_dx");
    const onParent = filterGraphToChildren(graph, "broad_only");
    expect(onParent?.edges.map((edge) => edge.id)).toContain("sub1");
    expect(onParent?.nodes.map((node) => node.id)).toContain("specific_dx");
    expect(collectQualifiersForTargets(graph, ["broad_only"])).toEqual([]);
  });
});

describe("collectFormulaLeads", () => {
  it("collects concrete leads and skips derived", () => {
    expect(collectFormulaLeads(ruleViews).sort()).toEqual(["II", "V2"]);
  });
});

describe("side-node collectors", () => {
  it("finds qualifiers that qualify a target and patients that feed a rule", () => {
    const graph: GraphResponse = {
      ...graphFixture,
      nodes: [
        ...graphFixture.nodes,
        {
          id: "stemi_caveat",
          label: "stemi_caveat",
          type: "Qualifier",
          sources: [],
          attrs: { text: "mimic risk" },
        },
        { id: "age", label: "age", type: "Patient", sources: [], attrs: { datatype: "number" } },
      ],
      edges: [
        ...graphFixture.edges,
        {
          id: "q1",
          from: "stemi_caveat",
          to: "diagnosis_stemi",
          relation: "qualifies",
          sources: [],
          attrs: {},
        },
        {
          id: "p1",
          from: "age",
          to: "STEMI_rule",
          relation: "triggers",
          sources: [],
          attrs: {},
        },
      ],
    };

    expect(collectQualifiersForTargets(graph, ["diagnosis_stemi"]).map((node) => node.id)).toEqual([
      "stemi_caveat",
    ]);
    expect(collectPatientsFeedingRules(graph, ["STEMI_rule"]).map((node) => node.id)).toEqual(["age"]);
  });
});

describe("findRuleDivForGraphNode", () => {
  it("maps a trace node to its rule div", () => {
    const node = findGraphNodeByName(graphFixture, "metric_v2");
    expect(node).not.toBeNull();
    expect(findRuleDivForGraphNode(ruleViews, node!)).toMatchObject({
      kind: "trace",
      diagnosisName: "STEMI",
      ruleName: "STEMI_rule",
      node: { node_name: "metric_v2" },
    });
  });

  it("maps a rule node to its rule card", () => {
    const node = findGraphNodeByName(graphFixture, "STEMI_rule");
    expect(findRuleDivForGraphNode(ruleViews, node!)).toEqual({
      kind: "rule",
      diagnosisName: "STEMI",
      ruleName: "STEMI_rule",
    });
  });

  it("maps a diagnosis node to its diagnosis card", () => {
    const node = findGraphNodeByName(graphFixture, "STEMI");
    expect(findRuleDivForGraphNode(ruleViews, node!)).toEqual({
      kind: "diagnosis",
      diagnosisName: "STEMI",
    });
  });

  it("prefers the rule-div under the current diagnosis when a symptom is shared", () => {
    const sharedViews: RuleVisualization[] = [
      ...ruleViews,
      {
        rule_name: "unrelated_rule",
        resulting_diagnoses: ["Unrelated"],
        aggregated: [],
        per_hit: [],
        triggered_symptoms: [
          {
            node_name: "metric_v2",
            source: "metric",
            formula: null,
            lead: "V2",
            metric_name: "ST_deviation_J_point",
            value: [0.01],
            indexes: { kind: "points", points: [10], ranges: [] },
            components: [],
          },
        ],
      },
    ];
    const node = findGraphNodeByName(graphFixture, "metric_v2");
    expect(findRuleDivForGraphNode(sharedViews, node!, "Unrelated")).toMatchObject({
      kind: "trace",
      diagnosisName: "Unrelated",
      ruleName: "unrelated_rule",
      node: { node_name: "metric_v2" },
    });
    expect(findRuleDivForGraphNode(sharedViews, node!, "STEMI")).toMatchObject({
      kind: "trace",
      diagnosisName: "STEMI",
      ruleName: "STEMI_rule",
    });
  });

  it("cycles through occurrences of a shared node under the preferred diagnosis", () => {
    const multi: RuleVisualization[] = [
      ...ruleViews,
      {
        rule_name: "Second_rule",
        resulting_diagnoses: ["STEMI"],
        aggregated: [],
        per_hit: [],
        triggered_symptoms: [
          {
            node_name: "metric_v2",
            source: "metric",
            formula: null,
            lead: "V2",
            metric_name: "ST_deviation_J_point",
            value: [0.04],
            indexes: { kind: "points", points: [11], ranges: [] },
            components: [],
          },
        ],
      },
      {
        rule_name: "unrelated_rule",
        resulting_diagnoses: ["Unrelated"],
        aggregated: [],
        per_hit: [],
        triggered_symptoms: [
          {
            node_name: "metric_v2",
            source: "metric",
            formula: null,
            lead: "V2",
            metric_name: "ST_deviation_J_point",
            value: [0.01],
            indexes: { kind: "points", points: [10], ranges: [] },
            components: [],
          },
        ],
      },
    ];
    const node = findGraphNodeByName(graphFixture, "metric_v2")!;
    const matches = findAllRuleDivMatches(multi, node);
    const first = pickRuleDivMatch(matches, "STEMI", null);
    const second = pickRuleDivMatch(matches, "STEMI", first);
    const third = pickRuleDivMatch(matches, "STEMI", second);

    expect(first).toMatchObject({ diagnosisName: "STEMI", ruleName: "STEMI_rule", kind: "trace" });
    expect(second).toMatchObject({ diagnosisName: "STEMI", ruleName: "Second_rule", kind: "trace" });
    expect(third).toMatchObject({ diagnosisName: "STEMI", ruleName: "STEMI_rule", kind: "trace" });
    expect(pickRuleDivMatch(matches, "Unrelated", null)).toMatchObject({
      diagnosisName: "Unrelated",
      ruleName: "unrelated_rule",
    });
  });
});
