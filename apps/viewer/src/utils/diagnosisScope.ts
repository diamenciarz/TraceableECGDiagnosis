import { canonicalNodeType } from "../constants";
import { collectChildrenSubgraph } from "../hooks/useHighlightController";
import type {
  GraphNode,
  GraphResponse,
  RuleVisualization,
  SignalTraceNode,
  TraceTreeNode,
} from "../types";
import {
  buildOrderedDiagnosisGroups,
  buildTraceTreesByRule,
  isConcreteLead,
} from "./signalTrace";
import { resolveGraphNodeIds } from "./signalGraphSelection";
import { filterSourceMap } from "./filterSourceMap";
import { edgeRelation } from "./graphEdgeRelation";

function normalizeName(value: string): string {
  return value.trim().toLowerCase();
}

function namesMatch(node: GraphNode, name: string): boolean {
  const needle = name.trim();
  if (!needle) {
    return false;
  }
  return (
    node.id === needle
    || node.label === needle
    || normalizeName(node.id) === normalizeName(needle)
    || normalizeName(node.label) === normalizeName(needle)
  );
}

function collectLeadsFromNode(node: SignalTraceNode, leads: Set<string>): void {
  if (isConcreteLead(node.lead)) {
    leads.add(node.lead);
  }
  for (const child of node.components ?? []) {
    collectLeadsFromNode(child, leads);
  }
}

export function collectFormulaLeads(rules: RuleVisualization[] | null | undefined): string[] {
  const leads = new Set<string>();
  for (const rule of rules ?? []) {
    for (const symptom of rule.triggered_symptoms ?? []) {
      collectLeadsFromNode(symptom, leads);
    }
  }
  return Array.from(leads);
}

export function emptyDisplayGraph(graph: GraphResponse): GraphResponse {
  return {
    ...graph,
    meta: {
      ...graph.meta,
      node_count: 0,
      edge_count: 0,
    },
    nodes: [],
    edges: [],
    source_to_nodes: {},
    source_to_edges: {},
  };
}

export function filterGraphToChildren(
  graph: GraphResponse | null,
  diagnosisName: string | null | undefined,
): GraphResponse | null {
  if (!graph) {
    return null;
  }

  const needle = diagnosisName?.trim() ?? "";
  if (!needle) {
    return graph;
  }

  const { seedIds, nodeIds, edgeIds } = collectChildrenSubgraph(graph, needle);
  if (seedIds.length === 0) {
    return graph;
  }
  const nodeIdSet = new Set(nodeIds);
  const edgeIdSet = new Set(edgeIds);
  const ruleIds = new Set(
    graph.nodes.filter((node) => node.type === "Rule").map((node) => node.id),
  );
  const ruledDiagnosisIds = new Set<string>();
  const nodesById = new Map(graph.nodes.map((node) => [node.id, node]));
  for (const edge of graph.edges) {
    if (!ruleIds.has(edge.from)) {
      continue;
    }
    const target = nodesById.get(edge.to);
    if (target?.type !== "Diagnosis") {
      continue;
    }
    const relation = (edge.relation || "").toLowerCase();
    if (!relation || relation === "results_in") {
      ruledDiagnosisIds.add(edge.to);
    }
  }
  for (const node of graph.nodes) {
    if (node.type === "Diagnosis" && !ruledDiagnosisIds.has(node.id)) {
      nodeIdSet.add(node.id);
    }
  }
  const nodes = graph.nodes.filter((node) => nodeIdSet.has(node.id));
  const edges = graph.edges.filter(
    (edge) => edgeIdSet.has(edge.id) && nodeIdSet.has(edge.from) && nodeIdSet.has(edge.to),
  );
  const visibleNodeIds = new Set(nodes.map((node) => node.id));
  const visibleEdgeIds = new Set(edges.map((edge) => edge.id));

  return {
    ...graph,
    meta: {
      ...graph.meta,
      node_count: nodes.length,
      edge_count: edges.length,
    },
    nodes,
    edges,
    source_to_nodes: filterSourceMap(graph.source_to_nodes ?? {}, visibleNodeIds),
    source_to_edges: filterSourceMap(graph.source_to_edges ?? {}, visibleEdgeIds),
  };
}

export function findGraphNodeByName(
  graph: GraphResponse | null,
  name: string | null | undefined,
): GraphNode | null {
  const needle = name?.trim() ?? "";
  if (!graph || !needle) {
    return null;
  }
  const ids = resolveGraphNodeIds(graph, [needle]);
  const id = ids[0];
  if (!id) {
    return null;
  }
  return graph.nodes.find((node) => node.id === id) ?? null;
}

export function collectQualifiersForTargets(
  graph: GraphResponse | null,
  targetIds: Iterable<string>,
): GraphNode[] {
  if (!graph) {
    return [];
  }
  const targets = new Set(targetIds);
  const nodesById = new Map(graph.nodes.map((node) => [node.id, node]));
  const found: GraphNode[] = [];
  const seen = new Set<string>();
  for (const edge of graph.edges) {
    if (edgeRelation(edge) !== "qualifies" || !targets.has(edge.to)) {
      continue;
    }
    const node = nodesById.get(edge.from);
    if (!node || canonicalNodeType(node.type) !== "Qualifier" || seen.has(node.id)) {
      continue;
    }
    seen.add(node.id);
    found.push(node);
  }
  return found;
}

export function collectPatientsFeedingRules(
  graph: GraphResponse | null,
  ruleIds: Iterable<string>,
): GraphNode[] {
  if (!graph) {
    return [];
  }
  const rules = new Set(ruleIds);
  const nodesById = new Map(graph.nodes.map((node) => [node.id, node]));
  const found: GraphNode[] = [];
  const seen = new Set<string>();
  for (const edge of graph.edges) {
    if (!rules.has(edge.to)) {
      continue;
    }
    const rel = edgeRelation(edge);
    if (rel && rel !== "triggers") {
      continue;
    }
    const node = nodesById.get(edge.from);
    if (!node || canonicalNodeType(node.type) !== "Patient" || seen.has(node.id)) {
      continue;
    }
    seen.add(node.id);
    found.push(node);
  }
  return found;
}

export type RuleDivMatch =
  | { kind: "diagnosis"; diagnosisName: string }
  | { kind: "rule"; diagnosisName: string; ruleName: string }
  | {
    kind: "trace";
    diagnosisName: string;
    ruleName: string;
    traceNodeId: string;
    node: SignalTraceNode;
  };

function diagnosisNamesEqual(left: string, right: string): boolean {
  return left === right || normalizeName(left) === normalizeName(right);
}

function collectTracesInTree(
  tree: TraceTreeNode,
  node: GraphNode,
  diagnosisName: string,
  ruleName: string,
  matches: RuleDivMatch[],
): void {
  if (namesMatch(node, tree.node.node_name)) {
    matches.push({
      kind: "trace",
      diagnosisName,
      ruleName,
      traceNodeId: tree.id,
      node: tree.node,
    });
  }
  for (const child of tree.children) {
    collectTracesInTree(child, node, diagnosisName, ruleName, matches);
  }
}

export function ruleDivMatchKey(match: RuleDivMatch): string {
  if (match.kind === "diagnosis") {
    return `diagnosis:${match.diagnosisName}`;
  }
  if (match.kind === "rule") {
    return `rule:${match.diagnosisName}:${match.ruleName}`;
  }
  return `trace:${match.diagnosisName}:${match.traceNodeId}`;
}

/** Left-panel occurrences of a graph node, in display order. */
export function findAllRuleDivMatches(
  ruleViews: RuleVisualization[],
  node: GraphNode,
): RuleDivMatch[] {
  const extra =
    node.type === "Diagnosis" ? [node.id, node.label].filter(Boolean) : [];
  const groups = buildOrderedDiagnosisGroups(ruleViews, null, extra);
  const treesByRule = buildTraceTreesByRule(ruleViews);
  const matches: RuleDivMatch[] = [];

  for (const group of groups) {
    for (const rule of group.rules) {
      for (const tree of treesByRule[rule.rule_name] ?? []) {
        collectTracesInTree(tree, node, group.diagnosisName, rule.rule_name, matches);
      }
      if (namesMatch(node, rule.rule_name)) {
        matches.push({
          kind: "rule",
          diagnosisName: group.diagnosisName,
          ruleName: rule.rule_name,
        });
      }
    }
    if (namesMatch(node, group.diagnosisName)) {
      matches.push({
        kind: "diagnosis",
        diagnosisName: group.diagnosisName,
      });
    }
  }

  return matches;
}

export function pickRuleDivMatch(
  matches: RuleDivMatch[],
  preferredDiagnosisName?: string | null,
  previous?: RuleDivMatch | null,
): RuleDivMatch | null {
  if (matches.length === 0) {
    return null;
  }

  const preferred = preferredDiagnosisName?.trim() ?? "";
  const preferredMatches = preferred
    ? matches.filter((match) => diagnosisNamesEqual(match.diagnosisName, preferred))
    : [];
  const scoped = preferredMatches.length > 0 ? preferredMatches : matches;

  if (!previous) {
    return scoped[0] ?? null;
  }

  const previousKey = ruleDivMatchKey(previous);
  const previousIndex = scoped.findIndex((match) => ruleDivMatchKey(match) === previousKey);
  if (previousIndex < 0) {
    return scoped[0] ?? null;
  }
  return scoped[(previousIndex + 1) % scoped.length] ?? null;
}

export function findRuleDivForGraphNode(
  ruleViews: RuleVisualization[],
  node: GraphNode,
  preferredDiagnosisName?: string | null,
  previous?: RuleDivMatch | null,
): RuleDivMatch | null {
  return pickRuleDivMatch(
    findAllRuleDivMatches(ruleViews, node),
    preferredDiagnosisName,
    previous,
  );
}
