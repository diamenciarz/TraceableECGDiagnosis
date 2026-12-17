import type { GraphResponse, RuleVisualization, SignalTraceNode } from "../types";

export type SignalGraphSelection = {
  highlightedNodeIds: Set<string>;
  highlightedEdgeIds: Set<string>;
  focusNodeIds: string[];
};

function normalizeKey(value: string): string {
  return value.trim().toLowerCase();
}

function resolveNodeIds(graph: GraphResponse, names: Iterable<string>): Set<string> {
  const exactIdMap = new Map<string, string[]>();
  const exactLabelMap = new Map<string, string[]>();
  const normalizedIdMap = new Map<string, string[]>();
  const normalizedLabelMap = new Map<string, string[]>();

  for (const node of graph.nodes) {
    const idMatches = exactIdMap.get(node.id) ?? [];
    idMatches.push(node.id);
    exactIdMap.set(node.id, idMatches);

    const labelMatches = exactLabelMap.get(node.label) ?? [];
    labelMatches.push(node.id);
    exactLabelMap.set(node.label, labelMatches);

    const normalizedId = normalizeKey(node.id);
    const normalizedIdMatches = normalizedIdMap.get(normalizedId) ?? [];
    normalizedIdMatches.push(node.id);
    normalizedIdMap.set(normalizedId, normalizedIdMatches);

    const normalizedLabel = normalizeKey(node.label);
    const normalizedLabelMatches = normalizedLabelMap.get(normalizedLabel) ?? [];
    normalizedLabelMatches.push(node.id);
    normalizedLabelMap.set(normalizedLabel, normalizedLabelMatches);
  }

  const resolved = new Set<string>();
  for (const rawName of names) {
    const name = rawName.trim();
    if (!name) continue;

    const exactIds = exactIdMap.get(name) ?? exactLabelMap.get(name) ?? [];
    if (exactIds.length > 0) {
      for (const id of exactIds) {
        resolved.add(id);
      }
      continue;
    }

    const normalized = normalizeKey(name);
    const fallbackIds = normalizedIdMap.get(normalized) ?? normalizedLabelMap.get(normalized) ?? [];
    for (const id of fallbackIds) {
      resolved.add(id);
    }
  }

  return resolved;
}

export function resolveGraphNodeIds(
  graph: GraphResponse | null,
  names: Iterable<string>,
): string[] {
  if (!graph) {
    return [];
  }
  return Array.from(resolveNodeIds(graph, names));
}

/**
 * TriggeredRules single-click / pin should only drive camera focus on the
 * clicked rule or symptom node. Full dependency highlighting is reserved for
 * explicit `children:<node>` search (middle-click), not automatic selection.
 */
export function buildSignalGraphSelection(
  graph: GraphResponse | null,
  selectedRule: RuleVisualization | null,
  pinnedTraceNode: SignalTraceNode | null,
): SignalGraphSelection {
  const empty: SignalGraphSelection = {
    highlightedNodeIds: new Set<string>(),
    highlightedEdgeIds: new Set<string>(),
    focusNodeIds: [],
  };

  if (!graph) {
    return empty;
  }

  // Prefer the pinned symptom/trace node; otherwise focus the selected rule only.
  if (pinnedTraceNode) {
    return {
      ...empty,
      focusNodeIds: resolveGraphNodeIds(graph, [pinnedTraceNode.node_name]),
    };
  }

  if (selectedRule) {
    return {
      ...empty,
      focusNodeIds: resolveGraphNodeIds(graph, [selectedRule.rule_name]),
    };
  }

  return empty;
}