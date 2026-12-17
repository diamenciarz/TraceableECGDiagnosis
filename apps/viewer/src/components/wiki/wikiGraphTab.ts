import { filterGraphToNodeIds } from "../../utils/graphSubgraph";
import type { GraphResponse } from "../../types";
import {
  WIKI_GRAPH_TAB_ID,
  wikiGoToHistoryIndex,
  wikiNavigateTab,
  wikiOpenTab,
  type WikiTabState,
  type WikiTarget,
} from "./wikiTabs";
import { wikiTypeForGraphNodeType } from "./wikiGraphTypeMap";

export const GRAPH_TAB_ROOT_ID = "graph";

export function isDefaultGraphTabView(target: WikiTarget | null | undefined): boolean {
  if (!target) {
    return true;
  }
  return target.type === "graph" && target.id === GRAPH_TAB_ROOT_ID && !target.nodeIds?.length && !target.foldRootId;
}

export function graphTabViewLabel(target: WikiTarget): string {
  if (isDefaultGraphTabView(target)) {
    return "Graph";
  }
  return target.label?.trim() || target.id;
}

export function graphWidgetTabTarget(nodeIds: readonly string[], label?: string): WikiTarget {
  const sorted = [...nodeIds].sort();
  return {
    type: "graph",
    id: `nodes:${sorted.join("+")}`,
    label: label?.trim() || "Graph",
    nodeIds: sorted,
  };
}

export function graphSubtreeTabTarget(foldRootId: string, label?: string): WikiTarget {
  return {
    type: "graph",
    id: `subtree:${foldRootId}`,
    label: label?.trim() || foldRootId,
    foldRootId,
  };
}

function graphViewsEqual(left: WikiTarget | null | undefined, right: WikiTarget | null | undefined): boolean {
  if (!left || !right) {
    return false;
  }
  return (
    left.type === right.type
    && left.id === right.id
    && (left.foldRootId ?? null) === (right.foldRootId ?? null)
    && (left.nodeIds ?? []).join("\0") === (right.nodeIds ?? []).join("\0")
  );
}

export function wikiActiveGraphTabView(state: WikiTabState): WikiTarget | null {
  const tab = state.tabs.find((entry) => entry.id === WIKI_GRAPH_TAB_ID);
  if (!tab) {
    return null;
  }
  return tab.history[tab.cursor] ?? null;
}

export function wikiOpenGraphView(state: WikiTabState, view: WikiTarget): WikiTabState {
  const next = wikiOpenTab(state, { type: "graph", id: GRAPH_TAB_ROOT_ID, label: "Graph" });
  const tab = next.tabs.find((entry) => entry.id === WIKI_GRAPH_TAB_ID);
  const current = tab?.history[tab.cursor];
  if (graphViewsEqual(current, view)) {
    return next;
  }
  if (isDefaultGraphTabView(view)) {
    return wikiGoToHistoryIndex(next, WIKI_GRAPH_TAB_ID, 0);
  }
  return wikiNavigateTab(next, WIKI_GRAPH_TAB_ID, view);
}

export type GraphTabDisplay = {
  graph: GraphResponse | null;
  foldRootId: string | null;
  fitNodeIds: string[] | null;
};

export function resolveGraphTabDisplay(input: {
  view: WikiTarget | null | undefined;
  scopedGraph: GraphResponse | null;
  fullGraph: GraphResponse | null;
  defaultFoldRootId: string | null;
}): GraphTabDisplay {
  const { view, scopedGraph, fullGraph, defaultFoldRootId } = input;
  if (!view || isDefaultGraphTabView(view)) {
    return {
      graph: scopedGraph,
      foldRootId: defaultFoldRootId,
      fitNodeIds: null,
    };
  }
  if (view.nodeIds?.length) {
    const universe = fullGraph ?? scopedGraph;
    const subgraph = filterGraphToNodeIds(universe, view.nodeIds);
    return {
      graph: subgraph,
      foldRootId: null,
      fitNodeIds: [...view.nodeIds],
    };
  }
  if (view.foldRootId) {
    return {
      graph: fullGraph ?? scopedGraph,
      foldRootId: view.foldRootId,
      fitNodeIds: null,
    };
  }
  return {
    graph: scopedGraph,
    foldRootId: defaultFoldRootId,
    fitNodeIds: null,
  };
}

export function wikiTargetForGraphNode(node: { id: string; label: string; type: string }): WikiTarget {
  return {
    type: wikiTypeForGraphNodeType(node.type),
    id: node.id,
    label: node.label || node.id,
  };
}
