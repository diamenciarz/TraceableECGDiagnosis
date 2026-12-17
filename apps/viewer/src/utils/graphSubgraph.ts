import type { GraphResponse } from "../types";
import { filterSourceMap } from "./filterSourceMap";

/** Keep only listed nodes and edges whose endpoints are both kept. */
export function filterGraphToNodeIds(
  graph: GraphResponse | null,
  nodeIds: readonly string[],
): GraphResponse | null {
  if (!graph) {
    return null;
  }
  const allowed = new Set(nodeIds);
  const nodes = graph.nodes.filter((node) => allowed.has(node.id));
  const visibleNodeIds = new Set(nodes.map((node) => node.id));
  const edges = graph.edges.filter(
    (edge) => visibleNodeIds.has(edge.from) && visibleNodeIds.has(edge.to),
  );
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
