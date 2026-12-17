import type { GraphNode, GraphResponse } from "../types";
import { edgeRelation } from "./graphEdgeRelation";

export { edgeRelation } from "./graphEdgeRelation";

export function subtypeGroups(
  graph: GraphResponse | null | undefined,
  nodeId: string,
): { parents: GraphNode[]; children: GraphNode[] } {
  if (!graph) {
    return { parents: [], children: [] };
  }
  const nodesById = new Map(graph.nodes.map((node) => [node.id, node]));
  const parents: GraphNode[] = [];
  const children: GraphNode[] = [];
  const seenParents = new Set<string>();
  const seenChildren = new Set<string>();
  for (const edge of graph.edges) {
    if (edgeRelation(edge) !== "subtype_of") {
      continue;
    }
    if (edge.from === nodeId) {
      const parent = nodesById.get(edge.to);
      if (parent && !seenParents.has(parent.id)) {
        seenParents.add(parent.id);
        parents.push(parent);
      }
    }
    if (edge.to === nodeId) {
      const child = nodesById.get(edge.from);
      if (child && !seenChildren.has(child.id)) {
        seenChildren.add(child.id);
        children.push(child);
      }
    }
  }
  const byLabel = (left: GraphNode, right: GraphNode) => {
    const label = (left.label || left.id).localeCompare(right.label || right.id);
    return label || left.id.localeCompare(right.id);
  };
  parents.sort(byLabel);
  children.sort(byLabel);
  return { parents, children };
}
