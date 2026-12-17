import type { GraphEdge } from "../types";

/** Normalized edge relation; falls back to attrs when relation is empty. */
export function edgeRelation(edge: GraphEdge): string {
  const fromAttr = edge.attrs?.relationship ?? edge.attrs?.relation;
  const named = String(edge.relation ?? "").trim();
  const raw = named || String(fromAttr ?? "").trim();
  return raw.toLowerCase();
}
