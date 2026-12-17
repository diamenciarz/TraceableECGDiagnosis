import { canonicalNodeType } from "../constants";
import type { GraphNode, GraphResponse } from "../types";
import { findGraphNodeByName } from "./diagnosisScope";
import type { ReportLink } from "./reportLinks";

const NODE_SCHEMES = new Set(["node", "rule", "feature", "patient"]);

function attrText(node: GraphNode, key: string): string {
  const raw = node.attrs?.[key];
  return raw == null ? "" : String(raw).trim();
}

export function reportLinkTooltip(
  graph: GraphResponse | null | undefined,
  link: Pick<ReportLink, "scheme" | "id">,
): string | null {
  if (!graph) {
    return null;
  }
  if (link.scheme === "ecg" || link.scheme === "beat" || link.scheme === "source" || link.scheme === "quote") {
    return null;
  }
  if (link.scheme && !NODE_SCHEMES.has(link.scheme)) {
    return null;
  }
  const ident = String(link.id || "").trim();
  if (!ident) {
    return null;
  }
  const node = findGraphNodeByName(graph, ident)
    ?? graph.nodes.find((item) => {
      if (canonicalNodeType(item.type) !== "Patient") {
        return false;
      }
      const attrs = item.attrs ?? {};
      return item.label === ident
        || item.id === ident
        || String(attrs.field ?? "") === ident
        || String(attrs.name ?? "") === ident;
    })
    ?? null;
  if (!node) {
    return null;
  }
  if (canonicalNodeType(node.type) === "Qualifier") {
    return attrText(node, "text") || null;
  }
  return attrText(node, "description") || null;
}
