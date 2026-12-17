import { useCallback, useMemo, useState } from "react";

import type { GraphResponse } from "../types";

type SearchField =
  | "any"
  | "id"
  | "label"
  | "type"
  | "description"
  | "sources"
  | "attrs"
  | "children";

const FIELD_ALIASES: Record<string, SearchField> = {
  id: "id",
  label: "label",
  type: "type",
  description: "description",
  desc: "description",
  sources: "sources",
  source: "sources",
  attrs: "attrs",
  attr: "attrs",
  children: "children",
  child: "children",
};

export type RankedNodeMatch = {
  id: string;
  score: number;
};

const TOKEN_SPLIT_REGEX = /\s+/;
const CASE_MATCH_PRIORITY_BONUS = 10_000;

type ParsedQuery = {
  field: SearchField;
  rawNeedle: string;
  needle: string;
  rawTokens: string[];
  tokens: string[];
};

type NodeSearchData = {
  idRaw: string;
  labelRaw: string;
  typeRaw: string;
  descriptionRaw: string;
  attrsRaw: string;
  sourcesRaw: string;
  id: string;
  label: string;
  type: string;
  description: string;
  attrs: string;
  sources: string;
  sourceSetLower: Set<string>;
  sourceSetRaw: Set<string>;
  combined: string;
};

function tokenize(value: string): string[] {
  return value.split(TOKEN_SPLIT_REGEX).filter(Boolean);
}

function parseQuery(query: string): ParsedQuery {
  const trimmed = query.trim();
  const colonIdx = trimmed.indexOf(":");

  if (colonIdx > 0) {
    const possibleField = trimmed.slice(0, colonIdx).trim().toLowerCase();
    const mapped = FIELD_ALIASES[possibleField];
    if (mapped) {
      const rawNeedle = trimmed.slice(colonIdx + 1).trim();
      const needle = rawNeedle.toLowerCase();
      return {
        field: mapped,
        rawNeedle,
        needle,
        rawTokens: tokenize(rawNeedle),
        tokens: tokenize(needle),
      };
    }
  }

  const rawNeedle = trimmed;
  const needle = rawNeedle.toLowerCase();
  return {
    field: "any",
    rawNeedle,
    needle,
    rawTokens: tokenize(rawNeedle),
    tokens: tokenize(needle),
  };
}

function scoreFieldText(text: string, needle: string, tokens: string[]): number {
  if (!needle) return 0;
  let score = 0;
  if (text === needle) score += 120;
  if (text.startsWith(needle)) score += 80;
  if (text.includes(needle)) score += 50;
  for (const token of tokens) {
    if (text.includes(token)) score += 18;
  }
  return score;
}

function scoreCaseSensitiveText(text: string, needle: string, tokens: string[]): number {
  if (!needle) return 0;
  let score = 0;
  if (text === needle) score += 140;
  if (text.startsWith(needle)) score += 95;
  if (text.includes(needle)) score += 60;
  for (const token of tokens) {
    if (text.includes(token)) score += 20;
  }
  return score;
}

function buildNodeSearchData(node: GraphResponse["nodes"][number]): NodeSearchData {
  const idRaw = node.id;
  const labelRaw = node.label;
  const typeRaw = node.type || "unknown";
  const attrsRaw = JSON.stringify(node.attrs ?? {});
  const descriptionRaw = String(node.attrs?.description ?? "");
  const sourceList = (node.sources ?? []).map((value) => String(value));
  const sourcesRaw = sourceList.join(" ");

  const id = idRaw.toLowerCase();
  const label = labelRaw.toLowerCase();
  const type = typeRaw.toLowerCase();
  const attrs = attrsRaw.toLowerCase();
  const description = descriptionRaw.toLowerCase();
  const sources = sourcesRaw.toLowerCase();
  const combined = `${id} ${label} ${type} ${attrs} ${description} ${sources}`;

  return {
    idRaw,
    labelRaw,
    typeRaw,
    descriptionRaw,
    attrsRaw,
    sourcesRaw,
    id,
    label,
    type,
    description,
    attrs,
    sources,
    sourceSetLower: new Set(sourceList.map((value) => value.toLowerCase())),
    sourceSetRaw: new Set(sourceList),
    combined,
  };
}

function scoreByField(data: NodeSearchData, query: ParsedQuery): number {
  if (!query.needle) return 0;

  if (query.field === "sources") {
    if (!query.tokens.length) return 0;
    const allPresent = query.tokens.every((token) => data.sourceSetLower.has(token));
    if (!allPresent) return 0;

    const allCasePresent = query.rawTokens.every((token) => data.sourceSetRaw.has(token));
    const caseBonus = allCasePresent ? CASE_MATCH_PRIORITY_BONUS + query.rawTokens.length * 20 : 0;
    return 200 + query.tokens.length * 10 + caseBonus;
  }

  if (query.field === "description") {
    const base = scoreFieldText(data.description, query.needle, query.tokens);
    if (!base) return 0;
    const caseScore = scoreCaseSensitiveText(data.descriptionRaw, query.rawNeedle, query.rawTokens);
    return base + (caseScore > 0 ? CASE_MATCH_PRIORITY_BONUS + caseScore : 0);
  }

  if (query.field === "id") {
    const base = scoreFieldText(data.id, query.needle, query.tokens);
    if (!base) return 0;
    const caseScore = scoreCaseSensitiveText(data.idRaw, query.rawNeedle, query.rawTokens);
    return base + (caseScore > 0 ? CASE_MATCH_PRIORITY_BONUS + caseScore : 0);
  }

  if (query.field === "label") {
    const base = scoreFieldText(data.label, query.needle, query.tokens);
    if (!base) return 0;
    const caseScore = scoreCaseSensitiveText(data.labelRaw, query.rawNeedle, query.rawTokens);
    return base + (caseScore > 0 ? CASE_MATCH_PRIORITY_BONUS + caseScore : 0);
  }

  if (query.field === "type") {
    const base = scoreFieldText(data.type, query.needle, query.tokens);
    if (!base) return 0;
    const caseScore = scoreCaseSensitiveText(data.typeRaw, query.rawNeedle, query.rawTokens);
    return base + (caseScore > 0 ? CASE_MATCH_PRIORITY_BONUS + caseScore : 0);
  }

  if (query.field === "attrs") {
    const base = scoreFieldText(data.attrs, query.needle, query.tokens);
    if (!base) return 0;
    const caseScore = scoreCaseSensitiveText(data.attrsRaw, query.rawNeedle, query.rawTokens);
    return base + (caseScore > 0 ? CASE_MATCH_PRIORITY_BONUS + caseScore : 0);
  }

  return 0;
}

function scoreAnyField(data: NodeSearchData, query: ParsedQuery): number {
  if (!query.needle) return 0;

  let score = 0;

  if (data.id === query.needle) score += 150;
  if (data.label === query.needle) score += 140;

  if (data.id.startsWith(query.needle)) score += 100;
  if (data.label.startsWith(query.needle)) score += 90;
  if (data.type.startsWith(query.needle)) score += 60;

  if (data.id.includes(query.needle)) score += 70;
  if (data.label.includes(query.needle)) score += 60;
  if (data.type.includes(query.needle)) score += 35;

  for (const token of query.tokens) {
    if (data.id.includes(token)) score += 25;
    if (data.label.includes(token)) score += 20;
    if (data.type.includes(token)) score += 12;
    if (data.attrs.includes(token)) score += 6;
    if (data.sources.includes(token)) score += 4;
  }

  if (query.tokens.length > 1 && query.tokens.every((token) => data.combined.includes(token))) {
    score += 30;
  }

  if (!score) return 0;

  const caseScore =
    scoreCaseSensitiveText(data.idRaw, query.rawNeedle, query.rawTokens) +
    scoreCaseSensitiveText(data.labelRaw, query.rawNeedle, query.rawTokens) +
    scoreCaseSensitiveText(data.typeRaw, query.rawNeedle, query.rawTokens) +
    scoreCaseSensitiveText(data.descriptionRaw, query.rawNeedle, query.rawTokens);

  return score + (caseScore > 0 ? CASE_MATCH_PRIORITY_BONUS + caseScore : 0);
}

function scoreNodeMatch(
  node: GraphResponse["nodes"][number],
  query: ParsedQuery,
): number {
  if (!query.needle) return 0;

  const data = buildNodeSearchData(node);
  if (query.field === "any") {
    return scoreAnyField(data, query);
  }
  return scoreByField(data, query);
}

export function rankNodeMatches(
  graph: GraphResponse | null,
  query: string,
): RankedNodeMatch[] {
  if (!graph) return [];

  const parsedQuery = parseQuery(query);
  if (!parsedQuery.needle) return [];

  return graph.nodes
    .map((node) => ({
      id: node.id,
      score: scoreNodeMatch(node, parsedQuery),
    }))
    .filter((item) => item.score > 0)
    .sort((a, b) => b.score - a.score || a.id.localeCompare(b.id));
}

export function findNodeMatches(graph: GraphResponse | null, query: string): string[] {
  return rankNodeMatches(graph, query).map((item) => item.id);
}

/**
 * Resolve seed nodes for `children:` by exact id/label only (no fuzzy/substring
 * ranking). Prefers case-sensitive equality; falls back to case-insensitive
 * full-string equality when that yields matches.
 */
function resolveExactChildrenSeeds(
  graph: GraphResponse,
  rawNeedle: string,
): string[] {
  const needle = rawNeedle.trim();
  if (!needle) return [];

  const caseSensitive = graph.nodes
    .filter((node) => node.id === needle || node.label === needle)
    .map((node) => node.id);
  if (caseSensitive.length > 0) {
    return caseSensitive;
  }

  const lowered = needle.toLowerCase();
  return graph.nodes
    .filter(
      (node) =>
        node.id.toLowerCase() === lowered || node.label.toLowerCase() === lowered,
    )
    .map((node) => node.id);
}

/**
 * For `children:<node>` search: include the matched node(s), every node with an
 * edge pointing to them, and all ancestors of those nodes recursively
 * (incoming BFS). Also include the connecting edge ids.
 *
 * Seed matching is an exact name filter (id or label), not ranked search.
 */
export function collectChildrenSubgraph(
  graph: GraphResponse | null,
  rawNeedle: string,
): { seedIds: string[]; nodeIds: string[]; edgeIds: string[] } {
  if (!graph) {
    return { seedIds: [], nodeIds: [], edgeIds: [] };
  }

  const startIds = resolveExactChildrenSeeds(graph, rawNeedle);
  if (startIds.length === 0) {
    return { seedIds: [], nodeIds: [], edgeIds: [] };
  }

  // Incoming adjacency: node id -> edges that point to it.
  const incomingEdgesByNode = new Map<string, GraphResponse["edges"]>();
  for (const edge of graph.edges) {
    const incoming = incomingEdgesByNode.get(edge.to) ?? [];
    incoming.push(edge);
    incomingEdgesByNode.set(edge.to, incoming);
  }

  const includedNodeIds = new Set<string>(startIds);
  const includedEdgeIds = new Set<string>();
  const queue = [...startIds];
  const visited = new Set<string>(startIds);

  while (queue.length > 0) {
    const currentId = queue.shift();
    if (!currentId) continue;

    for (const edge of incomingEdgesByNode.get(currentId) ?? []) {
      includedEdgeIds.add(edge.id);
      includedNodeIds.add(edge.from);
      if (!visited.has(edge.from)) {
        visited.add(edge.from);
        queue.push(edge.from);
      }
    }
  }

  return {
    seedIds: startIds,
    nodeIds: Array.from(includedNodeIds),
    edgeIds: Array.from(includedEdgeIds),
  };
}

export function useHighlightController(graph: GraphResponse | null) {
  const [highlightedNodeIds, setHighlightedNodeIds] = useState<string[]>([]);
  const [highlightedEdgeIds, setHighlightedEdgeIds] = useState<string[]>([]);
  const [statusText, setStatusText] = useState<string>("");

  const highlightedNodeSet = useMemo(
    () => new Set(highlightedNodeIds),
    [highlightedNodeIds],
  );

  const highlightedEdgeSet = useMemo(
    () => new Set(highlightedEdgeIds),
    [highlightedEdgeIds],
  );

  const clearHighlights = useCallback(() => {
    setHighlightedNodeIds((prev) => (prev.length ? [] : prev));
    setHighlightedEdgeIds((prev) => (prev.length ? [] : prev));
    setStatusText("");
  }, []);

  const highlightNodes = useCallback((nodeIds: string[], text?: string) => {
    const uniq = Array.from(new Set(nodeIds));
    setHighlightedNodeIds((prev) => {
      if (prev.length === uniq.length && prev.every((id, idx) => id === uniq[idx])) {
        return prev;
      }
      return uniq;
    });
    setStatusText(text ?? `Highlighted ${uniq.length} node(s).`);
  }, []);

  const highlightEdges = useCallback((edgeIds: string[]) => {
    const uniq = Array.from(new Set(edgeIds));
    setHighlightedEdgeIds((prev) => {
      if (prev.length === uniq.length && prev.every((id, idx) => id === uniq[idx])) {
        return prev;
      }
      return uniq;
    });
  }, []);

  const highlightBySource = useCallback(
    (sourceId: string) => {
      const ids = graph?.source_to_nodes[sourceId] ?? [];
      const edgeIds = graph?.source_to_edges[sourceId] ?? [];
      highlightNodes(
        ids,
        ids.length
          ? `Source ${sourceId} shared by ${ids.length} node(s) and ${edgeIds.length} edge(s).`
          : `No nodes found for source ${sourceId}.`,
      );
      highlightEdges(edgeIds);
    },
    [graph, highlightEdges, highlightNodes],
  );

  const searchNodes = useCallback(
    (query: string) => {
      const rankedMatches = rankNodeMatches(graph, query);
      const matches = rankedMatches.map((item) => item.id);

      const parsedQuery = parseQuery(query);
      if (parsedQuery.field === "sources") {
        const matchedEdgeIds = (graph?.edges ?? [])
          .filter((edge) => {
            const sourceSet = new Set(
              (edge.sources ?? []).map((value) => String(value).toLowerCase()),
            );
            return parsedQuery.tokens.every((token) => sourceSet.has(token));
          })
          .map((edge) => edge.id);

        highlightEdges(matchedEdgeIds);
        highlightNodes(
          matches,
          matches.length
            ? `Search matched ${matches.length} node(s) and highlighted ${matchedEdgeIds.length} edge(s).`
            : `No nodes match this search. Highlighted ${matchedEdgeIds.length} edge(s).`,
        );
        return rankedMatches;
      }

      if (parsedQuery.field === "children") {
        const { seedIds, nodeIds, edgeIds } = collectChildrenSubgraph(graph, parsedQuery.rawNeedle);
        highlightEdges(edgeIds);
        highlightNodes(
          nodeIds,
          nodeIds.length
            ? `Showing ${nodeIds.length} node(s) and ${edgeIds.length} edge(s) for children query.`
            : `No node found for children query "${parsedQuery.rawNeedle}".`,
        );
        // Candidate list shows every highlighted node; seeds rank first.
        const seedSet = new Set(seedIds);
        return nodeIds
          .map((id) => ({ id, score: seedSet.has(id) ? 1 : 0 }))
          .sort((a, b) => b.score - a.score || a.id.localeCompare(b.id));
      }

      setHighlightedEdgeIds((prev) => (prev.length ? [] : prev));
      highlightNodes(
        matches,
        matches.length
          ? `Search matched ${matches.length} node(s).`
          : "No nodes match this search.",
      );
      return rankedMatches;
    },
    [graph, highlightEdges, highlightNodes],
  );

  return {
    highlightedNodeSet,
    highlightedEdgeSet,
    statusText,
    clearHighlights,
    highlightNodes,
    highlightEdges,
    highlightBySource,
    searchNodes,
  };
}
