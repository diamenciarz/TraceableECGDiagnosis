import graphTypeToWikiJson from "@shared-fixtures/graph_type_to_wiki.json";

export const GRAPH_TYPE_TO_WIKI: Readonly<Record<string, string>> = graphTypeToWikiJson;

/** Legacy stored wiki tab types that should open the canonical page type. */
const STORED_WIKI_PAGE_TYPE_ALIASES: Readonly<Record<string, string>> = {
  ecg: "feature",
};

export function wikiTypeForGraphNodeType(graphType: string): string {
  const trimmed = graphType.trim();
  if (!trimmed) {
    return "entity";
  }
  const mapped = GRAPH_TYPE_TO_WIKI[trimmed];
  if (mapped) {
    return mapped;
  }
  return trimmed.toLowerCase();
}

export function normalizeStoredWikiPageType(pageType: string): string {
  const trimmed = pageType.trim();
  if (!trimmed) {
    return trimmed;
  }
  const key = trimmed.toLowerCase().replace(/-/g, "_");
  return STORED_WIKI_PAGE_TYPE_ALIASES[key] ?? trimmed;
}

export function remapLegacyEntityTabId(tabId: string): string {
  const colon = tabId.indexOf(":");
  if (colon <= 0) {
    return tabId;
  }
  const typePart = tabId.slice(0, colon);
  const idPart = tabId.slice(colon + 1);
  const normalizedType = normalizeStoredWikiPageType(typePart);
  if (normalizedType === typePart) {
    return tabId;
  }
  return `${normalizedType}:${idPart}`;
}
