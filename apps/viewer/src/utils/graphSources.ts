import type { BookResponse, BookVersionOption } from "../types";

export const NO_GRAPH_LOADED_MESSAGE =
  "No knowledge graph is loaded. Load a graph to see the sources it was built from.";
export const NO_GRAPH_SOURCES_MESSAGE =
  "This graph does not record which sources it was built from.";

/**
 * Empty-state text for the Source Viewer, or null when there is something to
 * show. The viewer lists only the sources and editions of the loaded graph.
 */
export function sourceViewerEmptyMessage(book: BookResponse | null | undefined): string | null {
  if (!book || book.scope !== "graph") {
    return null;
  }
  if (book.graph_loaded === false) {
    return NO_GRAPH_LOADED_MESSAGE;
  }
  if ((book.documents?.length ?? 0) > 0) {
    return null;
  }
  const missing = book.missing_sources ?? [];
  if (missing.length > 0) {
    return `The sources this graph was built from are no longer on disk: ${missing.join(", ")}.`;
  }
  return NO_GRAPH_SOURCES_MESSAGE;
}

export function isUncitedVersion(option: BookVersionOption): boolean {
  return option.node_count === 0 && option.edge_count === 0;
}

function plural(count: number, word: string): string {
  return `${count} ${word}${count === 1 ? "" : "s"}`;
}

/** Dropdown text for one edition, e.g. "V3 · main · 213 nodes". */
export function versionOptionLabel(option: BookVersionOption): string {
  const parts = [option.version];
  if (option.is_main) {
    parts.push("main");
  }
  parts.push(plural(option.node_count, "node"));
  const ancestorMax = Math.max(0, ...option.ancestor_counts.map((item) => item.node_count));
  if (ancestorMax > 0) {
    parts.push(`${ancestorMax} in ancestor runs`);
  }
  if (isUncitedVersion(option) && option.status !== "cited") {
    parts.push(option.status_label);
  }
  if (!option.available) {
    parts.push("unavailable");
  }
  return parts.join(" · ");
}

/** Tooltip with per-run counts and where the edition first appeared. */
export function versionOptionTitle(option: BookVersionOption): string {
  const lines = [
    `${option.version}: ${plural(option.node_count, "node")} and ${plural(option.edge_count, "edge")} in this graph cite it.`,
  ];
  for (const item of option.ancestor_counts) {
    lines.push(`${item.run} (ancestor): ${plural(item.node_count, "node")}`);
  }
  if (option.origin_run) {
    lines.push(`First used in ${option.origin_run}.`);
  }
  if (option.is_main) {
    lines.push("Main version: selected by the latest run.");
  }
  if (!option.available) {
    lines.push("Not on disk, so it cannot be opened.");
  }
  return lines.join("\n");
}
