import { describe, expect, it } from "vitest";

import type { BookResponse } from "../src/types";
import {
  isUncitedVersion,
  versionOptionLabel,
  versionOptionTitle,
  NO_GRAPH_LOADED_MESSAGE,
  NO_GRAPH_SOURCES_MESSAGE,
  sourceViewerEmptyMessage,
} from "../src/utils/graphSources";

const base: BookResponse = { documents_path: "", index_path: "", sections: [], section_index: [] };

describe("sourceViewerEmptyMessage", () => {
  it("is null before the book is loaded and for whole-corpus payloads", () => {
    expect(sourceViewerEmptyMessage(null)).toBeNull();
    expect(sourceViewerEmptyMessage({ ...base, scope: "all", documents: [] })).toBeNull();
    expect(sourceViewerEmptyMessage(base)).toBeNull();
  });

  it("says no graph is loaded", () => {
    expect(sourceViewerEmptyMessage({ ...base, scope: "graph", graph_loaded: false })).toBe(NO_GRAPH_LOADED_MESSAGE);
  });

  it("is null when the graph has sources", () => {
    expect(
      sourceViewerEmptyMessage({
        ...base,
        scope: "graph",
        graph_loaded: true,
        documents: [{ file_name: "BookA", version: "V2", virtual_path: "data/BookA", sections: [] }],
      }),
    ).toBeNull();
  });

  it("explains graphs without recorded or available sources", () => {
    expect(sourceViewerEmptyMessage({ ...base, scope: "graph", graph_loaded: true, documents: [] })).toBe(
      NO_GRAPH_SOURCES_MESSAGE,
    );
    expect(
      sourceViewerEmptyMessage({
        ...base,
        scope: "graph",
        graph_loaded: true,
        documents: [],
        missing_sources: ["BookA/V9"],
      }),
    ).toContain("BookA/V9");
  });
});

describe("version option labels", () => {
  const base = {
    version: "V2",
    node_count: 0,
    edge_count: 0,
    is_main: false,
    available: true,
    in_current_run: false,
    origin_run: "run_grand",
    runs: ["run_grand"],
    ancestor_counts: [],
    status: "selected_not_cited",
    status_label: "selected, not cited",
  };

  it("labels uncited editions with their status (hook for 'read, not cited')", () => {
    expect(isUncitedVersion(base)).toBe(true);
    expect(versionOptionLabel(base)).toBe("V2 · 0 nodes · selected, not cited");
    expect(versionOptionLabel({ ...base, status: "read_not_cited", status_label: "read, not cited" })).toBe(
      "V2 · 0 nodes · read, not cited",
    );
  });

  it("shows main, counts, ancestor counts and availability", () => {
    const main = { ...base, is_main: true, node_count: 213, status: "cited", status_label: "cited" };
    expect(versionOptionLabel(main)).toBe("V2 · main · 213 nodes");
    const old = {
      ...base,
      node_count: 1,
      status: "cited",
      ancestor_counts: [
        { run: "run_parent", node_count: 3, edge_count: 0 },
        { run: "run_grand", node_count: 9, edge_count: 1 },
      ],
      available: false,
    };
    expect(versionOptionLabel(old)).toBe("V2 · 1 node · 9 in ancestor runs · unavailable");
    const title = versionOptionTitle(old);
    expect(title).toContain("run_parent (ancestor): 3 nodes");
    expect(title).toContain("First used in run_grand.");
    expect(title).toContain("Not on disk");
  });
});
