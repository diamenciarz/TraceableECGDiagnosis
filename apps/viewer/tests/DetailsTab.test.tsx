import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { DetailsTab } from "../src/components/wiki/DetailsTab";
import { createWikiEventBus } from "../src/components/wiki/wikiEventBus";
import type { DetailEntity, GraphNode, GraphResponse, NodeHistoryEvent } from "../src/types";
import type { QuoteSpan } from "../src/utils/quoteDisplay";

const mocks = vi.hoisted(() => ({
  fetchWikiPage: vi.fn(),
}));

vi.mock("../src/services/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../src/services/api")>();
  return {
    ...actual,
    fetchWikiPage: (...args: unknown[]) => mocks.fetchWikiPage(...args),
  };
});

function span(sectionId: string, text: string): QuoteSpan {
  return {
    text,
    source_id: sectionId,
    section_id: sectionId,
    start: 0,
    end: text.length,
    span_kind: "verbatim",
  };
}

const node: GraphNode = {
  id: "Rule_1",
  label: "Rule 1",
  type: "Rule",
  sources: ["src-a"],
  attrs: { unknown_attr: "kept" },
};

const edgeEntity: DetailEntity = {
  kind: "edge",
  edge: {
    id: "e1",
    from: "a",
    to: "b",
    sources: ["src-b"],
    attrs: { weight: "1" },
  },
};

const history: NodeHistoryEvent[] = [
  {
    event_id: "e1",
    op: "created",
    node: "Rule_1",
    tool: "apply_findings",
    at: "2026-09-10T12:00:00+00:00",
    agent: "",
    thoughts: "Encoded rule.",
    quotes: [span("src-a", "Snippet")],
    sources: ["src-a"],
    details: {},
  },
  {
    event_id: "e2",
    op: "updated",
    node: "Rule_1",
    tool: "edit",
    at: "2026-09-11T12:00:00+00:00",
    agent: "",
    thoughts: "",
    quotes: [],
    sources: [],
    details: {},
  },
];

const graph: GraphResponse = {
  meta: { path: "g.graphml", node_count: 1, edge_count: 0 },
  nodes: [node],
  edges: [],
  source_to_nodes: {},
  source_to_edges: {},
  node_history: history,
};

describe("DetailsTab", () => {
  afterEach(() => {
    cleanup();
    mocks.fetchWikiPage.mockReset();
  });

  it("shows a hint when nothing is selected", () => {
    render(<DetailsTab graphPath="a.graphml" />);
    expect(screen.getByTestId("wiki-details-hint")).toBeInTheDocument();
    expect(screen.queryByTestId("wiki-page")).not.toBeInTheDocument();
  });

  it("shows attributes, sources, and node history for a selected node", async () => {
    mocks.fetchWikiPage.mockResolvedValue({
      type: "rule",
      id: "Rule_1",
      title: "Rule 1",
      blocks: [],
    });
    const bus = createWikiEventBus();
    render(
      <DetailsTab
        graphPath="a.graphml"
        runPath="run1"
        sources={{
          "src-a": {
            id: "src-a",
            title: "Source",
            heading_path: "",
            start_page: 1,
            page_content: "Snippet",
            html: "",
            metadata: {},
          },
        }}
        nodeHistory={history}
        graph={graph}
        wikiEventBus={bus}
        wikiTabId="details"
      />,
    );
    bus.publish({
      topic: "node-selection",
      tabId: "graph",
      entity: { kind: "node", node },
    });
    expect(await screen.findByTestId("details-panel")).toBeInTheDocument();
    expect(screen.getByText("kept")).toBeInTheDocument();
    expect(screen.getByTestId("source-chip-src-a")).toBeInTheDocument();
    expect(screen.getAllByTestId("node-history").length).toBeGreaterThan(0);
    expect(document.querySelectorAll(".node-history-event")).toHaveLength(history.length);
    expect(await screen.findByTestId("wiki-page")).toBeInTheDocument();
    await waitFor(() => expect(mocks.fetchWikiPage).toHaveBeenCalled());
  });

  it("shows edge attributes and sources without a wiki page", async () => {
    const bus = createWikiEventBus();
    render(
      <DetailsTab
        graphPath="a.graphml"
        sources={{}}
        wikiEventBus={bus}
        wikiTabId="details"
      />,
    );
    bus.publish({
      topic: "node-selection",
      tabId: "graph",
      entity: edgeEntity,
    });
    expect(await screen.findByTestId("details-panel")).toBeInTheDocument();
    expect(await screen.findByText("weight")).toBeInTheDocument();
    expect(screen.queryByTestId("wiki-page")).not.toBeInTheDocument();
    expect(screen.queryByTestId("wiki-details-wiki-page")).not.toBeInTheDocument();
  });

  it("Keep as page opens an entity tab", async () => {
    mocks.fetchWikiPage.mockResolvedValue({
      type: "rule",
      id: "Rule_1",
      title: "Rule 1",
      blocks: [],
    });
    const bus = createWikiEventBus();
    const onOpenTarget = vi.fn();
    render(
      <DetailsTab
        graphPath="a.graphml"
        wikiEventBus={bus}
        wikiTabId="details"
        onOpenTarget={onOpenTarget}
      />,
    );
    bus.publish({
      topic: "node-selection",
      tabId: "graph",
      entity: { kind: "node", node },
    });
    fireEvent.click(await screen.findByTestId("wiki-details-keep-page"));
    expect(onOpenTarget).toHaveBeenCalledWith({
      type: "rule",
      id: "Rule_1",
      label: "Rule 1",
    });
  });
});
