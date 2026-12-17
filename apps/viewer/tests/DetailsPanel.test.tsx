import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { DetailsPanel } from "../src/components/DetailsPanel";
import type { DetailEntity, GraphResponse, NodeHistoryEvent, SourcePayload } from "../src/types";
import type { QuoteSpan } from "../src/utils/quoteDisplay";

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

const entity: DetailEntity = {
  kind: "node",
  node: {
    id: "Rule_1",
    label: "Rule 1",
    type: "Rule",
    sources: ["12"],
    attrs: {
      unknown_attr: "kept",
    },
  },
};

const sources: Record<string, SourcePayload> = {
  "12": {
    id: "12",
    title: "Source Title",
    heading_path: "Section > Sub",
    start_page: 4,
    page_content: "Snippet content about STEMI",
    html: "",
    metadata: {},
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
    thoughts: "Encoded STEMI rule from this paragraph.",
    quotes: [span("12", "Snippet content about STEMI")],
    sources: ["12"],
    details: {},
  },
];

describe("DetailsPanel", () => {
  afterEach(() => {
    cleanup();
  });

  it("keeps Open Sources visible when no node is selected", () => {
    const onOpenInSource = vi.fn();
    render(
      <DetailsPanel
        entity={null}
        sources={{}}
        onSourceClick={() => undefined}
        onOpenInSource={onOpenInSource}
      />,
    );

    expect(screen.getByText("Select a node or edge to inspect.")).toBeInTheDocument();
    const button = screen.getByRole("button", { name: "Open Sources" });
    expect(button).toBeEnabled();
    fireEvent.click(button);
    expect(onOpenInSource).toHaveBeenCalledWith("");
  });

  it("renders unknown attributes", () => {
    render(
      <DetailsPanel
        entity={entity}
        sources={sources}
        onSourceClick={() => undefined}
        onOpenInSource={() => undefined}
      />,
    );

    expect(screen.getByText("Node Details")).toBeInTheDocument();
    expect(screen.getByText("name")).toBeInTheDocument();
    expect(screen.getByText("Rule 1")).toBeInTheDocument();
    expect(screen.getByText("label")).toBeInTheDocument();
    expect(screen.getByText("Rule_1")).toBeInTheDocument();
    expect(screen.getByText("type")).toBeInTheDocument();
    expect(screen.getByText("Rule")).toBeInTheDocument();
    expect(screen.getByText("unknown_attr")).toBeInTheDocument();
    expect(screen.getByText("kept")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Open Sources" })).toBeInTheDocument();
  });

  it("opens each node source chip in the source viewer", () => {
    const onOpenInSource = vi.fn();
    render(
      <DetailsPanel
        entity={entity}
        sources={sources}
        onSourceClick={() => undefined}
        onOpenInSource={onOpenInSource}
      />,
    );
    fireEvent.click(screen.getByTestId("source-chip-12"));
    expect(onOpenInSource).toHaveBeenCalledWith("12");
  });

  it("renders wiki navigation actions when callbacks are provided", () => {
    const onOpenWikiPage = vi.fn();
    const onOpenSubtreeTab = vi.fn();
    render(
      <DetailsPanel
        entity={{
          kind: "node",
          node: {
            id: "dx1",
            label: "STEMI",
            type: "Diagnosis",
            sources: [],
            attrs: {},
          },
        }}
        sources={{}}
        onSourceClick={() => undefined}
        onOpenInSource={() => undefined}
        onOpenWikiPage={onOpenWikiPage}
        onOpenSubtreeTab={onOpenSubtreeTab}
      />,
    );
    fireEvent.click(screen.getByTestId("details-open-page"));
    fireEvent.click(screen.getByTestId("details-open-subtree"));
    expect(onOpenWikiPage).toHaveBeenCalledTimes(1);
    expect(onOpenSubtreeTab).toHaveBeenCalledTimes(1);
  });

  it("hides subject_key on Patient nodes because the label already shows it", () => {
    render(
      <DetailsPanel
        entity={{
          kind: "node",
          node: {
            id: "age",
            label: "Age",
            type: "Patient",
            sources: [],
            attrs: {
              subject_key: "age",
              datatype: "number",
            },
          },
        }}
        sources={{}}
        onSourceClick={() => undefined}
        onOpenInSource={() => undefined}
      />,
    );

    expect(screen.getByText("name")).toBeInTheDocument();
    expect(screen.getByText("Age")).toBeInTheDocument();
    expect(screen.getByText("label")).toBeInTheDocument();
    expect(screen.getByText("age")).toBeInTheDocument();
    expect(screen.queryByText("subject_key")).not.toBeInTheDocument();
    expect(screen.getByText("datatype")).toBeInTheDocument();
    expect(screen.getByText("number")).toBeInTheDocument();
  });

  it("renders a page transcription as transcribed from the page", () => {
    const transcribed: NodeHistoryEvent[] = [
      {
        ...history[0],
        quotes: [
          {
            text: "scan line",
            source_id: "12",
            section_id: "12",
            start: 0,
            end: 9,
            span_kind: "page_transcription",
            page: 6,
          },
        ],
      },
    ];
    render(
      <DetailsPanel
        entity={entity}
        sources={sources}
        nodeHistory={transcribed}
        onSourceClick={() => undefined}
        onOpenInSource={() => undefined}
      />,
    );

    const chip = screen.getByRole("button", { name: /transcribed from p\. 6/ });
    expect(chip.textContent).not.toContain('"scan line"');
    expect(screen.queryByText('"scan line"')).not.toBeInTheDocument();
  });

  it("renders node history quotes and opens the book after expanding", () => {
    const onOpenInSource = vi.fn();
    const onSourceClick = vi.fn();
    render(
      <DetailsPanel
        entity={entity}
        sources={sources}
        nodeHistory={history}
        onSourceClick={onSourceClick}
        onOpenInSource={onOpenInSource}
      />,
    );

    expect(screen.getByTestId("node-history")).toBeInTheDocument();
    expect(screen.getByText("Encoded STEMI rule from this paragraph.")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Open in Source" })).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Open Sources" }));
    expect(onOpenInSource).toHaveBeenCalledWith("12");

    fireEvent.click(screen.getByRole("button", { name: /Snippet content about STEMI/ }));
    expect(onSourceClick).toHaveBeenCalledWith("12");
    expect(screen.getByRole("heading", { name: "Source Title" })).toBeInTheDocument();
    expect(screen.queryByText("Section > Sub")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Open in Source" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Open in Source" }));
    expect(onOpenInSource).toHaveBeenCalledTimes(2);
    expect(onOpenInSource).toHaveBeenLastCalledWith("12");
  });

  it("keeps any number of history quote dropdowns expanded at once", () => {
    const extraSource: SourcePayload = {
      id: "13",
      title: "Other Title",
      heading_path: "Other chapter",
      start_page: 5,
      page_content: "another excerpt about recovery",
      html: "",
      metadata: {},
    };
    const twoQuoteHistory: NodeHistoryEvent[] = [
      {
        ...history[0],
        quotes: [
          span("12", "Snippet content about STEMI"),
          span("13", "another excerpt about recovery"),
        ],
        sources: ["12", "13"],
      },
    ];

    render(
      <DetailsPanel
        entity={entity}
        sources={{ ...sources, "13": extraSource }}
        nodeHistory={twoQuoteHistory}
        onSourceClick={() => undefined}
        onOpenInSource={() => undefined}
      />,
    );

    expect(screen.getByRole("button", { name: /Snippet content about STEMI/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /another excerpt about recovery/ })).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Snippet content about STEMI/ }));
    fireEvent.click(screen.getByRole("button", { name: /another excerpt about recovery/ }));
    expect(screen.getAllByRole("button", { name: "Open in Source" })).toHaveLength(2);
    expect(screen.getByRole("heading", { name: "Source Title" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Other Title" })).toBeInTheDocument();
    expect(screen.getByTestId("history-quote-12-0")).toHaveTextContent("Snippet content about STEMI");
    expect(screen.getByTestId("history-quote-13-0")).toHaveTextContent("another excerpt about recovery");
  });

  it("puts same-source quotes from one edit into a single dropdown with multiple highlights", () => {
    const sharedSource: SourcePayload = {
      ...sources["12"],
      page_content: "first highlight here then second highlight there",
    };
    const sameSourceHistory: NodeHistoryEvent[] = [
      {
        ...history[0],
        quotes: [
          span("12", "first highlight"),
          span("12", "second highlight"),
        ],
      },
    ];

    render(
      <DetailsPanel
        entity={entity}
        sources={{ "12": sharedSource }}
        nodeHistory={sameSourceHistory}
        onSourceClick={() => undefined}
        onOpenInSource={() => undefined}
      />,
    );

    const dropdown = screen.getByRole("button", { name: /first highlight/ });
    expect(dropdown).toHaveTextContent("first highlight");
    expect(dropdown).toHaveTextContent("second highlight");
    expect(screen.getAllByRole("button", { name: /first highlight/ })).toHaveLength(1);
    fireEvent.click(dropdown);
    expect(screen.getByRole("heading", { name: "Source Title" })).toBeInTheDocument();
    expect(screen.queryByText("Section > Sub")).not.toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: "Open in Source" })).toHaveLength(1);
    expect(screen.getByTestId("history-quote-12-0")).toHaveTextContent("first highlight");
    expect(screen.getByTestId("history-quote-12-1")).toHaveTextContent("second highlight");
  });

  it("shows only the leaf section title above the unfolded source text", () => {
    const longPathSource: SourcePayload = {
      ...sources["12"],
      title: "Distal to First Septal Branch, Proximal to First Diagonal Branch",
      heading_path: "Determining the Site of Occlusion in the Coronary Artery > ANTERIOR ST SEGMENT ELEVATION MI > BOX 1-2 > Distal to First Septal Branch, Proximal to First Diagonal Branch",
    };

    render(
      <DetailsPanel
        entity={entity}
        sources={{ "12": longPathSource }}
        nodeHistory={history}
        onSourceClick={() => undefined}
        onOpenInSource={() => undefined}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: /Snippet content about STEMI/ }));
    expect(
      screen.getByRole("heading", { name: "Distal to First Septal Branch, Proximal to First Diagonal Branch" }),
    ).toBeInTheDocument();
    expect(screen.queryByText(/Determining the Site of Occlusion in the Coronary Artery >/)).not.toBeInTheDocument();
  });

  it("shows a yellow target button for linked edges and hides the tool name", () => {
    const onGraphWriteClick = vi.fn();
    const linkHistory: NodeHistoryEvent[] = [
      {
        event_id: "e-link",
        op: "created",
        node: "Rule_1",
        tool: "link_qualifier",
        at: "2026-09-14T12:04:29+00:00",
        agent: "",
        thoughts: "Attach the qualifier.",
        quotes: [],
        sources: [],
        details: { to: "st_elevation_myocardial_infarction" },
      },
    ];

    render(
      <DetailsPanel
        entity={entity}
        sources={sources}
        nodeHistory={linkHistory}
        onSourceClick={() => undefined}
        onOpenInSource={() => undefined}
        onGraphWriteClick={onGraphWriteClick}
      />,
    );

    expect(screen.getByText("created")).toBeInTheDocument();
    expect(screen.queryByText("link_qualifier")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Target st_elevation_myocardial_infarction" }));
    expect(onGraphWriteClick).toHaveBeenCalledWith("st_elevation_myocardial_infarction");
  });

  it("shows a typed history entry and a created-edge target", () => {
    const onGraphWriteClick = vi.fn();
    const typedHistory: NodeHistoryEvent[] = [
      {
        event_id: "h1",
        op: "source_conflict_resolved",
        node: "Rule_1",
        tool: "resolve_conflict",
        at: "2026-10-19T12:00:00+00:00",
        agent: "",
        thoughts: "Kept the first criterion.",
        quotes: [span("Pkg/V1/1", "alpha threshold is 1 mm in this section.")],
        sources: ["Pkg/V1/1"],
        details: { entry_id: "h1" },
      },
      {
        event_id: "h2",
        op: "edge_from_cross_reference",
        node: "Rule_1",
        tool: "link_cross_reference",
        at: "2026-10-19T12:01:00+00:00",
        agent: "",
        thoughts: "Added an edge from a cross-reference.",
        quotes: [],
        sources: [],
        details: { to: "dx_alpha", relationship: "results_in", entry_id: "h2" },
      },
    ];

    render(
      <DetailsPanel
        entity={entity}
        sources={sources}
        nodeHistory={typedHistory}
        onSourceClick={() => undefined}
        onOpenInSource={() => undefined}
        onGraphWriteClick={onGraphWriteClick}
      />,
    );

    expect(screen.getByText("source_conflict_resolved")).toBeInTheDocument();
    expect(screen.getByText("Kept the first criterion.")).toBeInTheDocument();
    expect(screen.queryByTestId("history-conflict-decision")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Target dx_alpha" }));
    expect(onGraphWriteClick).toHaveBeenCalledWith("dx_alpha");
  });

  it("shows which conflict quotes the builder kept", () => {
    const typedHistory: NodeHistoryEvent[] = [
      {
        event_id: "h9",
        op: "source_conflict_resolved",
        node: "Rule_1",
        tool: "resolve_conflict",
        at: "2026-10-19T12:00:00+00:00",
        agent: "",
        thoughts: "Both cutoffs stay, for different groups.",
        quotes: [
          span("Pkg/V1/1", "Men under 40 need 2.5 mm."),
          span("Pkg/V1/2", "Women need 1.5 mm."),
          span("Pkg/V1/3", "Use 1 mm in every lead."),
        ],
        sources: ["Pkg/V1/1", "Pkg/V1/2", "Pkg/V1/3"],
        details: {
          entry_id: "h9",
          outcome: {
            kind: "several_kept",
            kept: [
              { criterion: "ST >= 1.5", conditions: "women", quote_index: 1 },
              { criterion: "ST >= 1.5", conditions: "men under 40", quote_index: 0 },
            ],
          },
        },
      },
    ];

    render(
      <DetailsPanel
        entity={entity}
        sources={{
          ...sources,
          "Pkg/V1/1": { ...sources["12"], id: "Pkg/V1/1", title: "Male thresholds" },
          "Pkg/V1/2": { ...sources["12"], id: "Pkg/V1/2", title: "Female thresholds" },
        }}
        nodeHistory={typedHistory}
        onSourceClick={() => undefined}
        onOpenInSource={() => undefined}
      />,
    );

    const decision = screen.getByTestId("history-conflict-decision");
    expect(decision).toHaveTextContent("Kept");
    expect(decision).toHaveTextContent("Female thresholds");
    expect(decision).toHaveTextContent("ST >= 1.5 when women");
    expect(decision).toHaveTextContent("Male thresholds");
    expect(decision).toHaveTextContent("ST >= 1.5 when men under 40");
    expect(decision).toHaveTextContent("Not kept");
    expect(decision).toHaveTextContent("Use 1 mm in every lead.");
    expect(screen.getByText("Both cutoffs stay, for different groups.")).toBeInTheDocument();
  });

  it("compresses edge identity onto the title line", () => {
    const edgeEntity: DetailEntity = {
      kind: "edge",
      edge: {
        id: "e1",
        from: "A",
        to: "B",
        relation: "SUGGESTS",
        sources: [],
        attrs: {},
      },
    };

    render(
      <DetailsPanel
        entity={edgeEntity}
        sources={{}}
        onSourceClick={() => undefined}
        onOpenInSource={() => undefined}
      />,
    );

    expect(screen.getByText("Edge Details")).toBeInTheDocument();
    expect(screen.getByText("from")).toBeInTheDocument();
    expect(screen.getByText("A")).toBeInTheDocument();
    expect(screen.getByText("to")).toBeInTheDocument();
    expect(screen.getByText("B")).toBeInTheDocument();
    expect(screen.queryByText("relationship")).not.toBeInTheDocument();
    expect(screen.queryByText("SUGGESTS")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Open Sources" })).not.toBeInTheDocument();
  });

  it("lists subtype parents and children for a diagnosis", () => {
    const onGraphWriteClick = vi.fn();
    const graph: GraphResponse = {
      meta: { path: "fixture.graphml", node_count: 3, edge_count: 2 },
      nodes: [
        { id: "specific", label: "Specific", type: "Diagnosis", sources: [], attrs: {} },
        { id: "broad", label: "Broad", type: "Diagnosis", sources: [], attrs: {} },
        { id: "narrow", label: "Narrow", type: "Diagnosis", sources: [], attrs: {} },
      ],
      edges: [
        {
          id: "up",
          from: "specific",
          to: "broad",
          relation: "subtype_of",
          sources: [],
          attrs: { relationship: "subtype_of" },
        },
        {
          id: "down",
          from: "narrow",
          to: "specific",
          relation: "subtype_of",
          sources: [],
          attrs: {},
        },
      ],
      source_to_nodes: {},
      source_to_edges: {},
    };
    render(
      <DetailsPanel
        entity={{
          kind: "node",
          node: {
            id: "specific",
            label: "Specific",
            type: "Diagnosis",
            sources: [],
            attrs: {},
          },
        }}
        sources={{}}
        graph={graph}
        onSourceClick={() => undefined}
        onOpenInSource={() => undefined}
        onGraphWriteClick={onGraphWriteClick}
      />,
    );

    expect(screen.getByText("Subtype of")).toBeInTheDocument();
    expect(screen.getByText("Subtypes")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Broad" }));
    fireEvent.click(screen.getByRole("button", { name: "Narrow" }));
    expect(onGraphWriteClick).toHaveBeenNthCalledWith(1, "broad");
    expect(onGraphWriteClick).toHaveBeenNthCalledWith(2, "narrow");
  });
});
