import { cleanup, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

const fetchBuilderMemory = vi.hoisted(() => vi.fn());

vi.mock("../src/services/api", () => ({
  fetchBuilderMemory,
  fetchWikiIndex: vi.fn(async () => []),
  fetchActiveKb: vi.fn(async () => ({ path: "", source: "fallback" })),
}));

import { RunMemoryPanel } from "../src/components/kb/RunMemoryPanel";

const memory = {
  draft: {
    status: "Draft: 1 node, 1 problem, 1 not on the graph.",
    problems: ["nodes[0].datatype is missing"],
    nodes: [
      {
        node_id: "inferior_st",
        action: "add",
        type: "ECG",
        Name: "Inferior ST",
        on_graph: false,
        findings: ["worker-001/f1"],
      },
    ],
  },
  global_rules: {
    rules: [
      {
        id: "st_elevation_thresholds",
        statement: "Link every ST-elevation diagnosis to the shared criterion.",
        scope: "corpus",
        applies_to: ["STEMI", "Diagnosis"],
        source_ids: ["Fourth_Definition_of_MI_2018"],
        status: "applied",
        quotes: [
          {
            text: "new ST elevation at the J point",
            source_id: "Fourth_Definition_of_MI_2018/V1/2",
          },
          {
            text: "contiguous leads",
            source_id: "AHA_Ischemia_Infarction_2009_PartVI/V1/4",
          },
        ],
      },
    ],
  },
};

describe("RunMemoryPanel", () => {
  afterEach(() => {
    cleanup();
    fetchBuilderMemory.mockReset();
  });

  it("renders global rules and draft", async () => {
    fetchBuilderMemory.mockResolvedValue(memory);
    render(<RunMemoryPanel path="run_a/Graph.graphml" />);

    expect(await screen.findByTestId("builder-draft-status")).toHaveTextContent(
      "Draft: 1 node, 1 problem, 1 not on the graph.",
    );
    expect(screen.getByTestId("builder-draft-node")).toHaveTextContent("inferior_st");
    expect(screen.getByTestId("builder-draft-node")).toHaveTextContent("draft-only");
    expect(screen.getByTestId("builder-draft-node")).toHaveTextContent("findings: worker-001/f1");
    expect(screen.getByTestId("builder-draft-problem")).toHaveTextContent(
      "nodes[0].datatype is missing",
    );

    const rule = screen.getByTestId("builder-global-rule");
    expect(rule).toHaveTextContent("Link every ST-elevation diagnosis to the shared criterion.");
    expect(rule).toHaveTextContent("st_elevation_thresholds");
    expect(rule).toHaveTextContent("scope: corpus");
    expect(rule).toHaveTextContent("status: applied");
    expect(rule).toHaveTextContent("applies to: STEMI, Diagnosis");
    expect(rule).toHaveTextContent("sources: Fourth_Definition_of_MI_2018");

    const quotes = screen.getAllByTestId("builder-global-rule-quote");
    expect(quotes[0]).toHaveTextContent("new ST elevation at the J point");
    expect(quotes[0]).toHaveTextContent("Fourth_Definition_of_MI_2018/V1/2");
    expect(quotes[1]).toHaveTextContent("contiguous leads");
    expect(quotes[1]).toHaveTextContent("AHA_Ischemia_Infarction_2009_PartVI/V1/4");
    expect(fetchBuilderMemory).toHaveBeenCalledWith("run_a/Graph.graphml");
  });

  it("shows empty states when the run has no rules", async () => {
    fetchBuilderMemory.mockResolvedValue({
      global_rules: { rules: [] },
      draft: { nodes: [], problems: [], status: "" },
    });
    render(<RunMemoryPanel path="run_empty/Graph.graphml" />);

    expect(await screen.findByText("No draft")).toBeInTheDocument();
    expect(screen.getByText("No global rules yet")).toBeInTheDocument();
    expect(screen.queryByTestId("builder-global-rule")).not.toBeInTheDocument();
  });

  it("loads memory through an injected fetcher", async () => {
    const fetcher = vi.fn(async () => memory);
    render(<RunMemoryPanel path="run_injected/Graph.graphml" fetcher={fetcher} />);
    expect(await screen.findByTestId("builder-global-rule")).toHaveTextContent(
      "st_elevation_thresholds",
    );
    expect(fetcher).toHaveBeenCalledWith("run_injected/Graph.graphml");
    expect(fetchBuilderMemory).not.toHaveBeenCalled();
  });

  it("refetches when the path changes and after a live run ends", async () => {
    fetchBuilderMemory.mockResolvedValue({
      global_rules: { rules: [] },
      draft: { nodes: [], problems: [], status: "" },
    });
    const view = render(<RunMemoryPanel path="run_a/Graph.graphml" live />);
    await waitFor(() => expect(fetchBuilderMemory).toHaveBeenCalledTimes(1));

    view.rerender(<RunMemoryPanel path="run_b/Graph.graphml" live />);
    await waitFor(() => expect(fetchBuilderMemory).toHaveBeenCalledTimes(2));
    expect(fetchBuilderMemory).toHaveBeenLastCalledWith("run_b/Graph.graphml");

    view.rerender(<RunMemoryPanel path="run_b/Graph.graphml" live={false} />);
    await waitFor(() => expect(fetchBuilderMemory).toHaveBeenCalledTimes(3));
    expect(fetchBuilderMemory).toHaveBeenLastCalledWith("run_b/Graph.graphml");
  });
});
