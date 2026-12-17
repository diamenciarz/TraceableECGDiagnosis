import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const mocks = vi.hoisted(() => ({
  fetchWikiIndex: vi.fn(async () => []),
  fetchActiveKb: vi.fn(async () => ({ path: "", source: "fallback" })),
  fetchBuilderHistory: vi.fn(),
}));

vi.mock("../src/services/api", () => mocks);

import {
  AgentHistory,
  BuilderHistory,
  TURN_BUCKET,
  bucketRanges,
  builderHistoryTree,
  historyFromReasoningEvents,
  historyItemId,
} from "../src/components/AgentHistory";

describe("historyItemId", () => {
  it("keys tool calls and results by call id instead of list order", () => {
    expect(historyItemId({ kind: "tool_call", call_id: "c-a", name: "finish_section" }, "fallback")).toBe("tool_call-c-a");
    expect(historyItemId({ kind: "tool_result", call_id: "c-a", name: "finish_section" }, "fallback")).toBe("tool_result-c-a");
    expect(historyItemId({ kind: "thought", call_id: "c-a" }, "thought-0")).toBe("thought-0");
    expect(historyItemId({ kind: "tool_call", name: "finish_section" }, "turn-0-3")).toBe("turn-0-3");
  });
});

describe("AgentHistory", () => {
  afterEach(() => {
    cleanup();
  });

  beforeEach(() => {
    mocks.fetchBuilderHistory.mockReset();
    mocks.fetchBuilderHistory.mockResolvedValue({
      turns: [],
      checkpoint: 0,
      from_turn: 0,
      to_turn: 100,
    });
  });

  it("labels thoughts with duration and expands tool results", () => {
    const items = historyFromReasoningEvents([
      { kind: "thought", content: { text: "checking STE", duration_s: 4.1 } },
      { kind: "tool", content: { name: "list_beats", args: {} } },
      { kind: "tool_result", content: { name: "list_beats", output: "[0,1,2]", duration_s: 0.2 } },
    ]);
    render(<AgentHistory items={items} />);
    expect(screen.getByText("Thought for 4.1s")).toBeInTheDocument();
    expect(screen.getByText("Called list_beats")).toBeInTheDocument();
    const thoughtChip = screen.getByText("thought");
    expect(thoughtChip).toHaveClass("kb-builder-chip", "is-thought");
    expect(thoughtChip.closest(".kb-builder-event")).toHaveClass("is-thought");
    fireEvent.click(screen.getByText("list_beats returned"));
    expect(screen.getByTestId("builder-event-body")).toHaveTextContent("[0,1,2]");
  });

  it("shift-clicks a group to unfold descendants and Fold all / Unfold all work", () => {
    const items = builderHistoryTree({
      outline: { checkpoints: [{ index: 0, name: "Current", turn_count: 1 }] },
      windows: {
        "0:0": [{
          turn: 0,
          items: [
            { kind: "tool_call", title: "Called get_section", name: "get_section" },
          ],
        }],
      },
      open: () => true,
    });
    render(<AgentHistory items={items} />);
    fireEvent.click(screen.getByTestId("agent-history-unfold-all"));
    expect(screen.getByText("Called get_section")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("agent-history-fold-all"));
    expect(screen.queryByText("Called get_section")).not.toBeInTheDocument();
    fireEvent.click(screen.getByText("Current"), { shiftKey: true });
    expect(screen.getByText("Called get_section")).toBeInTheDocument();
    fireEvent.click(screen.getByText("Current"), { shiftKey: true });
    expect(screen.queryByText("Called get_section")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("agent-history-unfold-all"));
    expect(screen.getByText("Called get_section")).toBeInTheDocument();
  });

  it("hides index-only thought stubs", () => {
    const items = builderHistoryTree({
      outline: { checkpoints: [{ index: 0, name: "Current", turn_count: 1 }] },
      windows: {
        "0:0": [{
          turn: 0,
          items: [
            { kind: "thought", title: "Thought", body: "[#260]" },
            { kind: "thought", title: "Thought", body: "[#2 offloaded thought]" },
            { kind: "tool_call", title: "Called locate_quote_tool", name: "locate_quote_tool" },
          ],
        }],
      },
      open: () => true,
    });
    render(<AgentHistory items={items} />);
    fireEvent.click(screen.getByText("Turn 0"));
    expect(screen.queryByText("[#260]")).not.toBeInTheDocument();
    expect(screen.queryByText("[#2 offloaded thought]")).not.toBeInTheDocument();
    expect(screen.getByText("Called locate_quote_tool")).toBeInTheDocument();
  });

  it("keeps a yellow thought chip inside the turn next to tools", () => {
    const items = builderHistoryTree({
      outline: { checkpoints: [{ index: 0, name: "Current", turn_count: 1 }] },
      windows: {
        "0:0": [{
          turn: 0,
          items: [
            { kind: "thought", title: "Thought", body: "I'll open RCA." },
            { kind: "tool_call", title: "Called get_section", name: "get_section" },
          ],
        }],
      },
      open: () => true,
      fills: { "0:0": { promptTokens: 16000, contextLength: 32000 } },
    });
    render(<AgentHistory items={items} />);
    fireEvent.click(screen.getByText("Turn 0"));
    expect(screen.getByTestId("builder-turn-fill-turn-0-0")).toHaveAttribute(
      "title",
      "16,000 / 32,000 (50.0%)",
    );
    expect(screen.getByText("Thought")).toBeInTheDocument();
    expect(screen.getByText("thought")).toHaveClass("is-thought");
    expect(screen.getByText("tool")).not.toHaveClass("is-thought");
  });

  it("keeps only the selected tool call and its result", () => {
    const items = builderHistoryTree({
      outline: {
        checkpoints: [{
          index: 0,
          name: "Current",
          turn_count: 101,
          tools: { feedback: [100], get_section: [0] },
        }],
      },
      windows: {
        "0:0": [{
          turn: 0,
          items: [
            { kind: "thought", title: "Thought", body: "planning" },
            { kind: "tool_call", title: "Called get_section", name: "get_section" },
          ],
        }],
        "0:100": [{
          turn: 100,
          items: [
            { kind: "thought", title: "Thought", body: "before feedback" },
            { kind: "tool_call", title: "Called feedback", name: "feedback" },
            { kind: "tool_result", title: "feedback returned", name: "feedback", body: "saved" },
            { kind: "tool_call", title: "Called save_graph", name: "save_graph" },
          ],
        }],
      },
      open: () => true,
      toolFilter: "feedback",
    });
    render(<AgentHistory items={items} />);
    expect(screen.getByText("Called feedback")).toBeInTheDocument();
    expect(screen.getByText("feedback returned")).toBeInTheDocument();
    expect(screen.queryByText("Called get_section")).not.toBeInTheDocument();
    expect(screen.queryByText("Called save_graph")).not.toBeInTheDocument();
    expect(screen.queryByText("planning")).not.toBeInTheDocument();
    expect(screen.queryByText("before feedback")).not.toBeInTheDocument();
    expect(screen.queryByText("Turns 0–99")).not.toBeInTheDocument();
    expect(screen.getByText("Turn 100")).toBeInTheDocument();
  });

  it("greys an offloaded result of the filtered tool and keeps its call", () => {
    const items = builderHistoryTree({
      outline: {
        checkpoints: [{
          index: 0,
          name: "Current",
          turn_count: 1,
          tools: { feedback: [0], get_section: [0] },
        }],
      },
      windows: {
        "0:0": [{
          turn: 0,
          items: [
            { kind: "thought", title: "Thought", body: "planning" },
            { kind: "tool_call", title: "Called get_section", name: "get_section" },
            { kind: "tool_result", title: "get_section returned", name: "get_section" },
            { kind: "tool_call", title: "Called feedback", name: "feedback" },
          ],
        }],
      },
      open: () => true,
      toolFilter: "get_section",
      membership: [
        { checkpoint: 0, turn: 0, index: 0, in_context: false },
        { checkpoint: 0, turn: 0, index: 1, in_context: true },
        { checkpoint: 0, turn: 0, index: 2, in_context: false },
        { checkpoint: 0, turn: 0, index: 3, in_context: true },
      ],
    });
    render(<AgentHistory items={items} />);
    const call = screen.getByText("Called get_section").closest(".kb-builder-event");
    const result = screen.getByText("get_section returned").closest(".kb-builder-event");
    expect(call).not.toHaveClass("is-out-of-context");
    expect(result).toHaveClass("is-out-of-context");
    expect(screen.queryByText("Called feedback")).not.toBeInTheDocument();
    expect(screen.getByTestId("builder-retention-turn-0-0")).toHaveAttribute(
      "title",
      "1 / 2 in context",
    );
  });

  it("counts kept indexes out of the indexes that existed by the selected turn", () => {
    const early = Array.from({ length: 4 }, (_, index) => ({
      checkpoint: 0,
      turn: 1,
      index,
      in_context: true,
    }));
    const later = Array.from({ length: 196 }, (_, index) => ({
      checkpoint: 0,
      turn: 100,
      index,
      in_context: index < 146,
    }));
    const outline = {
      checkpoints: [{ index: 0, name: "Current", turn_count: 101 }],
    };
    const atTurn = (turn: number) => builderHistoryTree({
      outline,
      windows: {},
      open: () => false,
      membership: [...early, ...later],
      selectedTurn: { checkpoint: 0, turn },
    });
    expect(atTurn(1)[0]?.retention).toEqual({ kept: 4, total: 4 });
    expect(atTurn(100)[0]?.retention).toEqual({ kept: 150, total: 200 });
    expect(atTurn(0)[0]?.retention).toBeUndefined();
  });

  it("nests checkpoint then 100-turn buckets then turns", () => {
    const items = builderHistoryTree({
      outline: {
        checkpoints: [
          { index: 0, name: "dx_rca", turn_count: 1 },
          { index: 1, name: "Current", turn_count: 1 },
        ],
      },
      windows: {
        "0:0": [{
          turn: 0,
          items: [
            { kind: "thought", title: "Thought", body: "I'll open RCA." },
            { kind: "tool_call", title: "Called get_section", name: "get_section", body: { source_id: "Book/V1/1" } },
            { kind: "tool_result", title: "get_section returned", name: "get_section", body: "body" },
          ],
        }],
        "1:0": [{
          turn: 0,
          items: [{ kind: "tool_call", title: "Called list_files", name: "list_files", body: {} }],
        }],
      },
      open: () => true,
      live: true,
      follow: true,
    });
    expect(items.map((row) => row.title)).toEqual(["dx_rca", "Current"]);
    expect(items[0]?.children?.[0]?.title).toBe("Turns 0–99");
    expect(items[0]?.children?.[0]?.children?.[0]?.title).toBe("Turn 0");
    expect(items[0]?.children?.[0]?.children?.[0]?.children?.map((row) => row.title)).toEqual([
      "Thought",
      "Called get_section",
      "get_section returned",
    ]);
    expect(items[1]?.defaultOpen).toBe(true);
    expect(items[1]?.children?.[0]?.children?.[0]?.defaultOpen).toBe(true);
  });

  it("adds a folder every 100 turns", () => {
    expect(bucketRanges(1)).toEqual([{ from: 0, to: TURN_BUCKET }]);
    expect(bucketRanges(100)).toEqual([{ from: 0, to: 100 }]);
    expect(bucketRanges(101)).toEqual([
      { from: 0, to: 100 },
      { from: 100, to: 200 },
    ]);
  });

  it("hydrates an open bucket and drops it on collapse", async () => {
    mocks.fetchBuilderHistory.mockResolvedValue({
      turns: [{
        turn: 0,
        items: [
          { kind: "thought", title: "Thought", body: "I'll open RCA." },
          { kind: "tool_call", title: "Called get_section", name: "get_section" },
        ],
      }],
      checkpoint: 0,
      from_turn: 0,
      to_turn: 100,
    });
    render(
      <BuilderHistory
        path="run_past/Graph.graphml"
        outline={{ checkpoints: [{ index: 0, name: "Current", turn_count: 1 }] }}
        live
        follow
      />,
    );
    await waitFor(() => {
      expect(screen.getByText("Called get_section")).toBeInTheDocument();
    });
    expect(mocks.fetchBuilderHistory).toHaveBeenCalledWith("run_past/Graph.graphml", 0, 0, 100);
    fireEvent.click(screen.getByText("Current"));
    expect(screen.queryByText("Called get_section")).not.toBeInTheDocument();
    expect(screen.queryByText("Turn 0")).not.toBeInTheDocument();
  });
});
