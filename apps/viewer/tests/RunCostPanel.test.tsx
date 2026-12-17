import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { RunCostPanel, placePanelTooltip, toolTokenShares } from "../src/components/kb/RunCostPanel";
import type { BuilderRunStatus } from "../src/services/api";

describe("placePanelTooltip", () => {
  const panel = { left: 100, top: 50, right: 300, bottom: 400 };

  it("keeps the tooltip inside the panel when the cursor is near an edge", () => {
    const nearRight = placePanelTooltip(290, 80, 120, 36, panel);
    expect(nearRight.x).toBeGreaterThanOrEqual(108);
    expect(nearRight.x + 120).toBeLessThanOrEqual(292);
    expect(nearRight.y).toBeGreaterThanOrEqual(58);
    expect(nearRight.y + 36).toBeLessThanOrEqual(392);

    const nearBottom = placePanelTooltip(160, 390, 80, 40, panel);
    expect(nearBottom.y).toBeGreaterThanOrEqual(58);
    expect(nearBottom.y + 40).toBeLessThanOrEqual(392);
  });
});

describe("toolTokenShares", () => {
  afterEach(() => {
    cleanup();
  });

  it("splits a call's input and output tokens across the tools it named", () => {
    const shares = toolTokenShares([
      { prompt_tokens: 800, completion_tokens: 20, tool_names: ["get_section"] },
      { prompt_tokens: 200, completion_tokens: 20, tool_names: ["propose_tree", "get_section"] },
      { prompt_tokens: 5000, completion_tokens: 100 },
    ]);
    expect(shares.inputs.map((row) => [row.label, row.value])).toEqual([
      ["get_section", 900],
      ["propose_tree", 100],
    ]);
    expect(shares.outputs.map((row) => [row.label, row.value])).toEqual([
      ["get_section", 30],
      ["propose_tree", 10],
    ]);
    expect(shares.inputs[0]?.color).toBe(shares.outputs[0]?.color);
    expect(shares.inputs[0]?.color).not.toBe(shares.inputs[1]?.color);

    const run = {
      id: "run",
      status: "stopped",
      progress: {},
      documents: [],
      cost: {
        points: [
          { prompt_tokens: 800, completion_tokens: 20, tool_names: ["get_section"] },
          { prompt_tokens: 200, completion_tokens: 20, tool_names: ["propose_tree", "get_section"] },
        ],
        cost_known: true,
        total_usd: 1,
        prompt_tokens: 1000,
        completion_tokens: 40,
        by_category: {},
        tools: [],
        files: [],
      },
    } as BuilderRunStatus;
    render(<RunCostPanel run={run} />);
    expect(screen.getByTestId("builder-cost-pie-tool-inputs")).toHaveTextContent("900 (90.0%)");
    expect(screen.getByTestId("builder-cost-pie-tool-outputs")).toHaveTextContent("30 (75.0%)");
    expect(screen.getByTestId("builder-cost-pie-tool-outputs")).toHaveTextContent("10 (25.0%)");
  });

  it("shows a lead versus subagents split and per-turn subagent cost", () => {
    const run = {
      id: "run",
      status: "running",
      progress: {},
      documents: [],
      cost: {
        points: [],
        cost_known: true,
        total_usd: 0.25,
        prompt_tokens: 250,
        completion_tokens: 25,
        by_category: {},
        tools: [],
        files: [],
        lead_usd: 0.15,
        subagents_usd: 0.1,
        lead_prompt_tokens: 150,
        lead_completion_tokens: 15,
        subagents_prompt_tokens: 100,
        subagents_completion_tokens: 10,
        by_turn_subagents: [
          { checkpoint_index: 0, turn: 2, prompt_tokens: 100, completion_tokens: 10, usd: 0.1 },
        ],
      },
    } as BuilderRunStatus;
    render(<RunCostPanel run={run} />);
    expect(screen.getByTestId("builder-cost-split-lead")).toHaveTextContent("Lead");
    expect(screen.getByTestId("builder-cost-split-lead")).toHaveTextContent("$0.1500");
    expect(screen.getByTestId("builder-cost-split-subagents")).toHaveTextContent("Subagents");
    expect(screen.getByTestId("builder-cost-split-subagents")).toHaveTextContent("$0.1000");
    expect(screen.getByTestId("builder-cost-turn-subagents")).toHaveTextContent("Turn 2");
    expect(screen.getByTestId("builder-cost-turn-subagents")).toHaveTextContent("$0.1000");
    expect(screen.getByTestId("builder-cost-pie-agents")).toBeInTheDocument();
  });

  it("renders a per-turn cost chart tooltip with tokens and USD", () => {
    const run = {
      id: "run",
      status: "running",
      progress: {},
      documents: [],
      history: { checkpoints: [{ index: 0, name: "Current", turn_count: 3 }] },
      cost: {
        points: [
          { checkpoint_index: 0, turn: 0, prompt_tokens: 100, completion_tokens: 10, usd: 0.02 },
          { checkpoint_index: 0, turn: 1, prompt_tokens: 200, completion_tokens: 20, usd: 0.04, role: "worker" },
          { checkpoint_index: 0, turn: 1, prompt_tokens: 50, completion_tokens: 5, usd: 0.01 },
        ],
        cost_known: true,
        total_usd: 0.07,
        prompt_tokens: 350,
        completion_tokens: 35,
        by_category: { completion: 0.07 },
        tools: [],
        files: [],
      },
    } as BuilderRunStatus;
    render(<RunCostPanel run={run} />);
    expect(screen.getByTestId("builder-cost-turn-chart")).toBeInTheDocument();
    fireEvent.mouseMove(screen.getByTestId("builder-cost-turn-chart-point-1"));
    const tooltip = screen.getByTestId("builder-cost-turn-chart-tooltip");
    expect(tooltip).toHaveTextContent("Turn 1");
    expect(tooltip).toHaveTextContent("250 input · 25 output");
    expect(tooltip).toHaveTextContent("$0.0500");
  });
});
