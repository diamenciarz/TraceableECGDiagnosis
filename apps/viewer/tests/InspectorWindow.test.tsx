import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { InspectorWindow } from "../src/components/inspector/InspectorWindow";

const mocks = vi.hoisted(() => ({
  fetchInspectorRuns: vi.fn(),
  fetchInspectorRunTree: vi.fn(),
  fetchInspectorAgentCalls: vi.fn(),
  fetchReasoningTurnContext: vi.fn(),
  fetchBuilderHistory: vi.fn(),
  fetchBuilderTurnContext: vi.fn(),
}));

vi.mock("../src/services/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../src/services/api")>();
  return {
    ...actual,
    fetchInspectorRuns: mocks.fetchInspectorRuns,
    fetchInspectorRunTree: mocks.fetchInspectorRunTree,
    fetchInspectorAgentCalls: mocks.fetchInspectorAgentCalls,
    fetchReasoningTurnContext: mocks.fetchReasoningTurnContext,
    fetchBuilderHistory: mocks.fetchBuilderHistory,
    fetchBuilderTurnContext: mocks.fetchBuilderTurnContext,
  };
});

const tokens = { prompt: 10, completion: 2, cached: 0, total: 12 };

const runRow = {
  run_id: "kbA/offline/mitdb/100/V7",
  kind: "reasoning",
  kb_hash: "kbA",
  signal_id: "100",
  setup_id: null,
  agent_version: "V7",
  dataset: "mitdb",
  path_kind: "offline",
  status: "completed",
  cost_usd: 0.28,
  tokens,
  stop: null,
  error: null,
  phase_count: 1,
  agent_count: 2,
  call_count: 3,
  documents: [{ kind: "report", path: "report.md", role: "output" }],
};

const tree = {
  ...runRow,
  phases: [
    {
      phase_id: "reasoning",
      status: "completed",
      cost_usd: 0.28,
      tokens,
      inputs: [{ kind: "case", path: "case.json", role: "input" }],
      outputs: [{ kind: "report", path: "report.md", role: "output" }],
      error: null,
      stop: null,
      agent_count: 2,
      agents: [
        {
          agent_id: "V7",
          parent_id: null,
          kind: "lead",
          turns: 1,
          status: "finished",
          cost_usd: 0.2,
          tokens,
          call_count: 2,
        },
        {
          agent_id: "tree:Long_QT",
          parent_id: "V7",
          kind: "tree",
          turns: 1,
          status: "finished",
          cost_usd: 0.08,
          tokens,
          call_count: 1,
          diagnosis_id: "Long_QT",
        },
      ],
    },
  ],
};

const callsPage = {
  run_id: runRow.run_id,
  agent_id: "V7",
  offset: 0,
  limit: 50,
  total: 2,
  calls: [
    {
      call_id: "call-inspect",
      turn: 0,
      tool: "inspect_rule",
      arg_keys: ["id"],
      result_bytes: 12,
      tokens,
      cost_usd: 0.2,
      status: "ok",
      agent_id: "V7",
    },
  ],
};

describe("InspectorWindow", () => {
  beforeEach(() => {
    mocks.fetchInspectorRuns.mockReset();
    mocks.fetchInspectorRunTree.mockReset();
    mocks.fetchInspectorAgentCalls.mockReset();
    mocks.fetchReasoningTurnContext.mockReset();
    mocks.fetchBuilderHistory.mockReset();
    mocks.fetchBuilderTurnContext.mockReset();
    mocks.fetchInspectorRuns.mockResolvedValue({ runs: [runRow] });
    mocks.fetchInspectorRunTree.mockResolvedValue(tree);
    mocks.fetchInspectorAgentCalls.mockResolvedValue(callsPage);
    const emptyTurnContext = {
      checkpoint: 0,
      turn: 0,
      prompt_tokens: 10,
      context_length: 128000,
      fill: 0.1,
      other_tokens: 0,
      items: [],
    };
    mocks.fetchReasoningTurnContext.mockResolvedValue(emptyTurnContext);
    mocks.fetchBuilderTurnContext.mockResolvedValue(emptyTurnContext);
    mocks.fetchBuilderHistory.mockResolvedValue({
      turns: [],
      checkpoint: 0,
      from_turn: 0,
      to_turn: 0,
    });
  });

  afterEach(() => {
    cleanup();
  });

  it("lists a run, opens the tree, and drills into a call", async () => {
    render(<InspectorWindow open onClose={() => undefined} />);
    expect(screen.getByTestId("run-inspector")).toBeInTheDocument();
    expect(await screen.findByTestId("inspector-run-row")).toHaveTextContent("kbA/offline/mitdb/100/V7");
    await waitFor(() => {
      expect(mocks.fetchInspectorRunTree).toHaveBeenCalledWith("kbA/offline/mitdb/100/V7");
    });
    fireEvent.click(screen.getByTestId("inspector-tab-tree"));
    expect(await screen.findByTestId("inspector-tree-run")).toHaveTextContent("kbA/offline/mitdb/100/V7");
    const agents = screen.getAllByTestId("inspector-agent-row");
    expect(agents[0]).toHaveTextContent("V7");
    fireEvent.click(screen.getByTestId("inspector-tab-call"));
    expect(await screen.findByTestId("inspector-call-row")).toHaveTextContent("inspect_rule");
    fireEvent.click(screen.getByTestId("inspector-call-row"));
    expect(screen.getByTestId("inspector-call-summary")).toHaveTextContent("call-inspect");
    expect(screen.getByTestId("inspector-call-summary")).toHaveTextContent("id");
    expect(screen.queryByText("PATIENT_CANARY")).not.toBeInTheDocument();
  });

  it("groups the run list by kind", async () => {
    mocks.fetchInspectorRuns.mockResolvedValue({
      runs: [
        runRow,
        {
          ...runRow,
          run_id: "build:run_1",
          kind: "kb_build",
          agent_version: null,
        },
      ],
    });
    render(<InspectorWindow open onClose={() => undefined} />);
    const groups = await screen.findAllByTestId("inspector-run-group");
    expect(groups.map((group) => group.getAttribute("data-kind"))).toEqual(["kb_build", "reasoning"]);
    expect(screen.getAllByTestId("inspector-run-row")).toHaveLength(2);
  });
});
