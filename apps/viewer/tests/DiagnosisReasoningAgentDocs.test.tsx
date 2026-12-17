import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const { PREVIEW_CATALOG, EMPTY_RUN_AGENT_DOCS, REASONING_RUN_IDLE, mocks } = vi.hoisted(() => {
  const PREVIEW_CATALOG = {
    description: "Reasoning agents",
    agents: [
      {
        name: "V5",
        readme: "V5 readme",
        preview: true,
        prompts: [
          {
            id: "human_prompt",
            title: "human prompt",
            filename: "human_prompt.txt",
            content:
              "Recording: {{recording_id}}\nGraph: {{graph}}\nSlot: {{slot_range}}\n{{#operator_goal}}\nOperator goal: {{operator_goal}}\n{{/operator_goal}}",
          },
        ],
        skills: [],
        tools: [
          {
            id: "lead",
            title: "Lead",
            groups: [
              {
                id: "case",
                title: "Case reads",
                tools: [
                  {
                    id: "inspect_diagnosis",
                    title: "inspect_diagnosis",
                    content: "Inspect candidates.",
                  },
                ],
              },
            ],
          },
        ],
      },
    ],
  };

  const EMPTY_RUN_AGENT_DOCS = {
    name: "V5",
    readme: "",
    preview: false,
    prompts: [] as (typeof PREVIEW_CATALOG.agents)[0]["prompts"],
    skills: [] as (typeof PREVIEW_CATALOG.agents)[0]["skills"],
    tools: [] as (typeof PREVIEW_CATALOG.agents)[0]["tools"],
  };

  const REASONING_RUN_IDLE_COST = {
    points: [],
    cost_known: false,
    total_usd: null,
    prompt_tokens: 0,
    completion_tokens: 0,
    by_category: {},
    tools: [],
    files: [],
  };

  const REASONING_RUN_IDLE: BuilderRunStatus = {
    id: "",
    status: "idle",
    history: { checkpoints: [] },
    cost: REASONING_RUN_IDLE_COST,
    progress: {},
    subagents: { queue_count: 0, workers: [] },
    documents: [],
  };

  const mocks = {
    fetchReasoningAgents: vi.fn(async () => [{ name: "V5", description: "V5" }]),
    fetchReasoningAgentCatalog: vi.fn(async () => PREVIEW_CATALOG),
    fetchReasoningRun: vi.fn(async () => ({ ...REASONING_RUN_IDLE })),
    fetchReasoningRunAgentDocs: vi.fn(async () => EMPTY_RUN_AGENT_DOCS),
    fetchReasoningHistory: vi.fn(async () => ({ turns: [], checkpoint: 0, from_turn: 0, to_turn: 0 })),
    fetchReasoningWorkers: vi.fn(async () => ({ workers: [], wait_edges: [] })),
    fetchReasoningDecisionChanges: vi.fn(async () => ({ decision_changes: [] })),
    fetchReasoningCase: vi.fn(async () => ({
      signal_id: "",
      graph_path: "",
      slot_range: "",
      evaluability: {},
      case_facts: [],
      candidates: [],
      patient_fields: { available: [], missing: [] },
      documents: [],
    })),
    fetchReasoningReport: vi.fn(async () => ({ submitted: false, draft: true, sections: {} })),
    fetchReasoningCoverage: vi.fn(async () => ({ ledger_rows: [] })),
    fetchReasoningMemory: vi.fn(async () => ({ memory: [], tasks: [] })),
    fetchLlmSettings: vi.fn(async () => ({
      provider: "openrouter",
      local_base: "",
      local_api_key: "",
      default_model: "",
      models: {},
      favorites: [],
      openrouter_base: "",
      openrouter_key_set: false,
      use_cases: [],
    })),
    fetchLlmModels: vi.fn(async () => ({
      provider: "openrouter",
      base_url: "",
      models: [],
    })),
  };

  return { PREVIEW_CATALOG, EMPTY_RUN_AGENT_DOCS, REASONING_RUN_IDLE, mocks };
});

vi.mock("../src/services/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../src/services/api")>();
  return { ...actual, ...mocks, fetchWikiIndex: vi.fn(async () => []), fetchActiveKb: vi.fn(async () => ({ path: "", source: "fallback" })) };
});

import * as api from "../src/services/api";
import type { BuilderRunStatus } from "../src/services/api";
import { DiagnosisReasoningWindow } from "../src/components/DiagnosisReasoningWindow";

function applyDefaultReasoningApiMocks() {
  for (const fn of [
    api.fetchReasoningAgents,
    api.fetchReasoningAgentCatalog,
    api.fetchReasoningRunAgentDocs,
    api.fetchReasoningRun,
  ]) {
    vi.mocked(fn).mockReset();
  }
  vi.mocked(api.fetchReasoningAgents).mockImplementation(async () => [{ name: "V5", description: "V5" }]);
  vi.mocked(api.fetchReasoningAgentCatalog).mockImplementation(async () => PREVIEW_CATALOG);
  vi.mocked(api.fetchReasoningRunAgentDocs).mockImplementation(async () => EMPTY_RUN_AGENT_DOCS);
  vi.mocked(api.fetchReasoningRun).mockImplementation(async () => ({ ...REASONING_RUN_IDLE }));
}

describe("DiagnosisReasoningWindow agent docs", () => {
  beforeEach(() => {
    applyDefaultReasoningApiMocks();
  });

  afterEach(() => {
    cleanup();
  });

  it("shows filled human prompt and lead tools on the Agent pane", async () => {
    render(
      <DiagnosisReasoningWindow
        open
        graphPath="sample.graphml"
        signalId="builtin:ptb_xl/00400_hr"
        windowStartSample={120}
        windowEndSample={480}
        onLog={() => undefined}
        onFinished={() => undefined}
        onClose={() => undefined}
      />,
    );

    fireEvent.click(screen.getByTestId("reasoning-center-agent"));
    await waitFor(() => {
      expect(api.fetchReasoningAgentCatalog).toHaveBeenCalled();
    });
    await waitFor(() => {
      expect(screen.getByTestId("agent-docs-preview-note")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByTestId("agent-docs-title-prompts"));
    fireEvent.click(await screen.findByTestId("agent-docs-title-prompt:human_prompt"));

    expect(screen.getByText(/Recording: builtin:ptb_xl\/00400_hr/)).toBeInTheDocument();
    expect(screen.getByText(/Graph: sample\.graphml/)).toBeInTheDocument();
    expect(screen.getByText(/Slot: 120-480/)).toBeInTheDocument();
    expect(screen.queryByText("{{recording_id}}")).not.toBeInTheDocument();
    expect(screen.getByTestId("agent-docs-preview-note")).toHaveTextContent("Preview of what Start would send.");

    fireEvent.click(screen.getByTestId("agent-docs-toggle-tools"), { shiftKey: true });
    expect(screen.getByText("Inspect candidates.")).toBeInTheDocument();
  });

  it("shows the logged human prompt and tools for a loaded run", async () => {
    vi.mocked(api.fetchReasoningRunAgentDocs).mockImplementation(async () => ({
      name: "V5",
      readme: "V5 readme",
      preview: false,
      prompts: [
        {
          id: "human_prompt",
          title: "human prompt",
          filename: "human_prompt.txt",
          content: "Recording: uploaded:demo/zero_beat_039c\nGraph: demo/Graph.graphml\nSlot: 0-5000",
        },
      ],
      skills: [],
      tools: [
        {
          id: "lead",
          title: "Lead",
          groups: [
            {
              id: "case",
              title: "Case reads",
              tools: [{ id: "inspect_diagnosis", title: "inspect_diagnosis", content: "Logged inspect." }],
            },
          ],
        },
      ],
    }));
    vi.mocked(api.fetchReasoningRun).mockImplementation(async () => ({
      ...REASONING_RUN_IDLE,
      id: "demo/uploaded/demo/run",
      status: "completed",
    }));

    render(
      <DiagnosisReasoningWindow
        open
        graphPath="sample.graphml"
        signalId="builtin:ptb_xl/00400_hr"
        windowStartSample={120}
        windowEndSample={480}
        runPath="demo/uploaded/demo/run"
        onLog={() => undefined}
        onFinished={() => undefined}
        onClose={() => undefined}
      />,
    );

    fireEvent.click(screen.getByTestId("reasoning-center-agent"));
    await waitFor(() => {
      expect(api.fetchReasoningRunAgentDocs).toHaveBeenCalled();
    });
    await waitFor(() => {
      expect(screen.queryByTestId("agent-docs-preview-note")).not.toBeInTheDocument();
    });
    fireEvent.click(screen.getByTestId("agent-docs-title-prompts"));
    fireEvent.click(await screen.findByTestId("agent-docs-title-prompt:human_prompt"));

    await waitFor(() => {
      expect(screen.getByText(/Recording: uploaded:demo\/zero_beat_039c/)).toBeInTheDocument();
    });
    expect(screen.queryByText(/Recording: builtin:ptb_xl\/00400_hr/)).not.toBeInTheDocument();
    expect(screen.queryByTestId("agent-docs-preview-note")).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId("agent-docs-toggle-tools"), { shiftKey: true });
    expect(screen.getByText("Logged inspect.")).toBeInTheDocument();
  });
});
