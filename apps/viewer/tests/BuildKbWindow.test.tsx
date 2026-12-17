import { type ReactElement } from "react";
import { act, cleanup, fireEvent, render as rtlRender, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type {
  BuilderHistoryTurn,
  BuilderTurnContext,
  ExtractorSource,
} from "../src/services/api";
import type { BookFile, BookResponse } from "../src/types";

const mocks = vi.hoisted(() => ({
  fetchWikiIndex: vi.fn(async () => []),
  fetchActiveKb: vi.fn(async () => ({ path: "", source: "fallback" })),
  fetchBuilderAgents: vi.fn(),
  fetchBuilderRuns: vi.fn(),
  fetchBuilderRun: vi.fn(),
  fetchBuilderGraphStats: vi.fn(),
  startBuilderRun: vi.fn(),
  forkBuilderRun: vi.fn(),
  continueBuilderRun: vi.fn(),
  stopBuilderRun: vi.fn(),
  abandonBuilderRun: vi.fn(),
  compareBuilderGraphs: vi.fn(),
  fetchBuilderHistory: vi.fn(
    async (
      _path: string,
      _checkpoint = 0,
      _fromTurn = 0,
      _toTurn = 100,
    ): Promise<{
      turns: BuilderHistoryTurn[];
      checkpoint: number;
      from_turn: number;
      to_turn: number;
    }> => ({ turns: [], checkpoint: 0, from_turn: 0, to_turn: 100 }),
  ),
  fetchBuilderTurnContext: vi.fn(async (): Promise<BuilderTurnContext> => ({
    checkpoint: 0,
    turn: 0,
    prompt_tokens: 0,
    context_length: null,
    fill: null,
    other_tokens: 0,
    items: [],
  })),
  fetchBuilderMemory: vi.fn(async () => ({
    global_rules: { rules: [] },
    draft: { nodes: [], problems: [], status: "" },
  })),
  fetchExtractorSources: vi.fn(async (): Promise<ExtractorSource[]> => []),
  fetchSources: vi.fn(async () => ({ sources: {} })),
  fetchBuilderBook: vi.fn(async (): Promise<BookResponse> => ({
    documents_path: "",
    index_path: "",
    sections: [],
    section_index: [],
    documents: [],
    scope: "selection",
  })),
  fetchExtractorDocuments: vi.fn(async (): Promise<{ documents: BookFile[] }> => ({ documents: [] })),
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
    models: [] as Array<{ id: string; context_length: number | null; [key: string]: unknown }>,
  })),
}));

vi.mock("../src/services/api", () => mocks);

import { BuildKbWindow } from "../src/components/kb/BuildKbWindow";

function render(ui: ReactElement) {
  return rtlRender(ui);
}

function historyWindow(
  items: Array<{ kind?: string; title: string; name?: string; body?: unknown }>,
  name = "Current",
) {
  return {
    outline: { checkpoints: [{ index: 0, name, turn_count: 1 }] },
    window: {
      turns: [{ turn: 0, items }],
      checkpoint: 0,
      from_turn: 0,
      to_turn: 100,
    },
  };
}

const layoutProps = {
  open: true as const,
  leftRatio: 0.22,
  rightRatio: 0.28,
  sourceListRatio: 0.28,
  selectedSource: "",
  selectedVersions: {},
  enabledSources: undefined as string[] | undefined,
  onLiveRunIdChange: () => undefined,
  onLayoutChange: () => undefined,
  onSourceListRatioChange: () => undefined,
  onSourceSelectionChange: () => undefined,
  onClose: () => undefined,
};

describe("BuildKbWindow", () => {
  afterEach(() => {
    cleanup();
    vi.useRealTimers();
    vi.clearAllMocks();
  });

  it("opens after being closed without crashing", async () => {
    mocks.fetchBuilderAgents.mockResolvedValue({
      description: "## V9 — current\nECG + Patient.",
      agents: [{
        name: "V9",
        readme: "Four teammates.",
        prompts: [{ id: "orchestrator_prompt", title: "orchestrator prompt", filename: "orchestrator_prompt.txt", content: "You orchestrate a team." }],
        skills: [{ id: "grounding", title: "grounding", filename: "grounding.md", content: "# Grounding\nCite literature." }],
      }],
    });
    mocks.fetchBuilderRuns.mockResolvedValue([]);
    mocks.fetchBuilderGraphStats.mockResolvedValue({
      loaded: "empty",
      node_count: 10,
      edge_count: 0,
      node_types: { ECG: 10 },
      edge_relationships: {},
      avg_in_degree: 0,
      avg_out_degree: 0,
      density: 0,
      ecg_builtin: 10,
      ecg_derived: 0,
      diagnoses_with_rules: 0,
      diagnoses_without_rules: 0,
      triggered_qualifiers_missing_trigger: 0,
      disconnected_literature_nodes: 0,
      cited_documents: [],
      cited_document_count: 0,
    });
    const view = render(<BuildKbWindow {...layoutProps} open={false} liveRunId="" />);
    expect(screen.queryByTestId("kb-builder")).not.toBeInTheDocument();
    view.rerender(<BuildKbWindow {...layoutProps} liveRunId="" />);
    await waitFor(() => {
      expect(screen.getByTestId("kb-builder")).toBeInTheDocument();
    });
    expect(screen.getByRole("heading", { name: "Build Knowledge Base" })).toBeInTheDocument();
  });

  it("hides left-pane contents when that pane is folded", async () => {
    mocks.fetchBuilderAgents.mockResolvedValue({
      description: "## V9 — current\nECG + Patient.",
      agents: [{
        name: "V9",
        readme: "Four teammates.",
        prompts: [{ id: "orchestrator_prompt", title: "orchestrator prompt", filename: "orchestrator_prompt.txt", content: "You orchestrate a team." }],
        skills: [{ id: "grounding", title: "grounding", filename: "grounding.md", content: "# Grounding\nCite literature." }],
      }],
    });
    mocks.fetchBuilderRuns.mockResolvedValue([]);
    mocks.fetchBuilderGraphStats.mockResolvedValue({
      loaded: "empty",
      node_count: 10,
      edge_count: 0,
      node_types: { ECG: 10 },
      edge_relationships: {},
      avg_in_degree: 0,
      avg_out_degree: 0,
      density: 0,
      ecg_builtin: 10,
      ecg_derived: 0,
      diagnoses_with_rules: 0,
      diagnoses_without_rules: 0,
      triggered_qualifiers_missing_trigger: 0,
      disconnected_literature_nodes: 0,
      cited_documents: [],
      cited_document_count: 0,
    });
    const { container } = render(
      <BuildKbWindow {...layoutProps} leftRatio={0} liveRunId="" />,
    );
    await waitFor(() => {
      expect(screen.getByTestId("kb-builder")).toBeInTheDocument();
    });
    expect(container.querySelector(".kb-builder-left")).toHaveClass("is-collapsed");
    fireEvent.click(screen.getByTestId("builder-sources-tab"));
    expect(container.querySelector(".kb-builder-left")).not.toBeInTheDocument();
    expect(screen.queryByTestId("builder-left-split")).not.toBeInTheDocument();
    expect(screen.queryByTestId("builder-right-split")).not.toBeInTheDocument();
  });

  it("hides the Max context slider at or below 256k and shows 256k steps above it", async () => {
    mocks.fetchBuilderAgents.mockResolvedValue({
      description: "V9",
      agents: [{ name: "V9", readme: "", prompts: [], skills: [] }],
    });
    mocks.fetchBuilderRuns.mockResolvedValue([]);
    const settings = {
      provider: "openrouter",
      local_base: "",
      local_api_key: "",
      default_model: "writer",
      models: { kb_building: "writer" },
      favorites: [],
      openrouter_base: "",
      openrouter_key_set: false,
      use_cases: [],
    };
    function catalog(contextLength: number) {
      return {
        provider: "openrouter",
        base_url: "",
        models: [{
          id: "writer",
          name: "Writer",
          description: "",
          context_length: contextLength,
          max_completion_tokens: null,
          pricing_prompt_per_million: null,
          pricing_completion_per_million: null,
          input_modalities: ["text"],
          output_modalities: ["text"],
          tokenizer: null,
          instruct_type: null,
          reasoning: false,
          owned_by: null,
        }],
      };
    }
    for (const contextLength of [128_000, 200_000, 262_144]) {
      let resolveModels: (value: ReturnType<typeof catalog>) => void = () => undefined;
      mocks.fetchLlmSettings.mockResolvedValueOnce(settings);
      mocks.fetchLlmModels.mockReturnValueOnce(new Promise((resolve) => {
        resolveModels = resolve;
      }));
      const view = render(
        <BuildKbWindow {...layoutProps} liveRunId="" contextTokens={524_288} />,
      );
      await waitFor(() => {
        expect(mocks.fetchLlmModels).toHaveBeenCalled();
      });
      await act(async () => {
        resolveModels(catalog(contextLength));
      });
      expect(screen.queryByTestId("builder-context-limit")).not.toBeInTheDocument();
      view.unmount();
      mocks.fetchLlmModels.mockClear();
      mocks.fetchLlmSettings.mockClear();
    }

    mocks.fetchLlmSettings.mockResolvedValueOnce(settings);
    mocks.fetchLlmModels.mockResolvedValueOnce(catalog(1_000_000));
    render(<BuildKbWindow {...layoutProps} liveRunId="" contextTokens={524_288} />);
    await waitFor(() => {
      expect(screen.getByTestId("builder-context-eighths")).toHaveTextContent("512k");
    });
    const visible = screen.getByTestId("builder-context-limit");
    expect(visible).toHaveAttribute("max", "3");
    expect(visible).toHaveValue("1");
  });

  it("hides the progress bar when no run is live", async () => {
    mocks.fetchBuilderAgents.mockResolvedValue({
      description: "## V9 — current\nECG + Patient.",
      agents: [{
        name: "V9",
        readme: "Four teammates.",
        prompts: [{ id: "orchestrator_prompt", title: "orchestrator prompt", filename: "orchestrator_prompt.txt", content: "You orchestrate a team." }],
        skills: [{ id: "grounding", title: "grounding", filename: "grounding.md", content: "# Grounding\nCite literature." }],
      }],
    });
    mocks.fetchBuilderRuns.mockResolvedValue([]);
    mocks.fetchBuilderGraphStats.mockResolvedValue({
      loaded: "empty",
      node_count: 10,
      edge_count: 0,
      node_types: { ECG: 10 },
      edge_relationships: {},
      avg_in_degree: 0,
      avg_out_degree: 0,
      density: 0,
      ecg_builtin: 10,
      ecg_derived: 0,
      diagnoses_with_rules: 0,
      diagnoses_without_rules: 0,
      triggered_qualifiers_missing_trigger: 0,
      disconnected_literature_nodes: 0,
      cited_documents: [],
      cited_document_count: 0,
    });

    const onContextEighthsChange = vi.fn();
    mocks.fetchLlmSettings.mockResolvedValueOnce({
      provider: "openrouter",
      local_base: "",
      local_api_key: "",
      default_model: "writer",
      models: { kb_building: "writer" },
      favorites: [],
      openrouter_base: "https://openrouter.ai/api/v1",
      openrouter_key_set: true,
      use_cases: [],
    });
    mocks.fetchLlmModels.mockResolvedValueOnce({
      provider: "openrouter",
      base_url: "",
      models: [{
        id: "writer",
        name: "Writer",
        description: "",
        context_length: 1_048_576,
        max_completion_tokens: null,
        pricing_prompt_per_million: null,
        pricing_completion_per_million: null,
        input_modalities: ["text"],
        output_modalities: ["text"],
        tokenizer: null,
        instruct_type: null,
        reasoning: false,
        owned_by: null,
      }],
    });
    render(
      <BuildKbWindow
        {...layoutProps}
        liveRunId=""
        contextTokens={786_432}
        onContextTokensChange={onContextEighthsChange}
      />,
    );

    await waitFor(() => {
      expect(screen.getByLabelText("Agent Version")).toHaveValue("V9");
    });
    expect(screen.getByRole("heading", { name: "Build Knowledge Base" })).toBeInTheDocument();
    expect(screen.getByTestId("builder-load-graph")).toBeInTheDocument();
    expect(screen.queryByText("Fork from")).not.toBeInTheDocument();
    expect(screen.getByTestId("builder-continue")).toBeDisabled();
    expect(screen.getByTestId("builder-fork")).toBeDisabled();
    expect(screen.getByTestId("builder-loaded-graph")).toHaveTextContent("Empty graph");
    await waitFor(() => {
      expect(screen.getByTestId("builder-start")).not.toBeDisabled();
    });
    const contextLimit = screen.getByTestId("builder-context-limit");
    expect(contextLimit).toHaveAttribute("type", "range");
    expect(contextLimit).toHaveAttribute("min", "0");
    expect(contextLimit).toHaveAttribute("max", "3");
    expect(contextLimit).toHaveAttribute("step", "1");
    await waitFor(() => {
      expect(screen.getByTestId("builder-context-eighths")).toHaveTextContent("768k");
    });
    expect(contextLimit.compareDocumentPosition(screen.getByTestId("builder-start")) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    fireEvent.change(contextLimit, { target: { value: "1" } });
    expect(screen.getByTestId("builder-context-eighths")).toHaveTextContent("512k");
    expect(onContextEighthsChange).not.toHaveBeenCalled();
    fireEvent.blur(contextLimit);
    expect(onContextEighthsChange).toHaveBeenCalledWith(524_288);
    fireEvent.change(contextLimit, { target: { value: "3" } });
    expect(screen.getByTestId("builder-context-eighths")).toHaveTextContent("1024k · full");
    fireEvent.blur(contextLimit);
    expect(onContextEighthsChange).toHaveBeenCalledWith(null);
    expect(screen.getByTestId("builder-start").parentElement).not.toHaveAttribute("title");
    expect(screen.getByLabelText("Agent Version")).not.toBeDisabled();
    expect(screen.queryByTestId("builder-progress")).not.toBeInTheDocument();
    expect(screen.getByTestId("kb-progress-idle")).toHaveTextContent(
      "Start a run to see its progress here",
    );
    expect(screen.getByTestId("builder-right-coverage")).toBeInTheDocument();
    expect(screen.getByTestId("builder-source-coverage")).toBeInTheDocument();
    expect(screen.queryByTestId("builder-cost")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("builder-right-costs"));
    expect(screen.getByTestId("builder-cost")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("builder-right-context"));
    expect(screen.getByTestId("builder-turn-context")).toHaveTextContent("Select a turn in the history.");
    fireEvent.click(screen.getByTestId("builder-right-costs"));
    fireEvent.click(screen.getByTestId("builder-load-graph"));
    expect(screen.getByTestId("graph-browser-empty").closest(".signal-browser-row")).toHaveClass("is-selected");
    fireEvent.click(screen.getByTestId("graph-browser-empty"));
    expect(screen.getByTestId("builder-sources-tab")).toHaveTextContent("Select Sources");
    expect(screen.getByTestId("builder-build-tab")).toHaveTextContent("Build Knowledge Base");
    expect(screen.getByTestId("builder-compare-tab")).toHaveTextContent("Compare Knowledge Bases");
    const toolbarButtons = screen.getByTestId("builder-center-toolbar").querySelectorAll("button");
    expect([...toolbarButtons].map((button) => button.textContent)).toEqual([
      "Agent Instructions",
      "Run Progress",
      "Source Viewer",
    ]);
    expect(
      screen.getByLabelText("Agent Version").compareDocumentPosition(screen.getByTestId("builder-source-viewer-button"))
      & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    fireEvent.click(screen.getByTestId("builder-center-description"));
    expect(screen.queryByTestId("builder-source-selection")).not.toBeInTheDocument();
    expect(screen.queryByTestId("builder-load-graph")).not.toBeInTheDocument();
    expect(screen.queryByTestId("builder-left-split")).not.toBeInTheDocument();
    expect(screen.getByLabelText("Agent Version")).toHaveValue("V9");
    expect(screen.getByTestId("builder-agent-readme")).toHaveTextContent("Four teammates.");
    expect(screen.getByTestId("agent-docs-title-readme")).toBeInTheDocument();
    expect(screen.getByTestId("agent-docs-divider-user")).toHaveTextContent("Not Shown to Agent (User Info)");
    expect(screen.getByTestId("agent-docs-divider-agent")).toHaveTextContent("Shown to Agent");
    expect(screen.getByTestId("agent-docs-title-prompts")).toBeInTheDocument();
    expect(screen.getByTestId("agent-docs-title-skills")).toBeInTheDocument();
    const docsOrder = [
      "agent-docs-divider-user",
      "agent-docs-title-readme",
      "agent-docs-divider-agent",
      "agent-docs-title-user-instructions",
      "agent-docs-title-prompts",
      "agent-docs-title-skills",
      "agent-docs-title-tools",
    ];
    const docsTestIds = [...screen.getByTestId("builder-agent-readme").querySelectorAll("[data-testid]")]
      .map((node) => node.getAttribute("data-testid"))
      .filter((id): id is string => id != null && docsOrder.includes(id));
    expect(docsTestIds).toEqual(docsOrder);
    fireEvent.click(screen.getByTestId("agent-docs-title-prompts"));
    fireEvent.click(screen.getByTestId("agent-docs-title-prompt:orchestrator_prompt"));
    expect(screen.getByText("You orchestrate a team.")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("agent-docs-title-skills"));
    fireEvent.click(screen.getByTestId("agent-docs-title-skill:grounding"));
    expect(screen.getByRole("heading", { name: "Grounding" })).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("agent-docs-title-tools"));
    expect(screen.getByText("No tools.")).toBeInTheDocument();
    expect(screen.queryByTestId("kb-progress-idle")).not.toBeInTheDocument();
    expect(screen.queryByTestId("builder-cost")).not.toBeInTheDocument();
    expect(screen.queryByTestId("builder-right-split")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("builder-center-progress"));
    expect(screen.getByTestId("builder-load-graph")).toBeInTheDocument();
    expect(screen.getByTestId("builder-cost")).toBeInTheDocument();
    expect(screen.queryByText("waiting for agent progress")).not.toBeInTheDocument();
  });

  it("opens build view, lists V9, and switches to compare exclusively", async () => {
    mocks.fetchBuilderAgents.mockResolvedValue({
      description: "## V9 — current\nECG + Patient.",
      agents: [{
        name: "V9",
        readme: "Four teammates.",
        prompts: [{ id: "orchestrator_prompt", title: "orchestrator prompt", filename: "orchestrator_prompt.txt", content: "You orchestrate a team." }],
        skills: [{ id: "grounding", title: "grounding", filename: "grounding.md", content: "# Grounding\nCite literature." }],
      }],
    });
    mocks.fetchBuilderRuns.mockResolvedValue([
      {
        id: "run_a",
        status: "completed",
        has_graph: true,
        graphs: ["run_a/Graph.graphml", "run_a/checkpoints/0001_dx/Graph.graphml"],
        continuable: true,
      },
    ]);
    mocks.fetchBuilderGraphStats.mockResolvedValue({
      loaded: "empty",
      node_count: 10,
      edge_count: 0,
      node_types: { ECG: 10 },
      edge_relationships: {},
      avg_in_degree: 0,
      avg_out_degree: 0,
      density: 0,
      ecg_builtin: 10,
      ecg_derived: 0,
      diagnoses_with_rules: 0,
      diagnoses_without_rules: 0,
      triggered_qualifiers_missing_trigger: 0,
      disconnected_literature_nodes: 0,
      cited_documents: [],
      cited_document_count: 0,
    });
    const liveHistory = historyWindow([
      { kind: "tool_call", title: "Called define_diagnosis_node", name: "define_diagnosis_node", body: { node_name: "stemi" } },
    ]);
    mocks.fetchBuilderHistory.mockResolvedValue(liveHistory.window);
    mocks.fetchBuilderTurnContext.mockResolvedValue({
      checkpoint: 0,
      turn: 0,
      prompt_tokens: 32000,
      context_length: 1_048_576,
      fill: 0.25,
      other_tokens: 10000,
      items: [{
        id: 1,
        kind: "tool",
        tool_name: "get_section",
        source_id: "Book/V1/0",
        chars: 40,
        offloaded: false,
        text: "section body",
      }],
      membership: [{ checkpoint: 0, turn: 0, index: 0, in_context: false }],
      tasks: [
        { id: "t1", title: "encode RCA", status: "in_progress", notes: "Read the chapter." },
        { id: "t2", title: "encode MI", status: "done", notes: "" },
      ],
    });
    mocks.fetchBuilderRun.mockResolvedValue({
      id: "run_live",
      status: "running",
      progress: { percent: 40, note: "STEMI tree" },
      history: liveHistory.outline,
      cost: {
        points: [{
          prompt_tokens: 32000,
          context_length: 1_048_576,
          checkpoint_index: 0,
          turn: 0,
        }],
        total_usd: 0.1,
        by_category: { tools: 0.1 },
        tools: [{ name: "define_diagnosis_node", usd: 0.1, percent: 100 }],
        files: [],
      },
      documents: [],
      section_visits: [
        {
          file_name: "Book",
          version: "V1",
          sections: [{
            index: 0,
            title: "Intro",
            source_id: "Book/V1/0",
            write_count: 2,
            writes: [
              {
                event_id: "e1",
                op: "created",
                node_name: "rca_occlusion",
                formula: "",
                text: "",
                thoughts: "STE III>II favors RCA.",
                description: "RCA",
              },
              {
                event_id: "e2",
                op: "edited",
                node_name: "rca_occlusion",
                formula: "",
                text: "",
                thoughts: "Encode the RCA tree next.",
                description: "RCA",
              },
            ],
          }],
        },
      ],
    });

    mocks.fetchLlmSettings.mockResolvedValueOnce({
      provider: "openrouter",
      local_base: "",
      local_api_key: "",
      default_model: "writer",
      models: { kb_building: "writer" },
      favorites: [],
      openrouter_base: "https://openrouter.ai/api/v1",
      openrouter_key_set: true,
      use_cases: [],
    });
    mocks.fetchLlmModels.mockResolvedValueOnce({
      provider: "openrouter",
      base_url: "",
      models: [{
        id: "writer",
        name: "Writer",
        description: "",
        context_length: 1_048_576,
        max_completion_tokens: null,
        pricing_prompt_per_million: null,
        pricing_completion_per_million: null,
        input_modalities: ["text"],
        output_modalities: ["text"],
        tokenizer: null,
        instruct_type: null,
        reasoning: false,
        owned_by: null,
      }],
    });
    const view = render(<BuildKbWindow {...layoutProps} liveRunId="run_live" />);

    await waitFor(() => {
      expect(screen.getByTestId("builder-stop-checkpoint")).toHaveTextContent("Stop at Checkpoint");
    });
    const contextLimit = screen.getByTestId("builder-context-limit");
    expect(contextLimit).toBeEnabled();
    expect(
      contextLimit.compareDocumentPosition(screen.getByTestId("builder-stop-checkpoint"))
      & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    expect(screen.getByLabelText("Agent Version")).toBeDisabled();
    expect(screen.getByText("Run in progress")).toBeInTheDocument();
    expect(screen.getByTestId("builder-visit-heatmap")).toBeInTheDocument();
    expect(screen.getByTestId("builder-section-thoughts")).toBeInTheDocument();
    expect(screen.getByTestId("builder-coverage-source-Book")).toBeInTheDocument();
    expect(screen.getByTestId("builder-coverage-version-Book/V1")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("builder-section-thought-Book/V1/0"));
    fireEvent.click(screen.getByTestId("builder-section-write-Book/V1/0-0"));
    expect(screen.getByText("STE III>II favors RCA.")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("builder-section-write-Book/V1/0-1"));
    expect(screen.getByText("Encode the RCA tree next.")).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByTestId("builder-history")).toHaveTextContent("define_diagnosis_node");
    });
    expect(screen.getByTestId("builder-turn-fill-turn-0-0")).toHaveAttribute(
      "title",
      "32,000 / 1,048,576 (3.1%)",
    );
    expect(screen.getByTestId("builder-run-timer")).toHaveTextContent("0:00:00");
    expect(screen.getByTestId("builder-history-fold-all")).toBeInTheDocument();
    expect(screen.getByTestId("builder-history-unfold-all")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("builder-right-costs"));
    fireEvent.click(screen.getByText("Turn 0"));
    expect(screen.getByTestId("builder-right-costs")).toHaveClass("is-active");
    expect(screen.queryByTestId("builder-turn-context")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("builder-right-context"));
    await waitFor(() => {
      expect(screen.getByTestId("builder-turn-context")).toHaveTextContent("Checkpoint 0");
    });
    expect(mocks.fetchBuilderTurnContext).toHaveBeenCalledWith("run_live/Graph.graphml", 0, 0);
    expect(screen.getByTestId("builder-turn-context-fill")).toHaveAttribute(
      "aria-label",
      "32,000 / 1,048,576 (3.1%)",
    );
    const onOpenCompare = vi.fn();
    view.rerender(
      <BuildKbWindow
        {...layoutProps}
        liveRunId="run_live"
        contextTokens={524_288}
        onOpenCompare={onOpenCompare}
      />,
    );
    expect(screen.getByTestId("builder-turn-context-fill")).toHaveAttribute(
      "aria-label",
      "32,000 / 524,288 (6.1%)",
    );
    expect(screen.getByTestId("builder-turn-fill-turn-0-0")).toHaveAttribute(
      "title",
      "32,000 / 524,288 (6.1%)",
    );
    expect(mocks.fetchBuilderTurnContext).toHaveBeenCalledTimes(1);
    expect(screen.getByTestId("builder-turn-context-fold-all")).toBeInTheDocument();
    expect(screen.getByTestId("builder-turn-task-t1")).toHaveTextContent("in progress");
    expect(screen.getByTestId("builder-turn-task-t1")).toHaveTextContent("encode RCA");
    expect(screen.getByTestId("builder-turn-task-t1")).toHaveTextContent("Read the chapter.");
    expect(screen.getByTestId("builder-turn-task-t2")).toHaveTextContent("done");
    expect(screen.getByTestId("builder-turn-task-t2")).not.toHaveTextContent("Read the chapter.");
    expect(screen.getByTestId("builder-retention-checkpoint-0")).toHaveAttribute("title", "0 / 1 in context");
    expect(screen.getByTestId("builder-turn-context")).not.toHaveTextContent("define_diagnosis_node");

    fireEvent.click(screen.getByText("Called define_diagnosis_node"));
    expect(screen.getByText(/stemi/)).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("builder-turn-context-unfold-all"));
    await waitFor(() => {
      expect(screen.getByTestId("builder-turn-context")).toHaveTextContent("Called define_diagnosis_node");
    });
    expect(screen.getByTestId("builder-turn-context").querySelector(".is-out-of-context")).toBeTruthy();

    fireEvent.click(screen.getByTestId("builder-compare-tab"));
    expect(onOpenCompare).toHaveBeenCalledTimes(1);
    expect(screen.queryByTestId("builder-compare-panel")).not.toBeInTheDocument();
    expect(screen.getByTestId("builder-history")).toBeInTheDocument();
  });

  it("shows the provider cost", async () => {
    mocks.fetchBuilderAgents.mockResolvedValue({
      description: "## V9",
      agents: [{ name: "V9", readme: "Four teammates." }],
    });
    mocks.fetchBuilderRuns.mockResolvedValue([]);
    mocks.fetchBuilderRun.mockResolvedValue({
      id: "run_live",
      status: "running",
      progress: { percent: 40, note: "survey" },
      history: { checkpoints: [] },
      cost: {
        points: [{
          prompt_tokens: 800,
          completion_tokens: 40,
          tool_names: ["get_section"],
        }],
        cost_known: true,
        total_usd: 0.2847,
        prompt_tokens: 1000,
        completion_tokens: 40,
        cached_tokens: 600,
        cache_write_tokens: 100,
        by_category: { tools: 0.2, completion: 0.0847 },
        tools: [{ name: "get_section", usd: 0.2, percent: 70.2 }],
        files: [{ file_name: "Book", usd: 0.2, percent: 70.2 }],
      },
      documents: [],
    });

    render(<BuildKbWindow {...layoutProps} liveRunId="run_live" />);
    await waitFor(() => {
      expect(screen.getByTestId("builder-right-costs")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByTestId("builder-right-costs"));
    await waitFor(() => {
      expect(screen.getByTestId("builder-cost")).toHaveTextContent("$0.2847");
    });
    expect(screen.getByTestId("builder-cost")).not.toHaveTextContent("forecast");
    expect(screen.getByTestId("builder-cost")).toHaveTextContent("300 input tokens");
    expect(screen.getByTestId("builder-cost")).toHaveTextContent("600 cached input tokens");
    expect(screen.getByTestId("builder-cost")).toHaveTextContent("40 write tokens");
    expect(screen.getByTestId("builder-cost")).toHaveTextContent("100 cache write tokens");
    expect(screen.getByTestId("builder-cost-pie-categories")).toHaveTextContent("tools");
    const tools = screen.getByTestId("builder-cost-pie-tools");
    const inputs = screen.getByTestId("builder-cost-pie-tool-inputs");
    const outputs = screen.getByTestId("builder-cost-pie-tool-outputs");
    expect(tools).toHaveTextContent("Inputs");
    expect(tools).toHaveTextContent("Outputs");
    expect(tools).toContainElement(inputs);
    expect(tools).toContainElement(outputs);
    expect(inputs.compareDocumentPosition(outputs) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(inputs).toHaveTextContent("get_section");
    expect(inputs).toHaveTextContent("800 (100.0%)");
    expect(outputs).toHaveTextContent("40 (100.0%)");
    expect(screen.getByTestId("builder-cost-pie-documents")).toHaveTextContent("Book");
    fireEvent.mouseMove(screen.getByTestId("builder-cost-pie-categories-slice-tools"));
    expect(screen.getByTestId("builder-cost-pie-categories-tooltip")).toHaveTextContent(
      "tools: $0.2000 (70.2%)",
    );
    fireEvent.mouseMove(screen.getByTestId("builder-cost-pie-tool-inputs-slice-get_section"));
    expect(screen.getByTestId("builder-cost-pie-tool-inputs-tooltip")).toHaveTextContent(
      "get_section: 800 (100.0%)",
    );
  });

  it("shows input and output tokens and no forecast when the provider sent no cost", async () => {
    mocks.fetchBuilderAgents.mockResolvedValue({
      description: "## V9",
      agents: [{ name: "V9", readme: "Four teammates." }],
    });
    mocks.fetchBuilderRuns.mockResolvedValue([]);
    mocks.fetchBuilderRun.mockResolvedValue({
      id: "run_live",
      status: "running",
      progress: { percent: 40, note: "survey" },
      history: { checkpoints: [] },
      cost: {
        points: [],
        cost_known: false,
        total_usd: null,
        prompt_tokens: 3302231,
        completion_tokens: 121659,
        by_category: {},
        tools: [],
        files: [],
      },
      documents: [],
    });

    render(<BuildKbWindow {...layoutProps} liveRunId="run_live" />);
    await waitFor(() => {
      expect(screen.getByTestId("builder-right-costs")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByTestId("builder-right-costs"));
    await waitFor(() => {
      expect(screen.getByTestId("builder-cost")).toHaveTextContent("3,302,231 input tokens");
    });
    expect(screen.getByTestId("builder-cost")).toHaveTextContent("0 cached input tokens");
    expect(screen.getByTestId("builder-cost")).toHaveTextContent("121,659 write tokens");
    expect(screen.getByTestId("builder-cost")).not.toHaveTextContent("cache write tokens");
    expect(screen.queryByText(/forecast/)).not.toBeInTheDocument();
  });

  it("shows a loaded run execution log in Run Progress", async () => {
    mocks.fetchBuilderAgents.mockResolvedValue({
      description: "## V9",
      agents: [{ name: "V9", readme: "Four teammates." }],
    });
    mocks.fetchBuilderRuns.mockResolvedValue([
      { id: "run_past", status: "completed", has_graph: true, graphs: ["run_past/Graph.graphml"], continuable: true },
    ]);
    mocks.fetchBuilderGraphStats.mockResolvedValue({
      loaded: "run_past/Graph.graphml",
      node_count: 12,
      edge_count: 3,
      node_types: { ECG: 10, Diagnosis: 2 },
      edge_relationships: {},
      avg_in_degree: 0,
      avg_out_degree: 0,
      density: 0,
      ecg_builtin: 10,
      ecg_derived: 0,
      diagnoses_with_rules: 1,
      diagnoses_without_rules: 1,
      triggered_qualifiers_missing_trigger: 0,
      disconnected_literature_nodes: 0,
      cited_documents: ["ECG_Emergency_Decision_Making"],
      cited_document_count: 1,
      selected_sources: [
        { name: "ECG_Emergency_Decision_Making", version: "V1" },
        { name: "Second_Book", version: "V2" },
      ],
      progress: { percent: 100, note: "final" },
      history: historyWindow([{ kind: "tool_call", title: "Called get_section", name: "get_section" }]).outline,
      cost: {
        points: [],
        total_usd: 0.2,
        by_category: {},
        tools: [],
        files: [],
      },
    });

    render(<BuildKbWindow {...layoutProps} liveRunId="" />);
    await waitFor(() => {
      expect(screen.getByTestId("builder-load-graph")).toBeInTheDocument();
    });
    mocks.fetchBuilderHistory.mockResolvedValue(
      historyWindow([{ kind: "tool_call", title: "Called get_section", name: "get_section" }]).window,
    );
    fireEvent.click(screen.getByTestId("builder-load-graph"));
    fireEvent.click(screen.getByTestId("graph-browser-file-run_past/Graph.graphml"));
    await waitFor(() => {
      expect(screen.getByTestId("builder-history")).toHaveTextContent("get_section");
    });
    expect(screen.getByTestId("builder-graph-stats")).toHaveTextContent("Nodes");
    const sources = screen.getByTestId("builder-selected-sources");
    expect(sources).toHaveTextContent("ECG_Emergency_Decision_Making (V1)");
    expect(sources).toHaveTextContent("Second_Book (V2)");
    expect(screen.queryByTestId("kb-progress-idle")).not.toBeInTheDocument();
  });

  it("formats unfolded event text with newlines, bold, and italics", async () => {
    mocks.fetchBuilderAgents.mockResolvedValue({
      description: "## V9",
      agents: [{ name: "V9", readme: "Four teammates." }],
    });
    mocks.fetchBuilderRuns.mockResolvedValue([]);
    const formatted = historyWindow([{
      kind: "tool_result",
      title: "define_diagnosis_node finished",
      name: "define_diagnosis_node",
      body: "Created **rca_occlusion**.\nUse *exact* quotes.",
    }]);
    mocks.fetchBuilderHistory.mockResolvedValue(formatted.window);
    mocks.fetchBuilderRun.mockResolvedValue({
      id: "run_live",
      status: "running",
      progress: { percent: 10, note: "" },
      history: formatted.outline,
      cost: {
        points: [],
        total_usd: 0,
        by_category: {},
        tools: [],
        files: [],
      },
      documents: [],
    });

    render(<BuildKbWindow {...layoutProps} liveRunId="run_live" />);
    await waitFor(() => {
      expect(screen.getByText("define_diagnosis_node finished")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByText("define_diagnosis_node finished"));
    const body = screen.getByTestId("builder-event-body");
    expect(body.querySelector("strong")).toHaveTextContent("rca_occlusion");
    expect(body.querySelector("em")).toHaveTextContent("exact");
    expect(body.querySelector("br")).not.toBeNull();
  });

  it("filters run progress history to one tool and clears it", async () => {
    mocks.fetchBuilderAgents.mockResolvedValue({
      description: "## V9",
      agents: [{ name: "V9", readme: "Four teammates." }],
    });
    mocks.fetchBuilderRuns.mockResolvedValue([]);
    const outline = {
      checkpoints: [{
        index: 0,
        name: "Current",
        turn_count: 1,
        tools: { feedback: [0], get_section: [0] },
      }],
    };
    mocks.fetchBuilderGraphStats.mockResolvedValue({
      loaded: "run_live/Graph.graphml",
      history: outline,
      node_count: 10,
      edge_count: 0,
      node_types: { ECG: 10 },
      edge_relationships: {},
      avg_in_degree: 0,
      avg_out_degree: 0,
      density: 0,
      ecg_builtin: 10,
      ecg_derived: 0,
      diagnoses_with_rules: 0,
      diagnoses_without_rules: 0,
      triggered_qualifiers_missing_trigger: 0,
      disconnected_literature_nodes: 0,
      cited_documents: [],
      cited_document_count: 0,
      cost: {
        points: [],
        total_usd: 0,
        by_category: {},
        tools: [],
        files: [],
      },
    });
    mocks.fetchBuilderHistory.mockResolvedValue({
      turns: [{
        turn: 0,
        items: [
          { kind: "thought", title: "Thought", body: "planning the tree" },
          { kind: "tool_call", title: "Called get_section", name: "get_section" },
          { kind: "tool_call", title: "Called feedback", name: "feedback" },
          { kind: "tool_result", title: "feedback returned", name: "feedback", body: "saved" },
        ],
      }],
      checkpoint: 0,
      from_turn: 0,
      to_turn: 100,
    });
    mocks.fetchBuilderRun.mockResolvedValue({
      id: "run_live",
      status: "running",
      progress: { percent: 10, note: "" },
      history: outline,
      cost: {
        points: [],
        total_usd: 0,
        by_category: {},
        tools: [],
        files: [],
      },
      documents: [],
    });

    render(<BuildKbWindow {...layoutProps} liveRunId="run_live" />);
    await waitFor(() => {
      expect(screen.getByText("Called get_section")).toBeInTheDocument();
    });
    expect(screen.queryByTestId("builder-history-tool-filter-clear")).not.toBeInTheDocument();
    fireEvent.change(screen.getByTestId("builder-history-tool-filter"), {
      target: { value: "feedback" },
    });
    expect(screen.getByText("Called feedback")).toBeInTheDocument();
    expect(screen.getByText("feedback returned")).toBeInTheDocument();
    expect(screen.queryByText("Called get_section")).not.toBeInTheDocument();
    expect(screen.queryByText("planning the tree")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("builder-history-tool-filter-clear"));
    expect(screen.getByText("Called get_section")).toBeInTheDocument();
    expect(screen.queryByTestId("builder-history-tool-filter-clear")).not.toBeInTheDocument();
    expect(screen.getByTestId("builder-history-tool-filter")).toHaveValue("");
  });

  it("filters turn context to one tool and greys its offloaded result", async () => {
    mocks.fetchBuilderAgents.mockResolvedValue({
      description: "## V9",
      agents: [{ name: "V9", readme: "Four teammates." }],
    });
    mocks.fetchBuilderRuns.mockResolvedValue([]);
    const outline = {
      checkpoints: [{
        index: 0,
        name: "Current",
        turn_count: 1,
        tools: { feedback: [0], get_section: [0] },
      }],
    };
    mocks.fetchBuilderGraphStats.mockResolvedValue({
      loaded: "run_live/Graph.graphml",
      history: outline,
      node_count: 10,
      edge_count: 0,
      node_types: { ECG: 10 },
      edge_relationships: {},
      avg_in_degree: 0,
      avg_out_degree: 0,
      density: 0,
      ecg_builtin: 10,
      ecg_derived: 0,
      diagnoses_with_rules: 0,
      diagnoses_without_rules: 0,
      triggered_qualifiers_missing_trigger: 0,
      disconnected_literature_nodes: 0,
      cited_documents: [],
      cited_document_count: 0,
      cost: {
        points: [],
        total_usd: 0,
        by_category: {},
        tools: [],
        files: [],
      },
    });
    const history = {
      turns: [{
        turn: 0,
        items: [
          { kind: "thought", title: "Thought", body: "planning the tree" },
          { kind: "tool_call", title: "Called get_section", name: "get_section" },
          { kind: "tool_result", title: "get_section returned", name: "get_section" },
          { kind: "tool_call", title: "Called feedback", name: "feedback" },
        ],
      }],
      checkpoint: 0,
      from_turn: 0,
      to_turn: 100,
    };
    mocks.fetchBuilderHistory.mockResolvedValue(history);
    mocks.fetchBuilderTurnContext.mockResolvedValue({
      checkpoint: 0,
      turn: 0,
      prompt_tokens: 1000,
      context_length: 8000,
      fill: 0.125,
      other_tokens: 0,
      items: [],
      membership: [
        { checkpoint: 0, turn: 0, index: 0, in_context: false },
        { checkpoint: 0, turn: 0, index: 1, in_context: true },
        { checkpoint: 0, turn: 0, index: 2, in_context: false },
        { checkpoint: 0, turn: 0, index: 3, in_context: true },
      ],
      tasks: [],
    });
    mocks.fetchBuilderRun.mockResolvedValue({
      id: "run_live",
      status: "running",
      progress: { percent: 10, note: "" },
      history: outline,
      cost: {
        points: [],
        total_usd: 0,
        by_category: {},
        tools: [],
        files: [],
      },
      documents: [],
    });

    render(<BuildKbWindow {...layoutProps} liveRunId="run_live" />);
    await waitFor(() => {
      expect(screen.getByText("Turn 0")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByText("Turn 0"));
    fireEvent.click(screen.getByTestId("builder-right-context"));
    await waitFor(() => {
      expect(screen.getByTestId("builder-turn-context-tool-filter")).toBeInTheDocument();
    });
    fireEvent.change(screen.getByTestId("builder-turn-context-tool-filter"), {
      target: { value: "get_section" },
    });
    const panel = screen.getByTestId("builder-turn-context");
    await waitFor(() => {
      expect(panel).toHaveTextContent("get_section returned");
    });
    expect(panel).not.toHaveTextContent("Called feedback");
    const leaves = Array.from(panel.querySelectorAll(".kb-builder-event:not(.is-group)"));
    const result = leaves.find((node) => node.textContent?.includes("get_section returned"));
    const called = leaves.find((node) => node.textContent?.includes("Called get_section"));
    expect(called).toBeTruthy();
    expect(called).not.toHaveClass("is-out-of-context");
    expect(result).toHaveClass("is-out-of-context");
    expect(panel.querySelector("[title='1 / 2 in context']")).toBeTruthy();
    expect(screen.getByTestId("builder-history-tool-filter")).toHaveValue("");
    fireEvent.click(screen.getByTestId("builder-turn-context-tool-filter-clear"));
    expect(screen.queryByTestId("builder-turn-context-tool-filter-clear")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("builder-turn-context-unfold-all"));
    await waitFor(() => {
      expect(panel).toHaveTextContent("Called feedback");
    });
  });

  it("opens Select Sources as its own section without the left pane", async () => {
    mocks.fetchBuilderAgents.mockResolvedValue({
      description: "## V9",
      agents: [{ name: "V9", readme: "Four teammates." }],
    });
    mocks.fetchBuilderRuns.mockResolvedValue([]);
    mocks.fetchBuilderGraphStats.mockResolvedValue({
      loaded: "empty",
      node_count: 10,
      edge_count: 0,
      node_types: { ECG: 10 },
      edge_relationships: {},
      avg_in_degree: 0,
      avg_out_degree: 0,
      density: 0,
      ecg_builtin: 10,
      ecg_derived: 0,
      diagnoses_with_rules: 0,
      diagnoses_without_rules: 0,
      triggered_qualifiers_missing_trigger: 0,
      disconnected_literature_nodes: 0,
      cited_documents: [],
      cited_document_count: 0,
    });
    mocks.fetchExtractorSources.mockResolvedValue([
      {
        name: "BookA",
        original: "original.pdf",
        original_kind: "pdf",
        versions: ["V1", "V2"],
        latest_version: "V2",
        has_documents: true,
      },
    ]);

    const { container } = render(<BuildKbWindow {...layoutProps} liveRunId="" selectedSource="BookA" />);
    await waitFor(() => {
      expect(screen.getByTestId("builder-sources-tab")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByTestId("builder-sources-tab"));
    await waitFor(() => {
      expect(screen.getByTestId("builder-source-enable-BookA")).toBeInTheDocument();
    });
    expect(container.querySelector(".kb-builder-left")).not.toBeInTheDocument();
    expect(container.querySelector(".kb-builder-center")).not.toBeInTheDocument();
    expect(screen.queryByTestId("builder-left-split")).not.toBeInTheDocument();
    expect(screen.queryByTestId("builder-right-split")).not.toBeInTheDocument();
    expect(screen.queryByTestId("builder-center-toolbar")).not.toBeInTheDocument();
    expect(screen.getByTestId("builder-source-list-split")).toBeInTheDocument();
    expect(screen.queryByTestId("builder-agent-readme")).not.toBeInTheDocument();
    expect(screen.queryByTestId("builder-cost")).not.toBeInTheDocument();
    expect(screen.getByTestId("builder-source-enable-BookA")).toHaveAttribute("aria-checked", "true");
    fireEvent.click(screen.getByTestId("extractor-fold-BookA"));
    await waitFor(() => {
      expect(screen.getByTestId("extractor-versions-BookA")).toBeInTheDocument();
    });
    expect(screen.queryByTestId("extractor-add-version-BookA")).not.toBeInTheDocument();
    expect(screen.queryByTestId("extractor-version-edit-BookA-V2")).not.toBeInTheDocument();
    expect(screen.queryByTestId("extractor-version-delete-BookA-V2")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("builder-build-tab"));
    expect(container.querySelector(".kb-builder-left")).toBeInTheDocument();
    expect(screen.getByTestId("builder-center-toolbar")).toBeInTheDocument();
    expect(screen.getByTestId("builder-source-coverage")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("builder-right-costs"));
    expect(screen.getByTestId("builder-cost")).toBeInTheDocument();
  });

  it("starts a run with the enabled source versions", async () => {
    mocks.fetchBuilderAgents.mockResolvedValue({
      description: "## V9",
      agents: [{ name: "V9", readme: "Four teammates." }],
    });
    mocks.fetchBuilderRuns.mockResolvedValue([]);
    mocks.fetchBuilderGraphStats.mockResolvedValue({
      loaded: "empty",
      node_count: 10,
      edge_count: 0,
      node_types: { ECG: 10 },
      edge_relationships: {},
      avg_in_degree: 0,
      avg_out_degree: 0,
      density: 0,
      ecg_builtin: 10,
      ecg_derived: 0,
      diagnoses_with_rules: 0,
      diagnoses_without_rules: 0,
      triggered_qualifiers_missing_trigger: 0,
      disconnected_literature_nodes: 0,
      cited_documents: [],
      cited_document_count: 0,
    });
    mocks.startBuilderRun.mockResolvedValue({ id: "run_new", agent: "V9", status: "running" });

    render(
      <BuildKbWindow
        {...layoutProps}
        liveRunId=""
        selectedVersions={{ BookA: "V2" }}
        enabledSources={["BookA"]}
      />,
    );
    await waitFor(() => {
      expect(screen.getByTestId("builder-load-graph")).toBeInTheDocument();
    });
    expect(screen.getByTestId("builder-loaded-graph")).toHaveTextContent("Empty graph");
    fireEvent.click(screen.getByTestId("builder-start"));
    await waitFor(() => {
      expect(mocks.startBuilderRun).toHaveBeenCalledWith({
        agent: "V9",
        graph_path: "empty",
        sources: [{ name: "BookA", version: "V2" }],
      });
    });
  });

  it("sends persisted user instructions and source notes on Start Run", async () => {
    mocks.fetchBuilderAgents.mockResolvedValue({
      description: "## V9",
      agents: [{ name: "V9", readme: "Four teammates." }],
    });
    mocks.fetchBuilderRuns.mockResolvedValue([]);
    mocks.fetchBuilderGraphStats.mockResolvedValue({
      loaded: "empty",
      node_count: 10,
      edge_count: 0,
      node_types: { ECG: 10 },
      edge_relationships: {},
      avg_in_degree: 0,
      avg_out_degree: 0,
      density: 0,
      ecg_builtin: 10,
      ecg_derived: 0,
      diagnoses_with_rules: 0,
      diagnoses_without_rules: 0,
      triggered_qualifiers_missing_trigger: 0,
      disconnected_literature_nodes: 0,
      cited_documents: [],
      cited_document_count: 0,
    });
    mocks.startBuilderRun.mockResolvedValue({ id: "run_notes", agent: "V9", status: "running" });

    render(
      <BuildKbWindow
        {...layoutProps}
        liveRunId=""
        selectedVersions={{ BookA: "V2" }}
        enabledSources={["BookA"]}
        userPrompt="Prefer BookA over inherited nodes."
        sourceNotes={{ BookA: { V2: "later edition" }, BookB: { V1: "   " } }}
      />,
    );
    fireEvent.click(await screen.findByTestId("builder-start"));
    await waitFor(() => {
      expect(mocks.startBuilderRun).toHaveBeenCalledWith({
        agent: "V9",
        graph_path: "empty",
        sources: [{ name: "BookA", version: "V2" }],
        user_prompt: "Prefer BookA over inherited nodes.",
        source_notes: { BookA: { V2: "later edition" } },
      });
    });
  });

  it("disables Start Run when every source is turned off", async () => {
    mocks.fetchBuilderAgents.mockResolvedValue({
      description: "## V9",
      agents: [{ name: "V9", readme: "Four teammates." }],
    });
    mocks.fetchBuilderRuns.mockResolvedValue([]);
    mocks.fetchBuilderGraphStats.mockResolvedValue({
      loaded: "empty",
      node_count: 10,
      edge_count: 0,
      node_types: { ECG: 10 },
      edge_relationships: {},
      avg_in_degree: 0,
      avg_out_degree: 0,
      density: 0,
      ecg_builtin: 10,
      ecg_derived: 0,
      diagnoses_with_rules: 0,
      diagnoses_without_rules: 0,
      triggered_qualifiers_missing_trigger: 0,
      disconnected_literature_nodes: 0,
      cited_documents: [],
      cited_document_count: 0,
    });

    render(<BuildKbWindow {...layoutProps} liveRunId="" enabledSources={[]} />);
    await waitFor(() => {
      expect(screen.getByTestId("builder-load-graph")).toBeInTheDocument();
    });
    expect(screen.getByTestId("builder-start")).toBeDisabled();
    expect(screen.getByTestId("builder-start").parentElement).toHaveAttribute(
      "title",
      "Enable at least one source in Select Sources.",
    );
  });

  const emptyCost = {
    points: [],
    total_usd: 0,
    by_category: {},
    tools: [],
    files: [],
  };

  it("does not advance the run timer when runtime.running is false", async () => {
    vi.useFakeTimers();
    mocks.fetchBuilderAgents.mockResolvedValue({
      description: "## V9",
      agents: [{ name: "V9", readme: "Four teammates." }],
    });
    mocks.fetchBuilderRuns.mockResolvedValue([]);
    mocks.fetchBuilderRun.mockResolvedValue({
      id: "run_stopped",
      status: "stopped",
      progress: { percent: 40, note: "halted" },
      history: { checkpoints: [] },
      cost: emptyCost,
      documents: [],
      runtime: { elapsed_s: 65, running: false },
    });
    mocks.fetchBuilderGraphStats.mockResolvedValue({
      loaded: "run_stopped/Graph.graphml",
      history: { checkpoints: [] },
      node_count: 10,
      edge_count: 0,
      node_types: { ECG: 10 },
      edge_relationships: {},
      avg_in_degree: 0,
      avg_out_degree: 0,
      density: 0,
      ecg_builtin: 10,
      ecg_derived: 0,
      diagnoses_with_rules: 0,
      diagnoses_without_rules: 0,
      triggered_qualifiers_missing_trigger: 0,
      disconnected_literature_nodes: 0,
      cited_documents: [],
      cited_document_count: 0,
      runtime: { elapsed_s: 65, running: false },
    });

    render(<BuildKbWindow {...layoutProps} liveRunId="run_stopped" />);
    await vi.waitFor(() => {
      expect(screen.getByTestId("builder-run-timer")).toHaveTextContent("0:01:05");
    });
    act(() => {
      vi.advanceTimersByTime(10_000);
    });
    expect(screen.getByTestId("builder-run-timer")).toHaveTextContent("0:01:05");
  });

  const statsPayload = (nodeCount: number, loaded = "run_live/Graph.graphml") => ({
    loaded,
    history: { checkpoints: [] as Array<{ index: number; name: string; turn_count: number }> },
    node_count: nodeCount,
    edge_count: 0,
    node_types: { ECG: 10, Diagnosis: Math.max(0, nodeCount - 10) },
    edge_relationships: {},
    avg_in_degree: 0,
    avg_out_degree: 0,
    density: 0,
    ecg_builtin: 10,
    ecg_derived: 0,
    diagnoses_with_rules: 0,
    diagnoses_without_rules: 0,
    triggered_qualifiers_missing_trigger: 0,
    disconnected_literature_nodes: 0,
    cited_documents: [],
    cited_document_count: 0,
  });

  it("keeps Run Progress after a run completes and reloads graph lists", async () => {
    const onGraphsReload = vi.fn();
    mocks.fetchBuilderAgents.mockResolvedValue({
      description: "## V10",
      agents: [{ name: "V10", readme: "Four teammates." }],
    });
    mocks.fetchBuilderRuns
      .mockResolvedValueOnce([])
      .mockResolvedValue([
        {
          id: "run_done",
          status: "completed",
          has_graph: true,
          graphs: ["run_done/Graph.graphml"],
          continuable: true,
        },
      ]);
    const doneHistory = historyWindow([{ kind: "thought", title: "Finished RCA tree", body: "Finished RCA tree" }]);
    mocks.fetchBuilderGraphStats.mockResolvedValue({
      ...statsPayload(20, "run_done/Graph.graphml"),
      history: doneHistory.outline,
    });
    mocks.fetchBuilderHistory.mockResolvedValue(doneHistory.window);
    mocks.fetchBuilderRun.mockResolvedValue({
      id: "run_done",
      status: "completed",
      progress: { percent: 100, note: "final" },
      history: doneHistory.outline,
      cost: emptyCost,
      documents: [],
    });

    render(
      <BuildKbWindow {...layoutProps} liveRunId="run_done" onGraphsReload={onGraphsReload} />,
    );
    await waitFor(() => {
      expect(screen.getByTestId("builder-history")).toHaveTextContent("Finished RCA tree");
    });
    await waitFor(() => {
      expect(screen.getByTestId("builder-loaded-graph")).toHaveTextContent("run_done/Graph.graphml");
    });
    await waitFor(() => {
      expect(onGraphsReload).toHaveBeenCalled();
    });
    expect(mocks.fetchBuilderRuns.mock.calls.length).toBeGreaterThan(1);
    fireEvent.click(screen.getByTestId("builder-load-graph"));
    await waitFor(() => {
      expect(screen.getByTestId("graph-browser-file-run_done/Graph.graphml")).toBeInTheDocument();
    });
  });

  it("reloads graph lists when a checkpoint is recorded", async () => {
    const onGraphsReload = vi.fn();
    mocks.fetchBuilderAgents.mockResolvedValue({
      description: "## V10",
      agents: [{ name: "V10", readme: "Four teammates." }],
    });
    mocks.fetchBuilderRuns
      .mockResolvedValueOnce([])
      .mockResolvedValue([
        {
          id: "run_live",
          status: "running",
          has_graph: true,
          graphs: ["run_live/Graph.graphml", "run_live/checkpoints/0001_dx_rca/Graph.graphml"],
          continuable: false,
        },
      ]);
    mocks.fetchBuilderGraphStats.mockResolvedValue(statsPayload(16));
    mocks.fetchBuilderRun.mockResolvedValue({
      id: "run_live",
      status: "running",
      progress: { percent: 40, note: "dx_rca" },
      history: {
        checkpoints: [
          { index: 0, name: "dx_rca", turn_count: 0 },
          { index: 1, name: "Current", turn_count: 0 },
        ],
      },
      cost: emptyCost,
      documents: [],
    });

    render(
      <BuildKbWindow {...layoutProps} liveRunId="run_live" onGraphsReload={onGraphsReload} />,
    );
    await waitFor(() => {
      expect(onGraphsReload).toHaveBeenCalled();
    });
    expect(mocks.fetchBuilderRuns.mock.calls.length).toBeGreaterThan(1);
  });

  it("refreshes graph statistics while a run is in progress", async () => {
    mocks.fetchBuilderAgents.mockResolvedValue({
      description: "## V10",
      agents: [{ name: "V10", readme: "Four teammates." }],
    });
    mocks.fetchBuilderRuns.mockResolvedValue([]);
    mocks.fetchBuilderGraphStats.mockResolvedValue(statsPayload(10));
    mocks.fetchBuilderRun.mockResolvedValue({
      id: "run_live",
      status: "running",
      progress: { percent: 20, note: "STEMI" },
      history: { checkpoints: [{ index: 0, name: "Current", turn_count: 1 }] },
      cost: emptyCost,
      documents: [],
    });

    render(<BuildKbWindow {...layoutProps} liveRunId="run_live" />);
    await waitFor(() => {
      expect(screen.getByTestId("builder-loaded-graph")).toHaveTextContent("run_live/Graph.graphml");
    });
    await waitFor(() => {
      expect(screen.getByTestId("builder-stat-nodes")).toHaveTextContent("10");
    });
    mocks.fetchBuilderGraphStats.mockResolvedValue(statsPayload(24));
    await waitFor(() => {
      expect(screen.getByTestId("builder-stat-nodes")).toHaveTextContent("24");
    }, { timeout: 3000 });
  });

  it("stops polling after a run ends and clears the live id", async () => {
    vi.useFakeTimers();
    const onLiveRunIdChange = vi.fn();
    mocks.fetchBuilderAgents.mockResolvedValue({
      description: "## V10",
      agents: [{ name: "V10", readme: "Four teammates." }],
    });
    mocks.fetchBuilderRuns.mockResolvedValue([]);
    mocks.fetchBuilderGraphStats.mockResolvedValue(statsPayload(20, "run_done/Graph.graphml"));
    mocks.fetchBuilderRun.mockResolvedValue({
      id: "run_done",
      status: "stopped",
      progress: { percent: 40, note: "checkpoint" },
      history: { checkpoints: [{ index: 0, name: "Current", turn_count: 0 }] },
      cost: emptyCost,
      documents: [],
    });

    render(
      <BuildKbWindow
        {...layoutProps}
        liveRunId="run_done"
        onLiveRunIdChange={onLiveRunIdChange}
      />,
    );
    await act(async () => {
      await Promise.resolve();
    });
    await act(async () => {
      await Promise.resolve();
    });
    expect(onLiveRunIdChange).toHaveBeenCalledWith("");
    const runCalls = mocks.fetchBuilderRun.mock.calls.length;
    const statsCalls = mocks.fetchBuilderGraphStats.mock.calls.length;
    await act(async () => {
      vi.advanceTimersByTime(4000);
      await Promise.resolve();
    });
    expect(mocks.fetchBuilderRun.mock.calls.length).toBe(runCalls);
    expect(mocks.fetchBuilderGraphStats.mock.calls.length).toBe(statsCalls);
  });

  it("does not stack overlapping status polls", async () => {
    vi.useFakeTimers();
    let release: ((value: unknown) => void) | undefined;
    mocks.fetchBuilderAgents.mockResolvedValue({
      description: "## V10",
      agents: [{ name: "V10", readme: "Four teammates." }],
    });
    mocks.fetchBuilderRuns.mockResolvedValue([]);
    mocks.fetchBuilderGraphStats.mockResolvedValue(statsPayload(10, "run_live/Graph.graphml"));
    mocks.fetchBuilderRun.mockImplementation(
      () => new Promise((resolve) => {
        release = resolve;
      }),
    );

    render(<BuildKbWindow {...layoutProps} liveRunId="run_live" />);
    await act(async () => {
      await Promise.resolve();
    });
    expect(mocks.fetchBuilderRun).toHaveBeenCalledTimes(1);
    await act(async () => {
      vi.advanceTimersByTime(4000);
      await Promise.resolve();
    });
    expect(mocks.fetchBuilderRun).toHaveBeenCalledTimes(1);
    await act(async () => {
      release?.({
        id: "run_live",
        status: "running",
        progress: { percent: 10, note: "" },
        history: { checkpoints: [{ index: 0, name: "Current", turn_count: 1 }] },
        cost: emptyCost,
        documents: [],
      });
      await Promise.resolve();
    });
    await act(async () => {
      vi.advanceTimersByTime(800);
      await Promise.resolve();
    });
    expect(mocks.fetchBuilderRun.mock.calls.length).toBeGreaterThan(1);
  });

  it("Close does not stop a live run", async () => {
    const onClose = vi.fn();
    mocks.fetchBuilderAgents.mockResolvedValue({
      description: "## V10",
      agents: [{ name: "V10", readme: "Four teammates." }],
    });
    mocks.fetchBuilderRuns.mockResolvedValue([]);
    mocks.fetchBuilderGraphStats.mockResolvedValue(statsPayload(10, "empty"));
    mocks.fetchBuilderRun.mockResolvedValue({
      id: "run_live",
      status: "running",
      progress: { percent: 10, note: "" },
      history: { checkpoints: [{ index: 0, name: "Current", turn_count: 1 }] },
      cost: emptyCost,
      documents: [],
    });

    render(<BuildKbWindow {...layoutProps} liveRunId="run_live" onClose={onClose} />);
    await waitFor(() => {
      expect(screen.getByTestId("builder-stop-checkpoint")).toBeInTheDocument();
    });
    expect(screen.getByTestId("builder-load-graph")).toBeDisabled();
    fireEvent.click(screen.getByTestId("builder-load-graph"));
    expect(screen.queryByTestId("graph-browser-dialog")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    expect(onClose).toHaveBeenCalled();
    expect(mocks.stopBuilderRun).not.toHaveBeenCalled();
  });

  it("keeps Stop usable when stopBuilderRun fails", async () => {
    mocks.fetchBuilderAgents.mockResolvedValue({
      description: "## V10",
      agents: [{ name: "V10", readme: "Four teammates." }],
    });
    mocks.fetchBuilderRuns.mockResolvedValue([]);
    mocks.fetchBuilderGraphStats.mockResolvedValue(statsPayload(10, "run_live/Graph.graphml"));
    mocks.fetchBuilderRun.mockResolvedValue({
      id: "run_live",
      status: "running",
      progress: { percent: 10, note: "" },
      history: { checkpoints: [{ index: 0, name: "Current", turn_count: 1 }] },
      cost: emptyCost,
      documents: [],
    });
    mocks.stopBuilderRun.mockRejectedValueOnce(new Error("timeout"));

    render(<BuildKbWindow {...layoutProps} liveRunId="run_live" />);
    await waitFor(() => {
      expect(screen.getByTestId("builder-stop-checkpoint")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByTestId("builder-stop-checkpoint"));
    await waitFor(() => {
      expect(screen.getByTestId("builder-stop-error")).toHaveTextContent(
        "Stop request failed, try again",
      );
    });
    expect(screen.getByTestId("builder-stop-checkpoint")).toBeEnabled();
    expect(screen.queryByTestId("builder-stop-immediate")).not.toBeInTheDocument();

    mocks.stopBuilderRun.mockResolvedValueOnce({
      id: "run_live",
      status: "stopping",
      stop_mode: "checkpoint",
    });
    fireEvent.click(screen.getByTestId("builder-stop-checkpoint"));
    await waitFor(() => {
      expect(screen.getByTestId("builder-stop-immediate")).toBeInTheDocument();
    });
    expect(screen.queryByTestId("builder-stop-error")).not.toBeInTheDocument();
    expect(mocks.stopBuilderRun).toHaveBeenCalledTimes(2);
  });

  it("shows the loaded graph history instead of a leftover live run", async () => {
    const liveHistory = historyWindow([
      { kind: "tool_call", title: "Called live_tool", name: "live_tool" },
    ]);
    const pastHistory = historyWindow([
      { kind: "tool_call", title: "Called past_tool", name: "past_tool" },
    ]);
    mocks.fetchBuilderAgents.mockResolvedValue({
      description: "## V10",
      agents: [{ name: "V10", readme: "Four teammates." }],
    });
    mocks.fetchBuilderRuns.mockResolvedValue([
      { id: "run_past", status: "completed", has_graph: true, graphs: ["run_past/Graph.graphml"], continuable: true },
    ]);
    const onLiveRunIdChange = vi.fn();
    mocks.fetchBuilderRun.mockResolvedValue({
      id: "run_live",
      status: "completed",
      progress: { percent: 100, note: "final" },
      history: liveHistory.outline,
      cost: emptyCost,
      documents: [],
    });
    mocks.fetchBuilderHistory.mockImplementation(async (path: string) => (
      String(path).includes("run_past") ? pastHistory.window : liveHistory.window
    ));
    mocks.fetchBuilderGraphStats.mockImplementation(async (path: string) => {
      if (String(path).includes("run_past")) {
        return { ...statsPayload(12, "run_past/Graph.graphml"), history: pastHistory.outline };
      }
      return { ...statsPayload(10, "run_live/Graph.graphml"), history: liveHistory.outline };
    });

    const view = render(
      <BuildKbWindow
        {...layoutProps}
        liveRunId="run_live"
        onLiveRunIdChange={onLiveRunIdChange}
      />,
    );
    await waitFor(() => {
      expect(onLiveRunIdChange).toHaveBeenCalledWith("");
    });
    view.rerender(<BuildKbWindow {...layoutProps} liveRunId="" onLiveRunIdChange={onLiveRunIdChange} />);
    await waitFor(() => {
      expect(screen.getByTestId("builder-load-graph")).toBeEnabled();
    });
    fireEvent.click(screen.getByTestId("builder-load-graph"));
    fireEvent.click(screen.getByTestId("graph-browser-file-run_past/Graph.graphml"));
    await waitFor(() => {
      expect(screen.getByTestId("builder-history")).toHaveTextContent("past_tool");
    });
    expect(screen.getByTestId("builder-history")).not.toHaveTextContent("live_tool");
  });

  it("continues an unfinished run in the same folder", async () => {
    mocks.fetchBuilderAgents.mockResolvedValue({
      description: "## V2",
      agents: [{ name: "V2", readme: "One agent." }],
    });
    mocks.fetchBuilderRuns.mockResolvedValue([
      {
        id: "run_stopped",
        status: "stopped",
        has_graph: true,
        graphs: ["run_stopped/Graph.graphml"],
        resumable: true,
        forkable: true,
      },
    ]);
    mocks.fetchBuilderGraphStats.mockResolvedValue(statsPayload(12, "run_stopped/Graph.graphml"));
    mocks.continueBuilderRun.mockResolvedValue({ id: "run_stopped", agent: "V2", status: "running" });

    render(<BuildKbWindow {...layoutProps} liveRunId="" enabledSources={["BookA"]} selectedVersions={{ BookA: "V2" }} />);
    await waitFor(() => {
      expect(screen.getByTestId("builder-load-graph")).toBeEnabled();
    });
    fireEvent.click(screen.getByTestId("builder-load-graph"));
    fireEvent.click(screen.getByTestId("graph-browser-file-run_stopped/Graph.graphml"));
    await waitFor(() => {
      expect(screen.getByTestId("builder-continue")).toBeEnabled();
    });
    expect(screen.getByTestId("builder-fork")).toBeEnabled();
    expect(screen.getByTestId("builder-start")).toBeDisabled();
    fireEvent.click(screen.getByTestId("builder-continue"));
    await waitFor(() => {
      expect(mocks.continueBuilderRun).toHaveBeenCalledWith("run_stopped", expect.objectContaining({
        agent: "V2",
      }));
    });
  });

  it("forks a completed run then enables Start Run on the new folder", async () => {
    mocks.fetchBuilderAgents.mockResolvedValue({
      description: "## V2",
      agents: [{ name: "V2", readme: "One agent." }],
    });
    mocks.fetchBuilderRuns
      .mockResolvedValueOnce([
        {
          id: "run_done",
          status: "completed",
          has_graph: true,
          graphs: ["run_done/Graph.graphml"],
          resumable: false,
          forkable: true,
        },
      ])
      .mockResolvedValue([
        {
          id: "run_done",
          status: "completed",
          has_graph: true,
          graphs: ["run_done/Graph.graphml"],
          resumable: false,
          forkable: true,
        },
        {
          id: "run_forked",
          status: "forked",
          has_graph: true,
          graphs: ["run_forked/Graph.graphml"],
          resumable: false,
          forkable: true,
        },
      ]);
    mocks.fetchBuilderGraphStats.mockImplementation(async (path: string) => (
      String(path).includes("run_forked")
        ? statsPayload(12, "run_forked/Graph.graphml")
        : statsPayload(12, "run_done/Graph.graphml")
    ));
    mocks.forkBuilderRun.mockResolvedValue({ id: "run_forked", agent: "V2", status: "forked" });
    mocks.startBuilderRun.mockResolvedValue({ id: "run_forked", agent: "V2", status: "running" });

    render(<BuildKbWindow {...layoutProps} liveRunId="" enabledSources={["BookA"]} selectedVersions={{ BookA: "V2" }} />);
    await waitFor(() => {
      expect(screen.getByTestId("builder-load-graph")).toBeEnabled();
    });
    fireEvent.click(screen.getByTestId("builder-load-graph"));
    fireEvent.click(screen.getByTestId("graph-browser-file-run_done/Graph.graphml"));
    await waitFor(() => {
      expect(screen.getByTestId("builder-fork")).toBeEnabled();
    });
    expect(screen.getByTestId("builder-continue")).toBeDisabled();
    expect(screen.getByTestId("builder-start")).toBeDisabled();
    fireEvent.click(screen.getByTestId("builder-fork"));
    await waitFor(() => {
      expect(mocks.forkBuilderRun).toHaveBeenCalled();
      expect(mocks.startBuilderRun).not.toHaveBeenCalled();
    });
    await waitFor(() => {
      expect(screen.getByTestId("builder-loaded-graph")).toHaveTextContent("run_forked/Graph.graphml");
    });
    await waitFor(() => {
      expect(screen.getByTestId("builder-start")).toBeEnabled();
    });
    fireEvent.click(screen.getByTestId("builder-start"));
    await waitFor(() => {
      expect(mocks.startBuilderRun).toHaveBeenCalledWith(expect.objectContaining({
        agent: "V2",
        graph_path: "run_forked/Graph.graphml",
      }));
    });
  });

  it("opens the comparison page from the header", async () => {
    mocks.fetchBuilderAgents.mockResolvedValue({
      description: "## V9",
      agents: [{ name: "V9", readme: "Four teammates." }],
    });
    mocks.fetchBuilderRuns.mockResolvedValue([]);
    mocks.fetchBuilderGraphStats.mockResolvedValue({
      loaded: "empty",
      node_count: 10,
      edge_count: 0,
      node_types: { ECG: 10 },
      edge_relationships: {},
      avg_in_degree: 0,
      avg_out_degree: 0,
      density: 0,
      ecg_builtin: 10,
      ecg_derived: 0,
      diagnoses_with_rules: 0,
      diagnoses_without_rules: 0,
      triggered_qualifiers_missing_trigger: 0,
      disconnected_literature_nodes: 0,
      cited_documents: [],
      cited_document_count: 0,
    });
    const onOpenCompare = vi.fn();
    render(<BuildKbWindow {...layoutProps} liveRunId="" onOpenCompare={onOpenCompare} />);
    await waitFor(() => {
      expect(screen.getByTestId("builder-compare-tab")).toHaveTextContent("Compare Knowledge Bases");
    });
    fireEvent.click(screen.getByTestId("builder-compare-tab"));
    expect(onOpenCompare).toHaveBeenCalledTimes(1);
    expect(screen.queryByTestId("builder-compare-panel")).not.toBeInTheDocument();
    expect(mocks.compareBuilderGraphs).not.toHaveBeenCalled();
  });

  it("shows Source Coverage, Run Costs, Subagents, Turn Context, and Memory & Rules in the right panel", async () => {
    mocks.fetchBuilderAgents.mockResolvedValue({
      description: "## V9",
      agents: [{ name: "V9", readme: "Four teammates." }],
    });
    mocks.fetchBuilderRuns.mockResolvedValue([]);
    mocks.fetchBuilderGraphStats.mockResolvedValue({
      loaded: "empty",
      node_count: 10,
      edge_count: 0,
      node_types: { ECG: 10 },
      edge_relationships: {},
      avg_in_degree: 0,
      avg_out_degree: 0,
      density: 0,
      ecg_builtin: 10,
      ecg_derived: 0,
      diagnoses_with_rules: 0,
      diagnoses_without_rules: 0,
      triggered_qualifiers_missing_trigger: 0,
      disconnected_literature_nodes: 0,
      cited_documents: [],
      cited_document_count: 0,
    });

    render(<BuildKbWindow {...layoutProps} liveRunId="" />);
    await waitFor(() => {
      expect(screen.getByTestId("builder-right-coverage")).toBeInTheDocument();
    });
    const tabs = within(screen.getByTestId("builder-right-toolbar")).getAllByRole("button");
    expect(tabs.map((button) => button.textContent)).toEqual([
      "Source Coverage",
      "Run Costs",
      "Subagents",
      "Turn Context",
      "Memory & Rules",
    ]);
    expect(screen.getByTestId("builder-source-coverage")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("builder-right-costs"));
    expect(screen.getByTestId("builder-cost")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("builder-right-subagents"));
    expect(screen.getByTestId("builder-subagents")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("builder-right-context"));
    expect(screen.getByTestId("builder-turn-context")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("builder-right-memory"));
    expect(screen.getByTestId("builder-run-memory")).toBeInTheDocument();
  });

  it("opens the movable source viewer from the toolbar and from a heatmap cell", async () => {
    mocks.fetchBuilderAgents.mockResolvedValue({
      description: "## V9",
      agents: [{ name: "V9", readme: "Four teammates." }],
    });
    mocks.fetchBuilderRuns.mockResolvedValue([]);
    mocks.fetchBuilderGraphStats.mockResolvedValue({
      loaded: "empty",
      node_count: 0,
      edge_count: 0,
      node_types: {},
      edge_relationships: {},
      avg_in_degree: 0,
      avg_out_degree: 0,
      density: 0,
      ecg_builtin: 0,
      ecg_derived: 0,
      diagnoses_with_rules: 0,
      diagnoses_without_rules: 0,
      triggered_qualifiers_missing_trigger: 0,
      disconnected_literature_nodes: 0,
      cited_documents: [],
      cited_document_count: 0,
    });
    mocks.fetchBuilderHistory.mockResolvedValue({
      turns: [{
        turn: 0,
        items: [{ kind: "tool", title: "ask_sections", name: "ask_sections", body: { section_id: "Book/V1/0" } }],
      }],
      checkpoint: 0,
      from_turn: 0,
      to_turn: 100,
    });
    mocks.fetchBuilderRun.mockResolvedValue({
      id: "run_live",
      status: "running",
      progress: { percent: 10, note: "reading" },
      history: { checkpoints: [{ index: 0, name: "Current", turn_count: 1 }] },
      cost: {
        points: [],
        total_usd: 0,
        by_category: {},
        tools: [],
        files: [],
      },
      documents: [],
      subagents: {
        queue_count: 0,
        workers: [{
          id: "worker-1",
          turn: 1,
          checkpoint_index: 0,
          status: "finished",
          queue_position: null,
          section_id: "Book/V1/0",
          tool_calls: [],
          prompt_tokens: 0,
          completion_tokens: 0,
          usd: null,
        }],
      },
      section_visits: [{
        file_name: "Book",
        version: "V1",
        sections: [{
          index: 0,
          title: "Intro",
          source_id: "Book/V1/0",
          write_count: 0,
          writes: [],
        }],
      }],
    });
    mocks.fetchBuilderBook.mockResolvedValue({
      documents_path: "",
      index_path: "",
      sections: [],
      section_index: [],
      scope: "selection",
      documents: [
        {
          file_name: "Book",
          version: "V1",
          virtual_path: "",
          sections: [
            {
              metadata: {
                index: 0,
                heading_level: 1,
                title: "Intro",
                heading_path: "Intro",
                chunk_type: "section",
                source_id: "Book/V1/0",
                file_name: "Book",
                version: "V1",
              },
              page_content: "Section text for the viewer.",
            },
            {
              metadata: {
                index: 1,
                heading_level: 1,
                title: "Later chapter",
                heading_path: "Later chapter",
                chunk_type: "section",
                source_id: "Book/V1/1",
                file_name: "Book",
                version: "V1",
              },
              page_content: "A selected section the worker never opened.",
            },
          ],
        },
        {
          file_name: "Notes",
          version: "V1",
          virtual_path: "",
          sections: [
            {
              metadata: {
                index: 0,
                heading_level: 1,
                title: "Notes intro",
                heading_path: "Notes intro",
                chunk_type: "section",
                source_id: "Notes/V1/0",
                file_name: "Notes",
                version: "V1",
              },
              page_content: "Selected notes that were not visited.",
            },
          ],
        },
      ],
    });

    render(<BuildKbWindow {...layoutProps} liveRunId="run_live" />);
    await waitFor(() => {
      expect(screen.getByTestId("builder-source-viewer-button")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByTestId("builder-source-viewer-button"));
    await waitFor(() => {
      expect(mocks.fetchBuilderBook).toHaveBeenCalled();
    });
    expect(screen.getByTestId("source-viewer")).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByTestId("source-viewer")).toHaveTextContent("Later chapter");
      expect(screen.getByTestId("source-viewer")).toHaveTextContent("Notes");
    });
    fireEvent.click(within(screen.getByTestId("source-viewer")).getByRole("button", { name: "Close" }));

    fireEvent.click(screen.getByTestId("builder-read-cell-Book/V1/0"));
    await waitFor(() => {
      expect(screen.getByTestId("source-viewer")).toHaveTextContent("Section text for the viewer.");
    });
    expect(screen.getByTestId("source-viewer")).toHaveTextContent("Later chapter");
    expect(within(screen.getByTestId("source-viewer")).getByRole("button", { name: "Maximize" })).toBeInTheDocument();

    fireEvent.click(within(screen.getByTestId("source-viewer")).getByRole("button", { name: "Close" }));
    fireEvent.click(screen.getByTestId("builder-right-subagents"));
    fireEvent.click(screen.getByTestId("builder-section-id-link-Book/V1/0"));
    await waitFor(() => {
      expect(screen.getByTestId("source-viewer")).toHaveTextContent("Section text for the viewer.");
    });
  });

  it("shows an open-flags badge on a run row when the count is above zero", async () => {
    mocks.fetchBuilderAgents.mockResolvedValue({
      description: "## V9",
      agents: [{ name: "V9", readme: "Four teammates." }],
    });
    mocks.fetchBuilderRuns.mockResolvedValue([
      { id: "run_flagged", status: "completed", has_graph: true, graphs: [], open_flags: 2 },
      { id: "run_clear", status: "completed", has_graph: true, graphs: [], open_flags: 0 },
    ]);
    mocks.fetchBuilderGraphStats.mockResolvedValue({
      loaded: "empty",
      node_count: 0,
      edge_count: 0,
      node_types: {},
      edge_relationships: {},
      avg_in_degree: 0,
      avg_out_degree: 0,
      density: 0,
      ecg_builtin: 0,
      ecg_derived: 0,
      diagnoses_with_rules: 0,
      diagnoses_without_rules: 0,
      triggered_qualifiers_missing_trigger: 0,
      disconnected_literature_nodes: 0,
      cited_documents: [],
      cited_document_count: 0,
    });
    render(<BuildKbWindow {...layoutProps} liveRunId="" />);
    await waitFor(() => {
      expect(screen.getByTestId("builder-run-list")).toBeInTheDocument();
    });
    expect(screen.getByTestId("builder-open-flags-run_flagged")).toHaveTextContent("open flags: 2");
    expect(screen.queryByTestId("builder-run-row-run_clear")).not.toBeInTheDocument();
  });
});
