import { useState } from "react";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import axios from "axios";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { patientValuesFromAssignments } from "../src/components/home/DiagnosePatientWindow";
import { HomeScreen, type NavMode } from "../src/components/home/HomeScreen";
import { SelectLlmProviderWindow } from "../src/components/home/SelectLlmProviderWindow";

const mocks = vi.hoisted(() => ({
  fetchLlmSettings: vi.fn(),
  saveLlmSettings: vi.fn(),
  fetchLlmModels: vi.fn(),
}));

vi.mock("../src/services/api", () => ({
  fetchLlmSettings: mocks.fetchLlmSettings,
  saveLlmSettings: mocks.saveLlmSettings,
  fetchLlmModels: mocks.fetchLlmModels,
  fetchWikiIndex: vi.fn(async () => []),
  fetchActiveKb: vi.fn(async () => ({ path: "", source: "fallback" })),
}));

const settingsFixture = {
  provider: "openrouter" as const,
  local_base: "http://127.0.0.1:11434/v1",
  local_api_key: "ollama",
  default_model: "openai/gpt-4",
  models: {
    source_toc: "openai/gpt-4",
    source_extraction: "openai/gpt-4",
    source_prompt_edit: "openai/gpt-4",
    kb_building: "openai/gpt-4",
    diagnosis_reasoning: "openai/gpt-4",
    reasoning_judge: "openai/gpt-4",
    patient_assignment: "openai/gpt-4",
    diagnosis_matching: "openai/gpt-4",
  },
  favorites: [] as string[],
  openrouter_base: "https://openrouter.ai/api/v1",
  openrouter_key_set: true,
  use_cases: [
    { id: "source_toc", label: "Source table of contents", description: "Scans pages for headings." },
    { id: "source_extraction", label: "Source transcription", description: "Copies textbook pages." },
    { id: "kb_building", label: "Build Knowledge Base", description: "Writes the graph." },
    { id: "source_prompt_edit", label: "Extractor prompt editor", description: "Edits extractor skills." },
    { id: "diagnosis_reasoning", label: "Diagnosis Reasoning", description: "Writes a report." },
    { id: "reasoning_judge", label: "Reasoning judge (evaluation)", description: "Scores traces." },
    { id: "patient_assignment", label: "Diagnose Patient", description: "Fills Patient nodes." },
    { id: "diagnosis_matching", label: "Compare diagnoses", description: "Pairs equivalent diagnoses." },
  ],
};

const catalogFixture = {
  provider: "openrouter",
  base_url: "https://openrouter.ai/api/v1",
  models: [
    {
      id: "openai/gpt-4",
      name: "GPT-4",
      description: "A capable chat model.",
      context_length: 128000,
      max_completion_tokens: 4096,
      pricing_prompt_per_million: 2,
      pricing_completion_per_million: 8,
      input_modalities: ["text"],
      output_modalities: ["text"],
      tokenizer: "GPT",
      instruct_type: "chatml",
      reasoning: false,
      owned_by: null,
    },
    {
      id: "meta-llama/llama-3.1-8b-instruct",
      name: "Llama 3.1 8B",
      description: "Smaller local-friendly model.",
      context_length: 8192,
      max_completion_tokens: 2048,
      pricing_prompt_per_million: 0.05,
      pricing_completion_per_million: 0.08,
      input_modalities: ["text"],
      output_modalities: ["text"],
      tokenizer: "Llama",
      instruct_type: null,
      reasoning: false,
      owned_by: null,
    },
  ],
};

const noop = () => {};

function renderHome(
  kbCount: number,
  extras: Partial<{
    canContinue: boolean;
    onContinue: () => void;
    onOpenSelectLlmProvider: () => void;
    onOpenExtractSources: () => void;
    onOpenBuildKb: () => void;
    onOpenManagePatientContext: () => void;
    onOpenSelectKnowledgeBase: () => void;
    onOpenDiagnose: () => void;
    onOpenEvaluate: () => void;
    onOpenCompare: () => void;
    onOpenInspector: () => void;
  }> = {},
) {
  function Harness() {
    const [mode, setMode] = useState<NavMode>("none");
    return (
      <HomeScreen
        open
        mode={mode}
        onModeChange={setMode}
        kbCount={kbCount}
        canContinue={extras.canContinue}
        onContinue={extras.onContinue ?? noop}
        onOpenSelectLlmProvider={extras.onOpenSelectLlmProvider ?? noop}
        onOpenExtractSources={extras.onOpenExtractSources ?? noop}
        onOpenBuildKb={extras.onOpenBuildKb ?? noop}
        onOpenManagePatientContext={extras.onOpenManagePatientContext ?? noop}
        onOpenSelectKnowledgeBase={extras.onOpenSelectKnowledgeBase ?? noop}
        onOpenDiagnose={extras.onOpenDiagnose ?? noop}
        onOpenEvaluate={extras.onOpenEvaluate ?? noop}
        onOpenCompare={extras.onOpenCompare ?? noop}
        onOpenInspector={extras.onOpenInspector ?? noop}
      />
    );
  }
  return render(<Harness />);
}

function openClinician() {
  fireEvent.click(screen.getByTestId("clinician-mode"));
  expect(screen.getByTestId("clinician-mode-panel")).toBeInTheDocument();
}

function openDeveloper() {
  fireEvent.click(screen.getByTestId("developer-mode"));
  expect(screen.getByTestId("developer-mode-panel")).toBeInTheDocument();
}

function renderLlm() {
  return render(<SelectLlmProviderWindow open onClose={noop} />);
}

describe("HomeScreen", () => {
  beforeEach(() => {
    mocks.fetchLlmSettings.mockReset();
    mocks.saveLlmSettings.mockReset();
    mocks.fetchLlmModels.mockReset();
    mocks.fetchLlmSettings.mockResolvedValue(settingsFixture);
    mocks.saveLlmSettings.mockImplementation(async (payload) => ({
      ...settingsFixture,
      ...payload,
    }));
    mocks.fetchLlmModels.mockResolvedValue(catalogFixture);
  });

  afterEach(() => {
    cleanup();
  });

  it("shows Clinician Mode and Developer Mode buttons on Home", () => {
    renderHome(1);
    const buttons = within(screen.getByTestId("home-mode-picker")).getAllByRole("button");
    expect(buttons.map((button) => button.textContent)).toEqual([
      "Clinician Mode",
      "Developer Mode",
    ]);
    expect(screen.getByRole("heading", { name: "Home" })).toBeInTheDocument();
    expect(screen.queryByTestId("diagnose-patient")).not.toBeInTheDocument();
    expect(screen.queryByTestId("select-llm-provider")).not.toBeInTheDocument();
    expect(screen.queryByTestId("continue-diagnosis")).not.toBeInTheDocument();
    expect(screen.queryByTestId("evaluation-mode-toggle")).not.toBeInTheDocument();
  });

  it("does not show a my read first control in clinician mode", () => {
    renderHome(1);
    openClinician();
    expect(screen.queryByTestId("my-read-first-toggle")).not.toBeInTheDocument();
  });

  it("lists Clinician Mode actions with Continue only when a session can resume", () => {
    const onContinue = vi.fn();
    const onOpenDiagnose = vi.fn();
    renderHome(0, { onContinue, onOpenDiagnose });
    openClinician();
    expect(screen.getByRole("heading", { name: "Clinician Mode" })).toBeInTheDocument();
    expect(screen.queryByTestId("continue-diagnosis")).not.toBeInTheDocument();
    const buttons = within(screen.getByTestId("clinician-mode-actions")).getAllByRole("button");
    expect(buttons.map((button) => button.textContent)).toEqual([
      "Diagnose Patient",
      "Manage Patient Context",
    ]);
    const diagnose = screen.getByTestId("diagnose-patient");
    expect(diagnose).toBeDisabled();
    expect(screen.getByTitle("Build a knowledge base first.")).toContainElement(diagnose);
    fireEvent.click(screen.getByTestId("mode-back"));
    expect(screen.getByTestId("home-screen")).toBeInTheDocument();
    expect(screen.queryByTestId("clinician-mode-panel")).not.toBeInTheDocument();
    cleanup();
    renderHome(1, { canContinue: true, onContinue, onOpenDiagnose });
    openClinician();
    expect(within(screen.getByTestId("clinician-mode-actions")).getAllByRole("button").map((button) => button.textContent)).toEqual([
      "Continue Diagnosis",
      "Diagnose Patient",
      "Manage Patient Context",
    ]);
    fireEvent.keyDown(window, { key: "Escape" });
    expect(onContinue).not.toHaveBeenCalled();
    expect(screen.getByTestId("clinician-mode-panel")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("diagnose-patient"));
    expect(onOpenDiagnose).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByTestId("continue-diagnosis"));
    expect(onContinue).toHaveBeenCalledTimes(1);
  });

  it("keeps Select LLM Provider out of clinician mode actions", () => {
    renderHome(1);
    openClinician();
    expect(within(screen.getByTestId("clinician-mode-actions")).queryByTestId("select-llm-provider")).not.toBeInTheDocument();
  });

  it("lists Developer Mode tools from Evaluate down to Select LLM Provider", () => {
    const onOpenSelectLlmProvider = vi.fn();
    const onOpenExtractSources = vi.fn();
    const onOpenBuildKb = vi.fn();
    const onOpenManagePatientContext = vi.fn();
    const onOpenSelectKnowledgeBase = vi.fn();
    const onOpenCompare = vi.fn();
    const onOpenEvaluate = vi.fn();
    const onOpenInspector = vi.fn();
    renderHome(1, {
      canContinue: true,
      onOpenSelectLlmProvider,
      onOpenExtractSources,
      onOpenBuildKb,
      onOpenManagePatientContext,
      onOpenSelectKnowledgeBase,
      onOpenCompare,
      onOpenEvaluate,
      onOpenInspector,
    });
    openDeveloper();
    expect(screen.getByRole("heading", { name: "Developer Mode" })).toBeInTheDocument();
    const buttons = within(screen.getByTestId("developer-mode-actions")).getAllByRole("button");
    expect(buttons.map((button) => button.textContent)).toEqual([
      "Continue Diagnosis",
      "Evaluate",
      "Run Inspector",
      "Diagnose Patient",
      "Manage Patient Context",
      "Select Knowledge Base",
      "Compare Knowledge Bases",
      "Build Knowledge Base",
      "Extract Sources",
      "Select LLM Provider",
    ]);
    fireEvent.click(screen.getByTestId("open-evaluation"));
    fireEvent.click(screen.getByTestId("open-inspector"));
    fireEvent.click(screen.getByTestId("select-llm-provider"));
    fireEvent.click(screen.getByTestId("extract-sources"));
    fireEvent.click(screen.getByTestId("build-kb"));
    fireEvent.click(screen.getByTestId("open-compare"));
    fireEvent.click(screen.getByTestId("select-knowledge-base"));
    fireEvent.click(screen.getByTestId("manage-patient-context"));
    expect(onOpenEvaluate).toHaveBeenCalledTimes(1);
    expect(onOpenInspector).toHaveBeenCalledTimes(1);
    expect(onOpenSelectLlmProvider).toHaveBeenCalledTimes(1);
    expect(onOpenExtractSources).toHaveBeenCalledTimes(1);
    expect(onOpenBuildKb).toHaveBeenCalledTimes(1);
    expect(onOpenCompare).toHaveBeenCalledTimes(1);
    expect(onOpenSelectKnowledgeBase).toHaveBeenCalledTimes(1);
    expect(onOpenManagePatientContext).toHaveBeenCalledTimes(1);
    expect(screen.queryByTestId("home-llm-settings")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("mode-back"));
    expect(screen.getByTestId("home-screen")).toBeInTheDocument();
    expect(screen.queryByTestId("developer-mode-panel")).not.toBeInTheDocument();
  });

  it("lists LLM use cases and catalog properties", async () => {
    renderLlm();
    expect(screen.getByRole("heading", { name: "Select LLM Provider" })).toBeInTheDocument();
    expect(await screen.findByTestId("home-llm-settings")).toBeInTheDocument();
    expect(screen.getByTestId("llm-use-case-source_toc")).toBeInTheDocument();
    expect(screen.getByTestId("llm-use-case-source_extraction")).toBeInTheDocument();
    expect(screen.getByTestId("llm-use-case-source_prompt_edit")).toBeInTheDocument();
    expect(screen.getByTestId("llm-use-case-kb_building")).toBeInTheDocument();
    expect(screen.getByTestId("llm-use-case-diagnosis_reasoning")).toBeInTheDocument();
    expect(screen.getByTestId("llm-use-case-reasoning_judge")).toBeInTheDocument();
    expect(screen.getByTestId("llm-use-case-patient_assignment")).toBeInTheDocument();
    expect(screen.getByTestId("llm-use-case-diagnosis_matching")).toBeInTheDocument();
    expect(screen.getByTestId("llm-use-case-source_toc")).toHaveTextContent("Scans pages for headings.");
    expect(screen.getByTestId("llm-use-case-diagnosis_matching")).toHaveTextContent("Pairs equivalent diagnoses.");
    expect(screen.getByTestId("llm-openrouter-status")).toHaveTextContent("API key is set");
    expect(screen.getByTestId("llm-model-detail")).toHaveTextContent("A capable chat model.");
    expect(screen.getByTestId("llm-model-detail")).toHaveTextContent("128k");
    expect(screen.getByTestId("llm-model-detail")).toHaveTextContent("$2.00/M");
  });

  it("assigns a listed model to one use case and saves", async () => {
    renderLlm();
    await screen.findByTestId("home-llm-settings");
    await screen.findByText("Llama 3.1 8B");
    const kbCard = screen.getByTestId("llm-use-case-kb_building");
    fireEvent.click(within(kbCard).getByRole("combobox"));
    fireEvent.click(within(kbCard).getByRole("option", { name: /Llama 3.1 8B/ }));
    await waitFor(() => {
      expect(mocks.saveLlmSettings).toHaveBeenCalled();
    });
    const payload = mocks.saveLlmSettings.mock.calls[0][0];
    expect(payload.models.kb_building).toBe("meta-llama/llama-3.1-8b-instruct");
    expect(payload.models.source_extraction).toBe("openai/gpt-4");
  });

  it("shows local connection fields when Local GPU is selected", async () => {
    renderLlm();
    await screen.findByTestId("home-llm-settings");
    fireEvent.click(screen.getByTestId("llm-provider-local"));
    expect(screen.getByTestId("llm-local-base")).toHaveValue("http://127.0.0.1:11434/v1");
    expect(screen.getByTestId("llm-local-key")).toHaveValue("ollama");
    expect(screen.getByTestId("llm-fetch-models")).toBeInTheDocument();
    await waitFor(() => {
      expect(mocks.fetchLlmModels).toHaveBeenCalledWith(
        expect.objectContaining({ provider: "local" }),
      );
    });
  });

  it("explains how to start a local server when the catalog is refused", async () => {
    renderLlm();
    await screen.findByTestId("home-llm-settings");
    mocks.fetchLlmModels.mockRejectedValue(
      new axios.AxiosError(
        "Request failed with status code 502",
        "ERR_BAD_RESPONSE",
        undefined,
        undefined,
        {
          status: 502,
          statusText: "Bad Gateway",
          headers: {},
          config: { headers: new axios.AxiosHeaders() },
          data: {
            detail: {
              code: "llm_catalog_unreachable",
              title: "Local GPU is not connected",
              message: "Nothing is listening at http://127.0.0.1:11434/v1. Start the local LLM server, then fetch the catalog again.",
              steps: [
                "Install Ollama from https://ollama.com if it is not installed.",
                "Start it with ollama serve (the tray app also starts the server).",
                "Download a chat model, for example ollama pull llama3.2.",
                "Keep Base URL at http://127.0.0.1:11434/v1, then click Fetch models.",
              ],
            },
          },
        },
      ),
    );
    fireEvent.click(screen.getByTestId("llm-provider-local"));
    const notice = await screen.findByTestId("llm-catalog-error");
    expect(notice).toHaveTextContent("Local GPU is not connected");
    expect(notice).toHaveTextContent("Nothing is listening at http://127.0.0.1:11434/v1");
    expect(notice).toHaveTextContent("ollama serve");
    expect(notice).not.toHaveTextContent("WinError");
    expect(notice).not.toHaveTextContent("502");
  });

  it("stars a catalog model so it leads the use-case picker", async () => {
    renderLlm();
    await screen.findByTestId("home-llm-settings");
    fireEvent.click(await screen.findByLabelText("Add Llama 3.1 8B to favorites"));
    for (const id of ["kb_building", "diagnosis_matching", "source_toc"]) {
      const card = screen.getByTestId(`llm-use-case-${id}`);
      fireEvent.click(within(card).getByRole("combobox"));
      const options = within(card).getAllByRole("option");
      expect(options[0]).toHaveTextContent("Llama 3.1 8B");
      expect(options[1]).toHaveTextContent("GPT-4");
      fireEvent.keyDown(window, { key: "Escape" });
    }
    await waitFor(() => {
      expect(mocks.saveLlmSettings).toHaveBeenCalled();
    });
    expect(mocks.saveLlmSettings.mock.calls[0][0].favorites).toEqual([
      "meta-llama/llama-3.1-8b-instruct",
    ]);
  });

  it("lists favorite models above the rest, still sorted, filtered, and starrable", async () => {
    const alpha = {
      ...catalogFixture.models[1],
      id: "a/alpha",
      name: "Alpha",
      description: "A small favorite.",
      context_length: 1000,
      pricing_prompt_per_million: 1,
    };
    mocks.fetchLlmModels.mockResolvedValue({
      ...catalogFixture,
      models: [catalogFixture.models[0], alpha, catalogFixture.models[1]],
    });
    mocks.fetchLlmSettings.mockResolvedValue({
      ...settingsFixture,
      favorites: ["meta-llama/llama-3.1-8b-instruct", "a/alpha"],
    });
    renderLlm();
    const list = await screen.findByTestId("llm-model-list");
    const names = () => [...list.querySelectorAll(".home-model-name")].map((node) => node.textContent);
    expect(names()).toEqual(["Alpha", "Llama 3.1 8B", "GPT-4"]);
    expect(within(list).getAllByRole("option")).toHaveLength(3);
    expect(screen.getByTestId("llm-favorites-divider")).toBeInTheDocument();

    fireEvent.change(screen.getByTestId("llm-model-sort"), { target: { value: "context" } });
    expect(names()).toEqual(["Llama 3.1 8B", "Alpha", "GPT-4"]);

    fireEvent.click(within(list).getByText("Llama 3.1 8B"));
    expect(screen.getByTestId("llm-model-detail")).toHaveTextContent("Llama 3.1 8B");

    fireEvent.change(screen.getByTestId("llm-model-search"), { target: { value: "llama" } });
    expect(names()).toEqual(["Llama 3.1 8B"]);
    expect(screen.queryByTestId("llm-favorites-divider")).not.toBeInTheDocument();

    fireEvent.change(screen.getByTestId("llm-model-search"), { target: { value: "gpt" } });
    expect(names()).toEqual(["GPT-4"]);
    expect(screen.queryByTestId("llm-favorites-divider")).not.toBeInTheDocument();

    fireEvent.change(screen.getByTestId("llm-model-search"), { target: { value: "" } });
    fireEvent.change(screen.getByTestId("llm-model-sort"), { target: { value: "name" } });
    fireEvent.click(screen.getByLabelText("Remove Llama 3.1 8B from favorites"));
    await waitFor(() => {
      expect(mocks.saveLlmSettings.mock.calls.at(-1)?.[0].favorites).toEqual(["a/alpha"]);
    });
    expect(names()).toEqual(["Alpha", "GPT-4", "Llama 3.1 8B"]);
  });

  it("filters the use-case picker with a search box", async () => {
    renderLlm();
    await screen.findByTestId("home-llm-settings");
    await screen.findByText("Llama 3.1 8B");
    const kbCard = screen.getByTestId("llm-use-case-kb_building");
    fireEvent.click(within(kbCard).getByRole("combobox"));
    fireEvent.change(within(kbCard).getByRole("combobox"), {
      target: { value: "llama" },
    });
    const options = within(kbCard).getAllByRole("option");
    expect(options).toHaveLength(1);
    fireEvent.click(options[0]);
    await waitFor(() => {
      expect(mocks.saveLlmSettings).toHaveBeenCalled();
    });
    expect(mocks.saveLlmSettings.mock.calls[0][0].models.kb_building).toBe(
      "meta-llama/llama-3.1-8b-instruct",
    );
  });
});

describe("patientValuesFromAssignments", () => {
  it("keeps false and drops empty values", () => {
    expect(patientValuesFromAssignments([
      {
        node_name: "chest_pain",
        label: "Chest pain",
        datatype: "bool",
        subject_key: "chest_pain",
        description: "",
        value: false,
        quotes: [],
      },
      {
        node_name: "age",
        label: "Age",
        datatype: "number",
        subject_key: "age",
        description: "",
        value: null,
        quotes: [],
      },
      {
        node_name: "sex",
        label: "Sex",
        datatype: "string",
        subject_key: "sex",
        description: "",
        value: "male",
        quotes: ["male"],
      },
    ])).toEqual({ chest_pain: false, sex: "male" });
  });
});
