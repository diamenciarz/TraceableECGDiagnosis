import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { SelectLlmProviderWindow } from "../src/components/home/SelectLlmProviderWindow";
import { visionChoices } from "../src/components/home/SourceVisionUseCase";

const mocks = vi.hoisted(() => ({
  fetchLlmSettings: vi.fn(),
  saveLlmSettings: vi.fn(),
  fetchLlmModels: vi.fn(),
  fetchLlmVisionModels: vi.fn(),
}));

vi.mock("../src/services/api", () => ({
  fetchLlmSettings: mocks.fetchLlmSettings,
  saveLlmSettings: mocks.saveLlmSettings,
  fetchLlmModels: mocks.fetchLlmModels,
  fetchLlmVisionModels: mocks.fetchLlmVisionModels,
  fetchWikiIndex: vi.fn(async () => []),
  fetchActiveKb: vi.fn(async () => ({ path: "", source: "fallback" })),
}));

function model(id: string, name: string, prompt: number, image: number | null, modalities: string[]) {
  return {
    id,
    name,
    description: "",
    context_length: 1000000,
    max_completion_tokens: 8192,
    pricing_prompt_per_million: prompt,
    pricing_completion_per_million: prompt * 4,
    pricing_image_per_image: image,
    input_modalities: modalities,
    output_modalities: ["text"],
    tokenizer: null,
    instruct_type: null,
    reasoning: false,
    owned_by: null,
  };
}

const gemini = model("google/gemini-2.5-flash", "Gemini 2.5 Flash", 0.3, 3e-7, ["text", "image"]);
const textOnly = model("openai/gpt-4", "GPT-4", 2, null, ["text"]);

const settings = (saved: string) => ({
  provider: "openrouter" as const,
  local_base: "http://127.0.0.1:11434/v1",
  local_api_key: "ollama",
  default_model: "openai/gpt-4",
  models: { source_extraction: "openai/gpt-4", source_vision: saved },
  favorites: [] as string[],
  openrouter_base: "https://openrouter.ai/api/v1",
  openrouter_key_set: true,
  use_cases: [
    { id: "source_extraction", label: "Extract Sources", description: "Reads pages." },
    { id: "source_vision", label: "Source vision (figures/tables)", description: "Reads page images." },
  ],
});

function visionCatalog(overrides: Record<string, unknown> = {}) {
  return {
    models: [gemini],
    fetched_at: 1,
    cached: false,
    stale: false,
    offline: false,
    error: null,
    current: { saved: "", effective: "openai/gpt-4", default_model: "openai/gpt-4" },
    ttl_seconds: 3600,
    ...overrides,
  };
}

describe("Source vision use case", () => {
  beforeEach(() => {
    for (const fn of Object.values(mocks)) {
      fn.mockReset();
    }
    mocks.fetchLlmModels.mockResolvedValue({ provider: "openrouter", base_url: "", models: [textOnly, gemini] });
    mocks.saveLlmSettings.mockImplementation(async (payload) => ({ ...settings(""), ...payload }));
  });
  afterEach(() => cleanup());

  it("lists only vision models with prices plus a default entry, and saves the choice", async () => {
    mocks.fetchLlmSettings.mockResolvedValue(settings(""));
    mocks.fetchLlmVisionModels.mockResolvedValue(visionCatalog());
    render(<SelectLlmProviderWindow open onClose={() => {}} />);
    const card = await screen.findByTestId("llm-use-case-source_vision");
    expect(within(card).getByText("Source vision (figures/tables)")).toBeInTheDocument();
    await waitFor(() => expect(within(card).getByTestId("llm-vision-status")).toHaveTextContent("1 OpenRouter models accept images"));
    expect(within(card).getByRole("combobox")).toHaveValue("Default model (openai/gpt-4)");
    fireEvent.click(within(card).getByRole("combobox"));
    const options = within(card).getAllByRole("option");
    expect(options).toHaveLength(2);
    expect(options[1]).toHaveTextContent("google/gemini-2.5-flash");
    expect(options[1]).toHaveTextContent("in $0.30/M");
    expect(options[1]).toHaveTextContent("image $3.0e-7/image");
    expect(within(card).queryByText("GPT-4")).not.toBeInTheDocument();
    fireEvent.click(options[1]);
    await waitFor(() => expect(mocks.saveLlmSettings).toHaveBeenCalled());
    const payload = mocks.saveLlmSettings.mock.calls[0][0];
    expect(payload.models.source_vision).toBe("google/gemini-2.5-flash");
    expect(payload.models.source_extraction).toBe("openai/gpt-4");
    expect(payload.default_model).toBe("openai/gpt-4");
  });

  it("falls back to a text field with the saved id when OpenRouter is offline", async () => {
    mocks.fetchLlmSettings.mockResolvedValue(settings("google/gemini-2.5-flash"));
    mocks.fetchLlmVisionModels.mockResolvedValue(
      visionCatalog({ models: [], offline: true, error: { title: "Could not reach OpenRouter" } }),
    );
    render(<SelectLlmProviderWindow open onClose={() => {}} />);
    const input = await screen.findByTestId("llm-vision-model-input");
    expect(input).toHaveValue("google/gemini-2.5-flash");
    expect(screen.getByTestId("llm-vision-status")).toHaveTextContent("unreachable");
    fireEvent.change(input, { target: { value: "" } });
    fireEvent.blur(input);
    await waitFor(() => expect(mocks.saveLlmSettings).toHaveBeenCalled());
    expect(mocks.saveLlmSettings.mock.calls[0][0].models.source_vision).toBe("");
  });

  it("falls back to the text field when the vision endpoint itself fails", async () => {
    mocks.fetchLlmSettings.mockResolvedValue(settings("x/vision"));
    mocks.fetchLlmVisionModels.mockRejectedValue(new Error("Network Error"));
    render(<SelectLlmProviderWindow open onClose={() => {}} />);
    expect(await screen.findByTestId("llm-vision-model-input")).toHaveValue("x/vision");
  });

  it("keeps a saved id that is no longer listed", () => {
    const choices = visionChoices([gemini], [], "old/model", "");
    expect(choices.map((item) => item.id)).toEqual(["", "old/model", "google/gemini-2.5-flash"]);
    expect(choices[1].meta).toBe("not in the vision list");
  });

  it("orders local vision models before models with unknown image support", () => {
    const vision = {
      ...model("llava", "LLaVA", 0, null, ["text"]),
      pricing_prompt_per_million: null,
      pricing_completion_per_million: null,
      pricing_image_per_image: null,
      image_support: "yes" as const,
    };
    const unknown = {
      ...model("llama-cpp", "Llama.cpp", 0, null, ["text"]),
      image_support: "unknown" as const,
    };
    const choices = visionChoices([unknown, vision], ["llama-cpp"], "old/id", "llama3.2");
    expect(choices.map((item) => item.id)).toEqual(["", "old/id", "llava", "llama-cpp"]);
    expect(choices[0].name).toBe("Default model (llama3.2)");
    expect(choices[2].meta).toBe("accepts images");
    expect(choices[3].meta).toBe("image support unknown");
    expect(choices[3].favorite).toBe(true);
  });

  it("lists local models in a dropdown with vision first and the default option", async () => {
    mocks.fetchLlmSettings.mockResolvedValue({ ...settings(""), provider: "local" });
    const llava = {
      ...model("llava", "LLaVA", 0, null, ["image"]),
      pricing_prompt_per_million: null,
      pricing_completion_per_million: null,
      pricing_image_per_image: null,
      image_support: "yes" as const,
    };
    const llama = {
      ...model("llama-cpp", "Llama.cpp", 0, null, ["text"]),
      image_support: "unknown" as const,
    };
    mocks.fetchLlmVisionModels.mockResolvedValue(visionCatalog({ models: [llama, llava], provider: "local" }));
    render(<SelectLlmProviderWindow open onClose={() => {}} />);
    const card = await screen.findByTestId("llm-use-case-source_vision");
    await waitFor(() => expect(within(card).getByTestId("llm-vision-status")).toHaveTextContent("1 local model accepts images"));
    expect(within(card).getByTestId("llm-vision-status")).toHaveTextContent("1 more has unknown image support");
    expect(within(card).getByRole("combobox")).toHaveValue("Default model (openai/gpt-4)");
    fireEvent.click(within(card).getByRole("combobox"));
    const options = within(card).getAllByRole("option");
    expect(options).toHaveLength(3);
    expect(options[0]).toHaveTextContent("Default model (openai/gpt-4)");
    expect(options[1]).toHaveTextContent("llava");
    expect(options[1]).toHaveTextContent("accepts images");
    expect(options[2]).toHaveTextContent("llama-cpp");
    expect(options[2]).toHaveTextContent("image support unknown");
    expect(within(card).getByTestId("llm-vision-unknown-note")).toBeInTheDocument();
    fireEvent.click(options[1]);
    await waitFor(() => expect(mocks.saveLlmSettings).toHaveBeenCalled());
    expect(mocks.saveLlmSettings.mock.calls[0][0].models.source_vision).toBe("llava");
    expect(mocks.saveLlmSettings.mock.calls[0][0].default_model).toBe("openai/gpt-4");
  });

  it("uses a text field when the local server is unreachable and shows the catalog error", async () => {
    mocks.fetchLlmSettings.mockResolvedValue({ ...settings("llava"), provider: "local" });
    mocks.fetchLlmVisionModels.mockResolvedValue(visionCatalog({
      models: [],
      offline: true,
      provider: "local",
      error: {
        title: "Local GPU is not connected",
        message: "Nothing is listening at http://127.0.0.1:11434/v1.",
        steps: ["Start it with ollama serve (the tray app also starts the server)."],
      },
    }));
    render(<SelectLlmProviderWindow open onClose={() => {}} />);
    const input = await screen.findByTestId("llm-vision-model-input");
    expect(input).toHaveValue("llava");
    expect(screen.getByTestId("llm-vision-status")).toHaveTextContent("unavailable");
    const error = screen.getByTestId("llm-vision-error");
    expect(error).toHaveTextContent("Local GPU is not connected");
    expect(error).toHaveTextContent("Nothing is listening at http://127.0.0.1:11434/v1.");
    expect(error).toHaveTextContent("ollama serve");
    fireEvent.change(input, { target: { value: "custom-vlm" } });
    fireEvent.blur(input);
    await waitFor(() => expect(mocks.saveLlmSettings).toHaveBeenCalled());
    expect(mocks.saveLlmSettings.mock.calls[0][0].models.source_vision).toBe("custom-vlm");
  });

  it("uses a text field when the local server returns no models", async () => {
    mocks.fetchLlmSettings.mockResolvedValue({ ...settings(""), provider: "local" });
    mocks.fetchLlmVisionModels.mockResolvedValue(visionCatalog({ models: [], provider: "local" }));
    render(<SelectLlmProviderWindow open onClose={() => {}} />);
    expect(await screen.findByTestId("llm-vision-model-input")).toHaveValue("");
    expect(screen.getByTestId("llm-vision-status")).toHaveTextContent("returned no models");
    expect(screen.queryByTestId("llm-vision-error")).not.toBeInTheDocument();
  });
});
