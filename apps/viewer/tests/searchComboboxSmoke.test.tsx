import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("../src/services/api", () => ({
  fetchBookDiff: vi.fn(async () => {
    throw new Error("offline");
  }),
  fetchWikiIndex: vi.fn(async () => []),
  fetchActiveKb: vi.fn(async () => ({ path: "", source: "fallback" })),
  fetchLlmSettings: vi.fn(async () => ({
    provider: "openrouter",
    local_base: "http://127.0.0.1:11434/v1",
    local_api_key: "ollama",
    default_model: "openai/gpt-4",
    models: {},
    favorites: [],
    openrouter_base: "https://openrouter.ai/api/v1",
    openrouter_key_set: true,
    use_cases: [],
  })),
  fetchLlmModels: vi.fn(async () => ({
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
    ],
  })),
  fetchLlmVisionModels: vi.fn(async () => ({
    provider: "openrouter",
    models: [],
    offline: false,
  })),
  saveLlmSettings: vi.fn(async (payload: unknown) => payload),
}));

import { SearchPanel } from "../src/components/SearchPanel";
import { DocxTextEditor } from "../src/components/extractor/DocxTextEditor";
import { LlmSettingsPanel } from "../src/components/home/LlmSettingsPanel";
import { ModelCombobox } from "../src/components/home/ModelCombobox";
import { LiteratureTree } from "../src/components/literature/LiteratureTree";
import { WikiIndexPage } from "../src/components/wiki/WikiIndexPage";
import { WikiSearch } from "../src/components/wiki/WikiSearch";

afterEach(() => {
  cleanup();
});

describe("SearchCombobox migrations", () => {
  it("wiki header search uses the shared combobox", () => {
    render(
      <WikiSearch
        entries={[{ type: "feature", id: "f1", title: "QRS", aliases: [], status: "ready" }]}
        onOpenTarget={vi.fn()}
      />,
    );
    const input = screen.getByTestId("wiki-search-input");
    fireEvent.focus(input);
    expect(input).toHaveAttribute("role", "combobox");
    fireEvent.change(input, { target: { value: "qrs" } });
    expect(screen.getByRole("listbox", { name: "Wiki search results" })).toBeInTheDocument();
  });

  it("wiki index filter uses the shared combobox", () => {
    render(
      <WikiIndexPage
        entries={[{ type: "feature", id: "f1", title: "QRS", aliases: [], status: "ready" }]}
        onOpenTarget={vi.fn()}
      />,
    );
    expect(screen.getByTestId("wiki-index-filter")).toHaveAttribute("role", "combobox");
    expect(screen.getByTestId("wiki-index-fold-tree")).toBeInTheDocument();
  });

  it("graph SearchPanel uses the shared combobox", () => {
    render(
      <SearchPanel
        value="Rule"
        onChange={vi.fn()}
        onClear={vi.fn()}
        status="2 matches"
      />,
    );
    expect(screen.getByLabelText("Search graph nodes")).toHaveAttribute("role", "combobox");
    expect(screen.getByTestId("search-candidate-list")).toHaveAttribute("role", "listbox");
  });

  it("literature search uses the shared combobox", () => {
    render(
      <LiteratureTree
        isOpen
        loading={false}
        error={null}
        sections={[
          {
            metadata: {
              index: 1,
              heading_level: 1,
              title: "Intro",
              heading_path: "Intro",
              chunk_type: "section",
              file_name: "book.md",
              version: "v1",
            },
            page_content: "alpha target omega",
          },
        ]}
        sourceUsageIds={new Set()}
        targetSectionIndex={null}
        focusRequestToken={0}
        searchFocusRequestToken={0}
        maximizeRequestToken={0}
        topInset={0}
        maximizedLeftInset={0}
        maximizedRightInset={0}
        onIndexClick={vi.fn()}
        onClose={vi.fn()}
        searchHotkeyEnabled
      />,
    );
    const input = screen.getByLabelText("Search source");
    expect(input).toHaveAttribute("role", "combobox");
    fireEvent.focus(input);
    fireEvent.change(input, { target: { value: "target" } });
    expect(screen.getByRole("button", { name: /Section use history/ })).toBeInTheDocument();
    expect(screen.getByRole("listbox", { name: "Source search results" })).toBeInTheDocument();
  });

  it("DocxTextEditor find uses the shared combobox", async () => {
    render(
      <DocxTextEditor
        title="Raw"
        packageName="Demo"
        searchAriaLabel="Search raw source"
        editorAriaLabel="Raw source editor"
        testId="raw-editor"
        load={async () => ({ text: "hello target world", version: "1", exists: true })}
        save={async () => undefined}
      />,
    );
    const input = await screen.findByLabelText("Search raw source");
    expect(input).toHaveAttribute("role", "combobox");
    fireEvent.focus(input);
    fireEvent.change(input, { target: { value: "target" } });
    expect(screen.getByRole("listbox", { name: "Search raw source results" })).toBeInTheDocument();
  });

  it("ModelCombobox uses the shared combobox", () => {
    render(
      <ModelCombobox
        label="KB model"
        value="a"
        options={[
          { id: "a", name: "Alpha", favorite: true },
          { id: "b", name: "Beta", favorite: false },
        ]}
        onChange={vi.fn()}
      />,
    );
    const input = screen.getByRole("combobox", { name: "KB model" });
    fireEvent.focus(input);
    expect(screen.getByRole("listbox", { name: "KB model" })).toBeInTheDocument();
    expect(screen.getAllByRole("option")).toHaveLength(2);
  });

  it("LLM catalog uses the shared combobox", async () => {
    render(<LlmSettingsPanel />);
    const input = await screen.findByTestId("llm-model-search");
    expect(input).toHaveAttribute("role", "combobox");
    const catalog = screen.getByRole("listbox", { name: "Model catalog" });
    expect(catalog).toBeInTheDocument();
    expect(within(catalog).getAllByRole("option")).toHaveLength(1);
    expect(within(catalog).getByText("GPT-4")).toBeInTheDocument();
  });
});
