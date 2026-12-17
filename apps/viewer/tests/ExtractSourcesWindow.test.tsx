import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  createExtractorVersion,
  deleteExtractorVersion,
  fetchExtractorDocuments,
  fetchExtractorRaw,
  fetchExtractorRawJob,
  fetchExtractorRun,
  fetchExtractorSourceDocx,
  fetchExtractorVersionCost,
  startExtractorRawRegenerate,
  editExtractorPrompt,
  rebuildExtractorDocuments,
  renameExtractorVersion,
  resetExtractorPrompt,
  startExtractorRun,
  stopExtractorRun,
} from "../src/services/api";
import type { ExtractorPrompt } from "../src/services/api";
import { ExtractSourcesWindow } from "../src/components/extractor/ExtractSourcesWindow";

const { demoSource } = vi.hoisted(() => ({
  demoSource: {
    name: "Demo",
    original: "original.pdf",
    original_kind: "pdf",
    versions: ["V1", "V2"],
    latest_version: "V2",
    has_documents: true,
  },
}));

vi.mock("../src/services/api", () => ({
  fetchExtractorSources: vi.fn(async () => [
    {
      name: "Demo",
      original: "original.pdf",
      original_kind: "pdf",
      versions: ["V1", "V2"],
      latest_version: "V2",
      has_documents: true,
    },
    {
      name: "Other",
      original: "original.pdf",
      original_kind: "pdf",
      versions: ["V1"],
      latest_version: "V1",
      has_documents: true,
    },
  ]),
  fetchBook: vi.fn(async () => ({ sections: [], documents: [] })),
  fetchExtractorDocuments: vi.fn(async () => ({ documents: [] })),
  extractorFileUrl: () => "about:blank",
  uploadExtractorSource: vi.fn(),
  startExtractorRun: vi.fn(async () => ({ id: "abc", version: "V2", status: "running" })),
  fetchExtractorRaw: vi.fn(async (_name: string, version?: string) => ({
    text: `===== PAGE 1 =====\nHello ${version || ""}`,
    version: version || "V2",
    exists: true,
  })),
  saveExtractorRaw: vi.fn(async () => undefined),
  startExtractorRawRegenerate: vi.fn(async () => ({ id: "job1", status: "running", version: "V1" })),
  fetchExtractorRawJob: vi.fn(async () => ({
    id: "job1",
    status: "completed",
    version: "V1",
    text: "===== PAGE 1 =====\nHello",
    exists: true,
  })),
  cancelExtractorRawRegenerate: vi.fn(async () => ({ id: "job1", status: "cancelled", version: "V1" })),
  fetchExtractorSourceDocx: vi.fn(async (_name: string, version?: string) => ({
    text: `# Title ${version || ""}`,
    version: version || "V2",
    exists: true,
  })),
  fetchExtractorPrompt: vi.fn(async () => ({
    filename: "prompts/transcribe.md",
    path: "prompts/transcribe.md",
    files: ["README.md", "prompts/transcribe.md", "skills/skip.md"],
    tree: [
      { path: "README.md", title: "README", group: "readme" },
      { path: "prompts/transcribe.md", title: "transcribe", group: "prompts" },
      { path: "skills/skip.md", title: "skip", group: "skills" },
    ],
    text: "# Literature formatting\n\nUse PAGE markers.",
    exists: true,
    version: "V2",
  })),
  saveExtractorPrompt: vi.fn(async () => ({
    filename: "prompts/transcribe.md",
    path: "prompts/transcribe.md",
    files: ["README.md", "prompts/transcribe.md", "skills/skip.md"],
    tree: [
      { path: "README.md", title: "README", group: "readme" },
      { path: "prompts/transcribe.md", title: "transcribe", group: "prompts" },
      { path: "skills/skip.md", title: "skip", group: "skills" },
    ],
    text: "# Literature formatting\n\nUse PAGE markers.",
    exists: true,
    version: "V2",
  })),
  resetExtractorPrompt: vi.fn(async () => ({
    filename: "prompts/transcribe.md",
    path: "prompts/transcribe.md",
    files: ["README.md", "prompts/transcribe.md", "skills/skip.md"],
    tree: [
      { path: "README.md", title: "README", group: "readme" },
      { path: "prompts/transcribe.md", title: "transcribe", group: "prompts" },
      { path: "skills/skip.md", title: "skip", group: "skills" },
    ],
    text: "# Default prompt",
    exists: true,
    version: "V2",
  })),
  editExtractorPrompt: vi.fn(async () => ({
    filename: "prompts/transcribe.md",
    path: "prompts/transcribe.md",
    files: ["README.md", "prompts/transcribe.md", "skills/skip.md"],
    tree: [
      { path: "README.md", title: "README", group: "readme" },
      { path: "prompts/transcribe.md", title: "transcribe", group: "prompts" },
      { path: "skills/skip.md", title: "skip", group: "skills" },
    ],
    text: "# Updated prompt",
    exists: true,
    version: "V2",
  })),
  stopExtractorRun: vi.fn(async () => ({ id: "abc", status: "cancelling" })),
  saveExtractorSourceDocx: vi.fn(async () => undefined),
  rebuildExtractorDocuments: vi.fn(async () => ({ version: "V1", n_documents: 1 })),
  fetchExtractorRun: vi.fn(async () => ({
    id: "abc",
    package: "Demo",
    version: "V2",
    status: "running",
    progress: {},
    cost: { points: [], cost_known: false, total_usd: null, prompt_tokens: 0, completion_tokens: 0 },
  })),
  fetchExtractorVersionCost: vi.fn(async () => ({
    points: [],
    cost_known: false,
    total_usd: null,
    prompt_tokens: 0,
    completion_tokens: 0,
  })),
  fetchExtractorVersionUsage: vi.fn(async (_name: string, version: string) => {
    if (version === "V1") {
      return {
        used: true,
        graphs: [{ run_id: "run_1", agent_name: "V9", graph_path: "D:/runs/run_1/Graph.graphml" }],
        message: "Demo/V1 is used by run_1 (V9).",
      };
    }
    return { used: false, graphs: [], message: null };
  }),
  renameExtractorVersion: vi.fn(async (_name: string, _version: string, label: string) => ({
    ...demoSource,
    versions: ["V1", `V2_${label}`],
    latest_version: `V2_${label}`,
    version: `V2_${label}`,
  })),
  deleteExtractorVersion: vi.fn(async () => ({
    ...demoSource,
    versions: ["V1"],
    latest_version: "V1",
  })),
  createExtractorVersion: vi.fn(async (
    _name: string,
    mode: "empty" | "copy",
    _copyFrom?: string,
    destName?: string,
  ) => ({
    ...demoSource,
    versions: ["V1", "V2", mode === "copy" ? (destName || "V3") : "V3"],
    latest_version: mode === "copy" ? (destName || "V3") : "V3",
    created_version: mode === "copy" ? (destName || "V3") : "V3",
  })),
  fetchWikiIndex: vi.fn(async () => []),
  fetchActiveKb: vi.fn(async () => ({ path: "", source: "fallback" })),
}));

async function expandSourceVersions(name: string) {
  const fold = await screen.findByTestId(`extractor-fold-${name}`);
  if (fold.getAttribute("aria-expanded") !== "true") {
    fireEvent.click(fold);
  }
  expect(await screen.findByTestId(`extractor-versions-${name}`)).toBeInTheDocument();
}

describe("ExtractSourcesWindow", () => {
  afterEach(() => {
    cleanup();
    vi.clearAllMocks();
  });

  it("opens overlay with source list, chat, and start button", async () => {
    render(
      <ExtractSourcesWindow
        open
        leftRatio={0.2}
        pdfRatio={0.34}
        rawRatio={0.5}
        promptRatio={0.5}
        chatRatio={0.3}
        onLayoutChange={() => undefined}
        onLayoutCommit={() => undefined}
        onClose={() => undefined}
      />,
    );
    expect(await screen.findByTestId("source-extractor")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Extract Sources" })).toBeInTheDocument();
    expect(screen.getByTestId("extractor-start")).toBeInTheDocument();
    expect(await screen.findByTestId("raw-source-pane")).toBeInTheDocument();
    expect(screen.getByLabelText("Regenerate raw source from PDF")).toBeInTheDocument();
    expect(screen.getByTestId("docs-mode-toggle")).toHaveAttribute("aria-checked", "false");
    fireEvent.click(screen.getByTestId("docs-mode-toggle"));
    expect(await screen.findByTestId("source-docx-editor")).toBeInTheDocument();
    expect(screen.getByTestId("docs-mode-toggle")).toHaveAttribute("aria-checked", "true");
    expect(await screen.findByTestId("agent-prompt-pane")).toBeInTheDocument();
    expect(screen.getByTestId("agent-prompt-markdown")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("agent-prompt-mode-toggle"));
    expect(await screen.findByTestId("agent-prompt-editor")).toBeInTheDocument();
    expect(screen.getByTestId("extractor-toc")).toHaveTextContent("Table of Contents");
    fireEvent.click(screen.getByTestId("extractor-start"));
    await waitFor(() => {
      expect(startExtractorRun).toHaveBeenCalledWith("Demo", "V2", "extract");
      expect(screen.getByTestId("extractor-start")).toHaveTextContent("Stop extraction");
    });
    expect(screen.getByTestId("extractor-start")).toHaveClass("is-stop");
    fireEvent.click(screen.getByTestId("extractor-start"));
    await waitFor(() => {
      expect(stopExtractorRun).toHaveBeenCalledWith("abc");
    });
  });

  it("focuses generated-document search on Ctrl+F", async () => {
    render(
      <ExtractSourcesWindow
        open
        leftRatio={0.2}
        pdfRatio={0.34}
        rawRatio={0.5}
        promptRatio={0.5}
        chatRatio={0.3}
        onLayoutChange={() => undefined}
        onLayoutCommit={() => undefined}
        onClose={() => undefined}
      />,
    );
    expect(await screen.findByTestId("source-extractor")).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "f", ctrlKey: true });
    await waitFor(() => {
      expect(screen.getByLabelText("Search source")).toHaveFocus();
    });
  });

  it("focuses raw source search on Ctrl+Shift+F", async () => {
    render(
      <ExtractSourcesWindow
        open
        leftRatio={0.2}
        pdfRatio={0.34}
        rawRatio={0.5}
        promptRatio={0.5}
        chatRatio={0.3}
        onLayoutChange={() => undefined}
        onLayoutCommit={() => undefined}
        onClose={() => undefined}
      />,
    );
    expect(await screen.findByTestId("raw-source-pane")).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "f", ctrlKey: true, shiftKey: true });
    await waitFor(() => {
      expect(screen.getByLabelText("Search raw source")).toHaveFocus();
    });
  });

  it("blocks start extraction when raw_source.docx is missing", async () => {
    vi.mocked(fetchExtractorRaw).mockResolvedValue({
      text: "",
      version: "V2",
      exists: false,
    });
    render(
      <ExtractSourcesWindow
        open
        leftRatio={0.2}
        pdfRatio={0.34}
        rawRatio={0.5}
        promptRatio={0.5}
        chatRatio={0.3}
        onLayoutChange={() => undefined}
        onLayoutCommit={() => undefined}
        onClose={() => undefined}
      />,
    );
    fireEvent.click(await screen.findByTestId("extractor-start"));
    expect(await screen.findByTestId("extractor-missing-raw")).toHaveTextContent("raw_source.docx is missing or empty");
    expect(startExtractorRun).not.toHaveBeenCalled();
    vi.mocked(fetchExtractorRaw).mockImplementation(async (_name: string, version?: string) => ({
      text: `===== PAGE 1 =====\nHello ${version || ""}`,
      version: version || "V2",
      exists: true,
    }));
  });

  it("blocks start extraction when source.docx has no headings", async () => {
    vi.mocked(startExtractorRun).mockRejectedValueOnce(
      new Error("source.docx has no section headings. Click Table of Contents first."),
    );
    render(
      <ExtractSourcesWindow
        open
        leftRatio={0.2}
        pdfRatio={0.34}
        rawRatio={0.5}
        promptRatio={0.5}
        chatRatio={0.3}
        onLayoutChange={() => undefined}
        onLayoutCommit={() => undefined}
        onClose={() => undefined}
      />,
    );
    fireEvent.click(await screen.findByTestId("extractor-start"));
    expect(await screen.findByTestId("extractor-missing-toc")).toHaveTextContent("Table of Contents");
    expect(startExtractorRun).toHaveBeenCalledWith("Demo", "V2", "extract");
  });

  it("starts a table-of-contents run from the Agent Prompt header", async () => {
    render(
      <ExtractSourcesWindow
        open
        leftRatio={0.2}
        pdfRatio={0.34}
        rawRatio={0.5}
        promptRatio={0.5}
        chatRatio={0.3}
        onLayoutChange={() => undefined}
        onLayoutCommit={() => undefined}
        onClose={() => undefined}
      />,
    );
    fireEvent.click(await screen.findByTestId("extractor-toc"));
    await waitFor(() => {
      expect(startExtractorRun).toHaveBeenCalledWith("Demo", "V2", "toc");
      expect(screen.getByTestId("extractor-toc")).toHaveTextContent("Stop");
    });
    expect(screen.getByTestId("extractor-start")).toBeDisabled();
  });

  it("reloads generated documents after a run completes", async () => {
    vi.mocked(startExtractorRun).mockResolvedValue({
      id: "toc1",
      version: "V2",
      status: "running",
      mode: "toc",
    });
    vi.mocked(fetchExtractorRun).mockResolvedValue({
      id: "toc1",
      package: "Demo",
      version: "V2",
      status: "completed",
      mode: "toc",
      progress: { phase: "plan", pages_done: 3, pages_total: 3 },
      cost: { points: [], cost_known: false, total_usd: null, prompt_tokens: 0, completion_tokens: 0 },
    });
    render(
      <ExtractSourcesWindow
        open
        leftRatio={0.2}
        pdfRatio={0.34}
        rawRatio={0.5}
        promptRatio={0.5}
        chatRatio={0.3}
        onLayoutChange={() => undefined}
        onLayoutCommit={() => undefined}
        onClose={() => undefined}
      />,
    );
    fireEvent.click(await screen.findByTestId("extractor-toc"));
    await waitFor(() => {
      expect(rebuildExtractorDocuments).toHaveBeenCalledWith("Demo", "V2");
    }, { timeout: 4000 });
    await waitFor(() => {
      expect(fetchExtractorDocuments).toHaveBeenCalled();
    });
  });

  it("reloads generated documents after a run is stopped", async () => {
    vi.mocked(startExtractorRun).mockResolvedValue({
      id: "ext1",
      version: "V2",
      status: "running",
      mode: "extract",
    });
    vi.mocked(fetchExtractorRun).mockResolvedValue({
      id: "ext1",
      package: "Demo",
      version: "V2",
      status: "cancelled",
      mode: "extract",
      progress: { phase: "write", pages_done: 1, pages_total: 3 },
      cost: { points: [], cost_known: false, total_usd: null, prompt_tokens: 0, completion_tokens: 0 },
    });
    render(
      <ExtractSourcesWindow
        open
        leftRatio={0.2}
        pdfRatio={0.34}
        rawRatio={0.5}
        promptRatio={0.5}
        chatRatio={0.3}
        onLayoutChange={() => undefined}
        onLayoutCommit={() => undefined}
        onClose={() => undefined}
      />,
    );
    fireEvent.click(await screen.findByTestId("extractor-start"));
    await waitFor(() => {
      expect(rebuildExtractorDocuments).toHaveBeenCalledWith("Demo", "V2");
    }, { timeout: 4000 });
  });

  it("regenerates missing raw_source.docx when the pane opens", async () => {
    vi.mocked(fetchExtractorRaw).mockResolvedValueOnce({
      text: "",
      version: "V2",
      exists: false,
    });
    vi.mocked(fetchExtractorRawJob).mockResolvedValue({
      id: "job1",
      status: "running",
      version: "V2",
      text: "",
      exists: false,
    });
    render(
      <ExtractSourcesWindow
        open
        leftRatio={0.2}
        pdfRatio={0.34}
        rawRatio={0.5}
        promptRatio={0.5}
        chatRatio={0.3}
        onLayoutChange={() => undefined}
        onLayoutCommit={() => undefined}
        onClose={() => undefined}
      />,
    );
    await waitFor(() => {
      expect(startExtractorRawRegenerate).toHaveBeenCalledWith("Demo", "V2");
    });
    expect(screen.getByLabelText("Cancel regenerating raw source")).toHaveClass("is-busy");
    vi.mocked(fetchExtractorRawJob).mockResolvedValue({
      id: "job1",
      status: "completed",
      version: "V1",
      text: "===== PAGE 1 =====\nHello",
      exists: true,
    });
  });

  it("selects a source without unfolding versions until the triangle is clicked", async () => {
    render(
      <ExtractSourcesWindow
        open
        leftRatio={0.2}
        pdfRatio={0.34}
        rawRatio={0.5}
        promptRatio={0.5}
        chatRatio={0.3}
        onLayoutChange={() => undefined}
        onLayoutCommit={() => undefined}
        onClose={() => undefined}
      />,
    );
    const demo = await screen.findByRole("button", { name: /^Demo\b/ });
    expect(demo).toHaveTextContent("V2");
    expect(screen.queryByTestId("extractor-versions-Demo")).not.toBeInTheDocument();
    fireEvent.click(demo);
    expect(demo.closest(".source-extractor-item")).toHaveClass("is-active");
    expect(screen.queryByTestId("extractor-versions-Demo")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /^Other\b/ }));
    expect(screen.getByRole("button", { name: /^Other\b/ }).closest(".source-extractor-item")).toHaveClass("is-active");
    expect(screen.queryByTestId("extractor-versions-Other")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("extractor-fold-Demo"));
    expect(await screen.findByTestId("extractor-versions-Demo")).toBeInTheDocument();
    expect(screen.queryByTestId("extractor-versions-Other")).not.toBeInTheDocument();
  });

  it("picks a version from the triangle list and reloads editors", async () => {
    render(
      <ExtractSourcesWindow
        open
        leftRatio={0.2}
        pdfRatio={0.34}
        rawRatio={0.5}
        promptRatio={0.5}
        chatRatio={0.3}
        onLayoutChange={() => undefined}
        onLayoutCommit={() => undefined}
        onClose={() => undefined}
      />,
    );
    expect(await screen.findByTestId("raw-source-pane")).toBeInTheDocument();
    await waitFor(() => {
      expect(fetchExtractorRaw).toHaveBeenCalledWith("Demo", "V2");
      expect(fetchExtractorDocuments).toHaveBeenCalledWith("Demo", "V2");
    });
    fireEvent.click(screen.getByTestId("docs-mode-toggle"));
    await waitFor(() => {
      expect(fetchExtractorSourceDocx).toHaveBeenCalledWith("Demo", "V2");
    });
    await expandSourceVersions("Demo");
    fireEvent.click(screen.getByTestId("extractor-version-Demo-V1"));
    await waitFor(() => {
      expect(fetchExtractorRaw).toHaveBeenCalledWith("Demo", "V1");
      expect(fetchExtractorSourceDocx).toHaveBeenCalledWith("Demo", "V1");
      expect(fetchExtractorDocuments).toHaveBeenCalledWith("Demo", "V1");
    });
  });

  it("remembers the chosen version when switching sources", async () => {
    render(
      <ExtractSourcesWindow
        open
        leftRatio={0.2}
        pdfRatio={0.34}
        rawRatio={0.5}
        promptRatio={0.5}
        chatRatio={0.3}
        onLayoutChange={() => undefined}
        onLayoutCommit={() => undefined}
        onClose={() => undefined}
      />,
    );
    await expandSourceVersions("Demo");
    fireEvent.click(screen.getByTestId("extractor-version-Demo-V1"));
    await waitFor(() => {
      expect(fetchExtractorRaw).toHaveBeenCalledWith("Demo", "V1");
    });
    fireEvent.click(screen.getByRole("button", { name: /^Other\b/ }));
    await waitFor(() => {
      expect(fetchExtractorRaw).toHaveBeenCalledWith("Other", "V1");
    });
    fireEvent.click(screen.getByRole("button", { name: /^Demo\b/ }));
    await waitFor(() => {
      expect(fetchExtractorRaw).toHaveBeenLastCalledWith("Demo", "V1");
    });
  });

  it("blocks edit and delete when a graph uses the version", async () => {
    render(
      <ExtractSourcesWindow
        open
        leftRatio={0.2}
        pdfRatio={0.34}
        rawRatio={0.5}
        promptRatio={0.5}
        chatRatio={0.3}
        onLayoutChange={() => undefined}
        onLayoutCommit={() => undefined}
        onClose={() => undefined}
      />,
    );
    await expandSourceVersions("Demo");
    fireEvent.click(screen.getByLabelText("Delete V1"));
    const blocked = await screen.findByTestId("extractor-version-dialog");
    expect(blocked).toHaveTextContent(
      "Source's version is used by 1 graphs. Rename or delete those graphs first, or copy this version instead.",
    );
    expect(blocked).toHaveTextContent("run_1 (V9)");
    expect(deleteExtractorVersion).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "OK" }));
    fireEvent.click(screen.getByLabelText("Rename V1"));
    expect(await screen.findByTestId("extractor-version-dialog")).toHaveTextContent("Cannot edit V1");
    expect(renameExtractorVersion).not.toHaveBeenCalled();
  });

  it("renames a free version with V2_label sorting", async () => {
    render(
      <ExtractSourcesWindow
        open
        leftRatio={0.2}
        pdfRatio={0.34}
        rawRatio={0.5}
        promptRatio={0.5}
        chatRatio={0.3}
        onLayoutChange={() => undefined}
        onLayoutCommit={() => undefined}
        onClose={() => undefined}
      />,
    );
    await expandSourceVersions("Demo");
    fireEvent.click(screen.getByLabelText("Rename V2"));
    const dialog = await screen.findByTestId("extractor-version-dialog");
    fireEvent.change(screen.getByLabelText("Version name"), { target: { value: "draft" } });
    expect(dialog).toHaveTextContent("V2_draft");
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => {
      expect(renameExtractorVersion).toHaveBeenCalledWith("Demo", "V2", "draft");
    });
    expect(await screen.findByTestId("extractor-version-Demo-V2_draft")).toBeInTheDocument();
  });

  it("closes only the version popup on Escape", async () => {
    const onClose = vi.fn();
    render(
      <ExtractSourcesWindow
        open
        leftRatio={0.2}
        pdfRatio={0.34}
        rawRatio={0.5}
        promptRatio={0.5}
        chatRatio={0.3}
        onLayoutChange={() => undefined}
        onLayoutCommit={() => undefined}
        onClose={onClose}
      />,
    );
    await expandSourceVersions("Demo");
    fireEvent.click(screen.getByLabelText("Delete V2"));
    expect(await screen.findByTestId("extractor-version-dialog")).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "Escape" });
    await waitFor(() => {
      expect(screen.queryByTestId("extractor-version-dialog")).not.toBeInTheDocument();
    });
    expect(screen.getByTestId("source-extractor")).toBeInTheDocument();
    expect(onClose).not.toHaveBeenCalled();
  });

  it("confirms deletion of a free version", async () => {
    render(
      <ExtractSourcesWindow
        open
        leftRatio={0.2}
        pdfRatio={0.34}
        rawRatio={0.5}
        promptRatio={0.5}
        chatRatio={0.3}
        onLayoutChange={() => undefined}
        onLayoutCommit={() => undefined}
        onClose={() => undefined}
      />,
    );
    await expandSourceVersions("Demo");
    fireEvent.click(screen.getByLabelText("Delete V2"));
    expect(await screen.findByTestId("extractor-version-dialog")).toHaveTextContent("Delete V2?");
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));
    await waitFor(() => {
      expect(deleteExtractorVersion).toHaveBeenCalledWith("Demo", "V2");
    });
  });

  it("copies a chosen version from the add-version dropdown", async () => {
    render(
      <ExtractSourcesWindow
        open
        leftRatio={0.2}
        pdfRatio={0.34}
        rawRatio={0.5}
        promptRatio={0.5}
        chatRatio={0.3}
        onLayoutChange={() => undefined}
        onLayoutCommit={() => undefined}
        onClose={() => undefined}
      />,
    );
    await expandSourceVersions("Demo");
    fireEvent.click(screen.getByTestId("extractor-add-version-Demo"));
    expect(await screen.findByTestId("extractor-version-dialog")).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Version to copy"), { target: { value: "V1" } });
    const nameInput = screen.getByLabelText("New version name");
    expect(nameInput).toHaveValue("V3");
    fireEvent.change(nameInput, { target: { value: "V5" } });
    fireEvent.click(screen.getByTestId("extractor-add-confirm"));
    await waitFor(() => {
      expect(createExtractorVersion).toHaveBeenCalledWith("Demo", "copy", "V1", "V5");
    });
    expect(await screen.findByTestId("extractor-version-Demo-V5")).toBeInTheDocument();
  });

  it("creates a fresh empty version from the add popup", async () => {
    render(
      <ExtractSourcesWindow
        open
        leftRatio={0.2}
        pdfRatio={0.34}
        rawRatio={0.5}
        promptRatio={0.5}
        chatRatio={0.3}
        onLayoutChange={() => undefined}
        onLayoutCommit={() => undefined}
        onClose={() => undefined}
      />,
    );
    await expandSourceVersions("Demo");
    fireEvent.click(screen.getByTestId("extractor-add-version-Demo"));
    fireEvent.click(await screen.findByLabelText("Fresh empty version"));
    expect(screen.queryByLabelText("Version to copy")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("New version name")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("extractor-add-confirm"));
    await waitFor(() => {
      expect(createExtractorVersion).toHaveBeenCalledWith("Demo", "empty", undefined, undefined);
    });
    expect(await screen.findByTestId("extractor-version-Demo-V3")).toBeInTheDocument();
  });

  it("sends a prompt-edit message on Enter and inserts a newline on Shift+Enter", async () => {
    render(
      <ExtractSourcesWindow
        open
        leftRatio={0.2}
        pdfRatio={0.34}
        rawRatio={0.5}
        promptRatio={0.5}
        chatRatio={0.3}
        onLayoutChange={() => undefined}
        onLayoutCommit={() => undefined}
        onClose={() => undefined}
      />,
    );
    const box = await screen.findByLabelText("Edit agent prompt");
    fireEvent.change(box, { target: { value: "Keep page markers" } });
    fireEvent.keyDown(box, { key: "Enter", shiftKey: true });
    expect(editExtractorPrompt).not.toHaveBeenCalled();
    fireEvent.keyDown(box, { key: "Enter" });
    await waitFor(() => {
      expect(editExtractorPrompt).toHaveBeenCalledWith("Demo", "Keep page markers", "V2", "prompts/transcribe.md");
    });
  });

  it("locks prompts in markdown while the chat agent works", async () => {
    let finish: (value: ExtractorPrompt) => void = () => undefined;
    vi.mocked(editExtractorPrompt).mockImplementationOnce(
      () => new Promise<ExtractorPrompt>((resolve) => {
        finish = resolve;
      }),
    );
    render(
      <ExtractSourcesWindow
        open
        leftRatio={0.2}
        pdfRatio={0.34}
        rawRatio={0.5}
        promptRatio={0.5}
        chatRatio={0.3}
        onLayoutChange={() => undefined}
        onLayoutCommit={() => undefined}
        onClose={() => undefined}
      />,
    );
    fireEvent.click(await screen.findByTestId("agent-prompt-mode-toggle"));
    expect(await screen.findByTestId("agent-prompt-editor")).toBeInTheDocument();
    const box = screen.getByLabelText("Edit agent prompt");
    fireEvent.change(box, { target: { value: "Tighten skip rules" } });
    fireEvent.keyDown(box, { key: "Enter" });
    expect(await screen.findByTestId("agent-prompt-working")).toBeInTheDocument();
    expect(screen.getByTestId("agent-prompt-markdown")).toBeInTheDocument();
    expect(screen.getByTestId("agent-prompt-mode-toggle")).toBeDisabled();
    expect(screen.queryByTestId("agent-prompt-editor")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^Other\b/ })).toBeDisabled();
    expect(screen.getByTestId("extractor-source-list")).toHaveAttribute("aria-busy", "true");
    finish({
      filename: "prompts/transcribe.md",
      path: "prompts/transcribe.md",
      files: ["prompts/transcribe.md"],
      tree: [{ path: "prompts/transcribe.md", title: "transcribe", group: "prompts" }],
      text: "# Updated",
      exists: true,
      version: "V2",
    });
    await waitFor(() => {
      expect(screen.queryByTestId("agent-prompt-working")).not.toBeInTheDocument();
    });
  });

  it("resets the agent prompt to the default file", async () => {
    render(
      <ExtractSourcesWindow
        open
        leftRatio={0.2}
        pdfRatio={0.34}
        rawRatio={0.5}
        promptRatio={0.5}
        chatRatio={0.3}
        onLayoutChange={() => undefined}
        onLayoutCommit={() => undefined}
        onClose={() => undefined}
      />,
    );
    expect(await screen.findByTestId("agent-prompt-pane")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("agent-prompt-reset"));
    await waitFor(() => {
      expect(resetExtractorPrompt).toHaveBeenCalledWith("Demo", "V2");
    });
    await waitFor(() => {
      expect(screen.getByTestId("agent-prompt-markdown")).toHaveTextContent("Default prompt");
    });
  });

  it("closes the add-version popup on Escape", async () => {
    const onClose = vi.fn();
    render(
      <ExtractSourcesWindow
        open
        leftRatio={0.2}
        pdfRatio={0.34}
        rawRatio={0.5}
        promptRatio={0.5}
        chatRatio={0.3}
        onLayoutChange={() => undefined}
        onLayoutCommit={() => undefined}
        onClose={onClose}
      />,
    );
    await expandSourceVersions("Demo");
    fireEvent.click(screen.getByTestId("extractor-add-version-Demo"));
    expect(await screen.findByTestId("extractor-version-dialog")).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "Escape" });
    await waitFor(() => {
      expect(screen.queryByTestId("extractor-version-dialog")).not.toBeInTheDocument();
    });
    expect(screen.getByTestId("source-extractor")).toBeInTheDocument();
    expect(onClose).not.toHaveBeenCalled();
  });

  it("restores the saved source and version from preferences", async () => {
    render(
      <ExtractSourcesWindow
        open
        leftRatio={0.2}
        pdfRatio={0.34}
        rawRatio={0.5}
        promptRatio={0.5}
        chatRatio={0.3}
        selectedSource="Other"
        selectedVersions={{ Demo: "V1" }}
        onLayoutChange={() => undefined}
        onLayoutCommit={() => undefined}
        onClose={() => undefined}
      />,
    );
    await waitFor(() => {
      expect(fetchExtractorRaw).toHaveBeenCalledWith("Other", "V1");
      expect(fetchExtractorDocuments).toHaveBeenCalledWith("Other", "V1");
    });
    const other = screen.getByRole("button", { name: /^Other\b/ });
    expect(other.closest(".source-extractor-item")).toHaveClass("is-active");
    fireEvent.click(screen.getByRole("button", { name: /^Demo\b/ }));
    await waitFor(() => {
      expect(fetchExtractorRaw).toHaveBeenLastCalledWith("Demo", "V1");
    });
    await expandSourceVersions("Demo");
    expect(screen.getByTestId("extractor-version-Demo-V1").closest(".source-extractor-version-row")).toHaveClass("is-chosen");
  });

  it("persists source and version clicks", async () => {
    const onSelectionChange = vi.fn();
    render(
      <ExtractSourcesWindow
        open
        leftRatio={0.2}
        pdfRatio={0.34}
        rawRatio={0.5}
        promptRatio={0.5}
        chatRatio={0.3}
        onLayoutChange={() => undefined}
        onLayoutCommit={() => undefined}
        onSelectionChange={onSelectionChange}
        onClose={() => undefined}
      />,
    );
    await expandSourceVersions("Demo");
    fireEvent.click(screen.getByTestId("extractor-version-Demo-V1"));
    await waitFor(() => {
      expect(onSelectionChange).toHaveBeenLastCalledWith("Demo", { Demo: "V1" });
    });
    fireEvent.click(screen.getByRole("button", { name: /^Other\b/ }));
    await waitFor(() => {
      expect(onSelectionChange).toHaveBeenLastCalledWith("Other", { Demo: "V1" });
    });
  });

  it("shows the provider cost on the run panel", async () => {
    vi.mocked(fetchExtractorRun).mockResolvedValue({
      id: "abc",
      package: "Demo",
      version: "V2",
      status: "running",
      progress: { phase: "write", pages_done: 1, pages_total: 3 },
      cost: {
        points: [{ at: "2026-01-01T00:00:00Z", usd: 0.2847, usd_cumulative: 0.2847 }],
        cost_known: true,
        total_usd: 0.2847,
        prompt_tokens: 1000,
        completion_tokens: 40,
      },
    });
    render(
      <ExtractSourcesWindow
        open
        leftRatio={0.2}
        pdfRatio={0.34}
        rawRatio={0.5}
        promptRatio={0.5}
        chatRatio={0.3}
        onLayoutChange={() => undefined}
        onLayoutCommit={() => undefined}
        onClose={() => undefined}
      />,
    );
    fireEvent.click(await screen.findByTestId("extractor-start"));
    fireEvent.click(screen.getByTestId("extractor-run-view"));
    await waitFor(() => {
      expect(screen.getByTestId("extractor-cost")).toHaveTextContent("$0.2847");
    }, { timeout: 4000 });
    expect(screen.getByTestId("extractor-cost")).toHaveTextContent("1,000 input tokens");
    expect(screen.getByTestId("extractor-cost")).toHaveTextContent("40 output tokens");
  });

  it("loads cached cost when opening a finished version", async () => {
    vi.mocked(fetchExtractorVersionCost).mockResolvedValue({
      points: [{ at: "2026-10-06T20:45:45Z", usd: 0.1653, usd_cumulative: 0.1653 }],
      cost_known: true,
      total_usd: 0.1653,
      prompt_tokens: 1367372,
      completion_tokens: 123456,
    });
    render(
      <ExtractSourcesWindow
        open
        leftRatio={0.2}
        pdfRatio={0.34}
        rawRatio={0.5}
        promptRatio={0.5}
        chatRatio={0.3}
        onLayoutChange={() => undefined}
        onLayoutCommit={() => undefined}
        onClose={() => undefined}
      />,
    );
    fireEvent.click(await screen.findByTestId("extractor-run-view"));
    await waitFor(() => {
      expect(screen.getByTestId("extractor-cost")).toHaveTextContent("$0.1653");
    });
    expect(screen.getByTestId("extractor-cost")).toHaveTextContent("1,367,372 input tokens");
    expect(screen.getByTestId("extractor-cost")).toHaveTextContent("123,456 output tokens");
    expect(fetchExtractorVersionCost).toHaveBeenCalledWith("Demo", "V2");
  });

  it("shows input and output tokens when the provider sent no cost", async () => {
    vi.mocked(fetchExtractorRun).mockResolvedValue({
      id: "abc",
      package: "Demo",
      version: "V2",
      status: "running",
      progress: { phase: "write", pages_done: 1, pages_total: 3 },
      cost: {
        points: [],
        cost_known: false,
        total_usd: null,
        prompt_tokens: 3302231,
        completion_tokens: 121659,
      },
    });
    render(
      <ExtractSourcesWindow
        open
        leftRatio={0.2}
        pdfRatio={0.34}
        rawRatio={0.5}
        promptRatio={0.5}
        chatRatio={0.3}
        onLayoutChange={() => undefined}
        onLayoutCommit={() => undefined}
        onClose={() => undefined}
      />,
    );
    fireEvent.click(await screen.findByTestId("extractor-start"));
    fireEvent.click(screen.getByTestId("extractor-run-view"));
    await waitFor(() => {
      expect(screen.getByTestId("extractor-cost")).toHaveTextContent("3,302,231 input tokens");
    }, { timeout: 4000 });
    expect(screen.getByTestId("extractor-cost")).toHaveTextContent("121,659 output tokens");
    expect(screen.queryByText(/\$0\./)).not.toBeInTheDocument();
  });
});
