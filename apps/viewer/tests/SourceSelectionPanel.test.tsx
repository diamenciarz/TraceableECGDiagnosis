import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { BookFile } from "../src/types";

const mocks = vi.hoisted(() => ({
  fetchWikiIndex: vi.fn(async () => []),
  fetchActiveKb: vi.fn(async () => ({ path: "", source: "fallback" })),
  fetchExtractorSources: vi.fn(),
  fetchExtractorDocuments: vi.fn(async (): Promise<{ documents: BookFile[] }> => ({ documents: [] })),
}));

vi.mock("../src/services/api", () => mocks);

import { SourceSelectionPanel } from "../src/components/kb/SourceSelectionPanel";

const sources = [
  {
    name: "BookA",
    original: "original.pdf",
    original_kind: "pdf",
    versions: ["V1", "V2"],
    latest_version: "V2",
    has_documents: true,
  },
  {
    name: "BookB",
    original: "original.pdf",
    original_kind: "pdf",
    versions: ["V1"],
    latest_version: "V1",
    has_documents: true,
  },
];

describe("SourceSelectionPanel", () => {
  afterEach(() => {
    cleanup();
    vi.clearAllMocks();
  });

  it("loads a read-only list with enable toggles and persists a sanitized selection", async () => {
    mocks.fetchExtractorSources.mockResolvedValue(sources);
    const onSelectionChange = vi.fn();
    render(
      <SourceSelectionPanel
        selected="Gone"
        versions={{ Gone: "V9", BookA: "V1" }}
        enabled={["Gone", "BookA"]}
        listRatio={0.34}
        onListRatioChange={() => undefined}
        onSelectionChange={onSelectionChange}
      />,
    );
    await waitFor(() => {
      expect(screen.getByTestId("builder-source-enable-BookA")).toBeInTheDocument();
    });
    expect(screen.getByTestId("builder-source-selection")).toBeInTheDocument();
    expect(screen.getByTestId("builder-source-notes-split")).toBeInTheDocument();
    expect(screen.getByTestId("builder-source-notes-title")).toHaveTextContent("Source Notes");
    expect(screen.queryByText("Add source")).not.toBeInTheDocument();
    expect(screen.queryByText("Upload")).not.toBeInTheDocument();
    fireEvent.click(await screen.findByTestId("extractor-fold-BookA"));
    await waitFor(() => {
      expect(screen.getByTestId("extractor-versions-BookA")).toBeInTheDocument();
    });
    expect(screen.queryByTestId("extractor-add-version-BookA")).not.toBeInTheDocument();
    expect(screen.queryByTestId("extractor-version-edit-BookA-V1")).not.toBeInTheDocument();
    expect(screen.getByTestId("builder-source-enable-BookA")).toHaveAttribute("aria-checked", "true");
    expect(screen.getByTestId("builder-source-enable-BookB")).toHaveAttribute("aria-checked", "false");
    await waitFor(() => {
      expect(onSelectionChange).toHaveBeenCalledWith({
        selected: "BookA",
        versions: { BookA: "V1", BookB: "V1" },
        enabled: ["BookA"],
      });
    });
    fireEvent.click(screen.getByTestId("extractor-list-unfold-all"));
    expect(screen.getByTestId("extractor-versions-BookA")).toBeInTheDocument();
    expect(screen.getByTestId("extractor-versions-BookB")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("extractor-fold-BookA"), { shiftKey: true });
    expect(screen.queryByTestId("extractor-versions-BookA")).not.toBeInTheDocument();
    expect(screen.getByTestId("extractor-versions-BookB")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("extractor-list-fold-all"));
    expect(screen.queryByTestId("extractor-versions-BookA")).not.toBeInTheDocument();
    expect(screen.queryByTestId("extractor-versions-BookB")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("builder-source-enable-BookB"));
    expect(onSelectionChange).toHaveBeenCalledWith({
      selected: "BookA",
      versions: { BookA: "V1", BookB: "V1" },
      enabled: ["BookA", "BookB"],
    });
  });

  it("keeps the 6px split when a pane is collapsed", async () => {
    mocks.fetchExtractorSources.mockResolvedValue(sources);
    const view = render(
      <SourceSelectionPanel
        selected="BookA"
        versions={{ BookA: "V2" }}
        enabled={["BookA"]}
        listRatio={0}
        onListRatioChange={() => undefined}
        onSelectionChange={() => undefined}
      />,
    );
    await waitFor(() => {
      expect(screen.getByTestId("builder-source-list-split")).toBeInTheDocument();
    });
    expect(screen.getByTestId("builder-source-list-split")).toHaveAttribute("aria-orientation", "vertical");
    expect(screen.getByTestId("builder-source-notes-split")).toBeInTheDocument();
    expect(screen.queryByTestId("builder-source-list")).not.toBeInTheDocument();
    expect(document.querySelector(".kb-source-list")).toHaveClass("is-collapsed");
    view.rerender(
      <SourceSelectionPanel
        selected="BookA"
        versions={{ BookA: "V2" }}
        enabled={["BookA"]}
        listRatio={1}
        onListRatioChange={() => undefined}
        onSelectionChange={() => undefined}
      />,
    );
    expect(screen.getByTestId("builder-source-list-split")).toBeInTheDocument();
    expect(document.querySelector(".kb-source-preview")).toHaveClass("is-collapsed");
  });

  it("captures the pointer, clamps live, and snaps within 8% closed on release", async () => {
    mocks.fetchExtractorSources.mockResolvedValue(sources);
    const previousCapture = HTMLElement.prototype.setPointerCapture;
    const capture = vi.fn();
    HTMLElement.prototype.setPointerCapture = capture;
    const onListRatioChange = vi.fn();
    const onListRatioCommit = vi.fn();
    render(
      <SourceSelectionPanel
        selected="BookA"
        versions={{ BookA: "V2" }}
        enabled={["BookA"]}
        listRatio={0.34}
        onListRatioChange={onListRatioChange}
        onListRatioCommit={onListRatioCommit}
        onSelectionChange={() => undefined}
      />,
    );
    await waitFor(() => {
      expect(screen.getByTestId("builder-source-list-split")).toBeInTheDocument();
    });
    const body = screen.getByTestId("builder-source-selection");
    vi.spyOn(body, "getBoundingClientRect").mockReturnValue({
      x: 0,
      y: 0,
      width: 1000,
      height: 600,
      top: 0,
      left: 0,
      bottom: 600,
      right: 1000,
      toJSON() {
        return {};
      },
    });

    const split = screen.getByTestId("builder-source-list-split");
    fireEvent.pointerMove(split, { clientX: 40, pointerId: 1 });
    expect(onListRatioChange).not.toHaveBeenCalled();

    fireEvent.pointerDown(split, { clientX: 40, pointerId: 1 });
    expect(capture).toHaveBeenCalledWith(1);
    expect(onListRatioChange).toHaveBeenCalledWith(0.04);
    expect(body).toHaveClass("is-dragging");
    expect(onListRatioCommit).not.toHaveBeenCalled();

    fireEvent.pointerUp(split, { clientX: 40, pointerId: 1 });
    expect(onListRatioCommit).toHaveBeenCalledWith(0);
    expect(body).not.toHaveClass("is-dragging");
    HTMLElement.prototype.setPointerCapture = previousCapture;
  });

  it("lets the operator type notes for the selected source", async () => {
    mocks.fetchExtractorSources.mockResolvedValue(sources);
    const onSourceNotesChange = vi.fn();
    render(
      <SourceSelectionPanel
        selected="BookA"
        versions={{ BookA: "V2" }}
        enabled={["BookA"]}
        listRatio={0.34}
        notesRatio={0.28}
        sourceNotes={{}}
        onListRatioChange={() => undefined}
        onSelectionChange={() => undefined}
        onSourceNotesChange={onSourceNotesChange}
      />,
    );
    const field = await screen.findByTestId("builder-source-note");
    expect(field).toBeEnabled();
    expect(field.getAttribute("placeholder")).toContain("2023 update");
    fireEvent.change(field, { target: { value: "later edition" } });
    expect(onSourceNotesChange).toHaveBeenCalledWith({ BookA: { V2: "later edition" } });
  });

  it("keeps source notes per version", async () => {
    mocks.fetchExtractorSources.mockResolvedValue(sources);
    const view = render(
      <SourceSelectionPanel
        selected="BookA"
        versions={{ BookA: "V2" }}
        enabled={["BookA"]}
        listRatio={0.34}
        notesRatio={0.28}
        sourceNotes={{ BookA: { V1: "first edition", V2: "later edition" } }}
        onListRatioChange={() => undefined}
        onSelectionChange={() => undefined}
      />,
    );
    expect(await screen.findByTestId("builder-source-note")).toHaveValue("later edition");
    view.rerender(
      <SourceSelectionPanel
        selected="BookA"
        versions={{ BookA: "V1" }}
        enabled={["BookA"]}
        listRatio={0.34}
        notesRatio={0.28}
        sourceNotes={{ BookA: { V1: "first edition", V2: "later edition" } }}
        onListRatioChange={() => undefined}
        onSelectionChange={() => undefined}
      />,
    );
    expect(screen.getByTestId("builder-source-note")).toHaveValue("first edition");
  });

  it("opens matching literature folders from Select Sources search", async () => {
    HTMLElement.prototype.scrollTo = vi.fn();
    mocks.fetchExtractorSources.mockResolvedValue(sources);
    mocks.fetchExtractorDocuments.mockResolvedValue({
      documents: [{
        file_name: "BookA",
        version: "V2",
        virtual_path: "data/BookA",
        versions: ["V1", "V2"],
        sections: [
          {
            metadata: {
              index: 1,
              heading_level: 1,
              title: "Outer chapter",
              heading_path: "Outer chapter",
              chunk_type: "section",
              source_id: "BookA/V2/1",
              file_name: "BookA",
              version: "V2",
            },
            page_content: "intro without the needle",
          },
          {
            metadata: {
              index: 2,
              heading_level: 2,
              title: "Inner match",
              heading_path: "Outer chapter / Inner match",
              chunk_type: "section",
              source_id: "BookA/V2/2",
              file_name: "BookA",
              version: "V2",
            },
            page_content: "the uniquephrase lives here",
          },
        ],
      }],
    });
    render(
      <SourceSelectionPanel
        selected="BookA"
        versions={{ BookA: "V2" }}
        enabled={["BookA"]}
        listRatio={0.34}
        onListRatioChange={() => undefined}
        onSelectionChange={() => undefined}
      />,
    );
    const input = await screen.findByLabelText("Search source");
    await waitFor(() => {
      expect(screen.queryByText("Loading source…")).not.toBeInTheDocument();
    });
    fireEvent.focus(input);
    fireEvent.change(input, { target: { value: "uniquephrase" } });
    const listbox = screen.getByRole("listbox", { name: "Source search results" });
    expect(within(listbox).getByRole("option", { name: /uniquephrase/i })).toBeInTheDocument();
    const tree = document.querySelector(".book-tree-scroll") as HTMLElement;
    expect(tree.querySelector("[data-section-id='BookA/V2/2'] .book-tree-content")).not.toBeNull();
    fireEvent.click(within(listbox).getByRole("option", { name: /uniquephrase/i }));
    await waitFor(() => {
      expect(tree.querySelector(".book-search-highlight")?.textContent).toBe("uniquephrase");
      expect(HTMLElement.prototype.scrollTo).toHaveBeenCalled();
    });
  });
});
