import { cleanup, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { BuilderSourceViewer } from "../src/components/kb/BuilderSourceViewer";

const fetchBuilderBook = vi.fn();

vi.mock("../src/services/api", () => ({
  fetchBuilderBook: (...args: unknown[]) => fetchBuilderBook(...args),
  fetchBookDiff: vi.fn(async () => {
    throw new Error("offline");
  }),
  fetchWikiIndex: vi.fn(async () => []),
  fetchActiveKb: vi.fn(async () => ({ path: "", source: "fallback" })),
}));

const selectedBook = {
  documents_path: "",
  index_path: "",
  sections: [],
  section_index: [],
  scope: "selection" as const,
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
          page_content: "Visited section body.",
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
  ],
};

describe("BuilderSourceViewer", () => {
  afterEach(() => {
    cleanup();
  });

  beforeEach(() => {
    fetchBuilderBook.mockReset();
    fetchBuilderBook.mockResolvedValue(selectedBook);
    HTMLElement.prototype.scrollIntoView = vi.fn();
    HTMLElement.prototype.scrollTo = vi.fn();
  });

  it("loads every selected source and section for the run", async () => {
    render(
      <BuilderSourceViewer
        open
        runPath="run_live/Graph.graphml"
        sectionId={null}
        focusToken={0}
        topInset={48}
        maximizedLeftInset={0}
        maximizedRightInset={0}
        onClose={() => undefined}
      />,
    );
    await waitFor(() => {
      expect(fetchBuilderBook).toHaveBeenCalledWith("run_live/Graph.graphml");
    });
    await waitFor(() => {
      expect(screen.getByTestId("source-viewer")).toHaveTextContent("Later chapter");
    });
    const tree = document.querySelector(".book-tree-scroll") as HTMLElement;
    expect(tree.querySelector("[data-testid='literature-tree-fold-all']")).not.toBeNull();
    expect(document.querySelector(".source-viewer-header [data-testid='literature-tree-fold-all']")).toBeNull();
  });

  it("centers the requested section after the selected book loads", async () => {
    render(
      <BuilderSourceViewer
        open
        runPath="run_live/Graph.graphml"
        sectionId="Book/V1/1"
        focusToken={1}
        topInset={48}
        maximizedLeftInset={0}
        maximizedRightInset={0}
        onClose={() => undefined}
      />,
    );
    await waitFor(() => {
      expect(screen.getByTestId("source-viewer")).toHaveTextContent("A selected section the worker never opened.");
    });
  });
});
