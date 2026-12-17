import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { LiteraturePreviewPane } from "../src/components/literature/LiteraturePreviewPane";
import type { BookFile } from "../src/types";

vi.mock("../src/services/api", () => ({
  fetchBookDiff: vi.fn(async () => {
    throw new Error("offline");
  }),
  fetchWikiIndex: vi.fn(async () => []),
  fetchActiveKb: vi.fn(async () => ({ path: "", source: "fallback" })),
}));

const nestedDocuments: BookFile[] = [{
  file_name: "Demo",
  version: "V1",
  virtual_path: "data/Demo",
  versions: ["V1"],
  sections: [
    {
      metadata: {
        index: 1,
        heading_level: 1,
        title: "Outer chapter",
        heading_path: "Outer chapter",
        chunk_type: "section",
        source_id: "Demo/V1/1",
        file_name: "Demo",
        version: "V1",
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
        source_id: "Demo/V1/2",
        file_name: "Demo",
        version: "V1",
      },
      page_content: "the uniquephrase lives here",
    },
  ],
}];

describe("LiteraturePreviewPane", () => {
  afterEach(() => {
    cleanup();
  });

  beforeEach(() => {
    HTMLElement.prototype.scrollIntoView = vi.fn();
    HTMLElement.prototype.scrollTo = vi.fn();
  });

  it("opens matching folders and centers a clicked search hit", async () => {
    render(
      <div style={{ width: 800, height: 600 }}>
        <LiteraturePreviewPane
          version="V1"
          bookFiles={nestedDocuments}
          bookError={null}
          title="Demo V1"
        />
      </div>,
    );

    const input = screen.getByLabelText("Search source");
    fireEvent.focus(input);
    fireEvent.change(input, { target: { value: "uniquephrase" } });

    const listbox = screen.getByRole("listbox", { name: "Source search results" });
    expect(within(listbox).getByRole("option", { name: /uniquephrase/i })).toBeInTheDocument();

    const tree = document.querySelector(".book-tree-scroll") as HTMLElement;
    expect(tree.querySelector("[data-section-id='Demo/V1/2'] .book-tree-content")).not.toBeNull();
    expect(tree.querySelector(".book-search-highlight")?.textContent).toBe("uniquephrase");

    fireEvent.click(within(listbox).getByRole("option", { name: /uniquephrase/i }));

    await waitFor(() => {
      expect(tree.querySelector(".book-search-highlight")).not.toBeNull();
      expect(HTMLElement.prototype.scrollTo).toHaveBeenCalled();
    });
  });

  it("shift-clicks a chapter to unfold descendants and Fold all / Unfold all work", () => {
    render(
      <div style={{ width: 800, height: 600 }}>
        <LiteraturePreviewPane
          version="V1"
          bookFiles={nestedDocuments}
          bookError={null}
          title="Demo V1"
        />
      </div>,
    );

    expect(screen.queryByText("the uniquephrase lives here")).not.toBeInTheDocument();
    const outerToggle = document.querySelector("[data-section-id='Demo/V1/1'] .book-tree-toggle");
    expect(outerToggle).not.toBeNull();
    fireEvent.click(outerToggle as HTMLElement, { shiftKey: true });
    expect(screen.getByText("the uniquephrase lives here")).toBeInTheDocument();

    fireEvent.click(outerToggle as HTMLElement, { shiftKey: true });
    expect(screen.queryByText("the uniquephrase lives here")).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId("literature-tree-unfold-all"));
    expect(screen.getByText("the uniquephrase lives here")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("literature-tree-fold-all"));
    expect(screen.queryByText("Outer chapter")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("literature-tree-unfold-all"));
    expect(screen.getByText("Outer chapter")).toBeInTheDocument();
    const tree = document.querySelector(".book-tree-scroll") as HTMLElement;
    expect(tree.querySelector("[data-testid='literature-tree-fold-all']")).not.toBeNull();
    expect(document.querySelector(".source-viewer-header [data-testid='literature-tree-fold-all']")).toBeNull();
  });
});
