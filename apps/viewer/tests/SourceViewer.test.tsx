import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { SourceViewer } from "../src/components/SourceViewer";
import { fetchBookDiff } from "../src/services/api";
import type { BookFile, BookSection, BookVersionOption } from "../src/types";

vi.mock("../src/services/api", () => ({
  fetchBookDiff: vi.fn(async () => {
    throw new Error("offline");
  }),
  fetchWikiIndex: vi.fn(async () => []),
  fetchActiveKb: vi.fn(async () => ({ path: "", source: "fallback" })),
}));

function setViewportSize(width: number, height: number) {
  Object.defineProperty(window, "innerWidth", {
    configurable: true,
    writable: true,
    value: width,
  });
  Object.defineProperty(window, "innerHeight", {
    configurable: true,
    writable: true,
    value: height,
  });
}

const sections: BookSection[] = [
  {
    metadata: {
      index: 10,
      heading_level: 1,
      title: "Appendix",
      heading_path: "Appendix",
      chunk_type: "section",
    },
    page_content: "alpha beta gamma target delta epsilon zeta eta theta",
  },
  {
    metadata: {
      index: 2,
      heading_level: 1,
      title: "Target heading",
      heading_path: "Part I",
      chunk_type: "section",
    },
    page_content: "overview text without the keyword",
  },
  {
    metadata: {
      index: 7,
      heading_level: 1,
      title: "Middle chapter",
      heading_path: "Part II",
      chunk_type: "section",
    },
    page_content: "prefix words before the target phrase and more trailing words",
  },
  {
    metadata: {
      index: 20,
      heading_level: 1,
      title: "Unrelated chapter",
      heading_path: "Part III",
      chunk_type: "section",
    },
    page_content: "this paragraph does not contain the needle",
  },
];

const sourceUsageIds = new Set<string>(["2", "10"]);

async function clickCompare(scope: HTMLElement) {
  const compareButtonsBefore = screen.queryAllByRole("button", { name: "Compare to" }).length;
  fireEvent.click(within(scope).getByRole("button", { name: "Compare to" }));
  await waitFor(() => {
    expect(screen.queryAllByRole("button", { name: "Compare to" }).length).toBeLessThan(compareButtonsBefore);
    expect(screen.getAllByRole("button", { name: "Turn off version comparison" }).length).toBeGreaterThan(0);
    expect(screen.queryByText("Loading...")).not.toBeInTheDocument();
    expect(screen.queryByText("Loading diff…")).not.toBeInTheDocument();
  });
}

function renderSourceViewer() {
  return render(
    <SourceViewer
      isOpen
      loading={false}
      error={null}
      sections={sections}
      sourceUsageIds={sourceUsageIds}
      targetSectionIndex={null}
      focusRequestToken={0}
      searchFocusRequestToken={0}
      maximizeRequestToken={0}
      topInset={75}
      maximizedLeftInset={0}
      maximizedRightInset={0}
      onIndexClick={() => undefined}
      onClose={() => undefined}
      enableCompare
    />,
  );
}

describe("SourceViewer", () => {
  afterEach(() => {
    cleanup();
  });

  beforeEach(() => {
    setViewportSize(1600, 900);
    HTMLElement.prototype.scrollIntoView = vi.fn();
    HTMLElement.prototype.scrollTo = vi.fn();
    vi.mocked(fetchBookDiff).mockClear();
  });

  it("sorts search results by document index and shows snippets", () => {
    renderSourceViewer();

    const input = screen.getByLabelText("Search source");
    fireEvent.focus(input);
    fireEvent.change(input, {
      target: { value: "target" },
    });

    const listbox = screen.getByRole("listbox", { name: "Source search results" });
    const results = within(listbox).getAllByRole("option");

    expect(results.map((item) => item.textContent)).toEqual([
      "#2Target heading",
      "#7prefix words before the target phrase and more trailing words",
      "#10alpha beta gamma target delta epsilon zeta eta theta",
    ]);
  });

  it("highlights matches and expands only sections containing the query", () => {
    renderSourceViewer();

    const input = screen.getByLabelText("Search source");
    fireEvent.focus(input);
    fireEvent.change(input, {
      target: { value: "target" },
    });

    const listbox = screen.getByRole("listbox", { name: "Source search results" });
    const dropdownHighlights = listbox.querySelectorAll(".book-search-highlight");
    expect(dropdownHighlights.length).toBeGreaterThan(0);

    const bookHighlights = document.querySelectorAll(".book-tree-scroll .book-search-highlight");
    expect(bookHighlights.length).toBeGreaterThan(0);

    expect(screen.queryByText("this paragraph does not contain the needle")).not.toBeInTheDocument();
  });

  it("allows manual section toggle while search query remains typed", () => {
    renderSourceViewer();

    const input = screen.getByLabelText("Search source");
    fireEvent.focus(input);
    fireEvent.change(input, {
      target: { value: "target" },
    });

    const appendixTitle = screen.getByRole("button", { name: "Appendix" });
    const tree = document.querySelector(".book-tree-scroll") as HTMLElement;

    fireEvent.click(appendixTitle);
    expect(within(tree).queryByText(/alpha beta gamma/i)).not.toBeInTheDocument();

    fireEvent.click(appendixTitle);
    expect(within(tree).getByText(/alpha beta gamma/i)).toBeInTheDocument();
  });

  it("does not show the heading path in an open section", () => {
    renderSourceViewer();

    fireEvent.click(screen.getByRole("button", { name: "Target heading" }));
    const tree = document.querySelector(".book-tree-scroll") as HTMLElement;
    expect(within(tree).getByText("overview text without the keyword")).toBeInTheDocument();
    expect(within(tree).queryByText("Part I")).not.toBeInTheDocument();
    expect(tree.querySelector(".book-section-path")).not.toBeInTheDocument();
  });

  it("keeps original book line breaks in open section text", () => {
    render(
      <SourceViewer
        isOpen
        loading={false}
        error={null}
        sections={[
          {
            metadata: {
              index: 1,
              heading_level: 1,
              title: "List chapter",
              heading_path: "List chapter",
              chunk_type: "section",
            },
            page_content: "- ACC: American College of Cardiology\\n- ACCF: American College of Cardiology Foundation",
          },
        ]}
        sourceUsageIds={new Set()}
        targetSectionIndex={null}
        focusRequestToken={0}
        searchFocusRequestToken={0}
        maximizeRequestToken={0}
        topInset={75}
        maximizedLeftInset={0}
        maximizedRightInset={0}
        onIndexClick={() => undefined}
        onClose={() => undefined}
      enableCompare
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "List chapter" }));
    const paragraph = document.querySelector(".book-tree-content p") as HTMLElement;
    expect(paragraph.textContent).toBe(
      "- ACC: American College of Cardiology\n- ACCF: American College of Cardiology Foundation",
    );
  });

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

  function renderEmbeddedLiterature(files: BookFile[] = nestedDocuments) {
    return render(
      <SourceViewer
        isOpen
        loading={false}
        error={null}
        sections={[]}
        documents={files}
        sourceUsageIds={new Set()}
        targetSectionIndex={null}
        focusRequestToken={0}
        searchFocusRequestToken={0}
        maximizeRequestToken={0}
        topInset={0}
        maximizedLeftInset={0}
        maximizedRightInset={0}
        onIndexClick={() => undefined}
        onClose={() => undefined}
        embedded
        enableCompare
        compareBaseVersion="V1"
        enableLinkedNodes={false}
        enableSectionHistory={false}
      />,
    );
  }

  it("searches the documents tree when sections is empty", async () => {
    renderEmbeddedLiterature([{
      file_name: "Demo",
      version: "V1",
      virtual_path: "data/Demo",
      sections,
    }]);

    const input = screen.getByLabelText("Search source");
    fireEvent.focus(input);
    fireEvent.change(input, { target: { value: "target" } });

    const listbox = screen.getByRole("listbox", { name: "Source search results" });
    expect(within(listbox).getByRole("option", {
      name: /#10\s+alpha beta gamma target delta epsilon zeta eta theta/i,
    })).toBeInTheDocument();
  });

  it("opens nested folders that contain search matches in an embedded pane", () => {
    renderEmbeddedLiterature();

    expect(screen.queryByText("the uniquephrase lives here")).not.toBeInTheDocument();

    const input = screen.getByLabelText("Search source");
    fireEvent.focus(input);
    fireEvent.change(input, { target: { value: "uniquephrase" } });

    const listbox = screen.getByRole("listbox", { name: "Source search results" });
    expect(within(listbox).getByRole("option", { name: /uniquephrase/i })).toBeInTheDocument();

    const tree = document.querySelector(".book-tree-scroll") as HTMLElement;
    expect(tree.querySelector("[data-section-id='Demo/V1/2'] .book-tree-content")).not.toBeNull();
    expect(tree.querySelector(".book-search-highlight")?.textContent).toBe("uniquephrase");
  });

  it("scrolls to the matched phrase when a search result is clicked in an embedded pane", async () => {
    renderEmbeddedLiterature();

    const input = screen.getByLabelText("Search source");
    fireEvent.focus(input);
    fireEvent.change(input, { target: { value: "uniquephrase" } });

    const listbox = screen.getByRole("listbox", { name: "Source search results" });
    fireEvent.click(within(listbox).getByRole("option", { name: /uniquephrase/i }));

    await waitFor(() => {
      expect(document.querySelector(".book-tree-scroll .book-search-highlight")).not.toBeNull();
      expect(HTMLElement.prototype.scrollTo).toHaveBeenCalled();
    });
  });

  it("scrolls to the matched phrase when a search result is clicked", async () => {
    renderSourceViewer();

    const input = screen.getByLabelText("Search source");
    fireEvent.focus(input);
    fireEvent.change(input, {
      target: { value: "target" },
    });

    const listbox = screen.getByRole("listbox", { name: "Source search results" });
    const contentResult = within(listbox).getByRole("option", {
      name: /#10\s+alpha beta gamma target delta epsilon zeta eta theta/i,
    });

    fireEvent.click(contentResult);

    await waitFor(() => {
      expect(document.querySelector(".book-tree-scroll .book-search-highlight")).not.toBeNull();
      expect(HTMLElement.prototype.scrollTo).toHaveBeenCalled();
    });
  });

  it("hides search results when the search control loses focus", () => {
    render(
      <>
        <SourceViewer
          isOpen
          loading={false}
          error={null}
          sections={sections}
          sourceUsageIds={sourceUsageIds}
          targetSectionIndex={null}
          focusRequestToken={0}
          searchFocusRequestToken={0}
          maximizeRequestToken={0}
          topInset={75}
          maximizedLeftInset={0}
          maximizedRightInset={0}
          onIndexClick={() => undefined}
          onClose={() => undefined}
      enableCompare
        />
        <button type="button">Outside</button>
      </>,
    );

    const input = screen.getByLabelText("Search source");
    fireEvent.focus(input);
    fireEvent.change(input, { target: { value: "target" } });
    expect(screen.getByRole("listbox", { name: "Source search results" })).toBeInTheDocument();

    fireEvent.blur(input, { relatedTarget: screen.getByRole("button", { name: "Outside" }) });

    expect(screen.queryByRole("listbox", { name: "Source search results" })).not.toBeInTheDocument();
  });

  it("hides the search control while minimized", () => {
    render(
      <SourceViewer
        isOpen
        loading={false}
        error={null}
        sections={sections}
        sourceUsageIds={sourceUsageIds}
        targetSectionIndex={null}
        focusRequestToken={0}
        searchFocusRequestToken={0}
        maximizeRequestToken={0}
        topInset={75}
        maximizedLeftInset={0}
        maximizedRightInset={0}
        onIndexClick={() => undefined}
        onClose={() => undefined}
      enableCompare
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "Minimize" }));

    expect(screen.queryByLabelText("Search source")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Expand" })).toBeInTheDocument();
  });

  it("drags the window from empty title-bar space, not from search or window buttons", () => {
    renderSourceViewer();

    const bookWindow = document.querySelector(".source-viewer") as HTMLElement;
    const header = document.querySelector(".source-viewer-header") as HTMLElement;
    const startLeft = Number.parseFloat(bookWindow.style.left);
    const startTop = Number.parseFloat(bookWindow.style.top);

    fireEvent.mouseDown(header, { button: 0, clientX: 400, clientY: 90 });
    fireEvent.mouseMove(window, { clientX: 460, clientY: 120 });
    expect(Number.parseFloat(bookWindow.style.left)).toBe(startLeft + 60);
    expect(Number.parseFloat(bookWindow.style.top)).toBe(startTop + 30);
    fireEvent.mouseUp(window);

    fireEvent.mouseDown(screen.getByLabelText("Search source"), { button: 0, clientX: 400, clientY: 90 });
    fireEvent.mouseMove(window, { clientX: 500, clientY: 140 });
    expect(Number.parseFloat(bookWindow.style.left)).toBe(startLeft + 60);
    expect(Number.parseFloat(bookWindow.style.top)).toBe(startTop + 30);
    fireEvent.mouseUp(window);

    fireEvent.mouseDown(screen.getByRole("button", { name: "Close" }), { button: 0, clientX: 400, clientY: 90 });
    fireEvent.mouseMove(window, { clientX: 520, clientY: 160 });
    expect(Number.parseFloat(bookWindow.style.left)).toBe(startLeft + 60);
    expect(Number.parseFloat(bookWindow.style.top)).toBe(startTop + 30);
  });

  it("only shows source buttons for sections that are used by nodes", () => {
    renderSourceViewer();

    expect(screen.getByTestId("book-linked-nodes-2")).toHaveTextContent("Show Linked Nodes");
    expect(screen.getByTestId("book-linked-nodes-10")).toHaveTextContent("Show Linked Nodes");
    expect(screen.queryByTestId("book-linked-nodes-7")).not.toBeInTheDocument();
    expect(screen.queryByTestId("book-linked-nodes-20")).not.toBeInTheDocument();
  });

  it("shrinks the search control before hiding it on narrower windows", () => {
    setViewportSize(560, 900);

    renderSourceViewer();

    const searchControl = screen.getByLabelText("Search source").closest(".source-viewer-search");
    expect(searchControl).toHaveStyle({ width: "152px" });
  });

  it("temporarily hides the search control when the window is too narrow", () => {
    setViewportSize(500, 900);

    renderSourceViewer();

    expect(screen.queryByLabelText("Search source")).not.toBeInTheDocument();
  });

  it("focuses and selects the search input when a focus request token changes", async () => {
    const { rerender } = render(
      <SourceViewer
        isOpen
        loading={false}
        error={null}
        sections={sections}
        sourceUsageIds={sourceUsageIds}
        targetSectionIndex={null}
        focusRequestToken={0}
        searchFocusRequestToken={0}
        maximizeRequestToken={0}
        topInset={75}
        maximizedLeftInset={0}
        maximizedRightInset={0}
        onIndexClick={() => undefined}
        onClose={() => undefined}
      enableCompare
      />,
    );

    rerender(
      <SourceViewer
        isOpen
        loading={false}
        error={null}
        sections={sections}
        sourceUsageIds={sourceUsageIds}
        targetSectionIndex={null}
        focusRequestToken={0}
        searchFocusRequestToken={1}
        maximizeRequestToken={0}
        topInset={75}
        maximizedLeftInset={0}
        maximizedRightInset={0}
        onIndexClick={() => undefined}
        onClose={() => undefined}
      enableCompare
      />,
    );

    await waitFor(() => {
      const currentInput = screen.getAllByLabelText("Search source").at(-1) as HTMLInputElement;
      expect(currentInput).toHaveFocus();
    });
  });

  it("renders foldable source folders and hides compare when only one version exists", () => {
    const documents: BookFile[] = [
      {
        file_name: "BookA",
        version: "V1",
        virtual_path: "data/BookA",
        versions: ["V1"],
        sections: [
          {
            metadata: {
              index: 0,
              heading_level: 1,
              title: "Intro A",
              heading_path: "Intro A",
              chunk_type: "section",
              source_id: "BookA/V1/0",
              file_name: "BookA",
              version: "V1",
            },
            page_content: "alpha",
          },
        ],
        sections_by_version: {},
      },
      {
        file_name: "BookB",
        version: "V1",
        virtual_path: "data/BookB",
        versions: ["V1"],
        sections: [
          {
            metadata: {
              index: 0,
              heading_level: 1,
              title: "Intro B",
              heading_path: "Intro B",
              chunk_type: "section",
              source_id: "BookB/V1/0",
              file_name: "BookB",
              version: "V1",
            },
            page_content: "beta",
          },
        ],
      },
    ];

    render(
      <SourceViewer
        isOpen
        loading={false}
        error={null}
        sections={[...documents[0].sections, ...documents[1].sections]}
        documents={documents}
        sourceUsageIds={new Set(["BookA/V1/0"])}
        targetSectionIndex={null}
        focusRequestToken={0}
        searchFocusRequestToken={0}
        maximizeRequestToken={0}
        topInset={75}
        maximizedLeftInset={0}
        maximizedRightInset={0}
        onIndexClick={() => undefined}
        onClose={() => undefined}
      enableCompare
      />,
    );

    expect(screen.getByRole("button", { name: "BookA" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "BookB" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Compare to" })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "BookB" }));
    expect(screen.queryByText("beta")).not.toBeInTheDocument();
  });

  it("compares two versions side by side and clears with x", async () => {
    const v1: BookSection = {
      metadata: {
        index: 0,
        heading_level: 1,
        title: "Introduction",
        heading_path: "Introduction",
        chunk_type: "section",
        source_id: "BookA/V1/0",
        file_name: "BookA",
        version: "V1",
      },
      page_content: "old claim about STEMI",
    };
    const v2: BookSection = {
      metadata: {
        index: 0,
        heading_level: 1,
        title: "Introduction",
        heading_path: "Introduction",
        chunk_type: "section",
        source_id: "BookA/V2/0",
        file_name: "BookA",
        version: "V2",
      },
      page_content: "new claim about STEMI",
    };
    const documents: BookFile[] = [
      {
        file_name: "BookA",
        version: "V2",
        virtual_path: "data/BookA",
        versions: ["V1", "V2"],
        sections: [v2],
        sections_by_version: { V1: [v1], V2: [v2] },
      },
    ];

    render(
      <SourceViewer
        isOpen
        loading={false}
        error={null}
        sections={[v2]}
        documents={documents}
        sourceUsageIds={new Set()}
        targetSectionIndex={null}
        focusRequestToken={0}
        searchFocusRequestToken={0}
        maximizeRequestToken={0}
        topInset={75}
        maximizedLeftInset={0}
        maximizedRightInset={0}
        onIndexClick={() => undefined}
        onClose={() => undefined}
      enableCompare
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "Introduction" }));
    const introNode = screen.getByRole("button", { name: "Introduction" }).closest(".book-tree-node") as HTMLElement;
    await clickCompare(introNode);
    expect(document.querySelector(".book-diff")).toBeInTheDocument();
    expect(document.querySelector(".book-diff-del")?.textContent).toMatch(/old/);
    expect(document.querySelector(".book-diff-add")?.textContent).toMatch(/new/);
    expect(screen.getByTestId("book-diff-stat-BookA/V2/0")).toHaveTextContent("+3-3");

    fireEvent.click(within(introNode).getByRole("button", { name: "Turn off version comparison" }));
    expect(document.querySelector(".book-diff")).not.toBeInTheDocument();
    expect(screen.queryByTestId("book-diff-stat-BookA/V2/0")).not.toBeInTheDocument();
    expect(screen.getByText("new claim about STEMI")).toBeInTheDocument();
  });

  it("overwrites child comparisons only when Compare is clicked, and clears them all on x", async () => {
    function makeSection(
      title: string,
      index: number,
      level: number,
      path: string,
      version: string,
      content: string,
    ): BookSection {
      return {
        metadata: {
          index,
          heading_level: level,
          title,
          heading_path: path,
          chunk_type: "section",
          source_id: `BookA/${version}/${index}`,
          file_name: "BookA",
          version,
        },
        page_content: content,
      };
    }

    const parentPath = "Chapter";
    const childPath = "Chapter > Details";
    const parentV1 = makeSection("Chapter", 0, 1, parentPath, "V1", "p1");
    const childV1 = makeSection("Details", 1, 2, childPath, "V1", "c1");
    const parentV2 = makeSection("Chapter", 0, 1, parentPath, "V2", "p2");
    const childV2 = makeSection("Details", 1, 2, childPath, "V2", "c2");
    const parentV3 = makeSection("Chapter", 0, 1, parentPath, "V3", "p3");
    const childV3 = makeSection("Details", 1, 2, childPath, "V3", "c3");

    render(
      <SourceViewer
        isOpen
        loading={false}
        error={null}
        sections={[parentV3, childV3]}
        documents={[
          {
            file_name: "BookA",
            version: "V3",
            virtual_path: "data/BookA",
            versions: ["V1", "V2", "V3"],
            sections: [parentV3, childV3],
            sections_by_version: {
              V1: [parentV1, childV1],
              V2: [parentV2, childV2],
              V3: [parentV3, childV3],
            },
          },
        ]}
        sourceUsageIds={new Set()}
        targetSectionIndex={null}
        focusRequestToken={0}
        searchFocusRequestToken={0}
        maximizeRequestToken={0}
        topInset={75}
        maximizedLeftInset={0}
        maximizedRightInset={0}
        onIndexClick={() => undefined}
        onClose={() => undefined}
      enableCompare
      />,
    );

    function compareRowFor(title: string): HTMLElement {
      const titleButton = screen.getByRole("button", { name: title });
      const node = titleButton.closest(".book-tree-node") as HTMLElement;
      return node.querySelector(":scope > .book-tree-content > .book-section-path-row") as HTMLElement;
    }

    fireEvent.click(screen.getByRole("button", { name: "Chapter" }));
    fireEvent.click(screen.getByRole("button", { name: "Details" }));

    const childRow = compareRowFor("Details");
    await clickCompare(childRow);
    expect(within(childRow).getByLabelText("Compare to version")).toHaveValue("V2");
    expect(within(childRow).queryByLabelText("Compare left version")).not.toBeInTheDocument();
    expect(Array.from(within(childRow).getByLabelText("Compare to version").querySelectorAll("option")).map((option) => option.textContent)).toEqual(["V1", "V2"]);

    const parentRow = compareRowFor("Chapter");
    fireEvent.change(within(parentRow).getByLabelText("Compare to version"), { target: { value: "V1" } });
    expect(within(childRow).getByLabelText("Compare to version")).toHaveValue("V2");

    await clickCompare(parentRow);
    const childRowAfterParentCompare = compareRowFor("Details");
    const parentRowAfterCompare = compareRowFor("Chapter");
    expect(within(parentRowAfterCompare).queryByRole("button", { name: "Compare to" })).not.toBeInTheDocument();
    expect(within(parentRowAfterCompare).getByRole("button", { name: "Turn off version comparison" })).toBeInTheDocument();
    expect(within(childRowAfterParentCompare).queryByRole("button", { name: "Compare to" })).not.toBeInTheDocument();
    expect(within(childRowAfterParentCompare).getByRole("button", { name: "Turn off version comparison" })).toBeInTheDocument();
    expect(within(childRowAfterParentCompare).getByLabelText("Compare to version")).toHaveValue("V1");

    fireEvent.change(within(childRowAfterParentCompare).getByLabelText("Compare to version"), { target: { value: "V2" } });
    expect(within(childRowAfterParentCompare).getByLabelText("Compare to version")).toHaveValue("V2");
    expect(within(parentRowAfterCompare).getByLabelText("Compare to version")).toHaveValue("V1");

    fireEvent.click(within(childRowAfterParentCompare).getByRole("button", { name: "Turn off version comparison" }));
    const childRowAfterChildClear = compareRowFor("Details");
    const parentRowAfterChildClear = compareRowFor("Chapter");
    expect(within(childRowAfterChildClear).getByRole("button", { name: "Compare to" })).toBeInTheDocument();
    expect(within(childRowAfterChildClear).queryByRole("button", { name: "Turn off version comparison" })).not.toBeInTheDocument();
    expect(within(parentRowAfterChildClear).getByRole("button", { name: "Turn off version comparison" })).toBeInTheDocument();
    expect(within(parentRowAfterChildClear).queryByRole("button", { name: "Compare to" })).not.toBeInTheDocument();
    const detailsNode = screen.getByRole("button", { name: "Details" }).closest(".book-tree-node") as HTMLElement;
    expect(detailsNode.querySelector(":scope > .book-tree-content > .book-diff")).not.toBeInTheDocument();
    expect(
      parentRowAfterChildClear.closest(".book-tree-node")?.querySelector(":scope > .book-tree-content > .book-diff"),
    ).toBeInTheDocument();

    fireEvent.click(within(parentRowAfterChildClear).getByRole("button", { name: "Turn off version comparison" }));
    const childRowAfterClear = compareRowFor("Details");
    const parentRowAfterClear = compareRowFor("Chapter");
    expect(within(parentRowAfterClear).queryByRole("button", { name: "Turn off version comparison" })).not.toBeInTheDocument();
    expect(within(childRowAfterClear).queryByRole("button", { name: "Turn off version comparison" })).not.toBeInTheDocument();
    expect(parentRowAfterClear.closest(".book-tree-node")?.querySelector(".book-diff")).not.toBeInTheDocument();
  });

  it("shows GitHub-style character diff counts for a section's own text only", async () => {
    const parentPath = "THE IMPORTANCE OF ST SEGMENT DEVIATION";
    const childPath = `${parentPath} > Details`;
    const parentV1: BookSection = {
      metadata: {
        index: 0,
        heading_level: 1,
        title: parentPath,
        heading_path: parentPath,
        chunk_type: "section",
        source_id: "BookA/V1/0",
        file_name: "BookA",
        version: "V1",
      },
      page_content: "abc",
    };
    const childV1: BookSection = {
      metadata: {
        index: 1,
        heading_level: 2,
        title: "Details",
        heading_path: childPath,
        chunk_type: "section",
        source_id: "BookA/V1/1",
        file_name: "BookA",
        version: "V1",
      },
      page_content: "xxxxxxxxxx",
    };
    const parentV2: BookSection = {
      ...parentV1,
      metadata: { ...parentV1.metadata, version: "V2", source_id: "BookA/V2/0" },
      page_content: "abcde",
    };
    const childV2: BookSection = {
      ...childV1,
      metadata: { ...childV1.metadata, version: "V2", source_id: "BookA/V2/1" },
      page_content: "yyyyyyyyyy",
    };

    render(
      <SourceViewer
        isOpen
        loading={false}
        error={null}
        sections={[parentV2, childV2]}
        documents={[
          {
            file_name: "BookA",
            version: "V2",
            virtual_path: "data/BookA",
            versions: ["V1", "V2"],
            sections: [parentV2, childV2],
            sections_by_version: {
              V1: [parentV1, childV1],
              V2: [parentV2, childV2],
            },
          },
        ]}
        sourceUsageIds={new Set()}
        targetSectionIndex={null}
        focusRequestToken={0}
        searchFocusRequestToken={0}
        maximizeRequestToken={0}
        topInset={75}
        maximizedLeftInset={0}
        maximizedRightInset={0}
        onIndexClick={() => undefined}
        onClose={() => undefined}
      enableCompare
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: parentPath }));
    const parentNode = screen.getByRole("button", { name: parentPath }).closest(".book-tree-node") as HTMLElement;
    await clickCompare(parentNode);

    const parentStat = screen.getByTestId("book-diff-stat-BookA/V2/0");
    expect(parentStat).toHaveTextContent("+5-3");
    expect(parentStat.querySelector(".book-diff-stat-add")).toHaveTextContent("+5");
    expect(parentStat.querySelector(".book-diff-stat-del")).toHaveTextContent("-3");
    expect(screen.queryByTestId("book-diff-stat-BookA/V2/1")).not.toBeInTheDocument();

    const requestedAfterParent = vi.mocked(fetchBookDiff).mock.calls.flatMap((call) => call[0].sectionKeys ?? []);
    expect(requestedAfterParent).toContain(parentPath);
    expect(requestedAfterParent).not.toContain(childPath);

    fireEvent.click(screen.getByRole("button", { name: "Details" }));
    const childNode = screen.getByRole("button", { name: "Details" }).closest(".book-tree-node") as HTMLElement;
    await waitFor(() => {
      expect(childNode.querySelector(".book-diff")).toBeInTheDocument();
    });
    const childStat = screen.getByTestId("book-diff-stat-BookA/V2/1");
    expect(childStat).toHaveTextContent("+10-10");
    expect(parentStat).toHaveTextContent("+5-3");
    expect(vi.mocked(fetchBookDiff).mock.calls.flatMap((call) => call[0].sectionKeys ?? [])).toContain(childPath);

    const callsAfterChildOpen = vi.mocked(fetchBookDiff).mock.calls.length;
    fireEvent.click(screen.getByRole("button", { name: "Details" }));
    fireEvent.click(screen.getByRole("button", { name: "Details" }));
    await waitFor(() => {
      const reopened = screen.getByRole("button", { name: "Details" }).closest(".book-tree-node") as HTMLElement;
      expect(reopened.querySelector(".book-diff")).toBeInTheDocument();
    });
    expect(vi.mocked(fetchBookDiff).mock.calls.length).toBe(callsAfterChildOpen);
  });

  it("counts every word of an entirely deleted section as removals", async () => {
    const parentPath = "Chapter";
    const childPath = "Chapter > Removed subsection";
    const deletedText = "alpha beta gamma delta";
    const parentV1: BookSection = {
      metadata: {
        index: 0,
        heading_level: 1,
        title: "Chapter",
        heading_path: parentPath,
        chunk_type: "section",
        source_id: "BookA/V1/0",
        file_name: "BookA",
        version: "V1",
      },
      page_content: "keep me",
    };
    const childV1: BookSection = {
      metadata: {
        index: 1,
        heading_level: 2,
        title: "Removed subsection",
        heading_path: childPath,
        chunk_type: "section",
        source_id: "BookA/V1/1",
        file_name: "BookA",
        version: "V1",
      },
      page_content: deletedText,
    };
    const parentV2: BookSection = {
      ...parentV1,
      metadata: { ...parentV1.metadata, version: "V2", source_id: "BookA/V2/0" },
    };

    render(
      <SourceViewer
        isOpen
        loading={false}
        error={null}
        sections={[parentV2]}
        documents={[
          {
            file_name: "BookA",
            version: "V2",
            virtual_path: "data/BookA",
            versions: ["V1", "V2"],
            sections: [parentV2],
            sections_by_version: {
              V1: [parentV1, childV1],
              V2: [parentV2],
            },
          },
        ]}
        sourceUsageIds={new Set()}
        targetSectionIndex={null}
        focusRequestToken={0}
        searchFocusRequestToken={0}
        maximizeRequestToken={0}
        topInset={75}
        maximizedLeftInset={0}
        maximizedRightInset={0}
        onIndexClick={() => undefined}
        onClose={() => undefined}
      enableCompare
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "Chapter" }));
    const parentNode = screen.getByRole("button", { name: "Chapter" }).closest(".book-tree-node") as HTMLElement;
    await clickCompare(parentNode);

    expect(screen.getByText("Removed subsection")).toBeInTheDocument();
    expect(screen.queryByTestId("book-diff-stat-BookA/V2/0")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Removed subsection" }));
    await waitFor(() => {
      expect(screen.getByTestId("book-diff-stat-BookA/V1/1")).toHaveTextContent(`-${deletedText.length}`);
    });
    expect(screen.queryByTestId("book-diff-stat-BookA/V2/0")).not.toBeInTheDocument();
  });

  it("excludes the selected version from the compare-to dropdown", () => {
    const v1: BookSection = {
      metadata: {
        index: 0,
        heading_level: 1,
        title: "Introduction",
        heading_path: "Introduction",
        chunk_type: "section",
        source_id: "BookA/V1/0",
        file_name: "BookA",
        version: "V1",
      },
      page_content: "old",
    };
    const v2: BookSection = {
      ...v1,
      metadata: { ...v1.metadata, version: "V2", source_id: "BookA/V2/0" },
      page_content: "new",
    };
    render(
      <SourceViewer
        isOpen
        loading={false}
        error={null}
        sections={[v2]}
        documents={[
          {
            file_name: "BookA",
            version: "V2",
            virtual_path: "data/BookA",
            versions: ["V1", "V2"],
            sections: [v2],
            sections_by_version: { V1: [v1], V2: [v2] },
          },
        ]}
        sourceUsageIds={new Set()}
        targetSectionIndex={null}
        focusRequestToken={0}
        searchFocusRequestToken={0}
        maximizeRequestToken={0}
        topInset={75}
        maximizedLeftInset={0}
        maximizedRightInset={0}
        onIndexClick={() => undefined}
        onClose={() => undefined}
      enableCompare
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "Introduction" }));
    const introNode = document.querySelector('[data-section-id="BookA/V2/0"]') as HTMLElement;
    const targetSelect = within(introNode).getByLabelText("Compare to version") as HTMLSelectElement;
    expect(Array.from(targetSelect.options).map((option) => option.value)).toEqual(["V1"]);
    expect(targetSelect.value).toBe("V1");
    expect(within(introNode).getByRole("button", { name: "Compare to" })).toBeEnabled();
    expect(document.querySelector(".book-diff")).not.toBeInTheDocument();
  });

  it("renders cite commands as hyperlinks and hides the raw markup", () => {
    const intro: BookSection = {
      metadata: {
        index: 0,
        heading_level: 1,
        title: "Introduction",
        heading_path: "Introduction",
        chunk_type: "section",
        source_id: "BookA/V2/0",
        file_name: "BookA",
        version: "V2",
      },
      page_content: "Clinical descriptions appeared. \\cite{2,3} Later work followed.",
    };
    const references: BookSection = {
      metadata: {
        index: 1,
        heading_level: 1,
        title: "References",
        heading_path: "References",
        chunk_type: "section",
        source_id: "BookA/V2/1",
        file_name: "BookA",
        version: "V2",
      },
      page_content: "\\article{2} Herrick 1912.\n\\article{3} Friedberg 1939.",
    };
    render(
      <SourceViewer
        isOpen
        loading={false}
        error={null}
        sections={[intro, references]}
        documents={[{
          file_name: "BookA",
          version: "V2",
          virtual_path: "data/BookA",
          versions: ["V2"],
          sections: [intro, references],
          sections_by_version: { V2: [intro, references] },
        }]}
        sourceUsageIds={new Set()}
        targetSectionIndex={null}
        focusRequestToken={0}
        searchFocusRequestToken={0}
        maximizeRequestToken={0}
        topInset={75}
        maximizedLeftInset={0}
        maximizedRightInset={0}
        onIndexClick={() => undefined}
        onClose={() => undefined}
      enableCompare
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "Introduction" }));
    expect(screen.queryByText("\\cite{2,3}")).not.toBeInTheDocument();
    expect(screen.getByTestId("book-cite-2")).toHaveTextContent("2");
    expect(screen.getByTestId("book-cite-3")).toHaveTextContent("3");
    fireEvent.click(screen.getByTestId("book-cite-2"));
    expect(screen.getByRole("button", { name: "References" }).closest(".book-tree-node")).toHaveClass("active");
  });

  it("opens a targeted article when requested from outside the book", () => {
    const intro: BookSection = {
      metadata: {
        index: 0,
        heading_level: 1,
        title: "Introduction",
        heading_path: "Introduction",
        chunk_type: "section",
        source_id: "BookA/V2/0",
        file_name: "BookA",
        version: "V2",
      },
      page_content: "Clinical descriptions appeared. \\cite{2} Later work followed.",
    };
    const references: BookSection = {
      metadata: {
        index: 1,
        heading_level: 1,
        title: "References",
        heading_path: "References",
        chunk_type: "section",
        source_id: "BookA/V2/1",
        file_name: "BookA",
        version: "V2",
      },
      page_content: "\\article{2} Herrick 1912.",
    };
    render(
      <SourceViewer
        isOpen
        loading={false}
        error={null}
        sections={[intro, references]}
        documents={[{
          file_name: "BookA",
          version: "V2",
          virtual_path: "data/BookA",
          versions: ["V2"],
          sections: [intro, references],
          sections_by_version: { V2: [intro, references] },
        }]}
        sourceUsageIds={new Set()}
        targetSectionIndex={1}
        targetSourceId="BookA/V2/1"
        targetArticleId="2"
        focusRequestToken={1}
        searchFocusRequestToken={0}
        maximizeRequestToken={0}
        topInset={75}
        maximizedLeftInset={0}
        maximizedRightInset={0}
        onIndexClick={() => undefined}
        onClose={() => undefined}
      enableCompare
      />,
    );

    expect(screen.getByRole("button", { name: "References" }).closest(".book-tree-node")).toHaveClass("active");
    expect(screen.getByTestId("book-article-2")).toBeInTheDocument();
    expect(screen.getByTestId("book-article-2")).toHaveTextContent("[2]");
  });

  it("opens a chapter picker when an article is cited from multiple sections", () => {
    const first: BookSection = {
      metadata: {
        index: 0,
        heading_level: 1,
        title: "Introduction",
        heading_path: "Introduction",
        chunk_type: "section",
        source_id: "BookA/V2/0",
        file_name: "BookA",
        version: "V2",
      },
      page_content: "See \\cite{2}",
    };
    const second: BookSection = {
      metadata: {
        index: 1,
        heading_level: 1,
        title: "Methods",
        heading_path: "Methods",
        chunk_type: "section",
        source_id: "BookA/V2/1",
        file_name: "BookA",
        version: "V2",
      },
      page_content: "Also \\cite{2}",
    };
    const references: BookSection = {
      metadata: {
        index: 2,
        heading_level: 1,
        title: "References",
        heading_path: "References",
        chunk_type: "section",
        source_id: "BookA/V2/2",
        file_name: "BookA",
        version: "V2",
      },
      page_content: "\\article{2} Herrick 1912.",
    };
    render(
      <SourceViewer
        isOpen
        loading={false}
        error={null}
        sections={[first, second, references]}
        documents={[{
          file_name: "BookA",
          version: "V2",
          virtual_path: "data/BookA",
          versions: ["V2"],
          sections: [first, second, references],
          sections_by_version: { V2: [first, second, references] },
        }]}
        sourceUsageIds={new Set()}
        targetSectionIndex={null}
        focusRequestToken={0}
        searchFocusRequestToken={0}
        maximizeRequestToken={0}
        topInset={75}
        maximizedLeftInset={0}
        maximizedRightInset={0}
        onIndexClick={() => undefined}
        onClose={() => undefined}
      enableCompare
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "References" }));
    fireEvent.click(screen.getByTestId("book-article-2"));
    const picker = screen.getByTestId("book-citation-picker");
    expect(within(picker).getByRole("option", { name: "Introduction" })).toBeInTheDocument();
    expect(within(picker).getByRole("option", { name: "Methods" })).toBeInTheDocument();
  });

  it("shows formatted section use history at the bottom of a section", () => {
    render(
      <SourceViewer
        isOpen
        loading={false}
        error={null}
        sections={[
          {
            metadata: {
              index: 24,
              heading_level: 1,
              title: "Occlusion Proximal to the First Septal",
              heading_path: "Occlusion Proximal",
              chunk_type: "section",
              source_id: "ECG_Emergency_Decision_Making/V2/24",
            },
            page_content: "Very proximal LAD occlusion text.",
            agent_reasoning: [
              {
                role: "created",
                content: "",
                details: {
                  kind: "node_history",
                  op: "created",
                  node: "Proximal_LAD_occlusion",
                  graph_writes: ["Proximal_LAD_occlusion"],
                  quote_spans: ["ST elevation vector toward the base."],
                  updated_at: "2026-09-09T22:06:48+00:00",
                },
              },
              {
                role: "created",
                content: "",
                details: {
                  kind: "node_history",
                  op: "created",
                  node: "Very_proximal_LAD_basal_ischemia",
                  graph_writes: ["Very_proximal_LAD_basal_ischemia"],
                  quote_spans: ["Aligns with the basal pattern."],
                  updated_at: "2026-09-09T22:07:48+00:00",
                },
              },
            ],
          },
        ]}
        sourceUsageIds={new Set()}
        targetSectionIndex={null}
        focusRequestToken={0}
        searchFocusRequestToken={0}
        maximizeRequestToken={0}
        topInset={75}
        maximizedLeftInset={0}
        maximizedRightInset={0}
        onIndexClick={() => undefined}
        onClose={() => undefined}
      enableCompare
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "Occlusion Proximal to the First Septal" }));
    const toggle = screen.getByRole("button", { name: /Show section use history/i });
    expect(within(toggle).getByText("2 writes")).toBeInTheDocument();
    expect(screen.queryByText("Proximal_LAD_occlusion")).not.toBeInTheDocument();

    fireEvent.click(toggle);

    const writes = screen.getAllByTestId("book-reasoning-edit");
    expect(writes).toHaveLength(2);
    expect(within(writes[0]).getByText("Created")).toBeInTheDocument();
    expect(within(writes[0]).getByText("Proximal_LAD_occlusion")).toBeInTheDocument();
    expect(within(writes[0]).getByText(/ST elevation vector toward the base/)).toBeInTheDocument();
    expect(screen.queryByText("visit_id")).not.toBeInTheDocument();
    expect(screen.queryByText("LAD proximal site ECG predicates")).not.toBeInTheDocument();

    expect(within(writes[1]).getByText("Very_proximal_LAD_basal_ischemia")).toBeInTheDocument();
    expect(within(writes[1]).getByText("Aligns with the basal pattern.")).toBeInTheDocument();
  });

  it("lists a write without an extra unfold triangle", () => {
    render(
      <SourceViewer
        isOpen
        loading={false}
        error={null}
        sections={[
          {
            metadata: {
              index: 24,
              heading_level: 1,
              title: "Occlusion Proximal to the First Septal",
              heading_path: "Occlusion Proximal",
              chunk_type: "section",
              source_id: "ECG_Emergency_Decision_Making/V2/24",
            },
            page_content: "Very proximal LAD occlusion text.",
            agent_reasoning: [
              {
                role: "created",
                content: "",
                details: {
                  kind: "node_history",
                  op: "created",
                  node: "Proximal_LAD_occlusion",
                  graph_writes: ["Proximal_LAD_occlusion"],
                  quote_spans: ["ST elevation vector toward the base."],
                  updated_at: "2026-09-09T22:06:48+00:00",
                },
              },
            ],
          },
        ]}
        sourceUsageIds={new Set()}
        targetSectionIndex={null}
        focusRequestToken={0}
        searchFocusRequestToken={0}
        maximizeRequestToken={0}
        topInset={75}
        maximizedLeftInset={0}
        maximizedRightInset={0}
        onIndexClick={() => undefined}
        onClose={() => undefined}
      enableCompare
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "Occlusion Proximal to the First Septal" }));
    fireEvent.click(screen.getByRole("button", { name: /Show section use history/i }));

    const write = screen.getByTestId("book-reasoning-edit");
    expect(within(write).getByText("Proximal_LAD_occlusion")).toBeInTheDocument();
    expect(within(write).getByText("ST elevation vector toward the base.")).toBeInTheDocument();
    expect(screen.queryByTestId("book-reasoning-visit-toggle-0")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Expand visit|Collapse visit/ })).not.toBeInTheDocument();
  });

  it("unfolds section history then centers the matching history hit", async () => {
    HTMLElement.prototype.scrollTo = vi.fn();
    render(
      <SourceViewer
        isOpen
        loading={false}
        error={null}
        sections={[
          {
            metadata: {
              index: 8,
              heading_level: 1,
              title: "Myocardial injury",
              heading_path: "Myocardial injury",
              chunk_type: "section",
              source_id: "book/V2/8",
            },
            page_content: "Body text without the chip phrase.",
            agent_reasoning: [
              {
                role: "created",
                content: "Create the myocardial injury diagnosis named by the source.",
                details: {
                  kind: "node_history",
                  op: "created",
                  purpose: "myocardial_injury",
                  graph_writes: ["myocardial_injury"],
                  quote_spans: ["The term myocardial injury should be used when there is evidence of elevated cardiac troponin values."],
                  updated_at: "2026-09-14T20:36:00+00:00",
                },
              },
            ],
          },
        ]}
        sourceUsageIds={new Set()}
        targetSectionIndex={null}
        focusRequestToken={0}
        searchFocusRequestToken={0}
        maximizeRequestToken={0}
        topInset={75}
        maximizedLeftInset={0}
        maximizedRightInset={0}
        onIndexClick={() => undefined}
        onClose={() => undefined}
      />,
    );

    const input = screen.getByLabelText("Search source");
    fireEvent.focus(input);
    fireEvent.change(input, { target: { value: "Created myocardial_injury" } });
    fireEvent.click(screen.getByRole("button", { name: /Section use history: Exclude/i }));

    const listbox = screen.getByRole("listbox", { name: "Source search results" });
    const historyResult = within(listbox).getByRole("option", { name: /\[History\].*Created myocardial_injury/i });
    expect(screen.queryByRole("button", { name: /Hide section use history/i })).not.toBeInTheDocument();

    fireEvent.click(historyResult);

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Hide section use history/i })).toBeInTheDocument();
      expect(document.querySelector(".book-search-highlight")).not.toBeNull();
      expect(HTMLElement.prototype.scrollTo).toHaveBeenCalled();
    });

    fireEvent.change(input, { target: { value: "20:36" } });
    expect(screen.getByText("No matches found.")).toBeInTheDocument();
  });

  it("sends graph-write names to focus that node", () => {
    const onGraphWriteClick = vi.fn();
    render(
      <SourceViewer
        isOpen
        loading={false}
        error={null}
        sections={[
          {
            metadata: {
              index: 24,
              heading_level: 1,
              title: "Occlusion Proximal to the First Septal",
              heading_path: "Occlusion Proximal",
              chunk_type: "section",
              source_id: "ECG_Emergency_Decision_Making/V2/24",
            },
            page_content: "Very proximal LAD occlusion text.",
            agent_reasoning: [
              {
                role: "created",
                content: "",
                details: {
                  kind: "node_history",
                  op: "created",
                  node: "Proximal_LAD_occlusion",
                  graph_writes: ["Proximal_LAD_occlusion"],
                  quote_spans: ["ST elevation vector toward the base."],
                },
              },
            ],
          },
        ]}
        sourceUsageIds={new Set()}
        targetSectionIndex={null}
        focusRequestToken={0}
        searchFocusRequestToken={0}
        maximizeRequestToken={0}
        topInset={75}
        maximizedLeftInset={0}
        maximizedRightInset={0}
        onIndexClick={() => undefined}
        onGraphWriteClick={onGraphWriteClick}
        onClose={() => undefined}
      enableCompare
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "Occlusion Proximal to the First Septal" }));
    fireEvent.click(screen.getByRole("button", { name: /Show section use history/i }));
    fireEvent.click(screen.getByRole("button", { name: "Proximal_LAD_occlusion" }));
    expect(onGraphWriteClick).toHaveBeenCalledWith("Proximal_LAD_occlusion");
  });

  it("pins a graph-write node on double-click and searches children on middle-click", () => {
    const onGraphWriteClick = vi.fn();
    const onGraphWriteDoubleClick = vi.fn();
    const onGraphWriteMiddleClick = vi.fn();
    render(
      <SourceViewer
        isOpen
        loading={false}
        error={null}
        sections={[
          {
            metadata: {
              index: 24,
              heading_level: 1,
              title: "Occlusion Proximal to the First Septal",
              heading_path: "Occlusion Proximal",
              chunk_type: "section",
              source_id: "ECG_Emergency_Decision_Making/V2/24",
            },
            page_content: "Very proximal LAD occlusion text.",
            agent_reasoning: [
              {
                role: "created",
                content: "",
                details: {
                  kind: "node_history",
                  op: "created",
                  node: "Proximal_LAD_occlusion",
                  graph_writes: ["Proximal_LAD_occlusion"],
                  quote_spans: ["ST elevation vector toward the base."],
                },
              },
            ],
          },
        ]}
        sourceUsageIds={new Set()}
        targetSectionIndex={null}
        focusRequestToken={0}
        searchFocusRequestToken={0}
        maximizeRequestToken={0}
        topInset={75}
        maximizedLeftInset={0}
        maximizedRightInset={0}
        onIndexClick={() => undefined}
        onGraphWriteClick={onGraphWriteClick}
        onGraphWriteDoubleClick={onGraphWriteDoubleClick}
        onGraphWriteMiddleClick={onGraphWriteMiddleClick}
        onClose={() => undefined}
        enableCompare
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "Occlusion Proximal to the First Septal" }));
    fireEvent.click(screen.getByRole("button", { name: /Show section use history/i }));

    const nodeButton = screen.getByTestId("book-reasoning-visit-write");
    fireEvent.doubleClick(nodeButton);
    expect(onGraphWriteDoubleClick).toHaveBeenCalledWith("Proximal_LAD_occlusion");

    onGraphWriteClick.mockClear();
    fireEvent.mouseDown(nodeButton, { button: 1 });
    expect(onGraphWriteMiddleClick).toHaveBeenCalledWith("Proximal_LAD_occlusion");
    expect(onGraphWriteClick).not.toHaveBeenCalled();
  });
  it("shows the empty state instead of the tree when no graph is loaded", () => {
    render(
      <SourceViewer
        isOpen
        loading={false}
        error={null}
        sections={[]}
        documents={[]}
        sourceUsageIds={new Set()}
        targetSectionIndex={null}
        focusRequestToken={0}
        searchFocusRequestToken={0}
        maximizeRequestToken={0}
        topInset={75}
        maximizedLeftInset={0}
        maximizedRightInset={0}
        onIndexClick={() => undefined}
        onClose={() => undefined}
        emptyMessage="No knowledge graph is loaded."
      />,
    );
    expect(screen.getByTestId("source-viewer-empty")).toHaveTextContent("No knowledge graph is loaded.");
    expect(screen.queryByRole("button", { name: "Literature" })).not.toBeInTheDocument();
  });

  it("labels each source with the edition the graph used", () => {
    const documents: BookFile[] = [
      {
        file_name: "BookA",
        version: "V2",
        virtual_path: "data/BookA",
        versions: ["V1", "V2"],
        sections: [{ ...sections[0], metadata: { ...sections[0].metadata, source_id: "BookA/V2/10" } }],
      },
    ];
    render(
      <SourceViewer
        isOpen
        loading={false}
        error={null}
        sections={[]}
        documents={documents}
        sourceUsageIds={new Set()}
        targetSectionIndex={null}
        focusRequestToken={0}
        searchFocusRequestToken={0}
        maximizeRequestToken={0}
        topInset={75}
        maximizedLeftInset={0}
        maximizedRightInset={0}
        onIndexClick={() => undefined}
        onClose={() => undefined}
        enableCompare={false}
      />,
    );
    const badge = screen.getByTestId("book-file-version");
    expect(badge).toHaveTextContent("V2");
    expect(badge.getAttribute("title")).toContain("V1, V2");
    expect(screen.getByRole("button", { name: "BookA" })).toBeInTheDocument();
    expect(screen.queryByTestId("source-viewer-empty")).not.toBeInTheDocument();
  });
  describe("version dropdown", () => {
    const option = (version: string, extra: Partial<BookVersionOption> = {}): BookVersionOption => ({
      version,
      node_count: 0,
      edge_count: 0,
      is_main: false,
      available: true,
      in_current_run: true,
      origin_run: "run_child",
      runs: ["run_child"],
      ancestor_counts: [],
      status: "cited",
      status_label: "cited",
      ...extra,
    });
    const section = (version: string, title: string, node: string | null): BookSection => ({
      metadata: {
        index: 0,
        heading_level: 1,
        title,
        heading_path: title,
        chunk_type: "section",
        source_id: `BookA/${version}/0`,
        file_name: "BookA",
        version,
      },
      page_content: `${version} text`,
      agent_reasoning: node
        ? [{ role: "created", content: "", details: { kind: "node_history", op: "created", node, graph_writes: [node] } }]
        : [],
    });
    const documents: BookFile[] = [
      {
        file_name: "BookA",
        version: "V3",
        virtual_path: "data/BookA",
        versions: ["V1", "V2", "V3"],
        sections: [section("V3", "Chapter V3", "c1")],
        sections_by_version: {
          V1: [section("V1", "Chapter V1", "g1")],
          V3: [section("V3", "Chapter V3", "c1")],
        },
        version_options: [
          option("V1", { node_count: 1, ancestor_counts: [{ run: "run_parent", node_count: 4, edge_count: 0 }], origin_run: "run_grand" }),
          option("V2", { available: false, status: "selected_not_cited", status_label: "selected, not cited" }),
          option("V3", { node_count: 2, is_main: true }),
        ],
      },
    ];
    const renderPicker = (targetSourceId: string | null = null, focusRequestToken = 0) =>
      render(
        <SourceViewer
          isOpen
          loading={false}
          error={null}
          sections={[]}
          documents={documents}
          sourceUsageIds={new Set()}
          targetSectionIndex={null}
          targetSourceId={targetSourceId}
          focusRequestToken={focusRequestToken}
          searchFocusRequestToken={0}
          maximizeRequestToken={0}
          topInset={75}
          maximizedLeftInset={0}
          maximizedRightInset={0}
          onIndexClick={() => undefined}
          onClose={() => undefined}
          enableCompare={false}
        />,
      );

    it("defaults to the main version, marks it and shows node counts", () => {
      renderPicker();
      const select = screen.getByRole("combobox", { name: "Version of BookA" }) as HTMLSelectElement;
      expect(select.value).toBe("V3");
      expect(select).toHaveClass("is-main");
      const labels = Array.from(select.options).map((item) => item.textContent);
      expect(labels).toEqual([
        "V1 · 1 node · 4 in ancestor runs",
        "V2 · 0 nodes · selected, not cited · unavailable",
        "V3 · main · 2 nodes",
      ]);
      expect(select.options[1].disabled).toBe(true);
      expect(select.options[1]).toHaveClass("is-uncited");
      expect(select.options[2]).toHaveClass("is-main");
      expect(screen.getByRole("button", { name: "Chapter V3" })).toBeInTheDocument();
      expect(screen.queryByRole("button", { name: /Main V3/ })).not.toBeInTheDocument();
      expect(screen.queryByTestId("book-file-version")).not.toBeInTheDocument();
    });

    it("switches the text and section history to the chosen version and back to main", () => {
      renderPicker();
      const select = screen.getByRole("combobox", { name: "Version of BookA" }) as HTMLSelectElement;
      fireEvent.change(select, { target: { value: "V1" } });
      expect(select.value).toBe("V1");
      expect(select).not.toHaveClass("is-main");
      expect(screen.queryByRole("button", { name: "Chapter V3" })).not.toBeInTheDocument();
      fireEvent.click(screen.getByRole("button", { name: "Chapter V1" }));
      fireEvent.click(screen.getByRole("button", { name: /Show section use history/i }));
      expect(screen.getByRole("button", { name: "g1" })).toBeInTheDocument();
      expect(screen.queryByRole("button", { name: "c1" })).not.toBeInTheDocument();

      fireEvent.click(screen.getByRole("button", { name: "Main V3" }));
      expect(select.value).toBe("V3");
      expect(screen.getByRole("button", { name: "Chapter V3" })).toBeInTheDocument();
    });

    it("switches edition when asked to reveal a section of another version", async () => {
      renderPicker("BookA/V1/0", 1);
      const select = screen.getByRole("combobox", { name: "Version of BookA" }) as HTMLSelectElement;
      await waitFor(() => expect(select.value).toBe("V1"));
      expect(screen.getByRole("button", { name: "Chapter V1" })).toBeInTheDocument();
    });
  });
});
