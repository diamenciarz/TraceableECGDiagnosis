import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { MarkdownView } from "../src/components/MarkdownView";
import { ContextTextPreview } from "../src/components/patient/ContextTextPreview";
import { SourceViewer } from "../src/components/SourceViewer";
import type { BookFile, BookSection } from "../src/types";
import { markdownSearchMarks } from "../src/utils/bookText";

vi.mock("../src/services/api", () => ({
  fetchBookDiff: vi.fn(async () => {
    throw new Error("offline");
  }),
  fetchWikiIndex: vi.fn(async () => []),
  fetchActiveKb: vi.fn(async () => ({ path: "", source: "fallback" })),
}));

const MARKDOWN = [
  "## Limits",
  "",
  "- alpha",
  "- beta",
  "",
  "<script>alert(1)</script>",
  "",
  "<b>raw</b>",
  "",
  "[click](javascript:alert(1))",
  "",
  "[docs](https://example.com/docs)",
].join("\n");

function section(pageContent: string): BookSection {
  return {
    metadata: {
      index: 0,
      heading_level: 1,
      title: "Section",
      heading_path: "Section",
      chunk_type: "section",
      source_id: "Guide/V1/0",
      file_name: "Guide",
      version: "V1",
    },
    page_content: pageContent,
  };
}

function renderGuide(format: string) {
  const file: BookFile = {
    file_name: "Guide",
    version: "V1",
    virtual_path: "data/Guide",
    versions: ["V1"],
    original_format: format,
    sections: [section(MARKDOWN)],
  };
  return render(
    <SourceViewer
      isOpen
      loading={false}
      error={null}
      sections={file.sections}
      documents={[file]}
      sourceUsageIds={new Set(["Guide/V1/0"])}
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
}

function openSection() {
  fireEvent.click(screen.getByRole("button", { name: "Section" }));
}

describe("markdown literature sources", () => {
  afterEach(() => {
    cleanup();
  });

  it("renders a markdown source as headings and lists", () => {
    renderGuide("markdown");
    openSection();
    expect(screen.getByRole("heading", { level: 2, name: "Limits" })).toBeInTheDocument();
    const items = screen.getAllByRole("listitem").map((node) => node.textContent);
    expect(items).toEqual(["alpha", "beta"]);
    expect(screen.getByRole("link", { name: "docs" })).toHaveAttribute("href", "https://example.com/docs");
  });

  it.each(["text", "pdf"])("leaves a %s source as plain paragraphs", (format) => {
    const { container } = renderGuide(format);
    openSection();
    expect(screen.queryByRole("heading", { level: 2, name: "Limits" })).not.toBeInTheDocument();
    expect(screen.queryByRole("list")).not.toBeInTheDocument();
    expect(container.querySelector("a")).toBeNull();
    expect(container.querySelector("script")).toBeNull();
    const paragraphs = Array.from(container.querySelectorAll("p")).map((node) => node.textContent);
    expect(paragraphs).toContain("## Limits");
    expect(paragraphs.some((text) => text?.includes("- alpha"))).toBe(true);
  });

  it("does not insert raw HTML or javascript links from markdown", () => {
    const { container } = renderGuide("markdown");
    openSection();
    expect(container.querySelector("script")).toBeNull();
    expect(container.querySelector("b")).toBeNull();
    expect(container.querySelector('a[href^="javascript"]')).toBeNull();
    expect(container.textContent).toContain("<script>alert(1)</script>");
    expect(container.textContent).toContain("<b>raw</b>");
    expect(screen.getByText("click").closest("a")).toBeNull();
    expect(container.textContent).not.toContain("javascript:");
  });

  it("keeps search anchors on the visible markdown text", () => {
    const source = "Hello\n\n- alpha\n- beta\n";
    const marks = markdownSearchMarks("sec", source, "alpha");
    expect(marks[0]?.anchor).toBe("sec-content-1-2");
    expect(marks[0]?.start).toBe(source.indexOf("alpha"));
    const { container } = render(<MarkdownView source={source} marks={marks} />);
    const mark = container.querySelector("mark.book-search-highlight");
    expect(mark).toHaveTextContent("alpha");
    expect(mark).toHaveAttribute("data-search-anchor", "sec-content-1-2");
  });
});

describe("markdown context files", () => {
  it("renders markdown context and leaves other text in a pre", () => {
    const markdown = render(
      <ContextTextPreview text={"# Title\n\n- one\n"} format="markdown" testId="markdown-preview" />,
    );
    expect(screen.getByTestId("markdown-preview").classList.contains("patient-document-preview-scroller")).toBe(true);
    expect(markdown.container.querySelector("h1")).toHaveTextContent("Title");
    expect(markdown.container.querySelector("li")).toHaveTextContent("one");
    expect(markdown.container.querySelector("script")).toBeNull();
    markdown.unmount();

    const plain = render(
      <ContextTextPreview text={"# Title\n\n- one\n"} format="text" testId="plain-preview" />,
    );
    const preview = screen.getByTestId("plain-preview");
    expect(preview.classList.contains("patient-document-preview-scroller")).toBe(true);
    expect(preview.querySelector("pre.is-text")?.textContent).toBe("# Title\n\n- one\n");
    expect(plain.container.querySelector("h1")).toBeNull();
  });
});
