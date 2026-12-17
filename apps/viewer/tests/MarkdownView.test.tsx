import fs from "node:fs";

import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { FormattedText, FormattedValue, MarkdownView } from "../src/components/MarkdownView";
import { SectionLinkContext } from "../src/context/SectionLinkContext";
import { clerkingPath } from "./markdownBaseline.shared";

describe("FormattedText", () => {
  it("turns newlines into line breaks and markdown into bold and italics", () => {
    const { container } = render(
      <FormattedText source={"Created **rca_occlusion**.\nUse *exact* quotes."} />,
    );
    expect(container.querySelector("strong")).toHaveTextContent("rca_occlusion");
    expect(container.querySelector("em")).toHaveTextContent("exact");
    expect(container.querySelector("br")).not.toBeNull();
  });
});

describe("MarkdownView href safety", () => {
  it("stops a paragraph at an ordered list and keeps a windows path byte-identical", () => {
    const { container } = render(<MarkdownView source={"Intro\n1. First\n\nC:\\data\\{x}"} />);
    expect(container.querySelector("ol li")?.textContent).toBe("First");
    expect(container.querySelector("p")?.textContent).toBe("Intro");
    expect(container.textContent).toContain("C:\\data\\{x}");
  });

  it("renders the unsafe synthetic block on the clerking note with no href", () => {
    const clerking = fs.readFileSync(clerkingPath, "utf8");
    const extra = [
      "[x](javascript:alert(1))",
      "[x](JaVaScRiPt%3Aalert(1))",
      "{javascript:alert(1)}",
      "[x](data:text/html,hello)",
      "[x](//evil.example)",
      "[x](node:y)",
    ].join("\n\n");
    const { container } = render(<MarkdownView source={`${clerking}\n\n${extra}`} />);
    expect(container.querySelector("a[href]")).toBeNull();
    expect(container.textContent).toContain("{javascript:alert(1)}");
  });
});

describe("FormattedValue", () => {
  it("renders object fields without JSON-escaping newlines", () => {
    render(<FormattedValue value={{ thoughts: "First line\n**keep**" }} />);
    expect(screen.getByText("thoughts")).toBeInTheDocument();
    expect(screen.getByText("First line")).toBeInTheDocument();
    expect(screen.getByText("keep").tagName).toBe("STRONG");
  });

  it("renders ask_sections requests as a compact single-field list", () => {
    const { container } = render(
      <div className="tool-history-value">
        <FormattedValue
          value={{
            requests: [
              { section_id: "AHA_..._PartVI/V1/0" },
              { section_id: "AHA_..._PartVII/V1/1" },
            ],
          }}
        />
      </div>,
    );
    expect(screen.getByText("requests")).toBeInTheDocument();
    const list = container.querySelector(".formatted-compact-list");
    expect(list).not.toBeNull();
    expect(list?.querySelectorAll("li")).toHaveLength(2);
    expect(screen.getByText("AHA_..._PartVI/V1/0")).toBeInTheDocument();
    expect(container.querySelector(".formatted-field dt")).toHaveTextContent("requests");
    expect(container.querySelector(".formatted-field dd .formatted-compact-list")).not.toBeNull();
  });

  it("renders section_id values as links that open the source viewer", () => {
    const onOpen = vi.fn();
    render(
      <SectionLinkContext.Provider value={onOpen}>
        <FormattedValue
          value={{
            section_id: "Book/V1/1",
            requests: [{ section_id: "Notes/V2/0" }],
          }}
        />
      </SectionLinkContext.Provider>,
    );
    fireEvent.click(screen.getByTestId("builder-section-id-link-Book/V1/1"));
    expect(onOpen).toHaveBeenCalledWith("Book/V1/1");
    fireEvent.click(screen.getByTestId("builder-section-id-link-Notes/V2/0"));
    expect(onOpen).toHaveBeenCalledWith("Notes/V2/0");
  });
});
