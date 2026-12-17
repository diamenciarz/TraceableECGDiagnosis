import { describe, expect, it } from "vitest";
import { render } from "@testing-library/react";

import { renderProse, renderReasoningInline } from "../src/components/reasoning/reasoningReportProse";

describe("renderReasoningInline", () => {
  it("wraps double-asterisk spans in strong elements", () => {
    const { container } = render(<>{renderReasoningInline("See **important** text", "k")}</>);
    expect(container.querySelector("strong")?.textContent).toBe("important");
  });

  it("wraps nested emphasis and leaves links literal", () => {
    const { container } = render(
      <>{renderReasoningInline("**bold *em* bold** and [x](https://example.com)", "k")}</>,
    );
    expect(container.querySelector("strong em")?.textContent).toBe("em");
    expect(container.querySelector("a")).toBeNull();
    expect(container.textContent).toContain("[x](https://example.com)");
  });
});

describe("renderProse", () => {
  const inline = (chunk: string, key: string) => renderReasoningInline(chunk, key);

  it("renders fences, rules, ordered lists, and bold table cells", () => {
    const { container } = render(
      <>
        {renderProse(
          ["```js", "const x = 1;", "```", "", "---", "", "1. first", "2. second", "", "| A | B |", "| --- | --- |", "| **bold** | plain |"].join("\n"),
          "k",
          inline,
        )}
      </>,
    );
    expect(container.querySelector("pre code")?.textContent).toContain("const x = 1;");
    expect(container.querySelector("hr")).not.toBeNull();
    expect(container.querySelectorAll("ol li")).toHaveLength(2);
    expect(container.querySelector("td strong")?.textContent).toBe("bold");
  });
});
