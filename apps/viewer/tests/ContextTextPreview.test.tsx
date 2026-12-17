import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { ContextTextPreview } from "../src/components/patient/ContextTextPreview";
import { scrollQuoteMarkIntoScroller } from "../src/utils/patientQuoteSpans";

describe("ContextTextPreview quote highlight", () => {
  afterEach(() => {
    cleanup();
  });

  it("renders one mark whose text equals the quote when it matches the document", () => {
    const quote = "Alpha token in body.";
    const text = `Intro paragraph.\n${quote}\nTail paragraph.`;
    render(
      <ContextTextPreview
        text={text}
        format="text"
        testId="preview"
        highlight={{ quote, span: { start: text.indexOf("Alpha"), end: text.indexOf("Alpha") + quote.length } }}
      />,
    );
    const marks = screen.getAllByTestId("patient-quote-mark");
    expect(marks).toHaveLength(1);
    expect(marks[0]).toHaveTextContent(quote);
  });

  it("scrolls by adjusting the preview scroller scrollTop", () => {
    const scroller = document.createElement("div");
    const mark = document.createElement("mark");
    scroller.appendChild(mark);
    Object.defineProperty(scroller, "scrollTop", { writable: true, value: 0 });
    scroller.getBoundingClientRect = () => ({
      top: 100,
      left: 0,
      right: 0,
      bottom: 300,
      width: 0,
      height: 200,
      x: 0,
      y: 100,
      toJSON() {
        return {};
      },
    });
    mark.getBoundingClientRect = () => ({
      top: 460,
      left: 0,
      right: 0,
      bottom: 480,
      width: 0,
      height: 20,
      x: 0,
      y: 460,
      toJSON() {
        return {};
      },
    });
    scrollQuoteMarkIntoScroller(scroller, mark);
    expect(scroller.scrollTop).toBe(360);
  });
});
