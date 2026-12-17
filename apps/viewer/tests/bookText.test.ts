import { describe, expect, it } from "vitest";

import { normalizeBookNewlines, sectionParagraphs } from "../src/utils/bookText";

describe("normalizeBookNewlines", () => {
  it("turns escaped newline symbols into real line breaks", () => {
    expect(normalizeBookNewlines("line one\\nline two")).toBe("line one\nline two");
  });

  it("keeps already-decoded newlines", () => {
    expect(normalizeBookNewlines("line one\nline two")).toBe("line one\nline two");
  });
});

describe("sectionParagraphs", () => {
  it("keeps single newlines inside a paragraph so lists stay stacked", () => {
    expect(sectionParagraphs("- ACC: foo\n- ACCF: bar")).toEqual(["- ACC: foo\n- ACCF: bar"]);
  });

  it("splits blank-line paragraphs after decoding escaped newlines", () => {
    expect(sectionParagraphs("first\\n\\nsecond")).toEqual(["first", "second"]);
  });
});
