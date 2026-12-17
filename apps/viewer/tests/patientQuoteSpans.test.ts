import { describe, expect, it } from "vitest";

import {
  documentLinkForQuoteSpan,
  findQuoteHighlightRange,
  normalizePatientQuoteWsMap,
} from "../src/utils/patientQuoteSpans";

describe("findQuoteHighlightRange", () => {
  it("finds a quote with collapsed whitespace", () => {
    const text = "Alpha line\nsecond part.";
    const range = findQuoteHighlightRange(text, "Alpha line second part.", { start: 0, end: text.length });
    expect(range).toEqual({ start: 0, end: text.length });
    expect(text.slice(range!.start, range!.end)).toBe(text);
  });

  it("picks the occurrence nearest the span start", () => {
    const text = "Repeat token here. Another repeat token later.";
    const first = text.indexOf("Repeat token");
    const second = text.lastIndexOf("Repeat token");
    const nearerFirst = findQuoteHighlightRange(text, "Repeat token", { start: first, end: first + "Repeat token".length });
    const nearerSecond = findQuoteHighlightRange(text, "Repeat token", { start: second, end: second + "Repeat token".length });
    expect(nearerFirst?.start).toBe(first);
    expect(nearerSecond?.start).toBe(second);
  });
});

describe("normalizePatientQuoteWsMap", () => {
  it("maps normalized characters back to raw offsets", () => {
    const text = "a\nb";
    const mapped = normalizePatientQuoteWsMap(text);
    expect(mapped.normalized).toBe("a b");
    expect(mapped.mapping[0]).toEqual([0, 1]);
    expect(mapped.mapping[1]).toEqual([1, 2]);
    expect(mapped.mapping[2]).toEqual([2, 3]);
  });
});

describe("documentLinkForQuoteSpan", () => {
  it("matches a stored documents path suffix to a patient link", () => {
    const documents = [{ name: "note.txt", link: "note.txt" }];
    expect(documentLinkForQuoteSpan(documents, "documents/note.txt")).toBe("note.txt");
  });
});
