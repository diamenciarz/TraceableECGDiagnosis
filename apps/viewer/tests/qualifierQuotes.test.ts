import { describe, expect, it } from "vitest";

import { excerptPattern, resolveSourceQuotes, sourceKeyMatches } from "../src/utils/qualifierQuotes";

const sources = {
  "12": { page_content: "The ST segment elevation in lead V2 is diagnostic." },
  "34": { page_content: "A different paragraph about T-wave inversion." },
};

describe("resolveSourceQuotes", () => {
  it("maps a string quote onto the source that contains the excerpt", () => {
    expect(resolveSourceQuotes("ST segment elevation in lead V2", ["12", "34"], sources)).toEqual({
      "12": ["ST segment elevation in lead V2"],
    });
  });

  it("maps a dict of source quotes onto each matching source", () => {
    expect(resolveSourceQuotes(
      {
        "12": "ST segment elevation",
        "34": "T-wave inversion",
      },
      ["12", "34"],
      sources,
    )).toEqual({
      "12": ["ST segment elevation"],
      "34": ["T-wave inversion"],
    });
  });

  it("keeps multiple quotes for the same source as separate excerpts", () => {
    expect(resolveSourceQuotes(
      {
        "12": ["ST segment elevation", "lead V2"],
        "34": "T-wave inversion",
      },
      ["12", "34"],
      sources,
    )).toEqual({
      "12": ["ST segment elevation", "lead V2"],
      "34": ["T-wave inversion"],
    });
  });

  it("parses a stringified dict whose values are quote lists", () => {
    expect(resolveSourceQuotes(
      '{"12": ["ST segment elevation", "diagnostic"], "34": "T-wave inversion"}',
      ["12", "34"],
      sources,
    )).toEqual({
      "12": ["ST segment elevation", "diagnostic"],
      "34": ["T-wave inversion"],
    });
  });

  it("parses a JSON dict string and matches source ids by trailing section index", () => {
    expect(resolveSourceQuotes(
      JSON.stringify({
        "ECG_Emergency_Decision_Making/V1/12": "diagnostic",
      }),
      ["12"],
      sources,
    )).toEqual({
      "12": ["diagnostic"],
    });
  });

  it("treats a list of quotes as values and finds each containing source", () => {
    expect(resolveSourceQuotes(
      ["lead V2", "T-wave inversion"],
      ["12", "34"],
      sources,
    )).toEqual({
      "12": ["lead V2"],
      "34": ["T-wave inversion"],
    });
  });

  it("ignores empty quotes", () => {
    expect(resolveSourceQuotes("", ["12"], sources)).toEqual({});
    expect(resolveSourceQuotes(null, ["12"], sources)).toEqual({});
  });
});

describe("sourceKeyMatches", () => {
  it("matches full citation keys to section ids", () => {
    expect(sourceKeyMatches("ECG_Emergency_Decision_Making/V1/12", "12")).toBe(true);
    expect(sourceKeyMatches("12", "ECG_Emergency_Decision_Making/V1/12")).toBe(true);
    expect(sourceKeyMatches("12", "34")).toBe(false);
  });
});

describe("excerptPattern", () => {
  it("matches across collapsed whitespace", () => {
    const text = "ST segment\nelevation in lead V2";
    expect(excerptPattern("ST segment elevation").test(text)).toBe(true);
  });
});
