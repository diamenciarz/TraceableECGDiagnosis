import { describe, expect, it } from "vitest";

import { sanitizeBuilderSourceSelection } from "../src/utils/builderSources";

const sources = [
  {
    name: "BookA",
    original: "original.pdf",
    original_kind: "pdf",
    versions: ["V1", "V2"],
    latest_version: "V2",
    has_documents: true,
  },
  {
    name: "BookB",
    original: "original.pdf",
    original_kind: "pdf",
    versions: ["V1"],
    latest_version: "V1",
    has_documents: true,
  },
];

describe("sanitizeBuilderSourceSelection", () => {
  it("drops deleted sources and falls back to the latest version", () => {
    const next = sanitizeBuilderSourceSelection(
      sources,
      "Gone",
      { Gone: "V9", BookA: "V9", BookB: "V1" },
      ["Gone", "BookA"],
    );
    expect(next.selected).toBe("BookA");
    expect(next.versions).toEqual({ BookA: "V2", BookB: "V1" });
    expect(next.enabled).toEqual(["BookA"]);
  });

  it("enables every source when the saved list is missing", () => {
    const next = sanitizeBuilderSourceSelection(sources, "BookB", {}, undefined);
    expect(next.selected).toBe("BookB");
    expect(next.enabled).toEqual(["BookA", "BookB"]);
    expect(next.versions).toEqual({ BookA: "V2", BookB: "V1" });
  });

  it("keeps a disabled source selected for preview", () => {
    const next = sanitizeBuilderSourceSelection(
      sources,
      "BookA",
      { BookA: "V1" },
      ["BookB"],
    );
    expect(next.selected).toBe("BookA");
    expect(next.enabled).toEqual(["BookB"]);
    expect(next.versions.BookA).toBe("V1");
  });
});
