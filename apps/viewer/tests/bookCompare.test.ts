import { describe, expect, it } from "vitest";

import type { BookSection } from "../src/types";
import { mergeVersionSections, resolveComparedSides } from "../src/utils/bookCompare";

function section(title: string, index: number, content: string, version: string): BookSection {
  return {
    metadata: {
      index,
      heading_level: 1,
      title,
      heading_path: title,
      chunk_type: "section",
      source_id: `BookA/${version}/${index}`,
      file_name: "BookA",
      version,
    },
    page_content: content,
  };
}

describe("mergeVersionSections", () => {
  it("marks added and deleted sections", () => {
    const left = [
      section("Introduction", 0, "old intro", "V1"),
      section("Removed", 1, "gone", "V1"),
    ];
    const right = [
      section("Introduction", 0, "new intro", "V2"),
      section("New chapter", 1, "added", "V2"),
    ];
    const merged = mergeVersionSections(left, right);
    expect(merged.map((item) => item.presence)).toEqual(["both", "deleted", "added"]);
    expect(merged.find((item) => item.presence === "deleted")?.display.metadata.title).toBe("Removed");
    expect(merged.find((item) => item.presence === "added")?.display.metadata.title).toBe("New chapter");
  });
});

describe("resolveComparedSides", () => {
  it("does not treat a deleted section as present on the right", () => {
    const left = section("Removed", 1, "gone words here", "V1");
    const union = mergeVersionSections([left], [])[0];
    const sides = resolveComparedSides(left, union, [left], [], "V2");
    expect(sides.left?.page_content).toBe("gone words here");
    expect(sides.right).toBeNull();
  });
});
