import { describe, expect, it } from "vitest";

import type { BookSection } from "../src/types";
import { createSectionTree, fileRootId, sectionNodeId } from "../src/utils/bookTree";

function section(partial: Partial<BookSection["metadata"]> & { title: string; index: number }): BookSection {
  return {
    metadata: {
      heading_level: 1,
      heading_path: partial.title,
      chunk_type: "section",
      ...partial,
    },
    page_content: "",
  };
}

describe("createSectionTree", () => {
  it("keeps the same numeric index distinct across files", () => {
    const sections: BookSection[] = [
      section({
        index: 0,
        title: "Intro A",
        source_id: "BookA/V1/0",
        file_name: "BookA",
        version: "V1",
      }),
      section({
        index: 0,
        title: "Intro B",
        source_id: "BookB/V1/0",
        file_name: "BookB",
        version: "V1",
      }),
    ];
    const tree = createSectionTree(sections);
    expect(tree.sectionById.get("BookA/V1/0")?.metadata.title).toBe("Intro A");
    expect(tree.sectionById.get("BookB/V1/0")?.metadata.title).toBe("Intro B");
    expect(sectionNodeId(sections[0])).toBe("BookA/V1/0");
    expect(fileRootId("BookA")).toBe("file:BookA");
  });
});
