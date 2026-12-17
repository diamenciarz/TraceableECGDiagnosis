import { describe, expect, it } from "vitest";

import { buildReferenceIndex, findArticleLocation, parseBookMarkup, parseCiteIds } from "../src/utils/bookCitations";
import type { BookSection } from "../src/types";

describe("bookCitations", () => {
  it("parses cite ids and markup tokens", () => {
    expect(parseCiteIds("2, 3")).toEqual(["2", "3"]);
    const parts = parseBookMarkup("Hello \\cite{2,3} world \\article{2} rest");
    expect(parts.map((part) => part.kind)).toEqual(["text", "cite", "text", "article", "text"]);
    expect(parts[1]).toMatchObject({ kind: "cite", ids: ["2", "3"] });
    expect(parts[3]).toMatchObject({ kind: "article", id: "2" });
  });

  it("indexes articles and citing chapters within one book", () => {
    const sections: BookSection[] = [
      {
        metadata: {
          index: 0,
          heading_level: 1,
          title: "Introduction",
          heading_path: "Introduction",
          chunk_type: "section",
          source_id: "BookA/V2/0",
          file_name: "BookA",
          version: "V2",
        },
        page_content: "See \\cite{2,3}",
      },
      {
        metadata: {
          index: 1,
          heading_level: 1,
          title: "References",
          heading_path: "References",
          chunk_type: "section",
          source_id: "BookA/V2/1",
          file_name: "BookA",
          version: "V2",
        },
        page_content: "\\article{2} One.\n\\article{3} Two.",
      },
    ];
    const index = buildReferenceIndex(sections);
    expect(index.articles["2"]?.section_id).toBe("BookA/V2/1");
    expect(index.cited_from["2"]?.map((item) => item.title)).toEqual(["Introduction"]);
    expect(index.cited_from["3"]?.map((item) => item.section_id)).toEqual(["BookA/V2/0"]);
  });

  it("finds an article in the same book as the citing source", () => {
    const bookA: BookSection[] = [
      {
        metadata: {
          index: 0,
          heading_level: 1,
          title: "Introduction",
          heading_path: "Introduction",
          chunk_type: "section",
          source_id: "BookA/V2/0",
          file_name: "BookA",
          version: "V2",
        },
        page_content: "See \\cite{2}",
      },
      {
        metadata: {
          index: 1,
          heading_level: 1,
          title: "References",
          heading_path: "References",
          chunk_type: "section",
          source_id: "BookA/V2/1",
          file_name: "BookA",
          version: "V2",
        },
        page_content: "\\article{2} Herrick 1912.",
      },
    ];
    const bookB: BookSection[] = [
      {
        metadata: {
          index: 1,
          heading_level: 1,
          title: "Other refs",
          heading_path: "References",
          chunk_type: "section",
          source_id: "BookB/V1/1",
          file_name: "BookB",
          version: "V1",
        },
        page_content: "\\article{2} Someone else.",
      },
    ];

    const location = findArticleLocation(
      {
        sections: [...bookA, ...bookB],
        documents: [
          {
            file_name: "BookA",
            version: "V2",
            virtual_path: "data/BookA",
            sections: bookA,
            sections_by_version: { V2: bookA },
          },
          {
            file_name: "BookB",
            version: "V1",
            virtual_path: "data/BookB",
            sections: bookB,
            sections_by_version: { V1: bookB },
          },
        ],
      },
      "2",
      { sourceId: "BookA/V2/0", fileName: "BookA", version: "V2" },
    );

    expect(location?.section_id).toBe("BookA/V2/1");
    expect(location?.file_name).toBe("BookA");
  });
});
