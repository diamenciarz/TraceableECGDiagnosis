import fs from "node:fs";
import path from "node:path";
import { createElement } from "react";

import { cleanup, render } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { MarkdownView } from "../src/components/MarkdownView";
import { markdownSearchMarks } from "../src/utils/bookText";
import {
  MARKDOWN_BASELINE_QUERY,
  clerkingSourceMarks,
  markdownBaselineDir,
  readClerking,
  type SourceMark,
} from "./markdownBaseline.shared";

const marksPath = path.join(markdownBaselineDir, "source-marks.json");

describe("markdown baseline marks", () => {
  afterEach(() => {
    cleanup();
  });

  it("matches source-marks.json and does not write the fixture", () => {
    if (!fs.existsSync(marksPath)) {
      throw new Error(
        "Missing apps/viewer/tests/fixtures/markdown-baseline/source-marks.json. Generate it on master before source changes, from apps/viewer: UPDATE_MARKDOWN_BASELINE=1 npx vitest run tests/markdownBaseline.generate.test.ts",
      );
    }

    const before = fs.readFileSync(marksPath, "utf8");
    const fixture = JSON.parse(before) as {
      query: string;
      marks: SourceMark[];
    };
    expect(fixture.query).toBe(MARKDOWN_BASELINE_QUERY);

    const clerking = readClerking();
    const marks = clerkingSourceMarks(clerking);
    expect(marks).toEqual(fixture.marks);

    const { container } = render(
      createElement(MarkdownView, {
        source: clerking,
        marks: markdownSearchMarks("clerking", clerking, MARKDOWN_BASELINE_QUERY),
      }),
    );
    const rendered = [...container.querySelectorAll("mark")].map((node) => node.textContent ?? "");
    expect(rendered).toEqual(fixture.marks.map((mark) => mark.text));
    expect(fs.readFileSync(marksPath, "utf8")).toBe(before);
  });
});
