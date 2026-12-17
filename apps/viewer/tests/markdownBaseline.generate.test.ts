// Regenerates the master baseline. Skipped unless UPDATE_MARKDOWN_BASELINE=1.
// From apps/viewer:
// bash: UPDATE_MARKDOWN_BASELINE=1 npx vitest run tests/markdownBaseline.generate.test.ts
// PowerShell: $env:UPDATE_MARKDOWN_BASELINE=1; npx vitest run tests/markdownBaseline.generate.test.ts
// Then in PowerShell: Remove-Item Env:UPDATE_MARKDOWN_BASELINE
// (the variable stays set for the session).
//
// Writes LF line endings explicitly. Do not use os.EOL.
// Run this on master, before any tokenizer source change, and commit the fixtures.
// Do not regenerate after the switch: report.html and reasoning.html are the
// master render, and the PR diffs them against the new render.

import fs from "node:fs";
import path from "node:path";
import { createElement } from "react";

import { render, cleanup } from "@testing-library/react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, afterEach } from "vitest";

import { MarkdownView } from "../src/components/MarkdownView";
import { ReportMarkdown } from "../src/components/ReportMarkdown";
import { ReasoningReportView } from "../src/components/reasoning/ReasoningReportView";
import type { ReasoningReportSection } from "../src/services/api";
import { markdownSearchMarks } from "../src/utils/bookText";
import {
  MARKDOWN_BASELINE_QUERY,
  clerkingPath,
  clerkingSourceMarks,
  markdownBaselineDir,
  readClerking,
  reportJsonPath,
  reportMarkdownPath,
} from "./markdownBaseline.shared";

function writeLf(filePath: string, contents: string): void {
  const lf = contents.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  const text = lf.endsWith("\n") ? lf : `${lf}\n`;
  fs.writeFileSync(filePath, text);
}

describe.skipIf(process.env.UPDATE_MARKDOWN_BASELINE !== "1")("markdown baseline generator", () => {
  afterEach(() => {
    cleanup();
  });

  it("writes report.html, reasoning.html and source-marks.json with LF endings", () => {
    const reportMarkdown = fs.readFileSync(reportMarkdownPath, "utf8");
    const reportHtml = renderToStaticMarkup(
      createElement(ReportMarkdown, {
        blocks: [{ type: "text", markdown: reportMarkdown }],
      }),
    );

    const parsed = JSON.parse(fs.readFileSync(reportJsonPath, "utf8")) as {
      sections: ReasoningReportSection[];
    };
    const reasoningHtml = renderToStaticMarkup(
      createElement(ReasoningReportView, {
        sections: parsed.sections,
        expandAllForPrint: true,
      }),
    );

    const clerking = readClerking();
    const marks = clerkingSourceMarks(clerking);
    expect(marks.length).toBeGreaterThan(0);
    const { container } = render(
      createElement(MarkdownView, {
        source: clerking,
        marks: markdownSearchMarks("clerking", clerking, MARKDOWN_BASELINE_QUERY),
      }),
    );
    const rendered = [...container.querySelectorAll("mark")].map((node) => node.textContent ?? "");
    expect(rendered).toEqual(marks.map((mark) => mark.text));

    fs.mkdirSync(markdownBaselineDir, { recursive: true });
    writeLf(path.join(markdownBaselineDir, "report.html"), reportHtml);
    writeLf(path.join(markdownBaselineDir, "reasoning.html"), reasoningHtml);
    writeLf(
      path.join(markdownBaselineDir, "source-marks.json"),
      JSON.stringify(
        {
          query: MARKDOWN_BASELINE_QUERY,
          source: path.basename(clerkingPath),
          marks,
        },
        null,
        2,
      ),
    );
  });
});
