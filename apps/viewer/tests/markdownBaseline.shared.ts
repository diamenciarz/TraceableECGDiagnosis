import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { markdownSearchMarks, normalizeBookNewlines } from "../src/utils/bookText";

/** One search term on the cardiology admission clerking note. */
export const MARKDOWN_BASELINE_QUERY = "myocardial";

const testsDir = path.dirname(fileURLToPath(import.meta.url));

export const repoRoot = path.resolve(testsDir, "..", "..", "..");

export const markdownBaselineDir = path.join(testsDir, "fixtures", "markdown-baseline");

export const reportDir = path.join(
  repoRoot,
  "data",
  "demo",
  "E",
  "generated",
  "reasoning_runs",
  "run_20261028_175641_sex_enum",
  "uploaded",
  "Demo_patient_E",
  "ecg_2026-11-02_1144-run-d4cd9032",
  "V8",
);

export const reportMarkdownPath = path.join(reportDir, "report.md");
export const reportJsonPath = path.join(reportDir, "report.json");
export const clerkingPath = path.join(
  repoRoot,
  "data",
  "demo",
  "E",
  "uploaded",
  "documents",
  "demo-e-06-cardiology-admission-clerking.txt",
);

export type SourceMark = {
  offset: number;
  text: string;
};

export function readClerking(): string {
  return fs.readFileSync(clerkingPath, "utf8");
}

/** (offset, text) pairs for MARKDOWN_BASELINE_QUERY. Offsets are into normalizeBookNewlines. */
export function clerkingSourceMarks(source: string): SourceMark[] {
  const normalized = normalizeBookNewlines(source);
  return markdownSearchMarks("clerking", source, MARKDOWN_BASELINE_QUERY).map((mark) => ({
    offset: mark.start,
    text: normalized.slice(mark.start, mark.end),
  }));
}
