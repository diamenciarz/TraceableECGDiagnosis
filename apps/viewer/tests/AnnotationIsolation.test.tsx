import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

const EVALUATION_MARKERS = [
  "AnnotationEditor",
  "AnnotationSummary",
  "fetchSignalAnnotations",
  "saveSignalAnnotations",
  "utils/annotations",
  "annotation-editor",
  "annotation-summary",
];

const PATIENT_MARKERS = [
  "components/evaluation/",
  "GroundTruthSummary",
];

function resolveViewer(relative: string): string {
  const fromCwd = path.resolve(process.cwd(), relative);
  const fromViewer = path.resolve(process.cwd(), "apps/viewer", relative);
  return existsSync(fromCwd) ? fromCwd : fromViewer;
}

function walkFiles(dir: string): string[] {
  const found: string[] = [];
  if (!existsSync(dir)) {
    return found;
  }
  for (const entry of readdirSync(dir)) {
    const full = path.join(dir, entry);
    const info = statSync(full);
    if (info.isDirectory()) {
      found.push(...walkFiles(full));
    } else if (/\.(ts|tsx)$/.test(entry)) {
      found.push(full);
    }
  }
  return found;
}

describe("STA-271 evaluation isolation", () => {
  it("keeps evaluation components free of clinician annotation imports", () => {
    const evaluationDir = resolveViewer("src/components/evaluation");
    const files = walkFiles(evaluationDir);
    expect(files.length).toBeGreaterThan(0);
    const leaks: string[] = [];
    for (const file of files) {
      const source = readFileSync(file, "utf8");
      for (const marker of EVALUATION_MARKERS) {
        if (source.includes(marker)) {
          leaks.push(`${path.relative(evaluationDir, file)}: ${marker}`);
        }
      }
    }
    expect(leaks).toEqual([]);
  });

  it("keeps annotation components free of evaluation imports", () => {
    const files = [
      resolveViewer("src/components/patient/AnnotationEditor.tsx"),
      resolveViewer("src/components/patient/AnnotationSummary.tsx"),
      resolveViewer("src/utils/annotations.ts"),
    ];
    const leaks: string[] = [];
    for (const file of files) {
      const source = readFileSync(file, "utf8");
      for (const marker of PATIENT_MARKERS) {
        if (source.includes(marker)) {
          leaks.push(`${path.basename(file)}: ${marker}`);
        }
      }
    }
    expect(leaks).toEqual([]);
  });
});
