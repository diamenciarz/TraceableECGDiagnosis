import { describe, expect, it } from "vitest";

import type { EvaluationTestResult, EvaluationVerdict } from "../src/types";
import {
  buildEvaluationSource,
  datasetFromSignal,
  diagnosisNote,
  formatPhaseCostLine,
  formatRatio,
  judgeCell,
  joinLabels,
  metricLine,
  recordIdFromSignal,
  rowVisible,
  splitChangedRecords,
  splitLabels,
  splitNotCleanMarker,
  verdictClass,
  verdictTitle,
} from "../src/utils/evaluationFormat";

const result = (overrides: Partial<EvaluationTestResult> = {}): EvaluationTestResult => ({
  id: "t1",
  signal_id: "sig-1",
  set: "tune",
  order: 0,
  free: { verdict: "pass" },
  reasoning: { verdict: "fail" },
  ...overrides,
});

describe("evaluationFormat", () => {
  it("splits unique trimmed labels and joins them back", () => {
    expect(splitLabels(" dx-a, dx-b, dx-a , ")).toEqual(["dx-a", "dx-b"]);
    expect(joinLabels([{ label: "dx-a" }, { label: "dx-b" }])).toBe("dx-a, dx-b");
    expect(joinLabels(undefined)).toBe("");
  });

  it("builds a stored-run source from the test payload", () => {
    expect(datasetFromSignal("dataset:tiny/r1")).toBe("tiny");
    expect(recordIdFromSignal("dataset:tiny/r1")).toBe("r1");
    expect(buildEvaluationSource(
      { folder: "kb1/run-a", signalId: "dataset:tiny/r1" },
      {
        reasoning_run_id: "evaluation:by-digest/d/reasoning",
        log: null,
        metadata: { age: { known: false } },
        context_text: "note",
      },
    )).toEqual({
      folder: "kb1/run-a",
      signalId: "dataset:tiny/r1",
      runPath: "evaluation:by-digest/d/reasoning",
      log: null,
      metadata: { age: { known: false } },
      contextText: "note",
      dataset: "tiny",
      recordId: "r1",
    });
  });

  it("classifies verdicts and formats ratios", () => {
    expect(verdictClass("pass")).toBe("evaluation-verdict-pass");
    expect(verdictClass("fail")).toBe("evaluation-verdict-fail");
    expect(verdictClass("stopped")).toBe("evaluation-cell-stopped");
    expect(verdictClass("other")).toBe("");
    expect(formatRatio(0.5)).toBe("0.500");
    expect(formatRatio(null)).toBe("n/a");
    expect(formatRatio(Number.NaN)).toBe("n/a");
  });

  it("builds verdict titles, diagnosis notes and metric lines", () => {
    const verdict: EvaluationVerdict = {
      verdict: "fail",
      checks: {
        expected_present: {
          pass: false,
          diagnoses: [{ expected: "dx-a", status: "semi-match", via: "dx-b" }],
        },
        must_not_call_absent: { pass: false, present: ["dx-c"] },
        every_call_cited: { pass: false, uncited: ["dx-d"] },
        report_valid: { pass: false, errors: ["bad report"] },
      },
      error: "stopped",
    };
    expect(verdictTitle(verdict)).toBe(
      "dx-a semi-match via dx-b; called dx-c; uncited dx-d; bad report; stopped",
    );
    expect(verdictTitle(undefined)).toBe("");
    expect(diagnosisNote(verdict)).toBe("dx-a: semi-match via dx-b");
    expect(metricLine("Free", { accuracy: 1, precision: 0.5, recall: 0 })).toBe(
      "Free accuracy 1.000 precision 0.500 recall 0.000",
    );
  });

  it("filters result rows by set and verdict", () => {
    const heldOut = result({ set: "held-out", free: { verdict: "fail" }, reasoning: null });
    expect(rowVisible(heldOut, "held-out", "all")).toBe(true);
    expect(rowVisible(heldOut, "tune", "all")).toBe(false);
    expect(rowVisible(heldOut, "all", "fail")).toBe(true);
    expect(rowVisible(heldOut, "all", "pass")).toBe(false);
  });

  it("renders a dash for empty judge cells", () => {
    expect(judgeCell({ test_id: "t1", set: "" }, "set")).toBe("—");
    expect(judgeCell({ test_id: "t1" }, "efficiency")).toBe("—");
    expect(judgeCell({ test_id: "t1", efficiency: "0.5" }, "efficiency")).toBe("0.5");
  });

  it("formats unknown phase spend and split-not-clean markers", () => {
    expect(formatPhaseCostLine("This KB", {
      by_phase: {
        rules: { usd: 0.02, usd_known: true },
        reasoning: { usd_known: false },
        judge: { usd: 0.1, usd_known: true },
      },
    })).toBe("This KB: Rules $0.02 · Reasoning unknown · Judge $0.10");
    expect(splitNotCleanMarker("tiny", {
      folder: "a",
      kb: "kb",
      splits: { tiny: "sp1-old" },
      split_current: { tiny: false },
    }, { tiny: "sp1-current" })?.text).toBe(
      "held-out under split sp1-old, current split is sp1-current",
    );
    expect(splitNotCleanMarker("tiny", {
      folder: "a",
      kb: "kb",
      splits: { tiny: "sp1-current" },
      split_current: { tiny: true },
    }, { tiny: "sp1-current" })).toBeNull();
    expect(splitNotCleanMarker("tiny", {
      folder: "a",
      kb: "kb",
      splits: {},
      split_current: {},
    })?.text).toBe("split unknown");
    const uncleanRun = {
      folder: "a",
      kb: "kb",
      splits: { tiny: "sp1-old" },
      split_current: { tiny: false },
      tests: [
        { id: "r1", signal_id: "dataset:tiny/r1", dataset: "tiny", set: "tune", order: 0, free: { verdict: "pass" as const }, reasoning: null },
        { id: "r2", signal_id: "dataset:tiny/r2", dataset: "tiny", set: "held-out", order: 1, free: { verdict: "pass" as const }, reasoning: null },
      ],
    };
    const currentSets = { "dataset:tiny/r1": "held-out", "dataset:tiny/r2": "tune" };
    expect(splitChangedRecords("tiny", uncleanRun, currentSets)).toEqual([
      "dataset:tiny/r1",
      "dataset:tiny/r2",
    ]);
    expect(splitNotCleanMarker("tiny", uncleanRun, { tiny: "sp1-current" }, currentSets)?.tooltip).toContain(
      "dataset:tiny/r1",
    );
  });
});
