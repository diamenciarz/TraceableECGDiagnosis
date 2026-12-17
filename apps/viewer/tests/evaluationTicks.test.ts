import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, resolve } from "node:path";

import { describe, expect, it } from "vitest";

import type { EvaluationCellStatus } from "../src/types";
import {
  CHECKING_POLL_LIMIT_MS,
  CHECKING_POLL_MS,
  STATUS_BEHAVIOUR,
  applyTickTarget,
  cellsForRun,
  checkingPollDelay,
  clearFinishedTicks,
  isCellTickable,
  isJudgeEnabled,
  missingPrerequisites,
  type StatusBehaviourEntry,
  type StatusMap,
} from "../src/utils/evaluationTicks";

const steps = [
  { id: "delineation" as const, label: "Delineation", paid: false },
  { id: "rules" as const, label: "Rules", paid: true },
  { id: "reasoning" as const, label: "Reasoning", paid: true },
  { id: "judge" as const, label: "Judge", paid: true },
];

const a = "dataset:tiny/r1";
const b = "dataset:tiny/r2";
const status: StatusMap = {
  [a]: { delineation: "none", rules: "none", reasoning: "none", judge: "none" },
  [b]: { delineation: "done", rules: "done", reasoning: "done", judge: "none" },
};

describe("evaluationTicks", () => {
  it("auto-ticks missing Rules when ticking Reasoning", () => {
    const next = applyTickTarget({}, { scope: "cell", signalId: a, step: "reasoning" }, status, steps, {});
    // Delineation is free and is Rules' prerequisite; the fixture leaves it none, so it is ticked too.
    expect(next[a]).toEqual(["delineation", "rules", "reasoning"]);
  });

  it("does not send done cells", () => {
    const ticked = applyTickTarget({}, { scope: "column", step: "reasoning" }, status, steps, {
      "dataset:tiny": [a, b],
    });
    expect(cellsForRun(ticked, status, "reasoning")).toEqual([
      { signal_id: a, step: "reasoning" },
    ]);
  });

  it("disables Judge until reasoning is done", () => {
    expect(isJudgeEnabled(status[a])).toBe(false);
    expect(isCellTickable("judge", status[a])).toBe(false);
    expect(isCellTickable("judge", status[b])).toBe(true);
    expect(missingPrerequisites("reasoning", status[a])).toEqual(["delineation", "rules"]);
  });

  it("column Judge ticks only enabled cells", () => {
    const next = applyTickTarget({}, { scope: "column", step: "judge" }, status, steps, {
      "dataset:tiny": [a, b],
    });
    expect(next[a]).toBeUndefined();
    expect(next[b]).toEqual(["judge"]);
  });

  it("group ticks skip disabled Judge cells", () => {
    const next = applyTickTarget({}, { scope: "group", groupId: "dataset:tiny" }, status, steps, {
      "dataset:tiny": [a, b],
    });
    expect(next[a]).toEqual(["delineation", "rules", "reasoning"]);
    expect(next[b]).toEqual(["judge"]);
  });

  it("clears ticks when cells finish", () => {
    const ticks = { [a]: ["reasoning" as const] };
    const finished: StatusMap = { [a]: { reasoning: "done" } };
    expect(clearFinishedTicks(ticks, finished)).toEqual({});
  });
});

describe("STA-392 checking status", () => {
  it("classifies every cell status", () => {
    // tsc fails here when a status is added to EvaluationCellStatus and not to the table.
    const withoutChecking: Omit<Record<EvaluationCellStatus, StatusBehaviourEntry>, "checking"> = STATUS_BEHAVIOUR;
    // @ts-expect-error a table missing a status must not compile
    const unclassified: Record<EvaluationCellStatus, StatusBehaviourEntry> = withoutChecking;
    expect(unclassified).toBe(STATUS_BEHAVIOUR);
    const all: EvaluationCellStatus[] = [
      "none", "done", "outdated", "legacy", "running", "failed", "stopped",
      "unknown", "unavailable", "checking", "needs_review", "stale", "blocked",
    ];
    expect(Object.keys(STATUS_BEHAVIOUR).sort()).toEqual([...all].sort());
  });

  it("does not tick or send a checking cell", () => {
    const row: StatusMap = { [a]: { delineation: "checking", rules: "checking" } };
    expect(isCellTickable("delineation", row[a])).toBe(false);
    const ticked = applyTickTarget({}, { scope: "row", signalId: a }, row, steps, {});
    expect(ticked[a] ?? []).not.toContain("delineation");
    expect(cellsForRun({ [a]: ["delineation", "rules"] }, row)).toEqual([]);
  });

  it("an outdated cell is still sent and a done one is not", () => {
    const row: StatusMap = { [a]: { delineation: "outdated", rules: "done" } };
    expect(cellsForRun({ [a]: ["delineation", "rules"] }, row)).toEqual([
      { signal_id: a, step: "delineation" },
    ]);
  });

  it("polls every 2 s while a cell is checking and stops after 5 minutes", () => {
    const checking: StatusMap = { [a]: { delineation: "checking" } };
    expect(checkingPollDelay(checking, 0, 1000)).toBe(CHECKING_POLL_MS);
    expect(CHECKING_POLL_MS).toBe(2000);
    expect(checkingPollDelay(checking, 0, CHECKING_POLL_LIMIT_MS - 1)).toBe(CHECKING_POLL_MS);
    expect(checkingPollDelay(checking, 0, CHECKING_POLL_LIMIT_MS)).toBeNull();
    expect(checkingPollDelay({ [a]: { delineation: "done" } }, 0, 1000)).toBeNull();
  });
});

const DONE_COMPARISON = /[=!]==\s*["']done["']/;

function sourceFiles(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) {
      return sourceFiles(path);
    }
    return /\.tsx?$/.test(name) ? [path] : [];
  });
}

function doneComparisons(files: string[]): string[] {
  return files.filter((file) => DONE_COMPARISON.test(readFileSync(file, "utf-8")));
}

describe("STA-392 status guard", () => {
  const src = resolve(__dirname, "../src");
  const evaluationTicksModule = resolve(src, "utils/evaluationTicks.ts");
  const callers = sourceFiles(src).filter(
    (file) => file !== evaluationTicksModule && /utils\/evaluationTicks"/.test(readFileSync(file, "utf-8")),
  );

  it("no evaluation component or evaluationTicks caller compares a cell status with done", () => {
    const scanned = [...new Set([...sourceFiles(resolve(src, "components/evaluation")), ...callers])];
    expect(scanned.length).toBeGreaterThan(3);
    expect(doneComparisons(scanned)).toEqual([]);
  });

  it("the scan catches a planted comparison", () => {
    const planted = resolve(__dirname, "../tests/evaluationTicks.test.ts");
    expect(DONE_COMPARISON.test('if (status === "done") {')).toBe(true);
    expect(DONE_COMPARISON.test("if (status !== 'done') {")).toBe(true);
    expect(DONE_COMPARISON.test("isFinished(status)")).toBe(false);
    // This very file holds the word only inside the regex and the planted strings above.
    expect(doneComparisons([planted])).toEqual([planted]);
  });
});
