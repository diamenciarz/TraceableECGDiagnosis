import { describe, expect, it } from "vitest";

import {
  decideDiagnosisFromToolBody,
  groupReasoningWorkersByWave,
  reasoningWorkerStartError,
  reasoningWorkersPanelVisible,
  reasoningWorkersPresent,
  sortedReasoningWorkers,
  summarizeWorkerFromEvents,
  waitEdgesForWorker,
  workerIdsFromDecideBody,
  workerStatusClass,
  type ReasoningWorkerIndex,
} from "../src/utils/reasoningWorkers";

export const FIXTURE_WORKER_INDEX: ReasoningWorkerIndex = {
  workers: [
    {
      id: "Long_QT",
      diagnosis: "Long_QT",
      wave: 1,
      state: "suspended",
      prompt_tokens: 120,
      completion_tokens: 30,
      usd: 0.02,
      events: [
        { kind: "started", wave: 1, diagnosis: "Long_QT" },
        { kind: "turn", context_tokens: 900 },
        { kind: "question", question: "Is RBBB present?", depends_on: "RBBB" },
        { kind: "answer", message: "RBBB is absent on this window." },
      ],
    },
    {
      id: "RBBB",
      diagnosis: "RBBB",
      wave: 0,
      state: "finished",
      prompt_tokens: 80,
      completion_tokens: 10,
      events: [
        { kind: "started", wave: 0 },
        { kind: "result", verdict: "absent", argument: "No wide QRS pattern.", refs: ["rule:Wide_QRS@all"] },
      ],
    },
  ],
  wait_edges: [{ from: "Long_QT", on: "RBBB" }],
  totals: { prompt_tokens: 200, completion_tokens: 40, usd: 0.02, cost_known: true },
};

describe("reasoningWorkers utils", () => {
  it("detects when worker lanes should render", () => {
    expect(reasoningWorkersPresent(FIXTURE_WORKER_INDEX)).toBe(true);
    expect(reasoningWorkersPresent({ workers: [] })).toBe(false);
    expect(reasoningWorkersPanelVisible({ workers: [] })).toBe(false);
    expect(reasoningWorkersPanelVisible({
      workers: [],
      start_error: "RuntimeError: worker fan-out failed",
    })).toBe(true);
    expect(reasoningWorkerStartError({
      workers: [],
      start_error: "GraphNotFound: missing graph file /tmp/x.graphml",
    })).toBe("GraphNotFound: missing graph file /tmp/x.graphml");
  });

  it("sorts workers by wave then id", () => {
    expect(sortedReasoningWorkers(FIXTURE_WORKER_INDEX).map((row) => row.id)).toEqual(["RBBB", "Long_QT"]);
  });

  it("groups workers by wave", () => {
    expect(groupReasoningWorkersByWave(FIXTURE_WORKER_INDEX)).toEqual([
      { wave: 0, workerIds: ["RBBB"] },
      { wave: 1, workerIds: ["Long_QT"] },
    ]);
  });

  it("summarizes question, answer, verdict, and turns from events", () => {
    const longQt = FIXTURE_WORKER_INDEX.workers[0];
    expect(summarizeWorkerFromEvents(longQt.events)).toMatchObject({
      question: "Is RBBB present?",
      dependsOn: "RBBB",
      answer: "RBBB is absent on this window.",
      turnCount: 1,
    });
    const rbbb = FIXTURE_WORKER_INDEX.workers[1];
    expect(summarizeWorkerFromEvents(rbbb.events)).toMatchObject({
      verdict: "absent",
      argument: "No wide QRS pattern.",
      refs: ["rule:Wide_QRS@all"],
    });
  });

  it("lists wait edges for a worker", () => {
    expect(waitEdgesForWorker("Long_QT", FIXTURE_WORKER_INDEX.wait_edges)).toEqual([
      { from: "Long_QT", on: "RBBB" },
    ]);
  });

  it("maps worker states to subagent colour classes", () => {
    expect(workerStatusClass("finished")).toBe("is-finished");
    expect(workerStatusClass("suspended")).toBe("is-queued");
  });

  it("reads decide diagnosis from tool args", () => {
    expect(decideDiagnosisFromToolBody({ diagnosis: "Long_QT", status: "present" })).toBe("Long_QT");
  });

  it("maps decide bodies to V6 bare ids and V7 derived tree ids", () => {
    const body = { diagnosis: "Long_QT", status: "present" };
    expect(workerIdsFromDecideBody(body, new Set(["Long_QT"]))).toEqual(["Long_QT"]);
    expect(workerIdsFromDecideBody(body, new Set(["tree:Long_QT"]))).toEqual(["tree:Long_QT"]);
    expect(workerIdsFromDecideBody(body, new Set(["STEMI"]))).toEqual([]);
  });
});
