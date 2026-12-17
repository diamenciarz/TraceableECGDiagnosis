import { describe, expect, it } from "vitest";

import { ANALYSIS_WINDOW_SECONDS, samplesForSeconds } from "../src/analysisWindow";
import {
  analysedEndSample,
  analysedHasGaps,
  applyCaseSessionEvent,
  applyCaseSessionSnapshot,
  CASE_SESSION_STAGES,
  caseStagePlaceholderStatus,
  contextPageLoadFailedLine,
  contextTabsDone,
  emptyCaseSessionState,
  mappingMissingContext,
  stageErrorReason,
  mathVerdictsFromDetail,
  panelPlaceholderLabel,
  parsePatientContext,
  parseReasoningSubSteps,
  runButtonEnabled,
  stageHasContent,
  stageIsReady,
  type CaseSessionPublicState,
} from "../src/utils/caseSession";

describe("CASE_SESSION_STAGES", () => {
  it("is the pipeline order the server also uses", () => {
    expect([...CASE_SESSION_STAGES]).toEqual([
      "signal",
      "delineation",
      "mapping",
      "context",
      "math",
      "reasoning",
      "report",
    ]);
    const empty = emptyCaseSessionState();
    expect(Object.keys(empty.stages)).toEqual([...CASE_SESSION_STAGES]);
    expect(empty.connected).toBe(false);
    expect(empty.status).toBe("");
    expect(empty.seq).toBe(0);
    expect(empty.sessionId).toBe("");
    expect(empty.patientId).toBe("");
    expect(empty.signalId).toBe("");
    expect(empty.graphPath).toBe("");
    expect(empty.coveredRanges).toEqual([]);
    expect(empty.report).toEqual({ out_of_date: false, changes: [] });
    expect(empty.lastEvent).toBeNull();
    expect(empty.lastRunEndSample).toBeNull();
    expect(empty.live).toBe(false);
    expect(empty.reasoningRunId).toBeNull();
    expect(empty.patientContext).toEqual([]);
    expect(empty.linkedMetrics).toEqual([]);
    expect(empty.modelUnreachable).toBe(false);
    expect(empty.modelUnreachableNotice).toBeNull();
    expect(empty.patientContextMissing).toBe(false);
    expect(emptyCaseSessionState("abc").sessionId).toBe("abc");
  });
});

describe("analysedHasGaps", () => {
  it("is true with no coverage and false when [0, last) is filled", () => {
    expect(analysedHasGaps([])).toBe(true);
    expect(analysedHasGaps([{ start_sample: 0, end_sample: 0 }])).toBe(true);
    expect(analysedHasGaps([{ start_sample: 0, end_sample: 40 }])).toBe(false);
    expect(analysedHasGaps([{ start_sample: 5, end_sample: 40 }])).toBe(true);
    expect(
      analysedHasGaps([
        { start_sample: 0, end_sample: 40 },
        { start_sample: 70, end_sample: 100 },
      ]),
    ).toBe(true);
    expect(
      analysedHasGaps([
        { start_sample: 0, end_sample: 40 },
        { start_sample: 40, end_sample: 100 },
      ]),
    ).toBe(false);
  });

  it("takes the max end sample across ranges", () => {
    expect(analysedEndSample([])).toBe(0);
    expect(
      analysedEndSample([
        { start_sample: 0, end_sample: 10 },
        { start_sample: 4, end_sample: 25 },
      ]),
    ).toBe(25);
  });
});

describe("stage readiness", () => {
  it("treats done and error as ready, and only done as having content", () => {
    expect(stageIsReady({ mapping: { state: "done" } }, "mapping")).toBe(true);
    expect(stageIsReady({ mapping: { state: "error" } }, "mapping")).toBe(true);
    expect(stageIsReady({ mapping: { state: "running" } }, "mapping")).toBe(false);
    expect(stageIsReady({}, "mapping")).toBe(false);
    expect(stageHasContent({ mapping: { state: "done" } }, "mapping")).toBe(true);
    expect(stageHasContent({ mapping: { state: "error" } }, "mapping")).toBe(false);
    expect(stageHasContent(undefined, "mapping")).toBe(false);
  });

  it("maps placeholder status from the stage state", () => {
    expect(caseStagePlaceholderStatus({ report: { state: "done" } }, "report")).toBeNull();
    expect(caseStagePlaceholderStatus({ report: { state: "running" } }, "report")).toBe("loading");
    expect(caseStagePlaceholderStatus({ report: { state: "error" } }, "report")).toBe("unavailable");
    expect(caseStagePlaceholderStatus({ report: { state: "queued" } }, "report")).toBe("not_started");
    expect(caseStagePlaceholderStatus(undefined, "report")).toBe("not_started");
    expect(panelPlaceholderLabel("report")).toBe("Waiting for report…");
  });
});

describe("applyCaseSessionEvent", () => {
  it("ignores an event whose seq is not newer", () => {
    const current = emptyCaseSessionState("abc");
    const first = applyCaseSessionEvent(current, { seq: 2, stage: "signal", state: "done" });
    expect(first.seq).toBe(2);
    expect(first.stages.signal.state).toBe("done");
    const ignored = applyCaseSessionEvent(first, { seq: 2, stage: "signal", state: "queued" });
    expect(ignored).toBe(first);
    const older = applyCaseSessionEvent(first, { seq: 1, stage: "signal", state: "queued" });
    expect(older).toBe(first);
  });

  it("merges signal meta, coverage, report, patient context, and reasoning scope from events", () => {
    let state = emptyCaseSessionState("s1");
    state = applyCaseSessionEvent(state, {
      seq: 1,
      stage: "signal",
      state: "done",
      detail: { sampling_rate: 250, lead_count: 12 },
    });
    expect(state.signalMeta).toEqual({ sampling_rate: 250, lead_count: 12 });
    expect(state.connected).toBe(true);

    state = applyCaseSessionEvent(state, {
      seq: 2,
      stage: "delineation",
      state: "running",
      covered_ranges: [{ start_sample: 0, end_sample: 1000 }],
    });
    expect(state.coveredRanges).toEqual([{ start_sample: 0, end_sample: 1000 }]);

    state = applyCaseSessionEvent(state, {
      seq: 3,
      stage: "mapping",
      state: "done",
      detail: {
        fields: [{ id: "age", value: 64 }],
        missing_context: false,
        model_unreachable: true,
        model_unreachable_notice: {
          cause: "no_internet",
          message: "No internet connection. Check your connection, then Accept again.",
          user_fixable: true,
          wait: false,
        },
      },
    });
    expect(state.patientContext).toEqual([{ id: "age", value: 64 }]);
    expect(state.modelUnreachable).toBe(true);
    expect(state.modelUnreachableNotice?.cause).toBe("no_internet");
    expect(state.patientContextMissing).toBe(false);

    state = applyCaseSessionEvent(state, {
      seq: 4,
      stage: "reasoning",
      state: "done",
      detail: { scope: { covered_ranges: [{ start_sample: 0, end_sample: 500 }, { start_sample: 500, end_sample: 900 }] } },
    });
    expect(state.lastRunEndSample).toBe(900);

    state = applyCaseSessionEvent(state, {
      seq: 5,
      stage: "report",
      state: "queued",
      detail: { out_of_date: true, changes: [{ node: "troponin", before: 1, after: 2 }] },
    });
    expect(state.report.out_of_date).toBe(true);
    expect(state.report.changes[0]?.node).toBe("troponin");

    state = applyCaseSessionEvent(state, {
      seq: 6,
      stage: "math",
      state: "running",
      detail: { linked_metrics: ["qrs_duration", "qt_interval"] },
    });
    expect(state.linkedMetrics).toEqual(["qrs_duration", "qt_interval"]);
  });

  it("updates covered ranges from delineation stage rows when an event omits them", () => {
    let state = emptyCaseSessionState("s1");
    state = applyCaseSessionEvent(state, {
      seq: 1,
      stage: "delineation",
      state: "running",
      covered_ranges: [{ start_sample: 0, end_sample: 500 }],
    });
    expect(state.coveredRanges).toEqual([{ start_sample: 0, end_sample: 500 }]);
    state = applyCaseSessionEvent(state, {
      seq: 2,
      stage: "delineation",
      state: "done",
    });
    expect(state.coveredRanges).toEqual([{ start_sample: 0, end_sample: 500 }]);
  });

  it("keeps report changes when only out_of_date is present in report detail", () => {
    let state = emptyCaseSessionState("s1");
    state = applyCaseSessionEvent(state, {
      seq: 1,
      stage: "report",
      state: "queued",
      detail: { out_of_date: true },
    });
    expect(state.report.out_of_date).toBe(true);
    expect(state.report.changes).toEqual([]);
  });
});

describe("applyCaseSessionSnapshot", () => {
  it("replaces hook fields from the public session payload", () => {
    const current = emptyCaseSessionState("old");
    current.seq = 5;
    current.patientContext = [{ id: "keep", value: "nope" }];
    const snapshot: CaseSessionPublicState = {
      id: "sess-1",
      patient_id: "pt-a",
      signal_id: "sig-1",
      graph_path: "demo.graph",
      status: "ready",
      stages: {
        signal: { state: "done" },
        delineation: { state: "done", covered_ranges: [{ start_sample: 0, end_sample: 40 }] },
        mapping: { state: "running" },
        context: { state: "queued" },
        math: { state: "queued" },
        reasoning: { state: "queued" },
        report: { state: "queued" },
      },
      report: { out_of_date: true, changes: [{ node: "hr", before: 70, after: 80 }] },
      reasoning_run_id: "run-9",
      covered_ranges: [{ start_sample: 0, end_sample: 40 }],
      signal: { sampling_rate: 500 },
      last_run_end_sample: 40,
      live: true,
      patient_context: [{ id: "age", value: 64 }],
      linked_metrics: ["qrs_duration"],
    };
    const merged = applyCaseSessionSnapshot(current, snapshot);
    expect(merged.sessionId).toBe("sess-1");
    expect(merged.patientId).toBe("pt-a");
    expect(merged.signalId).toBe("sig-1");
    expect(merged.graphPath).toBe("demo.graph");
    expect(merged.status).toBe("ready");
    expect(merged.stages.signal.state).toBe("done");
    expect(merged.stages.mapping.state).toBe("running");
    expect(merged.signalMeta).toEqual({ sampling_rate: 500 });
    expect(merged.coveredRanges).toEqual([{ start_sample: 0, end_sample: 40 }]);
    expect(merged.report.out_of_date).toBe(true);
    expect(merged.report.changes[0]?.node).toBe("hr");
    expect(merged.lastRunEndSample).toBe(40);
    expect(merged.live).toBe(true);
    expect(merged.reasoningRunId).toBe("run-9");
    expect(merged.patientContext).toEqual([{ id: "age", value: 64 }]);
    expect(merged.linkedMetrics).toEqual(["qrs_duration"]);
    expect(merged.seq).toBe(5);
  });

  it("defaults missing report and coverage arrays to empty values", () => {
    const merged = applyCaseSessionSnapshot(emptyCaseSessionState("s1"), {
      id: "s1",
      patient_id: "p",
      signal_id: "s",
      graph_path: "g",
      status: "running",
      stages: Object.fromEntries(CASE_SESSION_STAGES.map((name) => [name, { state: "queued" }])) as CaseSessionPublicState["stages"],
      report: undefined as unknown as CaseSessionPublicState["report"],
      reasoning_run_id: null,
      covered_ranges: undefined as unknown as CaseSessionPublicState["covered_ranges"],
      signal: {},
    });
    expect(merged.coveredRanges).toEqual([]);
    expect(merged.report).toEqual({ out_of_date: false, changes: [] });
  });

  it("keeps patient context and linked metrics when the snapshot omits them", () => {
    const current = emptyCaseSessionState("s1");
    current.patientContext = [{ id: "age", value: 55 }];
    current.linkedMetrics = ["hr"];
    const merged = applyCaseSessionSnapshot(current, {
      id: "s1",
      patient_id: "p",
      signal_id: "s",
      graph_path: "g",
      status: "running",
      stages: Object.fromEntries(CASE_SESSION_STAGES.map((name) => [name, { state: "queued" }])) as CaseSessionPublicState["stages"],
      report: { out_of_date: false, changes: [] },
      reasoning_run_id: null,
      covered_ranges: [],
      signal: {},
    });
    expect(merged.patientContext).toEqual([{ id: "age", value: 55 }]);
    expect(merged.linkedMetrics).toEqual(["hr"]);
  });

  it("copies model unreachable and missing context from the snapshot", () => {
    const merged = applyCaseSessionSnapshot(emptyCaseSessionState("s1"), {
      id: "s1",
      patient_id: "p",
      signal_id: "s",
      graph_path: "g",
      status: "waiting",
      stages: Object.fromEntries(CASE_SESSION_STAGES.map((name) => [name, { state: "queued" }])) as CaseSessionPublicState["stages"],
      report: { out_of_date: false, changes: [] },
      reasoning_run_id: null,
      covered_ranges: [],
      signal: {},
      model_unreachable: true,
      model_unreachable_notice: {
        cause: "bad_key",
        message: "The model API key is missing or invalid. Set it in settings.",
        user_fixable: true,
        wait: false,
      },
      patient_context_missing: true,
    });
    expect(merged.modelUnreachable).toBe(true);
    expect(merged.modelUnreachableNotice).toEqual({
      cause: "bad_key",
      message: "The model API key is missing or invalid. Set it in settings.",
      user_fixable: true,
      wait: false,
    });
    expect(merged.patientContextMissing).toBe(true);
  });
});

describe("contextTabsDone", () => {
  it("reads tabs_done from mapping detail and rejects non-numbers", () => {
    expect(contextTabsDone(null)).toBeNull();
    expect(contextTabsDone({ tabs_done: "3" })).toBeNull();
    expect(contextTabsDone({ tabs_done: 2.5 })).toBe(2.5);
  });
});

describe("mappingMissingContext", () => {
  it("reads missing_context from the mapping stage", () => {
    const stages = emptyCaseSessionState().stages;
    expect(mappingMissingContext(stages)).toBe(false);
    stages.mapping = { state: "done", detail: { missing_context: true } };
    expect(mappingMissingContext(stages)).toBe(true);
  });
});

describe("stageErrorReason", () => {
  it("prefers the stored error and classified notice", () => {
    expect(stageErrorReason(null)).toBe("");
    expect(stageErrorReason({ error: "provider overloaded" })).toBe("provider overloaded");
    expect(stageErrorReason({
      model_unreachable_notice: {
        cause: "bad_key",
        message: "OpenRouter API key is missing.",
        user_fixable: true,
        wait: false,
      },
    })).toBe("OpenRouter API key is missing. You can fix this");
  });
});

describe("contextPageLoadFailedLine", () => {
  it("includes the HTTP error", () => {
    expect(contextPageLoadFailedLine("")).toBe("The page could not be loaded.");
    expect(contextPageLoadFailedLine("500 Internal Server Error")).toBe(
      "The page could not be loaded: 500 Internal Server Error",
    );
  });
});

describe("parsePatientContext and mathVerdictsFromDetail", () => {
  it("skips invalid rows and stringifies unexpected value types", () => {
    expect(parsePatientContext(null)).toEqual([]);
    expect(parsePatientContext([null, [], { id: "  ", value: 1 }])).toEqual([]);
    expect(parsePatientContext([{ id: "note", value: { nested: true } }])).toEqual([
      { id: "note", value: "[object Object]" },
    ]);
  });

  it("accepts diagnosis aliases and coerces confidence values", () => {
    expect(mathVerdictsFromDetail(null)).toEqual([]);
    expect(mathVerdictsFromDetail({ candidates: [null, [], { id: "  ", diagnosis: "Long_QT" }] })).toEqual([]);
    expect(
      mathVerdictsFromDetail({
        candidates: [{ diagnosis: "Long_QT", confidence_value: { level: 2 }, missing_patient: ["age"] }],
      }),
    ).toEqual([
      { id: "Long_QT", math_status: undefined, confidence_value: "[object Object]", missing_patient: ["age"] },
    ]);
  });
});

describe("parseReasoningSubSteps invalid rows", () => {
  it("skips non-object sub step rows", () => {
    expect(parseReasoningSubSteps({ sub_steps: [null, "R0", { id: "R2", state: "running" }] })).toEqual([
      { id: "R2", state: "running", label: "R2" },
    ]);
  });
});

describe("parseReasoningSubSteps", () => {
  it("keeps only R0-R4 ids and coercing unknown states to queued", () => {
    expect(parseReasoningSubSteps(null)).toEqual([]);
    expect(parseReasoningSubSteps({ sub_steps: "nope" })).toEqual([]);
    const steps = parseReasoningSubSteps({
      sub_steps: [
        { id: "R0", state: "done", label: "Orient" },
        { id: "R9", state: "running", label: "skip" },
        { id: "R1", state: "weird" },
      ],
    });
    expect(steps).toEqual([
      { id: "R0", state: "done", label: "Orient" },
      { id: "R1", state: "queued", label: "R1" },
    ]);
  });
});

describe("runButtonEnabled live window size", () => {
  it("needs a full analysis window of new samples after the last run", () => {
    const stages = emptyCaseSessionState().stages;
    const fs = 250;
    const needed = samplesForSeconds(ANALYSIS_WINDOW_SECONDS, fs);
    expect(
      runButtonEnabled({
        live: true,
        stages,
        coveredRanges: [{ start_sample: 0, end_sample: needed - 1 }],
        samplingRate: fs,
        lastRunEndSample: 0,
      }),
    ).toBe(false);
    stages.mapping = { state: "done" };
    expect(
      runButtonEnabled({
        live: true,
        stages,
        coveredRanges: [{ start_sample: 0, end_sample: needed }],
        samplingRate: fs,
        lastRunEndSample: 0,
      }),
    ).toBe(true);
    stages.mapping = { state: "action_required" };
    expect(
      runButtonEnabled({
        live: true,
        stages,
        coveredRanges: [{ start_sample: 0, end_sample: needed }],
        samplingRate: fs,
        lastRunEndSample: 0,
      }),
    ).toBe(false);
  });

  it("blocks while reasoning runs and requires delineation and math when not live", () => {
    const stages = { ...emptyCaseSessionState().stages };
    stages.reasoning = { state: "running" };
    stages.delineation = { state: "done" };
    stages.mapping = { state: "done" };
    stages.math = { state: "done" };
    expect(
      runButtonEnabled({
        live: false,
        stages,
        coveredRanges: [{ start_sample: 0, end_sample: 1000 }],
        samplingRate: 250,
        lastRunEndSample: null,
      }),
    ).toBe(false);
    stages.reasoning = { state: "queued" };
    expect(
      runButtonEnabled({
        live: false,
        stages,
        coveredRanges: [],
        samplingRate: 250,
        lastRunEndSample: null,
      }),
    ).toBe(true);
    expect(
      runButtonEnabled({
        live: true,
        stages,
        coveredRanges: [{ start_sample: 10, end_sample: 20 }],
        samplingRate: 250,
        lastRunEndSample: null,
      }),
    ).toBe(false);
    stages.math = { state: "running" };
    expect(
      runButtonEnabled({
        live: false,
        stages,
        coveredRanges: [],
        samplingRate: 250,
        lastRunEndSample: null,
      }),
    ).toBe(false);
  });
});
