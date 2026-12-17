import { renderHook, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { applyCaseSessionEvent, emptyCaseSessionState } from "../src/utils/caseSession";
import { resumeCaseSessionEvents, useCaseSession } from "../src/hooks/useCaseSession";

const fetchCaseSession = vi.fn();

vi.mock("../src/services/api", () => ({
  fetchCaseSession: (...args: unknown[]) => fetchCaseSession(...args),
  caseEventsUrl: (id: string, since = 0) => `http://localhost:8000/api/case-sessions/${id}/events?since=${since}`,
  fetchWikiIndex: vi.fn(async () => []),
  fetchActiveKb: vi.fn(async () => ({ path: "", source: "fallback" })),
}));

class FakeEventSource {
  static instances: FakeEventSource[] = [];
  url: string;
  onmessage: ((event: MessageEvent) => void) | null = null;
  onerror: (() => void) | null = null;
  closed = false;

  constructor(url: string) {
    this.url = url;
    FakeEventSource.instances.push(this);
  }

  close() {
    this.closed = true;
  }

  emit(payload: unknown) {
    this.onmessage?.({ data: JSON.stringify(payload) } as MessageEvent);
  }
}

describe("useCaseSession", () => {
  afterEach(() => {
    FakeEventSource.instances = [];
    fetchCaseSession.mockReset();
  });

  it("does not open an event source until a session id is set", () => {
    vi.stubGlobal("EventSource", FakeEventSource);
    const closed = renderHook(() => useCaseSession(null));
    expect(FakeEventSource.instances).toHaveLength(0);
    expect(closed.result.current.sessionId).toBe("");
    closed.unmount();
  });

  it("applies stage events in order and resumes with since", async () => {
    vi.stubGlobal("EventSource", FakeEventSource);
    fetchCaseSession.mockResolvedValue({
      id: "abc",
      patient_id: "p1",
      signal_id: "uploaded:demo/x",
      graph_path: "tiny.graphml",
      status: "running",
      stages: {
        signal: { state: "running" },
      },
      report: { out_of_date: false, changes: [] },
      reasoning_run_id: null,
      covered_ranges: [],
      signal: {},
    });
    const hook = renderHook(() => useCaseSession("abc"));
    await waitFor(() => {
      expect(FakeEventSource.instances).toHaveLength(1);
    });
    expect(FakeEventSource.instances[0].url).toContain("/api/case-sessions/abc/events?since=0");
    FakeEventSource.instances[0].emit({ seq: 1, stage: "signal", state: "done" });
    FakeEventSource.instances[0].emit({ seq: 2, stage: "delineation", state: "running" });
    await waitFor(() => {
      expect(hook.result.current.stages.signal.state).toBe("done");
    });
    expect(hook.result.current.seq).toBe(2);
    const merged = applyCaseSessionEvent(hook.result.current, { seq: 1, stage: "signal", state: "queued" });
    expect(merged.seq).toBe(2);
    hook.unmount();
    FakeEventSource.instances[0].close();
    const resumed = resumeCaseSessionEvents("abc", 1);
    expect(resumed.url).toContain("since=1");
    resumed.close();
  });
});

describe("applyCaseSessionEvent", () => {
  it("updates report out-of-date payload from events", () => {
    let state = emptyCaseSessionState("s1");
    state = applyCaseSessionEvent(state, {
      seq: 1,
      stage: "report",
      state: "queued",
      detail: { out_of_date: true, changes: [{ node: "troponin", before: 1, after: 2 }] },
    });
    expect(state.report.out_of_date).toBe(true);
    expect(state.report.changes[0]?.node).toBe("troponin");
  });
});
