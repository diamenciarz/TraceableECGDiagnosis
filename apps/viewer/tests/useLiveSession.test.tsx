import { renderHook, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { useLiveSession } from "../src/hooks/useLiveSession";

const fetchLiveSession = vi.fn();

vi.mock("../src/services/api", () => ({
  fetchLiveSession: (...args: unknown[]) => fetchLiveSession(...args),
  liveEventsUrl: (id: string, since = 0) => `http://localhost:8000/api/live/${id}/events?since=${since}`,
  setLiveReasoningAuto: vi.fn(async () => ({})),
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

describe("useLiveSession", () => {
  afterEach(() => {
    FakeEventSource.instances = [];
    fetchLiveSession.mockReset();
  });

  it("does not open an event source until the open signal is that live session", () => {
    vi.stubGlobal("EventSource", FakeEventSource);
    const closed = renderHook(() => useLiveSession(null));
    expect(FakeEventSource.instances).toHaveLength(0);
    expect(closed.result.current.signalId).toBe("");
    closed.unmount();
  });

  it("applies one SSE payload onto the timeline and closes on unmount", async () => {
    vi.stubGlobal("EventSource", FakeEventSource);
    fetchLiveSession.mockResolvedValue({
      id: "abc",
      signal_id: "uploaded:live/abc",
      status: "running",
      samples_written: 0,
      sampling_rate: 10,
      tokens_used: 0,
      token_cap: null,
      reasoning_auto: false,
      plot_mode: "scroll",
      event_markers: [],
      seq: 0,
    });
    const hook = renderHook(() => useLiveSession("abc"));
    await waitFor(() => {
      expect(FakeEventSource.instances).toHaveLength(1);
    });
    expect(FakeEventSource.instances[0].url).toContain("/api/live/abc/events?since=0");
    FakeEventSource.instances[0].emit({
      id: "abc",
      signal_id: "uploaded:live/abc",
      samples_written: 20,
      new_beats: [],
      window: { start_sample: 10, end_sample: 20 },
      ranking: [],
      timeline_delta: {
        kind: "splice",
        n_samples: 20,
        keep: 0,
        heartbeats_added: [{ start_sample: 0, end_sample: 20, r_peak: 10 }],
        diagnoses: [],
        values_added: {},
        cached_ranges: [],
      },
      event_markers: [{ id: "balloon", label: "balloon inflated", sample: 15 }],
      tokens_used: 7,
      token_cap: null,
      reasoning_auto: false,
      sampling_rate: 10,
      plot_mode: "sweep",
      status: "running",
      seq: 1,
    });
    await waitFor(() => {
      expect(hook.result.current.samplesWritten).toBe(20);
    });
    expect(hook.result.current.tokensUsed).toBe(7);
    expect(hook.result.current.plotMode).toBe("sweep");
    expect(hook.result.current.eventMarkers[0].label).toBe("balloon inflated");
    expect(hook.result.current.timeline?.heartbeats).toHaveLength(1);
    expect(hook.result.current.lastEvent?.signal_id).toBe("uploaded:live/abc");
    hook.unmount();
    expect(FakeEventSource.instances[0].closed).toBe(true);
  });

  it("keeps the ranking when a later delta omits it", async () => {
    vi.stubGlobal("EventSource", FakeEventSource);
    fetchLiveSession.mockResolvedValue({
      id: "abc",
      signal_id: "uploaded:live/abc",
      status: "running",
      samples_written: 0,
      sampling_rate: 10,
      tokens_used: 0,
      token_cap: null,
      reasoning_auto: true,
      plot_mode: "scroll",
      event_markers: [],
      seq: 0,
      flushed_seq: 0,
      ranking: [{ name: "kept", active: true }],
    });
    const hook = renderHook(() => useLiveSession("abc"));
    await waitFor(() => {
      expect(hook.result.current.ranking).toEqual([{ name: "kept", active: true }]);
    });
    FakeEventSource.instances[0].emit({
      id: "abc",
      signal_id: "uploaded:live/abc",
      kind: "delta",
      samples_written: 20,
      status: "running",
      seq: 1,
      start_sample: 0,
      end_sample: 20,
    });
    await waitFor(() => {
      expect(hook.result.current.seq).toBe(1);
    });
    expect(hook.result.current.ranking).toEqual([{ name: "kept", active: true }]);
    hook.unmount();
  });
});
