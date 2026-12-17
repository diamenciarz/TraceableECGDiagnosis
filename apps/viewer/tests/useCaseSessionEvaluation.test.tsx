import { renderHook, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { mergeCaseSessionSignalPayload, useCaseSessionEvaluation } from "../src/hooks/useCaseSessionEvaluation";
import { emptyCaseSessionState } from "../src/utils/caseSession";
import type { SignalDataPayload } from "../src/types";

const fetchCaseSessionEvaluation = vi.fn();

vi.mock("../src/services/api", () => ({
  fetchCaseSessionEvaluation: (...args: unknown[]) => fetchCaseSessionEvaluation(...args),
}));

describe("useCaseSessionEvaluation", () => {
  afterEach(() => {
    fetchCaseSessionEvaluation.mockReset();
  });

  it("refetches once when the math stage seq changes and not when it is unchanged", async () => {
    fetchCaseSessionEvaluation.mockResolvedValue({
      seq: 4,
      signal: { signal_id: "s1", lead_order: ["II"], data: { II: [0] } },
      rules: { visualization: [] },
      ranking: [],
    });
    let state = emptyCaseSessionState("sess-1");
    state.stages.math = { state: "running", seq: 4 };
    const hook = renderHook(({ session }) => useCaseSessionEvaluation(session), {
      initialProps: { session: state },
    });
    await waitFor(() => {
      expect(fetchCaseSessionEvaluation).toHaveBeenCalledTimes(1);
    });
    fetchCaseSessionEvaluation.mockClear();
    hook.rerender({ session: { ...state, seq: 99 } });
    await waitFor(() => {
      expect(fetchCaseSessionEvaluation).toHaveBeenCalledTimes(0);
    });
    state = {
      ...state,
      stages: { ...state.stages, math: { state: "done", seq: 5 } },
    };
    fetchCaseSessionEvaluation.mockResolvedValueOnce({
      seq: 5,
      signal: { signal_id: "s1", lead_order: ["II"], data: { II: [0] } },
      rules: { visualization: [] },
      ranking: [],
    });
    hook.rerender({ session: state });
    await waitFor(() => {
      expect(fetchCaseSessionEvaluation).toHaveBeenCalledTimes(1);
    });
    hook.unmount();
  });
});

describe("mergeCaseSessionSignalPayload", () => {
  it("overlays session evaluation delineation onto the base signal payload", () => {
    const base: SignalDataPayload = {
      signal_id: "s1",
      source_kind: "uploaded",
      label: "x",
      sampling_rate: 100,
      lead_order: ["II"],
      data: { II: [0, 1, 2] },
    };
    const merged = mergeCaseSessionSignalPayload(base, {
      seq: 1,
      signal: {
        ...base,
        delineation: { II: { P_peaks: [1] } },
      },
      rules: { visualization: [] },
      ranking: [],
    });
    expect(merged?.delineation?.II?.P_peaks).toEqual([1]);
  });
});
