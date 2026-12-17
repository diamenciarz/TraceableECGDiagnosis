import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useMappingReviewHost } from "../src/components/mapping/useMappingReviewHost";
import type { MappingReviewPayload } from "../src/components/mapping/mappingReviewModel";
import {
  STATUS_BEHAVIOUR,
  groundTruthVisible,
  isCellTickable,
} from "../src/utils/evaluationTicks";

const mocks = vi.hoisted(() => ({
  fetchMappingReview: vi.fn(),
  saveMappingReviewDraft: vi.fn(async () => ({})),
  acceptMappingReview: vi.fn(async () => ({})),
  fetchEvaluationReview: vi.fn(),
  saveEvaluationReviewDraft: vi.fn(async () => ({})),
  acceptEvaluationReview: vi.fn(async () => ({})),
  useEvaluation: vi.fn(),
  refreshCells: vi.fn(async () => undefined),
}));

vi.mock("../src/services/api", () => mocks);
vi.mock("../src/components/evaluation/state", () => ({ useEvaluation: mocks.useEvaluation }));

import { WikiMappingReviewPane } from "../src/components/wiki/WikiMappingReviewPane";
import { ReviewSection } from "../src/components/evaluation/ReviewSection";

function payload(overrides: Record<string, unknown> = {}): MappingReviewPayload {
  return {
    needs_rerun: false,
    message: "",
    state: "action_required",
    accepted: false,
    stale: false,
    counts: { escalated: 1, decided: 0 },
    escalated: [
      {
        kind: "node",
        section: "escalated",
        node_name: "has_diabetes",
        label: "Diabetes",
        datatype: "bool",
        candidate_set_hash: "csh1:aaa",
        resolution_status: "escalated",
        reason: "clinic versus intake",
        candidates: [{ candidate_id: "cand:true", value: true, quotes: ["q"], spans: [] }],
      },
    ],
    decided: [],
    resolved: [],
    documents: [{ document_id: "clinic", document_name: "clinic", text: "q" }],
    draft: [],
    picks: [],
    can_accept: false,
    ...overrides,
  } as MappingReviewPayload;
}

function evaluationContext(rules: string | undefined) {
  mocks.useEvaluation.mockReturnValue({
    state: {
      accepted: { setup_id: "su1-a" },
      tests: [{ signal_id: "dataset:d/r1", record_id: "r1" }],
      cellStatus: { "dataset:d/r1": rules ? { rules } : {} },
    },
    actions: { refreshCells: mocks.refreshCells },
    setupReady: true,
  });
}

beforeEach(() => {
  for (const fn of Object.values(mocks)) {
    fn.mockClear();
  }
});
afterEach(cleanup);

const SRC = resolve(__dirname, "../src/components");

describe("STA-341 review host hook", () => {
  it("both hosts get their load/draft/accept state from useMappingReviewHost", () => {
    for (const file of ["wiki/WikiMappingReviewPane.tsx", "evaluation/ReviewSection.tsx"]) {
      const text = readFileSync(resolve(SRC, file), "utf8");
      expect(text).toContain("useMappingReviewHost(");
      expect(text).not.toMatch(/useEffect\([^)]*fetch/s);
      expect(text).not.toContain("setPicks(");
    }
  });

  it("loads the draft, saves picks and refetches after accept", async () => {
    const fetch = vi.fn(async () => payload({ draft: [{ kind: "node", node_name: "has_diabetes", value: true }] }));
    const saveDraft = vi.fn(async () => ({}));
    const accept = vi.fn(async () => ({}));
    const { result } = renderHook(() =>
      useMappingReviewHost({ open: true, identity: "s1", api: { fetch, saveDraft, accept } }),
    );
    await waitFor(() => expect(result.current.status).toBe("ready"));
    expect(result.current.picks).toHaveLength(1);
    act(() => result.current.persist([]));
    expect(saveDraft).toHaveBeenCalledWith([]);
    act(() => result.current.accept());
    await waitFor(() => expect(accept).toHaveBeenCalled());
    await waitFor(() => expect(fetch).toHaveBeenCalledTimes(2));
  });

  it("stays idle when closed and reports a missing identity", async () => {
    const api = { fetch: vi.fn(), saveDraft: vi.fn(), accept: vi.fn() };
    const closed = renderHook(() => useMappingReviewHost({ open: false, identity: "s1", api }));
    expect(closed.result.current.status).toBe("idle");
    const noId = renderHook(() => useMappingReviewHost({ open: true, identity: " ", api }));
    await waitFor(() => expect(noId.result.current.status).toBe("error"));
    expect(api.fetch).not.toHaveBeenCalled();
  });

  it("Wiki host still reads the session route", async () => {
    mocks.fetchMappingReview.mockResolvedValue(payload());
    render(
      <WikiMappingReviewPane
        sessionId="sess1"
        stages={{ mapping: { state: "action_required" } } as never}
      />,
    );
    await waitFor(() => expect(mocks.fetchMappingReview).toHaveBeenCalledWith("sess1"));
    expect(mocks.fetchEvaluationReview).not.toHaveBeenCalled();
  });
});

describe("STA-341 evaluation review section", () => {
  it("renders nothing when no record waits on a review", () => {
    evaluationContext("done");
    const view = render(<ReviewSection />);
    expect(view.container.innerHTML).toBe("");
  });

  it("opens a needs_review record through the evaluation routes, never the session routes", async () => {
    evaluationContext("needs_review");
    mocks.fetchEvaluationReview.mockResolvedValue(
      payload({ review_state: "needs_review", blind: true, review_digest: "" }),
    );
    render(<ReviewSection />);
    fireEvent.click(screen.getByTestId("evaluation-review-open-dataset:d/r1"));
    await waitFor(() =>
      expect(mocks.fetchEvaluationReview).toHaveBeenCalledWith("su1-a", "dataset:d/r1"),
    );
    expect(await screen.findByTestId("evaluation-review-host")).toHaveAttribute(
      "data-review-state",
      "needs_review",
    );
    expect(mocks.fetchMappingReview).not.toHaveBeenCalled();
  });

  it("shows the type-changed warning for a stale review", async () => {
    evaluationContext("stale");
    mocks.fetchEvaluationReview.mockResolvedValue(
      payload({ review_state: "stale", type_changed: true, stale: true }),
    );
    render(<ReviewSection />);
    fireEvent.click(screen.getByTestId("evaluation-review-open-dataset:d/r1"));
    expect(await screen.findByTestId("evaluation-review-type-changed")).toBeInTheDocument();
  });

  it("renders only the blind allowlist: no ground truth, labels or paths reach the page", async () => {
    evaluationContext("needs_review");
    mocks.fetchEvaluationReview.mockResolvedValue(
      payload({ review_state: "needs_review", blind: true }),
    );
    render(<ReviewSection />);
    fireEvent.click(screen.getByTestId("evaluation-review-open-dataset:d/r1"));
    const host = await screen.findByTestId("evaluation-review-host");
    for (const hidden of ["ground_truth", "label.json", "graph_path", "patient_id", "note_verdicts"]) {
      expect(host.textContent ?? "").not.toContain(hidden);
    }
  });
});

describe("STA-341 cell statuses", () => {
  it("never lets the new gated statuses be ticked", () => {
    for (const status of ["unknown", "unavailable", "needs_review", "stale", "blocked"] as const) {
      expect(STATUS_BEHAVIOUR[status].tickable).toBe(false);
      expect(isCellTickable("rules", { rules: status })).toBe(false);
    }
    expect(isCellTickable("rules", { rules: "outdated" })).toBe(true);
    expect(isCellTickable("rules", { rules: "none" })).toBe(true);
  });

  it("shows ground truth only when the review is accepted or absent", () => {
    expect(groundTruthVisible(undefined)).toBe(true);
    expect(groundTruthVisible({ rules: "done" })).toBe(true);
    expect(groundTruthVisible({ rules: "none" })).toBe(true);
    for (const status of ["needs_review", "stale", "blocked", "unavailable"] as const) {
      expect(groundTruthVisible({ rules: status })).toBe(false);
    }
  });
});
