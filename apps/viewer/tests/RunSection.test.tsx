import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { RunSection } from "../src/components/evaluation/RunSection";
import { EMPTY_EVALUATION_STATE } from "../src/components/evaluation/state/evaluationReducer";

const box = vi.hoisted(() => ({ costLimit: "2" }));

vi.mock("../src/components/evaluation/state", () => ({
  useEvaluation: () => ({
    state: {
      costLimit: box.costLimit,
      plan: { counts: { done: 1, compute: 0, rejected: 0, paid: {} } },
      job: null,
      busy: false,
      delineator: "GroundTruthLudb",
      strategies: ["GroundTruthLudb"],
      statuses: [],
      accepted: null,
      activeKb: "",
      kbHash: "",
    },
    actions: {
      setDelineator: vi.fn(),
      setCostLimit: vi.fn(),
      run: vi.fn(),
    },
    setupReady: true,
  }),
}));

afterEach(() => {
  box.costLimit = "2";
  cleanup();
});

describe("RunSection cost field", () => {
  it("test_cost_field_says_whole_evaluation", () => {
    render(<RunSection />);
    const field = screen.getByLabelText("Cost limit for the whole evaluation ($)");
    expect(field).toHaveValue("2");
    expect(EMPTY_EVALUATION_STATE.costLimit).toBe("2");
    expect(screen.getByText(/One cap for all tests in this run together/)).toBeTruthy();
    expect(screen.getByTestId("evaluation-plan-summary").textContent).not.toContain(
      "Paid steps will be skipped",
    );
  });

  it("an empty cost field says paid steps will be skipped", () => {
    box.costLimit = "";
    render(<RunSection />);
    expect(screen.getByTestId("evaluation-plan-summary").textContent).toContain(
      "Paid steps will be skipped: no cost limit",
    );
  });
});
