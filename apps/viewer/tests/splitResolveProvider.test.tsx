import { useEffect } from "react";
import { cleanup, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { EvaluationProvider, useEvaluation } from "../src/components/evaluation/state";

const version = "sp1-0123456789ab";

const mocks = vi.hoisted(() => ({
  fetchEvaluationTests: vi.fn(),
  fetchEvaluationDatasets: vi.fn(),
  fetchEvaluations: vi.fn(),
  fetchDelineationStrategies: vi.fn(),
  fetchUiPreferences: vi.fn(),
  fetchEvaluationAgents: vi.fn(),
  fetchEvaluationSetup: vi.fn(),
  fetchEvaluationCost: vi.fn(),
  saveUiPreferences: vi.fn(async () => ({})),
  resolveEvaluationSplits: vi.fn(async () => ({ sets: {}, counts: {}, warnings: [] })),
}));

vi.mock("../src/services/evaluationApi", () => mocks);

function Warnings() {
  const { state, actions } = useEvaluation();
  useEffect(() => {
    void actions.ensureLoaded();
  }, [actions]);
  return (
    <div>
      <p data-testid="saved-old">{state.evaluationSplits.old ?? ""}</p>
      <ul>
        {state.splitSets.warnings.map((warning) => (
          <li key={`${warning.dataset}-${warning.code}`}>{warning.dataset}:{warning.code}:{warning.message}</li>
        ))}
      </ul>
    </div>
  );
}

describe("EvaluationProvider split resolve", () => {
  afterEach(() => {
    cleanup();
  });

  beforeEach(() => {
    vi.clearAllMocks();
    mocks.fetchEvaluationTests.mockResolvedValue({ tests: [] });
    mocks.fetchEvaluationDatasets.mockResolvedValue({ datasets: [] });
    mocks.fetchEvaluations.mockResolvedValue({ evaluations: [] });
    mocks.fetchDelineationStrategies.mockResolvedValue({ strategies: [], default_strategy: "" });
    mocks.fetchEvaluationAgents.mockResolvedValue({ agents: [] });
    mocks.fetchEvaluationSetup.mockResolvedValue({ setup: null });
    mocks.fetchEvaluationCost.mockResolvedValue(null);
    mocks.fetchUiPreferences.mockResolvedValue({
      evaluation_splits: { old: "holdout", tiny: version },
    });
  });

  it("sends a malformed saved version as missing and keeps the picker value", async () => {
    render(
      <EvaluationProvider>
        <Warnings />
      </EvaluationProvider>,
    );
    await waitFor(() => {
      expect(mocks.resolveEvaluationSplits).toHaveBeenCalledWith({ old: null, tiny: version });
    });
    expect(screen.getByTestId("saved-old")).toHaveTextContent("holdout");
    expect(screen.getByText(`old:missing_version:split holdout no longer exists`)).toBeInTheDocument();
  });
});
