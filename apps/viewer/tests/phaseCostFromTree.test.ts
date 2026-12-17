import { describe, expect, it } from "vitest";

import { phaseCostFromTree } from "../src/components/inspector/inspectorModel";
import type { InspectorRunTree } from "../src/components/inspector/inspectorTypes";

const tokens = { prompt: 1, completion: 1, cached: 0, total: 2 };

function phase(phaseId: string, cost: number | null, agentUsd: number): InspectorRunTree["phases"][number] {
  return {
    phase_id: phaseId,
    status: "completed",
    cost_usd: cost,
    tokens,
    inputs: [],
    outputs: [],
    error: null,
    stop: null,
    agent_count: 1,
    agents: [
      {
        agent_id: "child",
        parent_id: null,
        kind: "worker",
        turns: 1,
        status: "finished",
        cost_usd: agentUsd,
        tokens,
        call_count: 1,
      },
    ],
    counts: { done: 1, cache_hit: 0, failed: 0, running: 0 },
    child_runs: [],
  };
}

describe("phaseCostFromTree", () => {
  it("uses the job total and the stage split, not the sum of child agents", () => {
    const tree = {
      run_id: "evaluation:runs/job",
      kind: "evaluation_job",
      kb_hash: "kb",
      signal_id: null,
      setup_id: null,
      agent_version: null,
      dataset: null,
      path_kind: "rules_only",
      status: "completed",
      cost_usd: 0.25,
      tokens,
      stop: null,
      error: null,
      phase_count: 2,
      phases: [phase("mapping", 0.25, 9), phase("rules", 0, 9)],
      call_count: 1,
    } as InspectorRunTree;
    const cost = phaseCostFromTree(tree);
    expect(cost?.total).toBe(0.25);
    expect(cost?.usd_known).toBe(true);
    expect(cost?.by_phase?.mapping?.usd).toBe(0.25);
    expect(cost?.by_phase?.rules?.usd).toBe(0);
    expect(cost?.by_phase?.reasoning).toBeUndefined();
  });
});
