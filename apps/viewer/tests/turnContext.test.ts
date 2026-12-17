import { describe, expect, it } from "vitest";

import {
  aggregateTurnCosts,
  alignCostTurns,
  fillByTurnKey,
  formatContextFill,
  formatContextTokensLabel,
  shownContextWindow,
  turnCostTooltipLines,
} from "../src/utils/turnContext";

describe("turnContext helpers", () => {
  it("formats occupancy and zips old cost rows onto turns", () => {
    expect(formatContextFill(32000, 128000)).toBe("32,000 / 128,000 (25.0%)");
    expect(formatContextFill(400, null)).toBe("400 tokens");
    const aligned = alignCostTurns(
      [{ prompt_tokens: 10 }, { prompt_tokens: 20 }],
      { checkpoints: [{ index: 0, name: "Current", turn_count: 2 }] },
    );
    expect(aligned.map((row) => [row.checkpoint_index, row.turn])).toEqual([[0, 0], [0, 1]]);
  });

  it("shows a stored token cap and ignores it for windows of 256k or less", () => {
    expect(shownContextWindow(1_000_000, null)).toBe(1_000_000);
    expect(shownContextWindow(1_000_000, 524_288)).toBe(524_288);
    expect(shownContextWindow(1_000_000, 1_000_000)).toBe(1_000_000);
    expect(shownContextWindow(1_000_000, 2_000_000)).toBe(1_000_000);
    expect(shownContextWindow(1_048_576, 262_144)).toBe(262_144);
    expect(shownContextWindow(262_144, 1_000)).toBe(262_144);
    expect(shownContextWindow(128_000, 524_288)).toBe(128_000);
    expect(shownContextWindow(200_000, 50_000)).toBe(200_000);
    expect(shownContextWindow(null, 524_288)).toBeNull();
    expect(shownContextWindow(1_000_000, 0)).toBe(1_000_000);
    expect(formatContextTokensLabel(524_288, false)).toBe("512k");
    expect(formatContextTokensLabel(262_144, false)).toBe("256k");
    expect(formatContextTokensLabel(1_048_576, true)).toBe("1024k · full");
    expect(formatContextTokensLabel(1_000_000, true)).toBe("1,000,000 · full");
    const capped = fillByTurnKey(
      [{ checkpoint_index: 0, turn: 0, prompt_tokens: 32000, context_length: 1_048_576 }],
      524_288,
    );
    expect(capped["0:0"]).toEqual({ promptTokens: 32000, contextLength: 524_288 });
    const small = fillByTurnKey(
      [{ checkpoint_index: 0, turn: 0, prompt_tokens: 32000, context_length: 128_000 }],
      50_000,
    );
    expect(small["0:0"]).toEqual({ promptTokens: 32000, contextLength: 128_000 });
    expect(formatContextFill(32000, small["0:0"].contextLength)).toBe("32,000 / 128,000 (25.0%)");
  });
});
describe("aggregateTurnCosts", () => {
  it("sums lead, worker, and judge rows on the same turn", () => {
    const totals = aggregateTurnCosts([
      { checkpoint_index: 0, turn: 2, prompt_tokens: 90_000, completion_tokens: 1_000, usd: 0.12 },
      { checkpoint_index: 0, turn: 2, prompt_tokens: 4_000, completion_tokens: 200, usd: 0.03, role: "worker", parent_id: "lead" },
      { checkpoint_index: 0, turn: 2, prompt_tokens: 1_000, completion_tokens: 50, usd: 0.01, role: "finding_check" },
      { checkpoint_index: 0, turn: 3, prompt_tokens: 500, completion_tokens: 10, usd: 0.005 },
    ]);
    expect(totals).toEqual([
      {
        checkpoint_index: 0,
        turn: 2,
        prompt_tokens: 95_000,
        completion_tokens: 1_250,
        usd: 0.16,
      },
      {
        checkpoint_index: 0,
        turn: 3,
        prompt_tokens: 500,
        completion_tokens: 10,
        usd: 0.005,
      },
    ]);
    expect(turnCostTooltipLines(totals[0], true)).toEqual([
      "Turn 2",
      "95,000 input · 1,250 output",
      "$0.1600",
    ]);
  });

  it("treats cost_usd-only rows like legacy usd rows", () => {
    const legacy = aggregateTurnCosts([
      { checkpoint_index: 0, turn: 1, prompt_tokens: 100, completion_tokens: 10, usd: 0.05 },
    ]);
    const modern = aggregateTurnCosts([
      { checkpoint_index: 0, turn: 1, prompt_tokens: 100, completion_tokens: 10, cost_usd: 0.05 },
    ]);
    expect(modern).toEqual(legacy);
  });
});

describe("per-turn fill ignores worker and judge rows", () => {
  it("keeps the lead's prompt tokens when workers log on the same turn", () => {
    const fills = fillByTurnKey(
      alignCostTurns(
        [
          { checkpoint_index: 0, turn: 2, prompt_tokens: 90_000, context_length: 200_000 },
          { checkpoint_index: 0, turn: 2, prompt_tokens: 4_000, context_length: 200_000, role: "worker", parent_id: "lead" },
          { checkpoint_index: 0, turn: 2, prompt_tokens: 1_000, context_length: 200_000, role: "finding_check" },
        ],
        null,
      ),
    );
    expect(fills["0:2"].promptTokens).toBe(90_000);
  });

  it("does not let untagged worker rows take lead turn slots", () => {
    const outline = { checkpoints: [{ index: 0, turn_count: 2 }] } as never;
    const fills = fillByTurnKey(
      alignCostTurns(
        [
          { prompt_tokens: 10_000, context_length: 200_000 },
          { prompt_tokens: 500, context_length: 200_000, role: "worker" },
          { prompt_tokens: 20_000, context_length: 200_000 },
        ],
        outline,
      ),
    );
    expect(fills["0:0"].promptTokens).toBe(10_000);
    expect(fills["0:1"].promptTokens).toBe(20_000);
  });
});
