import type { BuilderCostPoint, BuilderHistoryOutline } from "../services/api";
import { rowCostUsd } from "./costRow";
import { formatTokenCount } from "./formatTokenCount";
import { CONTEXT_STEP_TOKENS, parseContextTokens } from "./uiPreferences";

export type ContextFill = {
  promptTokens: number;
  contextLength: number | null;
};

/**
 * Window shown for a turn. A stored cap below the model window narrows it.
 * Missing, invalid, and above-window caps are the full window. A window of
 * one step (262,144 tokens) or less ignores the stored cap. Unknown windows stay unknown.
 */
export function shownContextWindow(
  modelWindow: number | null | undefined,
  storedTokens: number | null | undefined,
): number | null {
  const model = typeof modelWindow === "number" && Number.isFinite(modelWindow) && modelWindow > 0
    ? Math.floor(modelWindow)
    : null;
  if (model == null) {
    return null;
  }
  if (model <= CONTEXT_STEP_TOKENS) {
    return model;
  }
  const stored = parseContextTokens(storedTokens);
  if (stored == null || stored >= model) {
    return model;
  }
  return stored;
}

/** Step ticks use binary k (512 × 1024 tokens reads `512k`). Other counts stay grouped integers. */
export function formatContextTokenCount(value: number): string {
  const rounded = Math.max(0, Math.round(value));
  if (rounded >= 1024 && rounded % 1024 === 0) {
    return `${rounded / 1024}k`;
  }
  return formatTokenCount(rounded);
}

/** Slider readout, e.g. `512k` or `1024k · full`. */
export function formatContextTokensLabel(tokens: number, full: boolean): string {
  const body = formatContextTokenCount(tokens);
  return full ? `${body} · full` : body;
}

export function contextFillRatio(
  promptTokens: number,
  contextLength: number | null | undefined,
): number | null {
  if (!contextLength || contextLength <= 0) {
    return null;
  }
  return Math.min(1, Math.max(0, promptTokens / contextLength));
}

export function contextFillColor(fill: number | null): string {
  if (fill == null) {
    return "rgba(255, 255, 255, 0.22)";
  }
  if (fill >= 0.8) {
    return "#e57373";
  }
  if (fill >= 0.5) {
    return "#f3cf79";
  }
  return "#5ec8ff";
}

export function formatContextFill(
  promptTokens: number,
  contextLength: number | null | undefined,
): string {
  const tokens = formatTokenCount(promptTokens);
  if (!contextLength || contextLength <= 0) {
    return `${tokens} tokens`;
  }
  const percent = ((promptTokens / contextLength) * 100).toFixed(1);
  return `${tokens} / ${formatTokenCount(contextLength)} (${percent}%)`;
}

export function turnFillKey(checkpoint: number, turn: number): string {
  return `${checkpoint}:${turn}`;
}

const LEAD_ROLES = new Set(["builder", "lead"]);
const SUBAGENT_ROLES = new Set([
  "worker",
  "research",
  "graph",
  "audit",
  "survey",
  "subagent",
  "finding_check",
]);

/** True for a worker or judge cost row. Untagged rows are the lead (mirrors workers.is_subagent_role). */
export function isSubagentCostRow(row: BuilderCostPoint): boolean {
  const role = String(row.role ?? "").trim().toLowerCase();
  if (LEAD_ROLES.has(role)) {
    return false;
  }
  if (SUBAGENT_ROLES.has(role)) {
    return true;
  }
  return Boolean(String(row.parent_id ?? "").trim());
}

export function alignCostTurns(
  points: BuilderCostPoint[] | null | undefined,
  outline: BuilderHistoryOutline | null | undefined,
): BuilderCostPoint[] {
  // Worker and judge rows carry the lead's dispatch turn; only lead rows describe the lead's context.
  const rows = (points ?? []).filter((row) => !isSubagentCostRow(row));
  const slots: Array<[number, number]> = [];
  for (const checkpoint of outline?.checkpoints ?? []) {
    for (let turn = 0; turn < checkpoint.turn_count; turn += 1) {
      slots.push([checkpoint.index, turn]);
    }
  }
  const used = new Set(
    rows
      .filter((row) => row.checkpoint_index != null && row.turn != null)
      .map((row) => turnFillKey(Number(row.checkpoint_index), Number(row.turn))),
  );
  const unused = slots.filter(([checkpoint, turn]) => !used.has(turnFillKey(checkpoint, turn)));
  let next = 0;
  return rows.map((row) => {
    if (row.checkpoint_index != null && row.turn != null) {
      return row;
    }
    const slot = unused[next];
    next += 1;
    if (!slot) {
      return row;
    }
    return { ...row, checkpoint_index: slot[0], turn: slot[1] };
  });
}

export type TurnCostTotal = {
  checkpoint_index: number;
  turn: number;
  prompt_tokens: number;
  completion_tokens: number;
  usd: number | null;
};

/** Sum every cost row on a turn (lead, workers, and judges). */
export function aggregateTurnCosts(points: BuilderCostPoint[]): TurnCostTotal[] {
  const buckets = new Map<string, TurnCostTotal & { usdSum: number; usdIncomplete: boolean }>();
  for (const row of points) {
    if (row.checkpoint_index == null || row.turn == null) {
      continue;
    }
    const checkpoint = Number(row.checkpoint_index);
    const turn = Number(row.turn);
    const key = turnFillKey(checkpoint, turn);
    const existing = buckets.get(key);
    const bucket = existing ?? {
      checkpoint_index: checkpoint,
      turn,
      prompt_tokens: 0,
      completion_tokens: 0,
      usd: null,
      usdSum: 0,
      usdIncomplete: false,
    };
    bucket.prompt_tokens += Math.max(0, Number(row.prompt_tokens || 0));
    bucket.completion_tokens += Math.max(0, Number(row.completion_tokens || 0));
    const charge = rowCostUsd(row);
    if (charge == null || !Number.isFinite(Number(charge))) {
      bucket.usdIncomplete = true;
    } else {
      bucket.usdSum += Number(charge);
    }
    buckets.set(key, bucket);
  }
  return [...buckets.values()]
    .sort((left, right) => left.checkpoint_index - right.checkpoint_index || left.turn - right.turn)
    .map((bucket) => ({
      checkpoint_index: bucket.checkpoint_index,
      turn: bucket.turn,
      prompt_tokens: bucket.prompt_tokens,
      completion_tokens: bucket.completion_tokens,
      usd: bucket.usdIncomplete ? null : bucket.usdSum,
    }));
}

export function turnCostTooltipLines(
  row: TurnCostTotal,
  costKnown: boolean,
): string[] {
  const title = row.checkpoint_index > 0
    ? `Checkpoint ${row.checkpoint_index} · Turn ${row.turn}`
    : `Turn ${row.turn}`;
  const lines = [
    title,
    `${formatTokenCount(row.prompt_tokens)} input · ${formatTokenCount(row.completion_tokens)} output`,
  ];
  if (costKnown && row.usd != null) {
    lines.push(`$${row.usd.toFixed(4)}`);
  }
  return lines;
}

export function fillByTurnKey(
  points: BuilderCostPoint[],
  storedTokens?: number | null,
): Record<string, ContextFill> {
  const out: Record<string, ContextFill> = {};
  for (const row of points) {
    if (row.checkpoint_index == null || row.turn == null) {
      continue;
    }
    out[turnFillKey(row.checkpoint_index, row.turn)] = {
      promptTokens: row.prompt_tokens ?? 0,
      contextLength: shownContextWindow(row.context_length, storedTokens),
    };
  }
  return out;
}