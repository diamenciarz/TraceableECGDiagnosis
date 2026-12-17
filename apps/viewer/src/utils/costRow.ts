/** Read a per-call charge from a cost.jsonl row or API point (``cost_usd`` or legacy ``usd``). */

export type CostMoneyRow = {
  cost_usd?: number | null;
  usd?: number | null;
};

export function rowCostUsd(row: CostMoneyRow | null | undefined): number | null {
  if (!row) {
    return null;
  }
  const primary = row.cost_usd;
  if (primary != null && Number.isFinite(Number(primary))) {
    return Number(primary);
  }
  const legacy = row.usd;
  if (legacy != null && Number.isFinite(Number(legacy))) {
    return Number(legacy);
  }
  return null;
}
