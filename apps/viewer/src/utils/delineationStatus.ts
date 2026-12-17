export type DelineationStatusRow = { strategy: string; status: string; reason: string };

export function delineationStatusText(
  strategy: string,
  statuses: DelineationStatusRow[] | undefined,
): string {
  const row = (statuses ?? []).find((item) => item.strategy === strategy);
  if (!row?.status) {
    return "";
  }
  return row.reason ? `${row.status}: ${row.reason}` : row.status;
}
