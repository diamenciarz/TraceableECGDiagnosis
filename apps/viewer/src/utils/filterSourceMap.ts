export function filterSourceMap(
  sourceMap: Record<string, string[]>,
  allowedIds: Set<string>,
): Record<string, string[]> {
  const next: Record<string, string[]> = {};
  for (const [sourceId, ids] of Object.entries(sourceMap)) {
    const kept = ids.filter((id) => allowedIds.has(id));
    if (kept.length > 0) {
      next[sourceId] = kept;
    }
  }
  return next;
}
