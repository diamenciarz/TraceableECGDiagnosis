/** Numeric suffix from ids like worker-2, worker-10, or worker-001. */
export function workerNumericSuffix(id: string): number {
  const match = /(\d+)\s*$/.exec(id.trim());
  return match ? Number(match[1]) : Number.NaN;
}

/** Sort worker ids numerically by suffix; non-numeric ids sort lexicographically after. */
export function compareWorkerIds(left: string, right: string): number {
  const leftNum = workerNumericSuffix(left);
  const rightNum = workerNumericSuffix(right);
  const leftOk = Number.isFinite(leftNum);
  const rightOk = Number.isFinite(rightNum);
  if (leftOk && rightOk && leftNum !== rightNum) {
    return leftNum - rightNum;
  }
  if (leftOk !== rightOk) {
    return leftOk ? -1 : 1;
  }
  return left.localeCompare(right);
}
