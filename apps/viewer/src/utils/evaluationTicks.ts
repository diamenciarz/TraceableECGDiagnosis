import type {
  EvaluationCell,
  EvaluationCellStatus,
  EvaluationStepId,
  EvaluationStepInfo,
} from "../types";

export const STEP_IDS: EvaluationStepId[] = ["delineation", "rules", "reasoning", "judge"];

export const PREREQUISITES: Record<EvaluationStepId, EvaluationStepId[]> = {
  delineation: [],
  rules: ["delineation"],
  reasoning: ["rules"],
  judge: ["reasoning"],
};

export type CellTarget =
  | { scope: "cell"; signalId: string; step: EvaluationStepId }
  | { scope: "row"; signalId: string }
  | { scope: "column"; step: EvaluationStepId }
  | { scope: "group"; groupId: string };

export type TickMap = Record<string, EvaluationStepId[]>;

export type StatusMap = Record<string, Partial<Record<EvaluationStepId, EvaluationCellStatus>>>;

export function isJudgeEnabled(
  rowStatus: Partial<Record<EvaluationStepId, EvaluationCellStatus>> | undefined,
): boolean {
  return isFinished(rowStatus?.reasoning);
}

/**
 * What a cell status means for the matrix. Every status is listed: adding one to
 * `EvaluationCellStatus` without classifying it here fails `tsc`.
 *
 * - `tickable`: the user may tick the cell.
 * - `sent`: a ticked cell with this status goes into a run request.
 * - `finished`: the result is current, so it satisfies a prerequisite.
 */
export type StatusBehaviourEntry = {
  tickable: boolean;
  sent: boolean;
  finished: boolean;
};

export const STATUS_BEHAVIOUR: Record<EvaluationCellStatus, StatusBehaviourEntry> = {
  none: { tickable: true, sent: true, finished: false },
  done: { tickable: false, sent: false, finished: true },
  outdated: { tickable: true, sent: true, finished: false },
  legacy: { tickable: true, sent: true, finished: false },
  running: { tickable: true, sent: true, finished: false },
  failed: { tickable: true, sent: true, finished: false },
  stopped: { tickable: true, sent: true, finished: false },
  // No run can fix these: a check is still deciding, or the input is not there.
  unknown: { tickable: false, sent: true, finished: false },
  unavailable: { tickable: false, sent: true, finished: false },
  checking: { tickable: false, sent: false, finished: false },
  needs_review: { tickable: false, sent: true, finished: false },
  stale: { tickable: false, sent: true, finished: false },
  blocked: { tickable: false, sent: true, finished: false },
};

/** A cell the matrix has no status for yet behaves as `none`. */
function behaviourOf(status: EvaluationCellStatus | undefined): StatusBehaviourEntry {
  return STATUS_BEHAVIOUR[status ?? "none"];
}

export function isFinished(status: EvaluationCellStatus | undefined): boolean {
  return behaviourOf(status).finished;
}

/** The matrix refreshes every 2 s while a cell is `checking`, for at most 5 min. */
export const CHECKING_POLL_MS = 2000;
export const CHECKING_POLL_LIMIT_MS = 5 * 60 * 1000;

export function hasCheckingCell(status: StatusMap): boolean {
  return Object.values(status).some((row) => (
    Object.values(row).some((item) => item === "checking")
  ));
}

/** Delay before the next refresh, or null when polling should stop. */
export function checkingPollDelay(status: StatusMap, startedAtMs: number, nowMs: number): number | null {
  if (!hasCheckingCell(status) || nowMs - startedAtMs >= CHECKING_POLL_LIMIT_MS) {
    return null;
  }
  return CHECKING_POLL_MS;
}

/** The review decides whether a record's ground truth may be shown next to its results. */
const REVIEW_HIDDEN_STATUSES: readonly EvaluationCellStatus[] = [
  "needs_review",
  "stale",
  "blocked",
  "unavailable",
];

export function groundTruthVisible(
  rowStatus: Partial<Record<EvaluationStepId, EvaluationCellStatus>> | undefined,
): boolean {
  const rules = rowStatus?.rules;
  return !(rules && REVIEW_HIDDEN_STATUSES.includes(rules));
}

export function isCellTickable(
  step: EvaluationStepId,
  rowStatus: Partial<Record<EvaluationStepId, EvaluationCellStatus>> | undefined,
): boolean {
  if (!behaviourOf(rowStatus?.[step]).tickable) {
    return false;
  }
  if (step === "judge" && !isJudgeEnabled(rowStatus)) {
    return false;
  }
  return true;
}

export function judgeDisabledReason(
  rowStatus: Partial<Record<EvaluationStepId, EvaluationCellStatus>> | undefined,
): string | null {
  if (isJudgeEnabled(rowStatus)) {
    return null;
  }
  return "needs a reasoning result first";
}

function prereqChain(step: EvaluationStepId): EvaluationStepId[] {
  const chain: EvaluationStepId[] = [];
  let current: EvaluationStepId | undefined = step;
  const seen = new Set<EvaluationStepId>();
  while (current) {
    const parents: EvaluationStepId[] = PREREQUISITES[current];
    if (!parents.length) {
      break;
    }
    const parent: EvaluationStepId | undefined = parents[0];
    if (parent == null || seen.has(parent)) {
      break;
    }
    seen.add(parent);
    chain.unshift(parent);
    current = parent;
  }
  return chain;
}

export function missingPrerequisites(
  step: EvaluationStepId,
  rowStatus: Partial<Record<EvaluationStepId, EvaluationCellStatus>> | undefined,
): EvaluationStepId[] {
  return prereqChain(step).filter((item) => !isFinished(rowStatus?.[item]));
}

function uniqueSteps(steps: EvaluationStepId[]): EvaluationStepId[] {
  const seen = new Set<EvaluationStepId>();
  const next: EvaluationStepId[] = [];
  for (const step of STEP_IDS) {
    if (steps.includes(step) && !seen.has(step)) {
      seen.add(step);
      next.push(step);
    }
  }
  return next;
}

function rowTicks(ticks: TickMap, signalId: string): EvaluationStepId[] {
  return ticks[signalId] ?? [];
}

function withRow(ticks: TickMap, signalId: string, steps: EvaluationStepId[]): TickMap {
  const next = { ...ticks };
  const unique = uniqueSteps(steps);
  if (!unique.length) {
    delete next[signalId];
  } else {
    next[signalId] = unique;
  }
  return next;
}

function addCell(
  ticks: TickMap,
  status: StatusMap,
  signalId: string,
  step: EvaluationStepId,
): TickMap {
  if (!isCellTickable(step, status[signalId])) {
    return ticks;
  }
  const current = rowTicks(ticks, signalId);
  const extras = missingPrerequisites(step, status[signalId]).filter((item) => (
    isCellTickable(item, status[signalId])
      || (!isFinished(status[signalId]?.[item]) && behaviourOf(status[signalId]?.[item]).sent)
  ));
  return withRow(ticks, signalId, [...current, ...extras, step]);
}

function removeCell(ticks: TickMap, signalId: string, step: EvaluationStepId): TickMap {
  return withRow(ticks, signalId, rowTicks(ticks, signalId).filter((item) => item !== step));
}

function tickableInRow(
  steps: EvaluationStepInfo[],
  signalId: string,
  status: StatusMap,
): EvaluationStepId[] {
  const ids = steps.length ? steps.map((step) => step.id) : STEP_IDS;
  return ids.filter((step) => isCellTickable(step, status[signalId]));
}

export function applyTickTarget(
  ticks: TickMap,
  target: CellTarget,
  status: StatusMap,
  steps: EvaluationStepInfo[],
  groupMembers: Record<string, string[]>,
): TickMap {
  if (target.scope === "cell") {
    const current = rowTicks(ticks, target.signalId);
    if (current.includes(target.step)) {
      return removeCell(ticks, target.signalId, target.step);
    }
    return addCell(ticks, status, target.signalId, target.step);
  }
  if (target.scope === "row") {
    const tickable = tickableInRow(steps, target.signalId, status);
    const current = rowTicks(ticks, target.signalId);
    const allOn = tickable.length > 0 && tickable.every((step) => current.includes(step));
    if (allOn) {
      return withRow(ticks, target.signalId, []);
    }
    let next = ticks;
    for (const step of tickable) {
      next = addCell(next, status, target.signalId, step);
    }
    return next;
  }
  const signalIds = target.scope === "column"
    ? [...new Set([...Object.keys(status), ...Object.values(groupMembers).flat()])]
    : (groupMembers[target.groupId] ?? []);
  const column = target.scope === "column" ? target.step : null;
  const work = signalIds.flatMap((signalId) => {
    const ids = column ? [column] : tickableInRow(steps, signalId, status);
    return ids
      .filter((step) => isCellTickable(step, status[signalId]))
      .map((step) => ({ signalId, step }));
  });
  const allOn = work.length > 0 && work.every(({ signalId, step }) => (
    rowTicks(ticks, signalId).includes(step)
  ));
  let next = ticks;
  if (allOn) {
    for (const { signalId, step } of work) {
      next = removeCell(next, signalId, step);
    }
    return next;
  }
  for (const { signalId, step } of work) {
    next = addCell(next, status, signalId, step);
  }
  return next;
}

export function clearFinishedTicks(ticks: TickMap, status: StatusMap): TickMap {
  let next: TickMap = {};
  for (const [signalId, steps] of Object.entries(ticks)) {
    const remaining = steps.filter((step) => !isFinished(status[signalId]?.[step]));
    if (remaining.length) {
      next = withRow(next, signalId, remaining);
    }
  }
  return next;
}

export function cellsForRun(
  ticks: TickMap,
  status: StatusMap,
  column?: EvaluationStepId,
): EvaluationCell[] {
  const cells: EvaluationCell[] = [];
  for (const [signalId, steps] of Object.entries(ticks)) {
    for (const step of STEP_IDS) {
      if (!steps.includes(step)) {
        continue;
      }
      if (column && step !== column) {
        continue;
      }
      if (!behaviourOf(status[signalId]?.[step]).sent) {
        continue;
      }
      cells.push({ signal_id: signalId, step });
    }
  }
  return cells;
}

export function isTicked(ticks: TickMap, signalId: string, step: EvaluationStepId): boolean {
  return (ticks[signalId] ?? []).includes(step);
}

export function defaultSteps(steps?: EvaluationStepInfo[] | null): EvaluationStepInfo[] {
  if (steps && steps.length) {
    return steps;
  }
  return [
    { id: "delineation", label: "Delineation", paid: false },
    { id: "rules", label: "Rules", paid: true },
    { id: "reasoning", label: "Reasoning", paid: true },
    { id: "judge", label: "Judge", paid: true },
  ];
}
