import { compareWorkerIds } from "./workerSort";

export type ReasoningWorkerEvent = {
  at?: string;
  kind?: string;
  question?: string;
  depends_on?: string;
  message?: string;
  verdict?: string;
  argument?: string;
  refs?: string[];
  error?: string;
  context_tokens?: number;
  wave?: number;
  diagnosis?: string;
};

export type ReasoningWorkerRow = {
  id: string;
  diagnosis?: string;
  wave?: number | null;
  state?: string;
  prompt_tokens?: number;
  completion_tokens?: number;
  cached_tokens?: number;
  usd?: number | null;
  cost_known?: boolean;
  context_length?: number | null;
  last_context_tokens?: number | null;
  events?: ReasoningWorkerEvent[];
};

export type ReasoningWaitEdge = {
  from: string;
  on: string;
};

export type ReasoningWorkerIndex = {
  workers: ReasoningWorkerRow[];
  wait_edges?: ReasoningWaitEdge[];
  start_error?: string;
  totals?: {
    prompt_tokens?: number;
    completion_tokens?: number;
    cached_tokens?: number;
    usd?: number | null;
    cost_known?: boolean;
  };
};

const START_ERROR_WORKER_ID = "_start";

export function reasoningWorkerStartError(index: ReasoningWorkerIndex | null | undefined): string {
  return String(index?.start_error ?? "").trim();
}

export function reasoningWorkersPresent(index: ReasoningWorkerIndex | null | undefined): boolean {
  return Boolean(index?.workers?.length);
}

export function reasoningWorkersPanelVisible(index: ReasoningWorkerIndex | null | undefined): boolean {
  return reasoningWorkersPresent(index) || Boolean(reasoningWorkerStartError(index));
}

export function sortedReasoningWorkers(index: ReasoningWorkerIndex | null | undefined): ReasoningWorkerRow[] {
  const rows = [...(index?.workers ?? [])].filter((row) => row.id !== START_ERROR_WORKER_ID);
  rows.sort((left, right) => {
    const leftWave = left.wave;
    const rightWave = right.wave;
    const leftHas = leftWave != null && Number.isFinite(Number(leftWave));
    const rightHas = rightWave != null && Number.isFinite(Number(rightWave));
    if (leftHas && rightHas && Number(leftWave) !== Number(rightWave)) {
      return Number(leftWave) - Number(rightWave);
    }
    if (leftHas !== rightHas) {
      return leftHas ? -1 : 1;
    }
    return compareWorkerIds(left.id, right.id);
  });
  return rows;
}

export type ReasoningWorkerWaveGroup = {
  wave: number;
  workerIds: string[];
};

export function groupReasoningWorkersByWave(
  index: ReasoningWorkerIndex | null | undefined,
): ReasoningWorkerWaveGroup[] {
  const byWave = new Map<number, string[]>();
  for (const worker of index?.workers ?? []) {
    if (worker.id === START_ERROR_WORKER_ID) {
      continue;
    }
    const wave = worker.wave;
    if (wave == null || !Number.isFinite(Number(wave))) {
      continue;
    }
    const key = Number(wave);
    const bucket = byWave.get(key) ?? [];
    bucket.push(worker.id);
    byWave.set(key, bucket);
  }
  return [...byWave.entries()]
    .sort(([left], [right]) => left - right)
    .map(([wave, workerIds]) => ({
      wave,
      workerIds: workerIds.sort(compareWorkerIds),
    }));
}

export function waitEdgesForWorker(
  workerId: string,
  edges: ReasoningWaitEdge[] | null | undefined,
): ReasoningWaitEdge[] {
  const id = workerId.trim();
  if (!id) {
    return [];
  }
  return (edges ?? []).filter((edge) => edge.from === id);
}

export function workerStatusClass(state: string | undefined): string {
  const raw = (state || "").trim().toLowerCase();
  if (raw === "finished" || raw === "done") {
    return "is-finished";
  }
  if (raw === "running") {
    return "is-running";
  }
  if (raw === "suspended") {
    return "is-queued";
  }
  if (raw === "error") {
    return "is-failed";
  }
  return "";
}

function asRecord(value: unknown): Record<string, unknown> | null {
  if (value && typeof value === "object" && !Array.isArray(value)) {
    return value as Record<string, unknown>;
  }
  if (typeof value === "string") {
    try {
      const parsed = JSON.parse(value) as unknown;
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        return parsed as Record<string, unknown>;
      }
    } catch {
      return null;
    }
  }
  return null;
}

export function decideDiagnosisFromToolBody(body: unknown): string {
  const record = asRecord(body);
  return String(record?.diagnosis ?? "").trim();
}

export function workerIdsFromDecideBody(
  body: unknown,
  knownWorkerIds: ReadonlySet<string>,
): string[] {
  const diagnosis = decideDiagnosisFromToolBody(body);
  if (!diagnosis) {
    return [];
  }
  if (knownWorkerIds.has(diagnosis)) {
    return [diagnosis];
  }
  const derived = `tree:${diagnosis}`;
  if (knownWorkerIds.has(derived)) {
    return [derived];
  }
  return [];
}

export function toolNameFromHistoryTitle(title: string): string {
  const match = /^Called\s+(.+)$/i.exec((title || "").trim());
  return match ? match[1].trim() : "";
}

export function summarizeWorkerFromEvents(events: ReasoningWorkerEvent[] | undefined): {
  question: string;
  dependsOn: string;
  answer: string;
  verdict: string;
  argument: string;
  refs: string[];
  error: string;
  turnCount: number;
} {
  let question = "";
  let dependsOn = "";
  let answer = "";
  let verdict = "";
  let argument = "";
  let refs: string[] = [];
  let error = "";
  let turnCount = 0;
  for (const event of events ?? []) {
    const kind = (event.kind || "").trim();
    if (kind === "turn") {
      turnCount += 1;
    } else if (kind === "question") {
      question = String(event.question ?? "").trim();
      dependsOn = String(event.depends_on ?? "").trim();
    } else if (kind === "answer") {
      answer = String(event.message ?? "").trim();
    } else if (kind === "result") {
      verdict = String(event.verdict ?? "").trim();
      argument = String(event.argument ?? "").trim();
      refs = (event.refs ?? []).map((item) => String(item).trim()).filter(Boolean);
    } else if (kind === "error") {
      error = String(event.error ?? "").trim();
    }
  }
  return {
    question,
    dependsOn,
    answer,
    verdict,
    argument,
    refs,
    error,
    turnCount,
  };
}
