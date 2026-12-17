import type {
  DiagnosisMetrics,
  EvaluationPhaseCost,
  EvaluationRunTestPayload,
  EvaluationSource,
  EvaluationSummary,
  EvaluationTestResult,
  EvaluationVerdict,
  PhaseCostBlock,
  ReasoningJudgeDisplayRow,
} from "../types";
export type EvaluationSet = "tune" | "held-out";

export function judgeCell(row: ReasoningJudgeDisplayRow, key: keyof ReasoningJudgeDisplayRow): string {
  const value = row[key];
  return value == null || value === "" ? "—" : value;
}

export function splitLabels(text: string): string[] {
  const seen = new Set<string>();
  const labels: string[] = [];
  for (const part of text.split(",")) {
    const label = part.trim();
    if (!label || seen.has(label)) {
      continue;
    }
    seen.add(label);
    labels.push(label);
  }
  return labels;
}

export function joinLabels(rows: Array<{ label: string }> | undefined): string {
  return (rows ?? []).map((row) => row.label).join(", ");
}

export function verdictClass(verdict: string | undefined): string {
  if (verdict === "pass") {
    return "evaluation-verdict-pass";
  }
  if (verdict === "fail") {
    return "evaluation-verdict-fail";
  }
  if (verdict === "stopped") {
    return "evaluation-cell-stopped";
  }
  return "";
}

export function verdictTitle(verdict: EvaluationVerdict | null | undefined): string {
  if (!verdict) {
    return "";
  }
  const parts: string[] = [];
  const checks = verdict.checks;
  const scored = checks?.expected_present?.diagnoses ?? [];
  if (scored.length) {
    const notes = scored
      .filter((row) => row.status !== "match")
      .map((row) => `${row.expected} ${row.status}${row.via ? ` via ${row.via}` : ""}`);
    if (notes.length) {
      parts.push(notes.join(", "));
    }
  } else if (checks?.expected_present && !checks.expected_present.pass) {
    parts.push(`missing ${(checks.expected_present.missing ?? []).join(", ")}`);
  }
  if (checks?.must_not_call_absent && !checks.must_not_call_absent.pass) {
    parts.push(`called ${(checks.must_not_call_absent.present ?? []).join(", ")}`);
  }
  if (checks?.every_call_cited && !checks.every_call_cited.pass) {
    parts.push(`uncited ${(checks.every_call_cited.uncited ?? []).join(", ")}`);
  }
  if (checks?.report_valid && !checks.report_valid.pass) {
    parts.push((checks.report_valid.errors ?? []).join(" "));
  }
  if (verdict.error) {
    parts.push(verdict.error);
  }
  return parts.filter(Boolean).join("; ");
}

export function formatRatio(value: number | null | undefined): string {
  if (typeof value !== "number" || Number.isNaN(value)) {
    return "n/a";
  }
  return value.toFixed(3);
}

export function metricLine(label: string, block: DiagnosisMetrics | undefined): string {
  return `${label} accuracy ${formatRatio(block?.accuracy)} precision ${formatRatio(block?.precision)} recall ${formatRatio(block?.recall)}`;
}

export function diagnosisNote(verdict: EvaluationVerdict | null | undefined): string {
  const rows = verdict?.checks?.expected_present?.diagnoses ?? [];
  return rows
    .map((row) => {
      const via = row.via ? ` via ${row.via}` : "";
      return `${row.expected}: ${row.status}${via}`;
    })
    .join("; ");
}

export function rowVisible(
  row: EvaluationTestResult,
  setFilter: string,
  verdictFilter: string,
  datasetFilter = "all",
): boolean {
  if (datasetFilter !== "all") {
    const dataset = row.dataset || datasetFromSignal(row.signal_id);
    if (dataset !== datasetFilter) {
      return false;
    }
  }
  if (setFilter !== "all" && row.set !== setFilter) {
    return false;
  }
  if (verdictFilter === "all") {
    return true;
  }
  return row.free?.verdict === verdictFilter || row.reasoning?.verdict === verdictFilter;
}

export function datasetFromSignal(signalId: string): string {
  const match = /^dataset:([^/]+)\//.exec(signalId);
  return match?.[1] ?? "";
}

export function recordIdFromSignal(signalId: string): string {
  const slash = signalId.lastIndexOf("/");
  if (slash < 0) {
    return signalId;
  }
  return signalId.slice(slash + 1);
}

export function buildEvaluationSource(
  selection: { folder: string; signalId: string; dataset?: string; recordId?: string },
  payload: EvaluationRunTestPayload,
): EvaluationSource {
  return {
    folder: selection.folder,
    signalId: selection.signalId,
    runPath: payload.reasoning_run_id ?? null,
    log: payload.log ?? null,
    metadata: payload.metadata ?? {},
    contextText: payload.context_text ?? null,
    dataset: selection.dataset || datasetFromSignal(selection.signalId),
    recordId: selection.recordId || recordIdFromSignal(selection.signalId),
  };
}

export function formatPhaseUsd(cost?: PhaseCostBlock | null): string {
  if (!cost || cost.usd_known === false || cost.usd == null || Number.isNaN(Number(cost.usd))) {
    return "unknown";
  }
  return `$${Number(cost.usd).toFixed(2)}`;
}

export function formatPhaseCostLine(
  prefix: string,
  cost?: EvaluationPhaseCost | null,
): string {
  const rules = formatPhaseUsd(cost?.by_phase?.rules);
  const reasoning = formatPhaseUsd(cost?.by_phase?.reasoning);
  const judge = formatPhaseUsd(cost?.by_phase?.judge);
  const extras = (
    [
      ["delineation", "Delineation"],
      ["mapping", "Mapping"],
      ["scores", "Scores"],
    ] as const
  )
    .filter(([key]) => cost?.by_phase?.[key] != null)
    .map(([key, label]) => `${label} ${formatPhaseUsd(cost?.by_phase?.[key])}`);
  const tail = extras.length ? ` · ${extras.join(" · ")}` : "";
  return `${prefix}: Rules ${rules} · Reasoning ${reasoning} · Judge ${judge}${tail}`;
}

export function shortKbHash(hash: string): string {
  const raw = hash.includes(":") ? hash.slice(hash.indexOf(":") + 1) : hash;
  return raw.slice(0, 8) || hash;
}

export function kbDisplayName(path: string): string {
  if (!path) {
    return "none";
  }
  const parts = path.split("/").filter(Boolean);
  return parts[parts.length - 1] || path;
}

export type SplitNotCleanMarker = {
  text: string;
  tooltip: string;
};

export function splitChangedRecords(
  dataset: string,
  run: EvaluationSummary | null,
  currentSets: Record<string, string> = {},
): string[] {
  if (!run) {
    return [];
  }
  const changed: string[] = [];
  for (const row of run.tests ?? []) {
    const rowDataset = row.dataset || datasetFromSignal(row.signal_id);
    if (rowDataset !== dataset) {
      continue;
    }
    const previous = row.set || "tune";
    const current = currentSets[row.signal_id] || "tune";
    if (previous !== current) {
      changed.push(row.signal_id);
    }
  }
  return changed;
}

export function splitNotCleanMarker(
  dataset: string,
  run: EvaluationSummary | null,
  selectedSplits: Record<string, string | null> = {},
  currentSets: Record<string, string> = {},
): SplitNotCleanMarker | null {
  if (!run) {
    return null;
  }
  const used = run.splits?.[dataset];
  if (!used) {
    return {
      text: "split unknown",
      tooltip: "This run has no recorded split version for this dataset.",
    };
  }
  if (run.split_current?.[dataset] !== false) {
    return null;
  }
  const current = selectedSplits[dataset];
  const text = `held-out under split ${used}, current split is ${current ?? "none"}`;
  const changed = splitChangedRecords(dataset, run, currentSets);
  const tooltip = changed.length
    ? `${text}. Records that changed set: ${changed.join(", ")}`
    : text;
  return { text, tooltip };
}
