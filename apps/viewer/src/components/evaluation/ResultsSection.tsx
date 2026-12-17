import { useState } from "react";

import type { EvaluationTestResult, ReasoningJudgeDisplayRow } from "../../types";
import { DEFAULT_COST_LIMIT_USD } from "../../constants";
import { costLimitFromField } from "../../utils/costLimit";
import {
  datasetFromSignal,
  diagnosisNote,
  formatPhaseUsd,
  judgeCell,
  metricLine,
  rowVisible,
  splitNotCleanMarker,
  verdictClass,
  verdictTitle,
} from "../../utils/evaluationFormat";
import { groupDatasetRecords } from "../../utils/evaluationMatrix";
import { groundTruthVisible } from "../../utils/evaluationTicks";
import { PatientSignalTree, type PatientSignalGroup } from "../patient/PatientSignalTree";
import { OpenInInspectorLink } from "../inspector/OpenInInspectorLink";
import { GroundTruthSummary } from "./GroundTruthSummary";
import { useEvaluation } from "./state";

const SKIPPED = "reasoning skipped (budget)";
const JUDGE_COLUMNS: { key: keyof ReasoningJudgeDisplayRow; label: string }[] = [
  { key: "test_id", label: "Test" },
  { key: "set", label: "Set" },
  { key: "steps", label: "Steps" },
  { key: "efficiency", label: "Efficiency" },
  { key: "factuality", label: "Factuality" },
  { key: "completeness", label: "Completeness" },
  { key: "unscored_steps", label: "Unscored steps" },
  { key: "expected_present", label: "Expected diagnosis" },
  { key: "must_not_call_absent", label: "Must not call" },
  { key: "every_call_cited", label: "Every call cited" },
  { key: "report_valid", label: "Report valid" },
  { key: "verdict", label: "Verdict" },
];

function ResultRow({
  row,
  onOpen,
}: {
  row: EvaluationTestResult;
  onOpen: (signalId: string) => void;
}) {
  const { state } = useEvaluation();
  const catalog = state.tests.find((item) => item.signal_id === row.signal_id);
  const dataset = row.dataset || catalog?.dataset || datasetFromSignal(row.signal_id);
  const marker = row.set === "held-out"
    ? splitNotCleanMarker(dataset, state.active, state.evaluationSplits, state.splitSets.sets)
    : null;
  return (
    <tr data-testid="evaluation-result-row" data-signal-id={row.signal_id}>
      <td>{row.signal_id}</td>
      <td>
        {row.set}
        {marker ? (
          <span
            className="evaluation-split-marker"
            data-testid={`evaluation-split-row-marker-${row.signal_id}`}
            title={marker.tooltip}
          >
            {marker.text}
          </span>
        ) : null}
      </td>
      <td data-testid="free-verdict" className={verdictClass(row.free?.verdict)} title={verdictTitle(row.free)}>
        {row.free?.verdict ?? "—"}
        {diagnosisNote(row.free) ? <span className="evaluation-diagnosis-note">{diagnosisNote(row.free)}</span> : null}
      </td>
      <td data-testid="reasoning-verdict" className={verdictClass(row.reasoning?.verdict)} title={verdictTitle(row.reasoning)}>
        {row.reasoning?.verdict ?? "—"}
        {diagnosisNote(row.reasoning) ? <span className="evaluation-diagnosis-note">{diagnosisNote(row.reasoning)}</span> : null}
      </td>
      <td>
        {groundTruthVisible(state.cellStatus[row.signal_id]) ? (
          <GroundTruthSummary truth={catalog?.ground_truth} compact />
        ) : (
          <span className="evaluation-gt-empty" data-testid="evaluation-ground-truth-hidden" title="hidden until the mapping review is accepted">
            —
          </span>
        )}
      </td>
      <td>
        {row.record_changed ? (
          <span data-testid="evaluation-record-changed" title="record changed since this run">
            record changed since this run
          </span>
        ) : null}
      </td>
      <td>
        <OpenInInspectorLink runId={row.inspector_run_id ?? null} />
        <button type="button" className="signal-open-button" onClick={() => onOpen(row.signal_id)}>
          Open
        </button>
      </td>
    </tr>
  );
}

type ResultsSectionProps = {
  onOpenStoredRun: (selection: { folder: string; signalId: string }) => void;
};

export function ResultsSection({ onOpenStoredRun }: ResultsSectionProps) {
  const { state, actions, fold, setupReady } = useEvaluation();
  const [rerunCap, setRerunCap] = useState(String(DEFAULT_COST_LIMIT_USD));
  const visible = (state.active?.tests ?? []).filter((row) => (
    rowVisible(row, state.setFilter, state.verdictFilter, state.datasetFilter)
  ));
  const grouped = groupDatasetRecords(
    visible.map((row) => {
      const catalog = state.tests.find((item) => item.signal_id === row.signal_id);
      return catalog ?? {
        signal_id: row.signal_id,
        dataset: row.dataset || datasetFromSignal(row.signal_id),
        patient_id: row.signal_id.split("/").pop() ?? row.signal_id,
        record_id: row.signal_id.split("/").pop() ?? row.signal_id,
        ground_truth: null,
      };
    }),
    state.datasets,
  );
  const resultGroups: PatientSignalGroup[] = grouped.map((group) => ({
    id: `results-${group.id}`,
    name: group.title,
    children: (
      <table className="evaluation-table">
        <thead>
          <tr>
            <th>Test</th>
            <th>Set</th>
            <th>Free</th>
            <th>Reasoning</th>
            <th>Ground truth</th>
            <th></th>
            <th></th>
          </tr>
        </thead>
        <tbody>
          {group.records.map((record) => {
            const row = visible.find((item) => item.signal_id === record.signal_id);
            if (!row) {
              return null;
            }
            return (
              <ResultRow
                key={`${state.active?.folder ?? "run"}-${row.signal_id}`}
                row={row}
                onOpen={(signalId) => {
                  const folder = state.active?.folder;
                  if (!folder) {
                    return;
                  }
                  onOpenStoredRun({ folder, signalId });
                }}
              />
            );
          })}
        </tbody>
      </table>
    ),
  }));
  const judgeTable = state.judge?.latest ?? null;
  const judgeRows = judgeTable?.table?.rows ?? [];
  const datasetsInRun = Array.from(new Set(
    (state.active?.tests ?? []).map((row) => row.dataset || datasetFromSignal(row.signal_id)).filter(Boolean),
  ));
  const heldOutMarkers = datasetsInRun.map((dataset) => {
    const marker = splitNotCleanMarker(
      dataset,
      state.active,
      state.evaluationSplits,
      state.splitSets.sets,
    );
    return marker ? { dataset, marker } : null;
  }).filter((item): item is { dataset: string; marker: NonNullable<ReturnType<typeof splitNotCleanMarker>> } => (
    Boolean(item)
  ));

  return (
    <section
      className="evaluation-area evaluation-area-results"
      data-testid="evaluation-results"
      aria-label="Results"
      aria-disabled={!setupReady}
    >
      <header className="evaluation-section-header">
        <h3>Results{state.active?.folder ? ` — ${state.active.folder}` : ""}</h3>
        <OpenInInspectorLink runId={state.active?.inspector_run_id ?? null} />
      </header>
      {state.active?.status === "stopped_cost_cap" || state.job?.status === "stopped_cost_cap" ? (
        <>
          <p className="evaluation-stopped-banner" data-testid="evaluation-stopped-banner">
            stopped: cost cap reached
          </p>
          <label className="home-llm-field">
            Cost limit for the rerun ($)
            <input
              data-testid="evaluation-rerun-cost"
              aria-label="Cost limit for the rerun ($)"
              inputMode="decimal"
              value={rerunCap}
              onChange={(event) => setRerunCap(event.target.value)}
            />
          </label>
          <button
            type="button"
            data-testid="evaluation-rerun-stopped"
            onClick={() => {
              void actions.rerunStopped(costLimitFromField(rerunCap, DEFAULT_COST_LIMIT_USD));
            }}
          >
            Rerun stopped items
          </button>
        </>
      ) : null}
      <div className="evaluation-previous home-model-list" data-testid="evaluation-run-list">
        {state.runs.map((run) => (
          <button
            key={run.folder}
            type="button"
            className={`signal-open-button${run.folder === state.active?.folder ? " is-active" : ""}`}
            disabled={!setupReady}
            onClick={() => void actions.openRun(run.folder)}
          >
            <span>{run.folder}</span>
            <span data-testid={`evaluation-run-cost-${run.folder}`}>
              {`Rules ${formatPhaseUsd(run.cost?.by_phase?.rules)} · Reasoning ${formatPhaseUsd(run.cost?.by_phase?.reasoning)} · Judge ${formatPhaseUsd(run.cost?.by_phase?.judge)}`}
            </span>
          </button>
        ))}
      </div>
      <div className="evaluation-filters">
        <label className="home-llm-field">
          Set
          <select
            data-testid="evaluation-set-filter"
            value={state.setFilter}
            disabled={!setupReady}
            onChange={(event) => actions.setSetFilter(event.target.value)}
          >
            <option value="all">all</option>
            <option value="tune">tune</option>
            <option value="held-out">held-out</option>
          </select>
        </label>
        <label className="home-llm-field">
          Verdict
          <select
            data-testid="evaluation-verdict-filter"
            value={state.verdictFilter}
            disabled={!setupReady}
            onChange={(event) => actions.setVerdictFilter(event.target.value)}
          >
            <option value="all">all</option>
            <option value="pass">pass</option>
            <option value="fail">fail</option>
            <option value={SKIPPED}>{SKIPPED}</option>
          </select>
        </label>
        <label className="home-llm-field">
          Dataset
          <select
            data-testid="evaluation-dataset-filter"
            value={state.datasetFilter}
            disabled={!setupReady}
            onChange={(event) => actions.setDatasetFilter(event.target.value)}
          >
            <option value="all">all</option>
            {state.datasets.map((row) => (
              <option key={row.name} value={row.name}>{row.title || row.name}</option>
            ))}
          </select>
        </label>
      </div>
      {state.active?.totals?.unavailable ? (
        <p data-testid="evaluation-totals-unavailable">{state.active.totals.unavailable}</p>
      ) : null}
      {state.active?.totals?.free_diagnosis ? (
        <div className="evaluation-metrics" data-testid="evaluation-metrics">
          <p data-testid="metric-free-semi-as-match">
            {metricLine("Free, semi-as-match", state.active.totals.free_diagnosis.semi_as_match)}
          </p>
          <p data-testid="metric-free-semi-as-miss">
            {metricLine("Free, semi-as-miss", state.active.totals.free_diagnosis.semi_as_miss)}
          </p>
          {(state.active.modes ?? []).includes("reasoning") ? (
            <>
              <p data-testid="metric-reasoning-semi-as-match">
                {metricLine("Reasoning, semi-as-match", state.active.totals.reasoning_diagnosis?.semi_as_match)}
              </p>
              <p data-testid="metric-reasoning-semi-as-miss">
                {metricLine("Reasoning, semi-as-miss", state.active.totals.reasoning_diagnosis?.semi_as_miss)}
              </p>
            </>
          ) : null}
          {heldOutMarkers.map(({ dataset, marker }) => (
            <p
              key={dataset}
              className="evaluation-split-marker"
              data-testid={`evaluation-split-unclean-${dataset}`}
              title={marker.tooltip}
            >
              {dataset} held-out: {marker.text}
            </p>
          ))}
        </div>
      ) : null}
      {resultGroups.length ? (
        <PatientSignalTree
          patients={[]}
          groups={resultGroups}
          isPatientOpen={fold.isOpen}
          onTogglePatientFold={(id, shiftKey) => fold.toggle(id, { recursive: shiftKey })}
          onFoldAll={fold.foldAll}
          onUnfoldAll={() => fold.unfoldAll(resultGroups.map((group) => group.id))}
          readOnly
          heading="Results"
          listTestId="evaluation-result-tree"
          foldAllTestId="evaluation-result-fold-all"
          unfoldAllTestId="evaluation-result-unfold-all"
        />
      ) : null}
      <section data-testid="reasoning-judge">
        <h3>Reasoning-check table</h3>
        {judgeRows.length ? (
          <>
            <p className="evaluation-metrics-note" data-testid="reasoning-judge-caption">
              {judgeTable?.judge_model ? `Judge ${judgeTable.judge_model}. ` : ""}
              Efficiency and factuality are micro-averaged over steps. Completeness is the mean over tests.
            </p>
            <table className="evaluation-table" data-testid="reasoning-judge-table">
              <thead>
                <tr>
                  {JUDGE_COLUMNS.map((column) => <th key={column.key}>{column.label}</th>)}
                </tr>
              </thead>
              <tbody>
                {judgeRows.map((row) => (
                  <tr key={`${judgeTable?.folder ?? "judge"}-${row.test_id ?? ""}`} data-testid="reasoning-judge-row">
                    {JUDGE_COLUMNS.map((column) => <td key={column.key}>{judgeCell(row, column.key)}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </>
        ) : (
          <p>No reasoning-check table for this evaluation.</p>
        )}
      </section>
    </section>
  );
}
