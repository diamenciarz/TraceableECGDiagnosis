import { useImperativeHandle, useMemo, useRef, type Ref } from "react";

import { FormattedValue } from "../MarkdownView";
import { ToolHistoryFold } from "../ToolHistoryFold";
import { formatTokenCount } from "../../utils/formatTokenCount";
import { formatUsd } from "../../utils/formatUsd";
import {
  decideDiagnosisFromToolBody,
  groupReasoningWorkersByWave,
  reasoningWorkerStartError,
  reasoningWorkersPanelVisible,
  reasoningWorkersPresent,
  sortedReasoningWorkers,
  summarizeWorkerFromEvents,
  waitEdgesForWorker,
  workerIdsFromDecideBody,
  workerStatusClass,
  type ReasoningWorkerIndex,
  type ReasoningWorkerRow,
} from "../../utils/reasoningWorkers";

function WorkerLane({
  worker,
  waitEdges,
  highlight,
  laneRef,
}: {
  worker: ReasoningWorkerRow;
  waitEdges: ReturnType<typeof waitEdgesForWorker>;
  highlight: boolean;
  laneRef?: (node: HTMLElement | null) => void;
}) {
  const summary = summarizeWorkerFromEvents(worker.events);
  const label = worker.diagnosis?.trim() || worker.id;
  const usd = formatUsd(worker.usd);
  const state = (worker.state || "").trim() || "unknown";
  return (
    <ToolHistoryFold
      className={`builder-subagent-worker reasoning-worker-lane ${workerStatusClass(state)}${highlight ? " is-selected" : ""}`}
      testId="reasoning-worker-lane"
      articleDataset={{
        "data-worker-id": worker.id,
        "data-diagnosis": label,
        "data-wave": worker.wave == null ? "" : String(worker.wave),
        "data-status": state,
      }}
      defaultOpen={highlight}
      header={(
        <>
          <span className={`builder-subagent-status ${workerStatusClass(state)}`}>{state}</span>
          <strong>{label}</strong>
          {worker.wave != null ? (
            <span className="reasoning-worker-wave">wave {worker.wave}</span>
          ) : null}
        </>
      )}
      preview={summary.verdict ? (
        <span className="agent-history-preview">{summary.verdict}</span>
      ) : summary.question ? (
        <span className="agent-history-preview">{summary.question}</span>
      ) : null}
    >
      <article ref={laneRef} className="reasoning-worker-lane-body">
        <p className="builder-subagent-meta" data-testid="reasoning-worker-cost">
          {formatTokenCount(worker.prompt_tokens ?? 0)} in · {formatTokenCount(worker.completion_tokens ?? 0)} out
          {usd ? ` · ${usd}` : ""}
          {summary.turnCount > 0 ? ` · ${summary.turnCount} turn${summary.turnCount === 1 ? "" : "s"}` : ""}
        </p>
        {waitEdges.length > 0 ? (
          <ul className="reasoning-worker-wait-edges" data-testid="reasoning-worker-wait-edges">
            {waitEdges.map((edge) => (
              <li key={`${edge.from}-${edge.on}`}>
                waits on <strong>{edge.on}</strong>
              </li>
            ))}
          </ul>
        ) : null}
        {summary.question ? (
          <p data-testid="reasoning-worker-question">
            <span className="kb-builder-chip">question</span> {summary.question}
            {summary.dependsOn ? ` (depends on ${summary.dependsOn})` : ""}
          </p>
        ) : null}
        {summary.answer ? (
          <p data-testid="reasoning-worker-answer">
            <span className="kb-builder-chip">answer</span> {summary.answer}
          </p>
        ) : null}
        {summary.verdict ? (
          <p data-testid="reasoning-worker-verdict">
            <span className="kb-builder-chip">verdict</span> {summary.verdict}
          </p>
        ) : null}
        {summary.argument ? (
          <p data-testid="reasoning-worker-argument">{summary.argument}</p>
        ) : null}
        {summary.refs.length > 0 ? (
          <p data-testid="reasoning-worker-refs">{summary.refs.join(", ")}</p>
        ) : null}
        {summary.error ? (
          <p className="builder-subagent-error" data-testid="reasoning-worker-error">{summary.error}</p>
        ) : null}
        {worker.events && worker.events.length > 0 ? (
          <details className="reasoning-worker-events">
            <summary>Event log</summary>
            <FormattedValue value={worker.events} />
          </details>
        ) : null}
      </article>
    </ToolHistoryFold>
  );
}

export type ReasoningWorkersPanelHandle = {
  scrollToWorker: (workerId: string) => void;
};

export function ReasoningWorkersView({
  index,
  highlightWorkerId = "",
  panelRef,
}: {
  index: ReasoningWorkerIndex | null;
  highlightWorkerId?: string;
  panelRef?: Ref<ReasoningWorkersPanelHandle>;
}) {
  const laneNodes = useRef<Map<string, HTMLElement>>(new Map());
  const workers = useMemo(() => sortedReasoningWorkers(index), [index]);
  const waves = useMemo(() => groupReasoningWorkersByWave(index), [index]);
  const startError = reasoningWorkerStartError(index);

  useImperativeHandle(panelRef, () => ({
    scrollToWorker(workerId: string) {
      laneNodes.current.get(workerId)?.scrollIntoView({ block: "nearest", behavior: "smooth" });
    },
  }));

  if (!reasoningWorkersPanelVisible(index)) {
    return null;
  }

  return (
    <section className="reasoning-workers-panel builder-subagents" data-testid="reasoning-workers-panel">
      <h3 className="builder-subagents-heading">Diagnosis workers</h3>
      {startError ? (
        <p className="builder-subagent-error" data-testid="reasoning-workers-start-error">
          Workers did not start: {startError}; the lead ran alone
        </p>
      ) : null}
      {waves.length > 0 ? (
        <ul className="reasoning-worker-waves" data-testid="reasoning-worker-waves">
          {waves.map((group) => (
            <li key={group.wave} data-testid="reasoning-worker-wave">
              Wave {group.wave}: {group.workerIds.join(", ")}
            </li>
          ))}
        </ul>
      ) : null}
      <div className="reasoning-worker-lanes">
        {workers.map((worker) => (
          <WorkerLane
            key={worker.id}
            worker={worker}
            waitEdges={waitEdgesForWorker(worker.id, index?.wait_edges)}
            highlight={highlightWorkerId === worker.id}
            laneRef={(node) => {
              if (node) {
                laneNodes.current.set(worker.id, node);
              } else {
                laneNodes.current.delete(worker.id);
              }
            }}
          />
        ))}
      </div>
    </section>
  );
}

export function ReasoningLeadWorkerExtras({
  toolTitle,
  toolBody,
  workerIndex,
  onJumpToWorker,
}: {
  toolTitle: string;
  toolBody: unknown;
  workerIndex: ReasoningWorkerIndex | null;
  onJumpToWorker?: (workerId: string) => void;
}) {
  if (!reasoningWorkersPresent(workerIndex)) {
    return null;
  }
  const known = new Set((workerIndex?.workers ?? []).map((row) => row.id));
  const tool = toolTitle.replace(/^Called\s+/i, "").trim();
  if (tool === "worker_status") {
    const waves = groupReasoningWorkersByWave(workerIndex);
    if (waves.length === 0) {
      return null;
    }
    return (
      <div className="reasoning-lead-wave-markers" data-testid="reasoning-lead-wave-markers">
        {waves.map((group) => (
          <p key={group.wave}>
            Wave {group.wave} started: {group.workerIds.join(", ")}
          </p>
        ))}
      </div>
    );
  }
  if (tool === "decide" && onJumpToWorker) {
    const ids = workerIdsFromDecideBody(toolBody, known);
    const workerId = ids[0] ?? "";
    if (!workerId) {
      return null;
    }
    const diagnosis = decideDiagnosisFromToolBody(toolBody) || workerId;
    return (
      <p className="reasoning-lead-worker-link" data-testid="reasoning-lead-worker-link">
        <button type="button" onClick={() => onJumpToWorker(workerId)}>
          Jump to worker lane {diagnosis}
        </button>
      </p>
    );
  }
  return null;
}
