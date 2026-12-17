import { useMemo } from "react";

import { formatTokenCount } from "../../utils/formatTokenCount";
import { formatUsd } from "../../utils/formatUsd";
import type { BuilderCostPoint, BuilderSubagents } from "../../services/api";
import type { ReasoningWorkerIndex } from "../../utils/reasoningWorkers";
import { ToolHistoryFold } from "../ToolHistoryFold";
import { BuilderWorkersView } from "./builderWorkers";
import type { InspectorWorker } from "./inspectorTypes";
import { ReasoningWorkersView, type ReasoningWorkersPanelHandle } from "./reasoningWorkers";

export type WorkerKindGroup = {
  kind: string;
  workers: InspectorWorker[];
};

export function groupWorkersByKind(workers: InspectorWorker[]): WorkerKindGroup[] {
  const groups: WorkerKindGroup[] = [];
  const indexFor = new Map<string, number>();
  for (const worker of workers) {
    const kind = worker.kind.trim() || "worker";
    const existing = indexFor.get(kind);
    if (existing == null) {
      indexFor.set(kind, groups.length);
      groups.push({ kind, workers: [worker] });
    } else {
      groups[existing].workers.push(worker);
    }
  }
  groups.sort((left, right) => left.kind.localeCompare(right.kind));
  for (const group of groups) {
    group.workers.sort((left, right) => left.id.localeCompare(right.id));
  }
  return groups;
}

function workerStatusClass(status: string): string {
  const token = status.trim() || "unknown";
  return `is-${token}`;
}

function InspectorWorkersView({
  workers,
  heading = "Workers",
  highlightWorkerId = "",
  startError = null,
  onSelectWorker,
}: {
  workers: InspectorWorker[];
  heading?: string;
  highlightWorkerId?: string;
  startError?: string | null;
  onSelectWorker?: (workerId: string) => void;
}) {
  const groups = useMemo(() => groupWorkersByKind(workers), [workers]);
  return (
    <section className="builder-subagents inspector-workers" data-testid="inspector-workers-panel">
      <h3 className="builder-subagents-heading">{heading}</h3>
      {startError ? (
        <p className="builder-subagent-error" data-testid="inspector-workers-start-error">
          {startError}
        </p>
      ) : null}
      {groups.length === 0 ? (
        <p className="kb-builder-progress-note">No workers yet.</p>
      ) : (
        groups.map((group) => (
          <ToolHistoryFold
            key={group.kind}
            className="builder-subagent-turn is-group"
            testId="inspector-worker-kind"
            defaultOpen
            header={(
              <>
                <span className="kb-builder-chip">{group.kind}</span>
                <strong>{group.kind}</strong>
                <span className="builder-subagent-turn-count">{group.workers.length}</span>
              </>
            )}
          >
            {group.workers.map((worker) => {
              const usd = formatUsd(worker.costUsd);
              const selected = highlightWorkerId === worker.id;
              return (
                <article
                  key={worker.id}
                  className={`builder-subagent-worker ${workerStatusClass(worker.status)}${selected ? " is-selected" : ""}`}
                  data-testid="inspector-worker"
                  data-worker-id={worker.id}
                  data-worker-kind={worker.kind}
                >
                  <button
                    type="button"
                    className="inspector-worker-select"
                    data-testid="inspector-worker-select"
                    onClick={() => onSelectWorker?.(worker.id)}
                  >
                    <span className={`builder-subagent-status ${workerStatusClass(worker.status)}`}>
                      {worker.status}
                    </span>
                    <strong>{worker.diagnosisId || worker.id}</strong>
                  </button>
                  <p className="builder-subagent-meta">
                    {formatTokenCount(worker.tokens.prompt)} in · {formatTokenCount(worker.tokens.completion)} out
                    {usd ? ` · ${usd}` : ""}
                    {` · ${worker.callCount} call${worker.callCount === 1 ? "" : "s"}`}
                    {worker.turns > 0 ? ` · ${worker.turns} turn${worker.turns === 1 ? "" : "s"}` : ""}
                  </p>
                </article>
              );
            })}
          </ToolHistoryFold>
        ))
      )}
    </section>
  );
}

export type WorkersPanelProps =
  | {
      variant?: "inspector";
      workers: InspectorWorker[];
      heading?: string;
      highlightWorkerId?: string;
      startError?: string | null;
      onSelectWorker?: (workerId: string) => void;
    }
  | {
      variant: "builder";
      subagents: BuilderSubagents | null | undefined;
      costPoints?: BuilderCostPoint[] | null;
      costKnown?: boolean;
    }
  | {
      variant: "reasoning";
      index: ReasoningWorkerIndex | null;
      highlightWorkerId?: string;
      panelRef?: Parameters<typeof ReasoningWorkersView>[0]["panelRef"];
    };

export function WorkersPanel(props: WorkersPanelProps) {
  if (props.variant === "builder") {
    return (
      <BuilderWorkersView
        subagents={props.subagents}
        costPoints={props.costPoints}
        costKnown={props.costKnown}
      />
    );
  }
  if (props.variant === "reasoning") {
    return (
      <ReasoningWorkersView
        index={props.index}
        highlightWorkerId={props.highlightWorkerId}
        panelRef={props.panelRef}
      />
    );
  }
  return (
    <InspectorWorkersView
      workers={props.workers}
      heading={props.heading}
      highlightWorkerId={props.highlightWorkerId}
      startError={props.startError}
      onSelectWorker={props.onSelectWorker}
    />
  );
}

export type { ReasoningWorkersPanelHandle };
