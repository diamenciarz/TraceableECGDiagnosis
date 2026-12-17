import { useEffect, useMemo, useRef } from "react";

import { sameFoldSet, useFoldState } from "../../hooks/useFoldState";
import { FoldAllButtons } from "../FoldAllButtons";
import { FormattedValue } from "../MarkdownView";
import { SectionIdLink } from "../SectionIdLink";
import { ToolHistoryFold } from "../ToolHistoryFold";
import { formatTokenCount } from "../../utils/formatTokenCount";
import { formatUsd } from "../../utils/formatUsd";
import { compareWorkerIds } from "../../utils/workerSort";
import type {
  BuilderCacheHit,
  BuilderCostPoint,
  BuilderSubagents,
  BuilderWorker,
  BuilderWorkerInputs,
} from "../../services/api";
import {
  aggregateTurnCosts,
  turnFillKey,
  type TurnCostTotal,
} from "../../utils/turnContext";

const EMPTY_WORKERS: BuilderWorker[] = [];

export type WorkerTurnGroup = {
  checkpoint_index: number;
  turn: number;
  workers: BuilderWorker[];
  cache_hits: BuilderCacheHit[];
};

const EMPTY_CACHE_HITS: BuilderCacheHit[] = [];

export function groupWorkersByTurn(
  workers: BuilderWorker[],
  cacheHits: BuilderCacheHit[] = EMPTY_CACHE_HITS,
): WorkerTurnGroup[] {
  const groups: WorkerTurnGroup[] = [];
  const indexFor = new Map<string, number>();
  const ensure = (checkpoint: number, turn: number): WorkerTurnGroup => {
    const key = `${checkpoint}:${turn}`;
    const existing = indexFor.get(key);
    if (existing == null) {
      indexFor.set(key, groups.length);
      const group: WorkerTurnGroup = { checkpoint_index: checkpoint, turn, workers: [], cache_hits: [] };
      groups.push(group);
      return group;
    }
    return groups[existing];
  };
  for (const worker of workers) {
    const checkpoint = Number(worker.checkpoint_index || 0);
    const turn = Number(worker.turn || 0);
    ensure(checkpoint, turn).workers.push(worker);
  }
  for (const hit of cacheHits) {
    const checkpoint = Number(hit.checkpoint_index || 0);
    const turn = Number(hit.turn || 0);
    ensure(checkpoint, turn).cache_hits.push(hit);
  }
  groups.sort((left, right) => (
    left.checkpoint_index - right.checkpoint_index || left.turn - right.turn
  ));
  for (const group of groups) {
    group.workers.sort((left, right) => compareWorkerIds(left.id, right.id));
  }
  return groups;
}

export function workerStatusClass(status: BuilderWorker["status"]): string {
  return `is-${status}`;
}

function formatTurnCostSummary(row: TurnCostTotal | undefined, costKnown: boolean): string | null {
  if (!row || (row.prompt_tokens === 0 && row.completion_tokens === 0 && row.usd == null)) {
    return null;
  }
  const usd = costKnown ? formatUsd(row.usd) : null;
  const tokens = `${formatTokenCount(row.prompt_tokens)} in · ${formatTokenCount(row.completion_tokens)} out`;
  return usd ? `${tokens} · ${usd}` : tokens;
}

function toolPreview(value: unknown): string {
  if (value == null) {
    return "";
  }
  if (typeof value === "string") {
    return value;
  }
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}

function turnFoldId(group: WorkerTurnGroup): string {
  return `turn:${group.checkpoint_index}:${group.turn}`;
}

function workerFoldId(id: string): string {
  return `worker:${id}`;
}

function toolFoldId(workerId: string, index: string | number): string {
  return `tool:${workerId}:${index}`;
}

function inputsFoldId(workerId: string): string {
  return `inputs:${workerId}`;
}

function cacheHitInputsFoldId(hit: BuilderCacheHit, index: number): string {
  return `cache-inputs:${hit.section_id}:${hit.turn}:${index}`;
}

function allSubagentFoldIds(groups: WorkerTurnGroup[]): string[] {
  const ids: string[] = [];
  for (const group of groups) {
    ids.push(turnFoldId(group));
    for (const worker of group.workers) {
      ids.push(workerFoldId(worker.id));
      ids.push(inputsFoldId(worker.id));
      worker.tool_calls.forEach((call, index) => {
        ids.push(toolFoldId(worker.id, call.call_id || index));
      });
    }
    group.cache_hits.forEach((hit, index) => {
      ids.push(cacheHitInputsFoldId(hit, index));
    });
  }
  return ids;
}

function subagentDescendants(groups: WorkerTurnGroup[], id: string): string[] {
  for (const group of groups) {
    if (turnFoldId(group) === id) {
      const ids: string[] = [];
      for (const worker of group.workers) {
        ids.push(workerFoldId(worker.id));
        ids.push(inputsFoldId(worker.id));
        worker.tool_calls.forEach((call, index) => {
          ids.push(toolFoldId(worker.id, call.call_id || index));
        });
      }
      group.cache_hits.forEach((hit, index) => {
        ids.push(cacheHitInputsFoldId(hit, index));
      });
      return ids;
    }
    for (const worker of group.workers) {
      if (workerFoldId(worker.id) === id) {
        return [
          inputsFoldId(worker.id),
          ...worker.tool_calls.map((call, index) => toolFoldId(worker.id, call.call_id || index)),
        ];
      }
    }
  }
  return [];
}

function defaultSubagentOpenIds(groups: WorkerTurnGroup[]): string[] {
  const lastKey = groups.length
    ? `${groups[groups.length - 1].checkpoint_index}:${groups[groups.length - 1].turn}`
    : "";
  const ids: string[] = [];
  for (const group of groups) {
    const key = `${group.checkpoint_index}:${group.turn}`;
    const live = group.workers.some((worker) => worker.status === "running" || worker.status === "queued");
    if (live || key === lastKey) {
      ids.push(turnFoldId(group));
    }
    for (const worker of group.workers) {
      if (live || worker.status === "running") {
        ids.push(workerFoldId(worker.id));
      }
      worker.tool_calls.forEach((call, index) => {
        if (call.status === "running") {
          ids.push(toolFoldId(worker.id, call.call_id || index));
        }
      });
    }
  }
  return ids;
}

export type FoldApi = {
  isOpen: (id: string) => boolean;
  toggle: (id: string, shiftKey: boolean) => void;
};

function WorkerToolRow({
  call,
  index,
  foldId,
  folds,
}: {
  call: BuilderWorker["tool_calls"][number];
  index: number;
  foldId: string;
  folds: FoldApi;
}) {
  const running = call.status === "running";
  const title = running ? `Calling ${call.tool}` : call.tool;
  const preview = toolPreview(call.arguments ?? call.result_summary);
  const body = (
    <>
      {call.arguments != null ? <FormattedValue value={call.arguments} /> : null}
      {call.result_summary ? (
        <p className="builder-subagent-tool-result">{call.result_summary}</p>
      ) : null}
      {call.arguments == null && !call.result_summary ? (
        <p className="formatted-empty">No details</p>
      ) : null}
    </>
  );
  return (
    <li
      key={`${call.tool}-${index}`}
      className={`builder-subagent-tool is-${call.status}`}
      data-testid="builder-subagent-tool"
      data-status={call.status}
    >
      <ToolHistoryFold
        open={folds.isOpen(foldId)}
        onToggle={(shiftKey) => folds.toggle(foldId, shiftKey)}
        className={running ? "is-running" : ""}
        header={(
          <>
            <span className="kb-builder-chip">tool</span>
            <span>{title}</span>
          </>
        )}
        preview={preview ? (
          <span className="agent-history-preview">{preview}</span>
        ) : null}
        bodyTestId="builder-subagent-tool-body"
      >
        {body}
      </ToolHistoryFold>
    </li>
  );
}

function WorkerInputsBody({ inputs }: { inputs: BuilderWorkerInputs | undefined }) {
  if (inputs == null) {
    return <p className="formatted-empty">inputs not recorded</p>;
  }
  return <FormattedValue value={inputs} />;
}

function WorkerInputs({
  worker,
  folds,
}: {
  worker: BuilderWorker;
  folds: FoldApi;
}) {
  const foldId = inputsFoldId(worker.id);
  const preview = worker.inputs?.visit_kind ?? "";
  return (
    <ToolHistoryFold
      open={folds.isOpen(foldId)}
      onToggle={(shiftKey) => folds.toggle(foldId, shiftKey)}
      className="builder-subagent-inputs"
      testId="builder-subagent-inputs"
      nested
      header={(
        <>
          <span className="kb-builder-chip">inputs</span>
          <span>Inputs</span>
        </>
      )}
      preview={preview ? (
        <span className="agent-history-preview">{preview}</span>
      ) : null}
      bodyTestId="builder-subagent-inputs-body"
    >
      <WorkerInputsBody inputs={worker.inputs} />
    </ToolHistoryFold>
  );
}

function WorkerTools({ worker, folds }: { worker: BuilderWorker; folds: FoldApi }) {
  if (worker.tool_calls.length === 0) {
    return (
      <p className="kb-builder-progress-note">
        {worker.status === "queued" ? "Waiting in the queue." : "No tool calls yet."}
      </p>
    );
  }
  return (
    <ul className="builder-subagent-tools">
      {worker.tool_calls.map((call, index) => (
        <WorkerToolRow
          key={call.call_id || `${call.tool}-${index}`}
          call={call}
          index={index}
          foldId={toolFoldId(worker.id, call.call_id || String(index))}
          folds={folds}
        />
      ))}
    </ul>
  );
}

export function WorkerCard({ worker, folds }: { worker: BuilderWorker; folds: FoldApi }) {
  const usd = formatUsd(worker.usd);
  const sectionId = worker.section_id || "";
  const extraLabel = worker.label && worker.label !== sectionId ? worker.label : "";
  const preview = sectionId || extraLabel ? (
    <span className="agent-history-preview">
      {sectionId ? <SectionIdLink sectionId={sectionId} /> : null}
      {sectionId && extraLabel ? " · " : null}
      {extraLabel || null}
    </span>
  ) : null;
  return (
    <ToolHistoryFold
      open={folds.isOpen(workerFoldId(worker.id))}
      onToggle={(shiftKey) => folds.toggle(workerFoldId(worker.id), shiftKey)}
      className={`builder-subagent-worker ${workerStatusClass(worker.status)}`}
      testId="builder-subagent-worker"
      articleDataset={{
        "data-worker-id": worker.id,
        "data-status": worker.status,
      }}
      nested
      header={(
        <>
          <span className={`builder-subagent-status ${workerStatusClass(worker.status)}`}>
            {worker.status}
          </span>
          <strong>{worker.id}</strong>
          {worker.queue_position != null ? (
            <span className="builder-subagent-queue-pos">queue {worker.queue_position}</span>
          ) : null}
        </>
      )}
      preview={preview}
    >
      <p className="builder-subagent-meta">
        {formatTokenCount(worker.prompt_tokens)} in · {formatTokenCount(worker.completion_tokens)} out
        {usd ? ` · ${usd}` : ""}
      </p>
      {worker.error ? <p className="builder-subagent-error">{worker.error}</p> : null}
      <WorkerInputs worker={worker} folds={folds} />
      <WorkerTools worker={worker} folds={folds} />
    </ToolHistoryFold>
  );
}

export function CacheHitMarker({
  hit,
  index,
  folds,
}: {
  hit: BuilderCacheHit;
  index: number;
  folds: FoldApi;
}) {
  const label = hit.section_id || hit.question || "cached";
  const foldId = cacheHitInputsFoldId(hit, index);
  const preview = hit.inputs?.visit_kind ?? hit.question;
  return (
    <li
      className="builder-subagent-cache-hit"
      data-testid="builder-subagent-cache-hit"
      data-section-id={hit.section_id}
      title={hit.question || hit.section_id}
    >
      <ToolHistoryFold
        open={folds.isOpen(foldId)}
        onToggle={(shiftKey) => folds.toggle(foldId, shiftKey)}
        className="builder-subagent-cache-hit-fold"
        nested
        header={(
          <>
            <span className="kb-builder-chip is-cached">cached</span>
            <span className="builder-subagent-cache-hit-label">
              {hit.section_id ? <SectionIdLink sectionId={hit.section_id} /> : label}
            </span>
          </>
        )}
        preview={preview ? (
          <span className="agent-history-preview">{preview}</span>
        ) : null}
        bodyTestId="builder-subagent-cache-hit-inputs-body"
      >
        <WorkerInputsBody inputs={hit.inputs} />
      </ToolHistoryFold>
    </li>
  );
}

function TurnFolder({
  group,
  folds,
  turnCost,
  costKnown,
}: {
  group: WorkerTurnGroup;
  folds: FoldApi;
  turnCost?: TurnCostTotal;
  costKnown: boolean;
}) {
  const title = group.checkpoint_index > 0
    ? `Checkpoint ${group.checkpoint_index} · Turn ${group.turn}`
    : `Turn ${group.turn}`;
  const count = group.workers.length + group.cache_hits.length;
  const turnCostSummary = formatTurnCostSummary(turnCost, costKnown);
  return (
    <ToolHistoryFold
      open={folds.isOpen(turnFoldId(group))}
      onToggle={(shiftKey) => folds.toggle(turnFoldId(group), shiftKey)}
      className="builder-subagent-turn is-group"
      testId="builder-subagent-turn"
      articleDataset={{
        "data-turn": String(group.turn),
        "data-checkpoint": String(group.checkpoint_index),
      }}
      nested
      header={(
        <>
          <span className="kb-builder-chip">turn</span>
          <strong>{title}</strong>
          {turnCostSummary ? (
            <span
              className="builder-subagent-turn-cost"
              data-testid="builder-subagent-turn-cost"
            >
              {turnCostSummary}
            </span>
          ) : null}
          <span className="builder-subagent-turn-count">{count}</span>
        </>
      )}
    >
      {group.cache_hits.length > 0 ? (
        <ul className="builder-subagent-cache-hits">
          {group.cache_hits.map((hit, index) => (
            <CacheHitMarker
              key={`${hit.section_id}:${hit.question}:${index}`}
              hit={hit}
              index={index}
              folds={folds}
            />
          ))}
        </ul>
      ) : null}
      {group.workers.map((worker) => (
        <WorkerCard
          key={worker.id}
          worker={worker}
          folds={folds}
        />
      ))}
    </ToolHistoryFold>
  );
}

export function BuilderWorkersView({
  subagents,
  costPoints,
  costKnown = false,
}: {
  subagents: BuilderSubagents | null | undefined;
  costPoints?: BuilderCostPoint[] | null;
  costKnown?: boolean;
}) {
  const workers = subagents?.workers ?? EMPTY_WORKERS;
  const cacheHits = subagents?.cache_hits ?? EMPTY_CACHE_HITS;
  const queueCount = subagents?.queue_count ?? 0;
  const groups = useMemo(() => groupWorkersByTurn(workers, cacheHits), [workers, cacheHits]);
  const turnCostByKey = useMemo(() => {
    const totals = aggregateTurnCosts(costPoints ?? []);
    return new Map(totals.map((row) => [turnFillKey(row.checkpoint_index, row.turn), row]));
  }, [costPoints]);
  const { isOpen, toggle, foldAll, unfoldAll, setOpenIds } = useFoldState(() => defaultSubagentOpenIds(groups));
  const seenRef = useRef(new Set<string>());

  useEffect(() => {
    const defaults = defaultSubagentOpenIds(groups);
    setOpenIds((current) => {
      const next = new Set(current);
      for (const id of defaults) {
        if (!seenRef.current.has(id)) {
          next.add(id);
        }
      }
      return sameFoldSet(current, next) ? current : next;
    });
    seenRef.current = new Set(allSubagentFoldIds(groups));
  }, [groups, setOpenIds]);

  const folds: FoldApi = {
    isOpen,
    toggle: (id, shiftKey) => toggle(id, {
      recursive: shiftKey,
      descendants: subagentDescendants(groups, id),
    }),
  };

  return (
    <div className="builder-subagents" data-testid="builder-subagents">
      <div className="builder-subagents-heading">
        <p className="builder-subagents-queue" data-testid="builder-subagents-queue">
          {queueCount === 1 ? "1 worker waiting in the queue" : `${queueCount} workers waiting in the queue`}
        </p>
        {groups.length > 0 ? (
          <FoldAllButtons
            onFoldAll={foldAll}
            onUnfoldAll={() => unfoldAll(allSubagentFoldIds(groups))}
            foldTestId="builder-subagents-fold-all"
            unfoldTestId="builder-subagents-unfold-all"
          />
        ) : null}
      </div>
      {groups.length === 0 ? (
        <p className="kb-builder-progress-note">No subagents yet.</p>
      ) : (
        groups.map((group) => {
          const key = `${group.checkpoint_index}:${group.turn}`;
          return (
            <TurnFolder
              key={key}
              group={group}
              folds={folds}
              turnCost={turnCostByKey.get(turnFillKey(group.checkpoint_index, group.turn))}
              costKnown={costKnown}
            />
          );
        })
      )}
    </div>
  );
}
