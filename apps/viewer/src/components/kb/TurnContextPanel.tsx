import { useEffect, useMemo, useRef, useState } from "react";

import {
  BuilderHistory,
  ToolHistoryFilter,
  toolNamesFromOutline,
  type ContextMembership,
  type FoldRequest,
} from "../AgentHistory";
import {
  fetchBuilderTurnContext,
  type BuilderHistoryOutline,
  type BuilderTaskSnapshot,
  type BuilderTurnContext,
} from "../../services/api";
import { formatTokenCount } from "../../utils/formatTokenCount";
import { formatContextFill, shownContextWindow } from "../../utils/turnContext";
import { FoldAllButtons } from "../FoldAllButtons";
import { ContextFillBar } from "./ContextFillBar";

export type SelectedTurn = { checkpoint: number; turn: number };

export type TurnContextFetcher = (
  path: string,
  checkpoint: number,
  turn: number,
) => Promise<BuilderTurnContext>;

const EMPTY_MEMBERSHIP: ContextMembership[] = [];

const TASK_STATUS_LABEL: Record<string, string> = {
  open: "open",
  in_progress: "in progress",
  done: "done",
  cancelled: "cancelled",
};

function TaskSnapshot({ tasks }: { tasks: BuilderTaskSnapshot[] }) {
  return (
    <section className="builder-turn-tasks" data-testid="builder-turn-tasks">
      <strong>Tasks</strong>
      {tasks.length === 0 ? (
        <p className="kb-builder-progress-note">No tasks.</p>
      ) : (
        <ul>
          {tasks.map((task) => (
            <li
              key={task.id}
              className="builder-turn-task"
              data-testid={`builder-turn-task-${task.id}`}
            >
              <span className={`builder-turn-task-status is-${task.status}`}>
                {TASK_STATUS_LABEL[task.status] ?? task.status}
              </span>
              <span className="builder-turn-task-id">{task.id}</span>
              <span className="builder-turn-task-title">
                {task.assignee ? `${task.title} (${task.assignee})` : task.title}
              </span>
              {task.notes ? <span className="builder-turn-task-notes">{task.notes}</span> : null}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

export function TurnContextPanel({
  path,
  selection,
  outline,
  live = false,
  contextTokens = null,
  fetcher = fetchBuilderTurnContext,
}: {
  path: string;
  selection: SelectedTurn | null;
  outline?: BuilderHistoryOutline | null;
  live?: boolean;
  /** Stored token cap. Null is this turn's full model window. */
  contextTokens?: number | null;
  fetcher?: TurnContextFetcher;
}) {
  const [payload, setPayload] = useState<BuilderTurnContext | null>(null);
  const [error, setError] = useState("");
  const [foldRequest, setFoldRequest] = useState<FoldRequest | null>(null);
  const [toolFilter, setToolFilter] = useState("");
  const foldToken = useRef(0);
  const toolNames = useMemo(() => toolNamesFromOutline(outline), [outline]);

  const historyPath = (path || "").trim();
  const usable = historyPath && historyPath.toLowerCase() !== "empty" && historyPath.toLowerCase() !== "new"
    ? historyPath
    : "";

  useEffect(() => {
    if (!usable || !selection) {
      setPayload(null);
      setError("");
      return;
    }
    let cancelled = false;
    setError("");
    void fetcher(usable, selection.checkpoint, selection.turn)
      .then((next) => {
        if (!cancelled) {
          setPayload(next);
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setPayload(null);
          setError(err instanceof Error ? err.message : "Could not load turn context.");
        }
      });
    return () => {
      cancelled = true;
    };
  }, [fetcher, usable, selection?.checkpoint, selection?.turn]);

  useEffect(() => {
    setToolFilter("");
  }, [usable]);

  function requestFold(mode: FoldRequest["mode"]) {
    foldToken.current += 1;
    setFoldRequest({ mode, token: foldToken.current });
  }

  if (!selection) {
    return (
      <div className="builder-turn-context" data-testid="builder-turn-context">
        <strong>Turn Context</strong>
        <p className="kb-builder-progress-note">Select a turn in the history.</p>
      </div>
    );
  }

  const membership = payload?.membership ?? EMPTY_MEMBERSHIP;
  const contextWindow = shownContextWindow(payload?.context_length, contextTokens);

  return (
    <div className="builder-turn-context" data-testid="builder-turn-context">
      <div className="builder-turn-context-heading">
        <strong>Turn Context</strong>
        <div className="builder-history-tools">
          <ToolHistoryFilter
            names={toolNames}
            value={toolFilter}
            onChange={setToolFilter}
            testId="builder-turn-context-tool-filter"
          />
          {payload ? (
            <FoldAllButtons
              onFoldAll={() => requestFold("closed")}
              onUnfoldAll={() => requestFold("open")}
              foldTestId="builder-turn-context-fold-all"
              unfoldTestId="builder-turn-context-unfold-all"
            />
          ) : null}
        </div>
      </div>
      <p className="builder-turn-context-label">
        Checkpoint {selection.checkpoint} · Turn {selection.turn}
      </p>
      {payload ? (
        <>
          <div className="builder-turn-context-fill">
            <ContextFillBar
              promptTokens={payload.prompt_tokens}
              contextLength={contextWindow}
              testId="builder-turn-context-fill"
            />
            <span>{formatContextFill(payload.prompt_tokens, contextWindow)}</span>
          </div>
          {payload.cached_tokens || payload.cache_write_tokens ? (
            <p className="builder-turn-context-label" data-testid="builder-turn-context-cache">
              {formatTokenCount(payload.cached_tokens || 0)} cached input
              {payload.cache_write_tokens
                ? ` · ${formatTokenCount(payload.cache_write_tokens)} cache write`
                : ""}
            </p>
          ) : null}
          <TaskSnapshot tasks={payload.tasks ?? []} />
          {payload.request_recorded === false ? (
            <p className="kb-builder-progress-note" data-testid="builder-turn-context-not-recorded">
              not recorded
            </p>
          ) : (
          <BuilderHistory
            key={`${selection.checkpoint}:${selection.turn}`}
            path={usable}
            outline={outline}
            live={live}
            follow={false}
            membership={membership}
            selectedTurn={selection}
            toolFilter={toolFilter}
            startFolded
            foldRequest={foldRequest}
            testId="builder-turn-context-history"
            emptyLabel="No history for this run yet."
          />
          )}
        </>
      ) : error ? (
        <p className="kb-builder-progress-note">{error}</p>
      ) : (
        <p className="kb-builder-progress-note">Loading turn context…</p>
      )}
    </div>
  );
}
