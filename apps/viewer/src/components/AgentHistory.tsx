import { useEffect, useMemo, useRef, useState } from "react";

import {
  fetchBuilderHistory,
  type BuilderCostPoint,
  type BuilderHistoryItem,
  type BuilderHistoryOutline,
  type BuilderHistoryTurn,
} from "../services/api";
import {
  alignCostTurns,
  fillByTurnKey,
  turnFillKey,
  type ContextFill,
} from "../utils/turnContext";
import { FoldAllButtons } from "./FoldAllButtons";
import { FormattedValue } from "./MarkdownView";
import { ToolHistoryFold } from "./ToolHistoryFold";
import { ContextFillBar, RetentionBar } from "./kb/ContextFillBar";
import {
  ReasoningLeadWorkerExtras,
} from "./reasoning/ReasoningWorkersPanel";
import type { ReasoningWorkerIndex } from "../utils/reasoningWorkers";

export const TURN_BUCKET = 100;

export type HistoryFetcher = (
  path: string,
  checkpoint: number,
  fromTurn: number,
  toTurn: number,
) => Promise<{ turns: BuilderHistoryTurn[] }>;

function historyItemMatchesDiagnosis(item: BuilderHistoryItem, diagnosis: string): boolean {
  const needle = diagnosis.trim();
  if (!needle) {
    return true;
  }
  if ((item.name || "").includes(needle)) {
    return true;
  }
  try {
    return JSON.stringify(item.body ?? item).includes(needle);
  } catch {
    return false;
  }
}

export type AgentHistoryItem = {
  id: string;
  kind: "thought" | "tool" | "result" | "other" | "group";
  title: string;
  duration_s?: number;
  body?: unknown;
  children?: AgentHistoryItem[];
  defaultOpen?: boolean;
  chip?: string;
  fill?: ContextFill;
  selected?: boolean;
  retention?: { kept: number; total: number };
  outOfContext?: boolean;
};

export type SelectedTurn = { checkpoint: number; turn: number };

export type ContextMembership = {
  checkpoint: number;
  turn: number;
  index: number;
  in_context: boolean;
};

export type FoldRequest = { mode: "closed" | "open"; token: number };

function membershipInContext(
  membership: ContextMembership[] | null | undefined,
  checkpoint: number,
  turn: number,
  index: number,
): boolean {
  return Boolean(
    membership?.some((row) => (
      row.checkpoint === checkpoint
      && row.turn === turn
      && row.index === index
      && row.in_context
    )),
  );
}

export function toolNamesFromOutline(
  outline: BuilderHistoryOutline | null | undefined,
): string[] {
  const names = new Set<string>();
  for (const checkpoint of outline?.checkpoints ?? []) {
    for (const name of Object.keys(checkpoint.tools ?? {})) {
      if (name) {
        names.add(name);
      }
    }
  }
  return [...names].sort((left, right) => left.localeCompare(right));
}

export function ToolHistoryFilter({
  names,
  value,
  onChange,
  testId,
}: {
  names: string[];
  value: string;
  onChange: (next: string) => void;
  testId: string;
}) {
  if (names.length === 0) {
    return null;
  }
  const selected = names.includes(value) ? value : "";
  return (
    <div className="builder-tool-filter">
      <select
        aria-label="Filter by tool"
        value={selected}
        onChange={(event) => onChange(event.target.value)}
        data-testid={testId}
      >
        <option value="">All tools</option>
        {names.map((name) => (
          <option key={name} value={name}>{name}</option>
        ))}
      </select>
      {value ? (
        <button
          type="button"
          className="builder-tool-filter-clear"
          aria-label="Remove tool filter"
          data-testid={`${testId}-clear`}
          onClick={() => onChange("")}
        >
          ×
        </button>
      ) : null}
    </div>
  );
}

function countedRetention(
  rows: Array<{ outOfContext?: boolean }>,
): { kept: number; total: number } | undefined {
  if (rows.length === 0) {
    return undefined;
  }
  return {
    kept: rows.filter((row) => !row.outOfContext).length,
    total: rows.length,
  };
}

function sumRetention(
  parts: Array<{ kept: number; total: number } | undefined>,
): { kept: number; total: number } | undefined {
  let kept = 0;
  let total = 0;
  for (const part of parts) {
    if (!part) {
      continue;
    }
    kept += part.kept;
    total += part.total;
  }
  return total > 0 ? { kept, total } : undefined;
}

function afterSelectedTurn(
  checkpoint: number,
  turn: number,
  selected: SelectedTurn | null | undefined,
): boolean {
  if (!selected) {
    return false;
  }
  if (checkpoint > selected.checkpoint) {
    return true;
  }
  return checkpoint === selected.checkpoint && turn > selected.turn;
}

function retentionFor(
  membership: ContextMembership[] | null | undefined,
  checkpoint: number,
  fromTurn?: number,
  toTurn?: number,
  selected?: SelectedTurn | null,
): { kept: number; total: number } | undefined {
  if (!membership) {
    return undefined;
  }
  const rows = membership.filter((row) => (
    row.checkpoint === checkpoint
    && !afterSelectedTurn(row.checkpoint, row.turn, selected)
    && (fromTurn == null || row.turn >= fromTurn)
    && (toTurn == null || row.turn < toTurn)
  ));
  if (rows.length === 0) {
    return undefined;
  }
  return {
    kept: rows.filter((row) => row.in_context).length,
    total: rows.length,
  };
}

export function parseTurnId(id: string): SelectedTurn | null {
  const match = /^turn-(\d+)-(\d+)$/.exec(id);
  if (!match) {
    return null;
  }
  return { checkpoint: Number(match[1]), turn: Number(match[2]) };
}

function formatDuration(seconds: number | undefined): string | null {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0) {
    return null;
  }
  if (seconds < 0.05) {
    return "0.1s";
  }
  return `${seconds.toFixed(1)}s`;
}

function asRecord(value: unknown): Record<string, unknown> | null {
  return value && typeof value === "object" && !Array.isArray(value)
    ? value as Record<string, unknown>
    : null;
}

function textOf(value: unknown): string {
  if (typeof value === "string") {
    return value;
  }
  if (value == null) {
    return "";
  }
  const record = asRecord(value);
  if (record) {
    const text = record.text ?? record.content ?? record.output ?? record.message;
    if (typeof text === "string") {
      return text;
    }
  }
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}

export function historyFromReasoningEvents(
  events: Array<{ at?: string; kind?: string; content?: unknown }> | null | undefined,
): AgentHistoryItem[] {
  const items: AgentHistoryItem[] = [];
  (events ?? []).forEach((event, index) => {
    const kind = event.kind || "other";
    const content = event.content;
    const record = asRecord(content);
    const duration = typeof record?.duration_s === "number" ? record.duration_s : undefined;
    if (kind === "thought") {
      const label = formatDuration(duration);
      items.push({
        id: `thought-${index}`,
        kind: "thought",
        title: label ? `Thought for ${label}` : "Thought",
        duration_s: duration,
        body: record?.text ?? content,
      });
      return;
    }
    if (kind === "tool") {
      const name = String(record?.name ?? "tool");
      items.push({
        id: `tool-${index}`,
        kind: "tool",
        title: `Called ${name}`,
        body: record?.args ?? content,
      });
      return;
    }
    if (kind === "tool_result") {
      const name = String(record?.name ?? "tool");
      items.push({
        id: `result-${index}`,
        kind: "result",
        title: `${name} returned`,
        duration_s: duration,
        body: record?.output ?? content,
      });
      return;
    }
    items.push({
      id: `other-${index}`,
      kind: "other",
      title: kind,
      body: content,
    });
  });
  return items;
}

export function bucketKey(checkpoint: number, fromTurn: number): string {
  return `${checkpoint}:${fromTurn}`;
}

export function bucketRanges(turnCount: number): Array<{ from: number; to: number }> {
  const count = Math.max(0, turnCount);
  if (count <= 0) {
    return [];
  }
  const ranges: Array<{ from: number; to: number }> = [];
  for (let from = 0; from < count; from += TURN_BUCKET) {
    ranges.push({ from, to: from + TURN_BUCKET });
  }
  return ranges;
}

export function checkpointId(index: number): string {
  return `checkpoint-${index}`;
}

export function bucketId(index: number, fromTurn: number): string {
  return `bucket-${index}-${fromTurn}`;
}

export function turnId(index: number, turn: number): string {
  return `turn-${index}-${turn}`;
}

const INDEX_THOUGHT_RE = /^\[#\d+(?:\s+offloaded thought)?\]\s*/i;

export function visibleThoughtBody(body: unknown): string | null {
  const text = typeof body === "string" ? body.trim() : textOf(body).trim();
  if (!text) {
    return null;
  }
  const stripped = text.replace(INDEX_THOUGHT_RE, "").trim();
  return stripped || null;
}

export function historyItemId(item: BuilderHistoryItem, fallback: string): string {
  const callId = typeof item.call_id === "string" ? item.call_id.trim() : "";
  if (callId && (item.kind === "tool_call" || item.kind === "tool_result")) {
    return `${item.kind}-${callId}`;
  }
  return fallback;
}

export function mapBuilderHistoryItem(item: BuilderHistoryItem, id: string): AgentHistoryItem {
  const kindRaw = item.kind || "other";
  const duration = typeof item.duration_s === "number" ? item.duration_s : undefined;
  if (kindRaw === "thought") {
    const label = formatDuration(duration);
    return {
      id,
      kind: "thought",
      title: label ? `Thought for ${label}` : (item.title || "Thought"),
      duration_s: duration,
      body: visibleThoughtBody(item.body) ?? item.body,
    };
  }
  if (kindRaw === "tool_call") {
    const name = item.name || "tool";
    return {
      id,
      kind: "tool",
      title: item.title || `Called ${name}`,
      body: item.body,
    };
  }
  if (kindRaw === "tool_result") {
    const name = item.name || "tool";
    return {
      id,
      kind: "result",
      title: item.title || `${name} returned`,
      duration_s: duration,
      body: item.body,
    };
  }
  return {
    id,
    kind: "other",
    title: item.title || kindRaw,
    duration_s: duration,
    body: item.body,
  };
}

function lastBucketFrom(turnCount: number): number {
  return Math.floor(Math.max(0, turnCount - 1) / TURN_BUCKET) * TURN_BUCKET;
}

export function isHistoryDefaultOpen(
  id: string,
  outline: BuilderHistoryOutline | null | undefined,
  live = false,
  follow = false,
): boolean {
  const checkpoints = outline?.checkpoints ?? [];
  const last = checkpoints[checkpoints.length - 1];
  if (!last) {
    return false;
  }
  if (id === checkpointId(last.index)) {
    return true;
  }
  if (last.turn_count > 0 && id === bucketId(last.index, lastBucketFrom(last.turn_count))) {
    return true;
  }
  if (live && follow && last.turn_count > 0 && id === turnId(last.index, last.turn_count - 1)) {
    return true;
  }
  return false;
}

export function builderHistoryTree(args: {
  outline: BuilderHistoryOutline | null | undefined;
  windows: Record<string, BuilderHistoryTurn[]>;
  open: (id: string) => boolean;
  live?: boolean;
  follow?: boolean;
  fills?: Record<string, ContextFill>;
  selectedId?: string | null;
  membership?: ContextMembership[] | null;
  forceOpen?: boolean;
  forceClosed?: boolean;
  toolFilter?: string;
  diagnosisFilter?: string;
  selectedTurn?: SelectedTurn | null;
}): AgentHistoryItem[] {
  const tool = (args.toolFilter || "").trim();
  const diagnosis = (args.diagnosisFilter || "").trim();
  const openedByDefault = (natural: boolean) => {
    if (args.forceOpen) {
      return true;
    }
    if (args.forceClosed) {
      return false;
    }
    return natural;
  };
  const checkpoints = args.outline?.checkpoints ?? [];
  const last = checkpoints[checkpoints.length - 1];
  return checkpoints.flatMap((checkpoint) => {
    const matchedTurns = tool
      ? new Set(checkpoint.tools?.[tool] ?? [])
      : null;
    if (matchedTurns && matchedTurns.size === 0) {
      return [];
    }
    const id = checkpointId(checkpoint.index);
    const ranges = bucketRanges(checkpoint.turn_count).filter((range) => (
      !matchedTurns || [...matchedTurns].some((turn) => turn >= range.from && turn < range.to)
    ));
    if (ranges.length === 0) {
      return [];
    }
    const groupOpen = tool ? true : last != null && checkpoint.index === last.index;
    const useFilteredRetention = Boolean(tool && args.membership);
    const bucketNodes = args.open(id)
      ? ranges.map((range) => {
        const bid = bucketId(checkpoint.index, range.from);
        const key = bucketKey(checkpoint.index, range.from);
        const turns = args.windows[key] ?? [];
        const isLastBucket = !tool && last != null
          && checkpoint.index === last.index
          && last.turn_count > 0
          && range.from === lastBucketFrom(last.turn_count);
        const turnNodes = args.open(bid)
          ? (matchedTurns
            ? [...matchedTurns]
              .filter((turn) => turn >= range.from && turn < range.to)
              .sort((left, right) => left - right)
              .map((turn) => turns.find((row) => row.turn === turn) ?? { turn, items: [] })
            : turns
          ).map((row) => {
            const tid = turnId(checkpoint.index, row.turn);
            const isLastTurn = Boolean(
              !tool
              && args.live
              && args.follow
              && last
              && checkpoint.index === last.index
              && row.turn === last.turn_count - 1,
            );
            const visible = row.items
              .filter((item) => item.kind !== "thought" || Boolean(visibleThoughtBody(item.body)))
              .map((item, index) => ({ item, index }))
              .filter(({ item }) => {
                if (diagnosis && !historyItemMatchesDiagnosis(item, diagnosis)) {
                  return false;
                }
                return (
                  !tool
                  || (
                    (item.kind === "tool_call" || item.kind === "tool_result")
                    && (item.name || "") === tool
                  )
                );
              });
            const leaves = visible.map(({ item, index }) => ({
              ...mapBuilderHistoryItem(item, historyItemId(item, `${tid}-${index}`)),
              defaultOpen: Boolean(args.forceOpen),
              outOfContext: args.membership
                ? !membershipInContext(args.membership, checkpoint.index, row.turn, index)
                : undefined,
            }));
            const writtenLater = afterSelectedTurn(checkpoint.index, row.turn, args.selectedTurn);
            return {
              id: tid,
              kind: "group" as const,
              chip: "turn",
              title: `Turn ${row.turn}`,
              defaultOpen: openedByDefault(Boolean(tool) || isLastTurn),
              fill: args.fills?.[turnFillKey(checkpoint.index, row.turn)],
              selected: args.selectedId === tid,
              retention: writtenLater
                ? undefined
                : useFilteredRetention
                  ? countedRetention(leaves)
                  : retentionFor(
                    args.membership,
                    checkpoint.index,
                    row.turn,
                    row.turn + 1,
                    args.selectedTurn,
                  ),
              children: leaves,
            };
          })
          : undefined;
        return {
          id: bid,
          kind: "group" as const,
          chip: "turns",
          title: `Turns ${range.from}–${range.to - 1}`,
          defaultOpen: openedByDefault(Boolean(tool) || isLastBucket),
          retention: useFilteredRetention
            ? sumRetention((turnNodes ?? []).map((node) => node.retention))
            : retentionFor(
              args.membership,
              checkpoint.index,
              range.from,
              range.to,
              args.selectedTurn,
            ),
          children: turnNodes,
        };
      })
      : undefined;
    return [{
      id,
      kind: "group" as const,
      chip: "checkpoint",
      title: checkpoint.name,
      defaultOpen: openedByDefault(groupOpen),
      retention: useFilteredRetention
        ? sumRetention((bucketNodes ?? []).map((node) => node.retention))
        : retentionFor(args.membership, checkpoint.index, undefined, undefined, args.selectedTurn),
      children: bucketNodes,
    }];
  });
}

function collectHistoryIds(items: AgentHistoryItem[]): string[] {
  const ids: string[] = [];
  function walk(list: AgentHistoryItem[]) {
    for (const item of list) {
      ids.push(item.id);
      if (item.children?.length) {
        walk(item.children);
      }
    }
  }
  walk(items);
  return ids;
}

function collectHistoryDescendantIds(item: AgentHistoryItem): string[] {
  return collectHistoryIds(item.children ?? []);
}

function assignFoldState(
  current: Record<string, boolean>,
  ids: Iterable<string>,
  open: boolean,
): Record<string, boolean> {
  const next = { ...current };
  for (const id of ids) {
    next[id] = open;
  }
  return next;
}

function findItem(items: AgentHistoryItem[], id: string): AgentHistoryItem | null {
  for (const item of items) {
    if (item.id === id) {
      return item;
    }
    if (item.children) {
      const found = findItem(item.children, id);
      if (found) {
        return found;
      }
    }
  }
  return null;
}

function isOpen(item: AgentHistoryItem, toggles: Record<string, boolean>): boolean {
  if (Object.prototype.hasOwnProperty.call(toggles, item.id)) {
    return toggles[item.id];
  }
  return Boolean(item.defaultOpen);
}

function HistoryRows({
  items,
  toggles,
  toggle,
  onSelectGroup,
  workerIndex = null,
  onJumpToWorker,
}: {
  items: AgentHistoryItem[];
  toggles: Record<string, boolean>;
  toggle: (id: string, recursive?: boolean) => void;
  onSelectGroup?: (id: string) => void;
  workerIndex?: ReasoningWorkerIndex | null;
  onJumpToWorker?: (workerId: string) => void;
}) {
  return (
    <>
      {items.map((item) => {
        const open = isOpen(item, toggles);
        if (item.kind === "group") {
          const preview = !open && item.children?.length
            ? item.children.map((child) => child.title).join(" · ")
            : null;
          const selected = Boolean(item.selected);
          return (
            <ToolHistoryFold
              key={item.id}
              open={open}
              onToggle={(shiftKey) => toggle(item.id, shiftKey)}
              className={`is-group${selected ? " is-selected" : ""}`}
              testId={`agent-history-${item.id}`}
              nested
              onHeaderClick={() => {
                if (item.chip === "turn") {
                  onSelectGroup?.(item.id);
                }
              }}
              ariaPressed={item.chip === "turn" ? selected : undefined}
              header={(
                <>
                  <span className="kb-builder-chip">{item.chip || "group"}</span>
                  <span>{item.title}</span>
                  {item.fill ? (
                    <ContextFillBar
                      promptTokens={item.fill.promptTokens}
                      contextLength={item.fill.contextLength}
                      testId={`builder-turn-fill-${item.id}`}
                    />
                  ) : null}
                  {item.retention ? (
                    <RetentionBar
                      kept={item.retention.kept}
                      total={item.retention.total}
                      testId={`builder-retention-${item.id}`}
                    />
                  ) : null}
                </>
              )}
              preview={preview ? (
                <span className="agent-history-preview">{preview}</span>
              ) : null}
            >
              <HistoryRows
                items={item.children ?? []}
                toggles={toggles}
                toggle={toggle}
                onSelectGroup={onSelectGroup}
                workerIndex={workerIndex}
                onJumpToWorker={onJumpToWorker}
              />
            </ToolHistoryFold>
          );
        }
        const chip = item.chip ?? (
          item.kind === "thought"
            ? "thought"
            : item.kind === "tool"
              ? "tool"
              : item.kind === "result"
                ? "returned"
                : "event"
        );
        const preview = open ? null : textOf(item.body);
        const thought = item.kind === "thought";
        return (
          <ToolHistoryFold
            key={item.id}
            open={open}
            onToggle={(shiftKey) => toggle(item.id, shiftKey)}
            className={`${thought ? "is-thought" : ""}${item.outOfContext ? " is-out-of-context" : ""}`}
            header={(
              <>
                <span className={`kb-builder-chip${thought ? " is-thought" : ""}`}>
                  {chip}
                </span>
                <span>{item.title}</span>
              </>
            )}
            preview={!open && preview ? (
              <span className="agent-history-preview">{preview}</span>
            ) : null}
            bodyTestId="builder-event-body"
          >
            {item.body == null || item.body === "" ? (
              <p className="formatted-empty">No details</p>
            ) : (
              <FormattedValue value={item.body} />
            )}
            {item.kind === "tool" ? (
              <ReasoningLeadWorkerExtras
                toolTitle={item.title}
                toolBody={item.body}
                workerIndex={workerIndex}
                onJumpToWorker={onJumpToWorker}
              />
            ) : null}
          </ToolHistoryFold>
        );
      })}
    </>
  );
}

export function AgentHistory({
  items,
  emptyLabel = "No agent history yet.",
  testId = "agent-history",
}: {
  items: AgentHistoryItem[];
  emptyLabel?: string;
  testId?: string;
}) {
  const [toggles, setToggles] = useState<Record<string, boolean>>({});

  function toggle(id: string, recursive = false) {
    setToggles((current) => {
      const item = findItem(items, id);
      const was = Object.prototype.hasOwnProperty.call(current, id)
        ? current[id]
        : Boolean(item?.defaultOpen);
      const nextOpen = !was;
      const next = { ...current, [id]: nextOpen };
      if (recursive && item) {
        return assignFoldState(next, collectHistoryDescendantIds(item), nextOpen);
      }
      return next;
    });
  }

  if (items.length === 0) {
    return <p className="kb-builder-progress-note">{emptyLabel}</p>;
  }

  return (
    <div className="kb-builder-events" data-testid={testId}>
      <FoldAllButtons
        onFoldAll={() => setToggles(assignFoldState({}, collectHistoryIds(items), false))}
        onUnfoldAll={() => setToggles(assignFoldState({}, collectHistoryIds(items), true))}
        foldTestId={`${testId}-fold-all`}
        unfoldTestId={`${testId}-unfold-all`}
      />
      <HistoryRows items={items} toggles={toggles} toggle={toggle} />
    </div>
  );
}

function usableHistoryPath(path: string | undefined): string {
  const raw = (path || "").trim();
  if (!raw || raw.toLowerCase() === "empty" || raw.toLowerCase() === "new") {
    return "";
  }
  return raw;
}

export function BuilderHistory({
  path,
  outline,
  live = false,
  follow = false,
  emptyLabel = "No agent history yet.",
  testId = "agent-history",
  costPoints,
  selectedTurn,
  onSelectTurn,
  membership,
  startFolded = false,
  foldRequest,
  toolFilter = "",
  diagnosisFilter = "",
  contextTokens = null,
  historyFetcher = fetchBuilderHistory,
  workerIndex = null,
  onJumpToWorker,
}: {
  path: string;
  outline?: BuilderHistoryOutline | null;
  live?: boolean;
  follow?: boolean;
  emptyLabel?: string;
  testId?: string;
  costPoints?: BuilderCostPoint[] | null;
  selectedTurn?: SelectedTurn | null;
  onSelectTurn?: (next: SelectedTurn) => void;
  membership?: ContextMembership[] | null;
  startFolded?: boolean;
  foldRequest?: FoldRequest | null;
  toolFilter?: string;
  diagnosisFilter?: string;
  /** Stored token cap applied to each turn's model window. Null is the full window. */
  contextTokens?: number | null;
  historyFetcher?: HistoryFetcher;
  workerIndex?: ReasoningWorkerIndex | null;
  onJumpToWorker?: (workerId: string) => void;
}) {
  const checkpoints = outline?.checkpoints ?? [];
  const activeTool = toolFilter.trim();
  const activeDiagnosis = diagnosisFilter.trim();
  const outlineSig = JSON.stringify(
    checkpoints.map((row) => [row.index, row.name, row.turn_count, row.tools ?? {}]),
  );
  const [toggles, setToggles] = useState<Record<string, boolean>>({});
  const [windows, setWindows] = useState<Record<string, BuilderHistoryTurn[]>>({});
  const [liveTick, setLiveTick] = useState(0);
  const [foldMode, setFoldMode] = useState<"default" | "closed" | "open">(
    startFolded ? "closed" : "default",
  );
  const historyPath = usableHistoryPath(path);

  useEffect(() => {
    setToggles({});
    setWindows({});
    setFoldMode(startFolded ? "closed" : "default");
  }, [historyPath, startFolded]);

  useEffect(() => {
    if (!foldRequest) {
      return;
    }
    setToggles({});
    setFoldMode(foldRequest.mode === "open" ? "open" : "closed");
  }, [foldRequest?.token]);

  const appliedFilter = useRef(`${activeTool}|${activeDiagnosis}`);
  useEffect(() => {
    const signature = `${activeTool}|${activeDiagnosis}`;
    if (appliedFilter.current === signature) {
      return;
    }
    appliedFilter.current = signature;
    setToggles({});
    setFoldMode(activeTool || activeDiagnosis ? "default" : (startFolded ? "closed" : "default"));
  }, [activeTool, activeDiagnosis, startFolded]);

  useEffect(() => {
    if (!live || !historyPath) {
      return;
    }
    const timer = window.setInterval(() => setLiveTick((n) => n + 1), 800);
    return () => window.clearInterval(timer);
  }, [live, historyPath]);

  function toolFilterOpens(id: string): boolean {
    if (!activeTool) {
      return false;
    }
    for (const checkpoint of checkpoints) {
      const turns = checkpoint.tools?.[activeTool] ?? [];
      if (turns.length === 0) {
        continue;
      }
      if (id === checkpointId(checkpoint.index)) {
        return true;
      }
      for (const turn of turns) {
        const from = Math.floor(turn / TURN_BUCKET) * TURN_BUCKET;
        if (id === bucketId(checkpoint.index, from)) {
          return true;
        }
      }
    }
    return false;
  }

  function opened(id: string, current = toggles): boolean {
    if (Object.prototype.hasOwnProperty.call(current, id)) {
      return current[id];
    }
    if (foldMode === "closed") {
      return false;
    }
    if (foldMode === "open") {
      return true;
    }
    if (activeTool) {
      return toolFilterOpens(id);
    }
    return isHistoryDefaultOpen(id, outline, live, follow);
  }

  const openBucketKeys = checkpoints.flatMap((checkpoint) => {
    if (!opened(checkpointId(checkpoint.index))) {
      return [];
    }
    return bucketRanges(checkpoint.turn_count)
      .filter((range) => opened(bucketId(checkpoint.index, range.from)))
      .map((range) => bucketKey(checkpoint.index, range.from));
  });
  const openBucketSig = openBucketKeys.join("|");

  useEffect(() => {
    const keep = new Set(openBucketKeys);
    setWindows((current) => {
      let changed = false;
      const next: Record<string, BuilderHistoryTurn[]> = {};
      for (const key of Object.keys(current)) {
        if (keep.has(key)) {
          next[key] = current[key];
        } else {
          changed = true;
        }
      }
      return changed ? next : current;
    });
    if (!historyPath || keep.size === 0) {
      return;
    }
    let cancelled = false;
    for (const key of keep) {
      const [checkpointRaw, fromRaw] = key.split(":");
      const checkpoint = Number(checkpointRaw);
      const fromTurn = Number(fromRaw);
      void historyFetcher(historyPath, checkpoint, fromTurn, fromTurn + TURN_BUCKET)
        .then((payload) => {
          if (!cancelled) {
            setWindows((current) => ({ ...current, [key]: payload.turns }));
          }
        })
        .catch(() => {
          if (!cancelled) {
            setWindows((current) => ({ ...current, [key]: current[key] ?? [] }));
          }
        });
    }
    return () => {
      cancelled = true;
    };
  }, [historyPath, openBucketSig, live ? outlineSig : "", live ? liveTick : 0, historyFetcher]);

  const fills = useMemo(
    () => fillByTurnKey(alignCostTurns(costPoints, outline), contextTokens),
    [costPoints, outlineSig, contextTokens],
  );
  const selectedId = selectedTurn
    ? turnId(selectedTurn.checkpoint, selectedTurn.turn)
    : null;

  const items = useMemo(
    () => builderHistoryTree({
      outline,
      windows,
      open: (id) => opened(id),
      live,
      follow,
      fills,
      selectedId,
      membership,
      forceOpen: foldMode === "open",
      forceClosed: foldMode === "closed",
      toolFilter: activeTool,
      diagnosisFilter: activeDiagnosis,
      selectedTurn,
    }),
    [outlineSig, windows, toggles, live, follow, fills, selectedId, membership, foldMode, activeTool, activeDiagnosis, selectedTurn],
  );

  function toggle(id: string, recursive = false) {
    setToggles((current) => {
      const nextOpen = !opened(id, current);
      const next = { ...current, [id]: nextOpen };
      if (!recursive) {
        return next;
      }
      const item = findItem(items, id);
      if (!item) {
        return next;
      }
      return assignFoldState(next, collectHistoryDescendantIds(item), nextOpen);
    });
  }

  function onSelectGroup(id: string) {
    const parsed = parseTurnId(id);
    if (parsed) {
      onSelectTurn?.(parsed);
    }
  }

  if (items.length === 0) {
    return (
      <p className="kb-builder-progress-note">
        {activeTool ? `No ${activeTool} calls.` : emptyLabel}
      </p>
    );
  }

  return (
    <div className="kb-builder-events" data-testid={testId}>
      <HistoryRows
        items={items}
        toggles={toggles}
        toggle={toggle}
        onSelectGroup={onSelectGroup}
        workerIndex={workerIndex}
        onJumpToWorker={onJumpToWorker}
      />
    </div>
  );
}
