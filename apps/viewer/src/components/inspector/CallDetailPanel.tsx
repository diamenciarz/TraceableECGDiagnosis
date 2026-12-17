import { TurnContextPanel, type SelectedTurn } from "../kb/TurnContextPanel";
import { fetchReasoningTurnContext } from "../../services/api";
import { formatTokenCount } from "../../utils/formatTokenCount";
import { formatUsd } from "../../utils/formatUsd";
import type { InspectorCall } from "./inspectorTypes";

export function CallDetailPanel({
  runId,
  agentId,
  calls,
  total,
  offset,
  limit,
  selectedCallId,
  loading,
  onSelectCall,
  onPage,
}: {
  runId: string;
  agentId: string;
  calls: InspectorCall[];
  total: number;
  offset: number;
  limit: number;
  selectedCallId: string;
  loading: boolean;
  onSelectCall: (callId: string) => void;
  onPage: (offset: number) => void;
}) {
  const selected = calls.find((call) => call.call_id === selectedCallId) ?? null;
  const selection: SelectedTurn | null = selected && selected.turn != null
    ? { checkpoint: 0, turn: selected.turn }
    : null;
  const pageCount = Math.max(1, Math.ceil(total / Math.max(limit, 1)));
  const pageIndex = Math.floor(offset / Math.max(limit, 1));
  return (
    <section className="inspector-panel" data-testid="inspector-call-detail">
      <h3>Call</h3>
      {!agentId ? (
        <p className="kb-builder-progress-note">Select an agent in the tree.</p>
      ) : (
        <>
          <p className="inspector-run-meta" data-testid="inspector-call-agent">
            {agentId}
            {` · ${total} call${total === 1 ? "" : "s"}`}
          </p>
          {loading ? <p className="kb-builder-progress-note">Loading calls…</p> : null}
          <ul className="inspector-call-list" data-testid="inspector-call-list">
            {calls.map((call) => {
              const usd = formatUsd(call.cost_usd);
              return (
                <li key={call.call_id}>
                  <button
                    type="button"
                    className={`inspector-call-row${call.call_id === selectedCallId ? " is-selected" : ""}`}
                    data-testid="inspector-call-row"
                    data-call-id={call.call_id}
                    onClick={() => onSelectCall(call.call_id)}
                  >
                    <span className="kb-builder-chip">{call.tool}</span>
                    <span>{call.call_id}</span>
                    <span className="inspector-run-meta">
                      {call.turn != null ? `turn ${call.turn} · ` : ""}
                      {call.status}
                      {usd ? ` · ${usd}` : ""}
                      {` · ${formatTokenCount(call.tokens?.prompt ?? 0)} in`}
                    </span>
                  </button>
                </li>
              );
            })}
          </ul>
          {total > limit ? (
            <div className="inspector-call-pager" data-testid="inspector-call-pager">
              <button
                type="button"
                disabled={offset <= 0}
                onClick={() => onPage(Math.max(0, offset - limit))}
              >
                Previous
              </button>
              <span>
                Page {pageIndex + 1} / {pageCount}
              </span>
              <button
                type="button"
                disabled={offset + limit >= total}
                onClick={() => onPage(offset + limit)}
              >
                Next
              </button>
            </div>
          ) : null}
          {selected ? (
            <dl className="inspector-call-summary" data-testid="inspector-call-summary">
              <dt>Call</dt>
              <dd>{selected.call_id}</dd>
              <dt>Tool</dt>
              <dd>{selected.tool}</dd>
              <dt>Status</dt>
              <dd>{selected.status}</dd>
              <dt>Arg keys</dt>
              <dd>{selected.arg_keys.join(", ") || "—"}</dd>
              <dt>Result bytes</dt>
              <dd>{selected.result_bytes ?? "—"}</dd>
            </dl>
          ) : null}
          <TurnContextPanel
            path={runId}
            selection={selection}
            fetcher={fetchReasoningTurnContext}
          />
        </>
      )}
    </section>
  );
}
