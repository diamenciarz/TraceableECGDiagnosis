import { useEffect, useRef, useState } from "react";

import { fetchReasoningMemory, type ReasoningMemoryPayload } from "../../services/api";

export type ReasoningMemoryFetcher = (path: string) => Promise<ReasoningMemoryPayload>;

const EMPTY: ReasoningMemoryPayload = { memory: [], tasks: [] };

export function ReasoningMemoryTasksPanel({
  path,
  live = false,
  fetcher = fetchReasoningMemory,
}: {
  path: string;
  live?: boolean;
  fetcher?: ReasoningMemoryFetcher;
}) {
  const [payload, setPayload] = useState<ReasoningMemoryPayload | null>(null);
  const [error, setError] = useState("");
  const usable = (path || "").trim();
  const liveRef = useRef(live);
  const [reload, setReload] = useState(0);

  useEffect(() => {
    if (liveRef.current && !live) {
      setReload((value) => value + 1);
    }
    liveRef.current = live;
  }, [live]);

  useEffect(() => {
    if (!usable) {
      setPayload(EMPTY);
      setError("");
      return;
    }
    let cancelled = false;
    setError("");
    void fetcher(usable)
      .then((next) => {
        if (!cancelled) {
          setPayload(next);
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setPayload(null);
          setError(err instanceof Error ? err.message : "Could not load memory.");
        }
      });
    return () => {
      cancelled = true;
    };
  }, [fetcher, usable, reload]);

  const loading = Boolean(usable) && payload === null && !error;
  const memory = payload?.memory ?? [];
  const tasks = payload?.tasks ?? [];

  return (
    <div className="builder-run-memory" data-testid="reasoning-memory-tasks">
      {error ? <p className="kb-builder-progress-note">{error}</p> : null}
      {loading ? <p className="kb-builder-progress-note">Loading memory…</p> : null}
      <section data-testid="reasoning-memory-notes">
        <strong>Memory</strong>
        {!loading && !error && memory.length === 0 ? (
          <p className="kb-builder-progress-note">No memory notes for this run.</p>
        ) : null}
        {!loading && !error
          ? memory.map((row, index) => (
              <article key={`${index}:${row.note}`} className="builder-section-thought">
                <div className="builder-section-thought-body">
                  <p className="builder-section-thought-text">{row.note}</p>
                  {row.category ? (
                    <p className="builder-section-thought-path">{row.category}</p>
                  ) : null}
                </div>
              </article>
            ))
          : null}
      </section>
      <section data-testid="reasoning-task-list">
        <strong>Tasks</strong>
        {!loading && !error && tasks.length === 0 ? (
          <p className="kb-builder-progress-note">No tasks.</p>
        ) : null}
        {!loading && !error ? (
          <ul>
            {tasks.map((task) => (
              <li key={task.id} className="builder-turn-task" data-testid={`reasoning-task-${task.id}`}>
                <span className={`builder-turn-task-status is-${task.status}`}>{task.status}</span>
                <span className="builder-turn-task-id">{task.id}</span>
                <span className="builder-turn-task-title">{task.text || task.title}</span>
              </li>
            ))}
          </ul>
        ) : null}
      </section>
    </div>
  );
}
