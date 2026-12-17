import { useEffect, useRef, useState } from "react";

import { fetchBuilderMemory } from "../../services/api";
import type { BuilderMemory } from "../../types";

const EMPTY_MEMORY: BuilderMemory = {
  global_rules: { rules: [] },
  draft: { nodes: [], problems: [], status: "" },
};

export type MemoryFetcher = (path: string) => Promise<BuilderMemory>;

function usableHistoryPath(path: string): string {
  const historyPath = (path || "").trim();
  if (!historyPath || historyPath.toLowerCase() === "empty" || historyPath.toLowerCase() === "new") {
    return "";
  }
  return historyPath;
}

export function RunMemoryPanel({
  path,
  live = false,
  fetcher = fetchBuilderMemory,
}: {
  path: string;
  /** True while the selected run is still going. A true-to-false change refetches. */
  live?: boolean;
  fetcher?: MemoryFetcher;
}) {
  const [memory, setMemory] = useState<BuilderMemory | null>(null);
  const [error, setError] = useState("");
  const usable = usableHistoryPath(path);
  const seenPath = useRef<string | null>(null);
  const liveRef = useRef(live);
  const [reload, setReload] = useState(0);

  useEffect(() => {
    if (liveRef.current && !live) {
      setReload((value) => value + 1);
    }
    liveRef.current = live;
  }, [live]);

  useEffect(() => {
    const pathChanged = seenPath.current !== usable;
    seenPath.current = usable;
    if (!usable) {
      setMemory(EMPTY_MEMORY);
      setError("");
      return;
    }
    if (pathChanged) {
      setMemory(null);
    }
    let cancelled = false;
    setError("");
    void fetcher(usable)
      .then((next) => {
        if (!cancelled) {
          setMemory(next);
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setMemory(null);
          setError(err instanceof Error ? err.message : "Could not load memory.");
        }
      });
    return () => {
      cancelled = true;
    };
  }, [fetcher, usable, reload]);

  const rules = memory?.global_rules.rules ?? [];
  const draftNodes = memory?.draft?.nodes ?? [];
  const draftProblems = memory?.draft?.problems ?? [];
  const draftStatus = memory?.draft?.status ?? "";
  const loading = Boolean(usable) && memory === null && !error;

  return (
    <div className="builder-run-memory" data-testid="builder-run-memory">
      {error ? <p className="kb-builder-progress-note">{error}</p> : null}
      {loading ? <p className="kb-builder-progress-note">Loading memory…</p> : null}
      <section data-testid="builder-draft">
        <strong>Draft</strong>
        {!loading && !error && draftNodes.length === 0 ? (
          <p className="kb-builder-progress-note">No draft</p>
        ) : null}
        {!loading && !error && draftStatus ? (
          <p className="kb-builder-progress-note" data-testid="builder-draft-status">
            {draftStatus}
          </p>
        ) : null}
        {!loading && !error
          ? draftNodes.map((node) => (
              <article
                key={node.node_id}
                className="builder-section-thought"
                data-testid="builder-draft-node"
              >
                <div className="builder-section-thought-body">
                  <p className="builder-section-thought-text">{node.node_id}</p>
                  <p className="builder-section-thought-path">
                    {[node.type, node.action, node.on_graph ? "on the graph" : "draft-only"]
                      .filter(Boolean)
                      .join(" · ")}
                  </p>
                  {node.Name ? (
                    <p className="builder-section-thought-path">{node.Name}</p>
                  ) : null}
                  {node.findings.length > 0 ? (
                    <p className="builder-section-thought-path">
                      findings: {node.findings.join(", ")}
                    </p>
                  ) : null}
                </div>
              </article>
            ))
          : null}
        {!loading && !error
          ? draftProblems.map((problem) => (
              <p
                key={problem}
                className="kb-builder-progress-note"
                data-testid="builder-draft-problem"
              >
                {problem}
              </p>
            ))
          : null}
      </section>
      <section>
        <strong>Global rules</strong>
        {!loading && !error && rules.length === 0 ? (
          <p className="kb-builder-progress-note">No global rules yet</p>
        ) : null}
        {!loading && !error
          ? rules.map((rule) => (
              <article
                key={rule.id}
                className="builder-section-thought"
                data-testid="builder-global-rule"
              >
                <div className="builder-section-thought-body">
                  <p className="builder-section-thought-text">{rule.statement}</p>
                  <p className="builder-section-thought-path">{rule.id}</p>
                  <p className="builder-section-thought-path">scope: {rule.scope}</p>
                  <p
                    className="builder-section-thought-path"
                    title="Records whether a node edit used this rule."
                  >
                    status: {rule.status}
                  </p>
                  <p className="builder-section-thought-path">
                    applies to: {rule.applies_to.join(", ")}
                  </p>
                  {rule.source_ids.length > 0 ? (
                    <p className="builder-section-thought-path">
                      sources: {rule.source_ids.join(", ")}
                    </p>
                  ) : null}
                  {rule.quotes.map((quote, index) => (
                    <div key={`${quote.source_id}:${index}`} data-testid="builder-global-rule-quote">
                      <p className="builder-section-thought-text">{quote.text}</p>
                      <p className="builder-section-thought-path">{quote.source_id}</p>
                    </div>
                  ))}
                </div>
              </article>
            ))
          : null}
      </section>
    </div>
  );
}
