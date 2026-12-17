import {
  forwardRef,
  useCallback,
  useImperativeHandle,
  useMemo,
  useRef,
  useState,
} from "react";

import { SearchCombobox, type SearchComboboxOption } from "../kit/SearchCombobox";
import type { CaseStageRow } from "../../utils/caseSession";
import { stageLabel } from "../../utils/wikiStageLabel";
import type { WikiTarget } from "./wikiTabs";
import { wikiTargetLabel } from "./wikiTabs";
import {
  applyWikiIndexStages,
  wikiEntryReady,
  wikiIndexEntryCategory,
  wikiIndexEntryTarget,
  wikiIndexOpenIndexTarget,
  wikiIndexVisibleEntries,
  type WikiIndexEntry,
} from "../../utils/wikiIndex";

export type WikiSearchHandle = {
  focus: () => void;
};

type WikiSearchProps = {
  entries: WikiIndexEntry[];
  stages?: Record<string, CaseStageRow>;
  recentlyClosed?: WikiTarget[];
  onOpenTarget: (target: WikiTarget) => void;
  onRequestContentFocus?: () => void;
};

export function wikiShellModalOpen(): boolean {
  return document.querySelector('[aria-modal="true"]') != null;
}

export function handleWikiSearchFindShortcut(event: KeyboardEvent, focusSearch: () => void): void {
  if (!(event.ctrlKey || event.metaKey) || event.shiftKey || event.key.toLowerCase() !== "f") {
    return;
  }
  if (wikiShellModalOpen()) {
    return;
  }
  event.preventDefault();
  focusSearch();
}

export const WikiSearch = forwardRef<WikiSearchHandle, WikiSearchProps>(function WikiSearch(
  { entries, stages, recentlyClosed = [], onOpenTarget, onRequestContentFocus },
  ref,
) {
  const [query, setQuery] = useState("");
  const inputRef = useRef<HTMLInputElement | null>(null);

  const indexed = useMemo(() => applyWikiIndexStages(entries, stages), [entries, stages]);
  const visible = useMemo(
    () => wikiIndexVisibleEntries(indexed, query, null),
    [indexed, query],
  );
  const trimmedQuery = query.trim();
  const statusText = trimmedQuery
    ? `${visible.length} match${visible.length === 1 ? "" : "es"}`
    : `${indexed.length} pages`;

  const openFromDropdown = useCallback(
    (target: WikiTarget) => {
      onOpenTarget(target);
      inputRef.current?.blur();
      onRequestContentFocus?.();
    },
    [onOpenTarget, onRequestContentFocus],
  );

  useImperativeHandle(ref, () => ({
    focus() {
      inputRef.current?.focus();
    },
  }), []);

  const options = useMemo<SearchComboboxOption[]>(() => {
    if (!trimmedQuery) {
      const recent: SearchComboboxOption[] = recentlyClosed.map((target) => ({
        id: `recent:${target.type}:${target.id}:${target.label ?? ""}`,
        testId: `wiki-search-recent-${target.type}-${target.id}`,
        title: `Reopen ${wikiTargetLabel(target)}`,
        ariaLabel: `Reopen ${wikiTargetLabel(target)}`,
        className: "wiki-search-result",
        content: (
          <>
            <span className="wiki-search-result-title">{wikiTargetLabel(target)}</span>
            <span className="wiki-search-result-meta">Recently closed</span>
          </>
        ),
        onActivate: () => openFromDropdown(target),
      }));
      recent.push({
        id: "open-index",
        testId: "wiki-search-open-index",
        title: "Open the wiki index panel",
        ariaLabel: "Open wiki index",
        className: "wiki-search-result",
        content: <span className="wiki-search-result-title">Open index</span>,
        onActivate: () => openFromDropdown(wikiIndexOpenIndexTarget()),
      });
      return recent;
    }
    return visible.map((entry) => {
      const ready = wikiEntryReady(entry, stages);
      const pendingStage = entry.stage ? stageLabel(entry.stage) : "";
      const openLabel = ready
        ? `Open ${entry.title}`
        : `${entry.title} (waiting for ${pendingStage || "pipeline stage"})`;
      return {
        id: `${entry.type}:${entry.id}`,
        disabled: !ready,
        testId: `wiki-search-result-${entry.type}-${entry.id}`,
        title: openLabel,
        ariaLabel: openLabel,
        className: `wiki-search-result${ready ? "" : " is-pending"}`,
        content: (
          <>
            <span className="wiki-search-result-title">{entry.title}</span>
            <span className="wiki-search-result-meta">
              {wikiIndexEntryCategory(entry)}
              {!ready && pendingStage ? ` · ${pendingStage}` : ""}
            </span>
          </>
        ),
        onActivate: () => {
          if (!ready) {
            return;
          }
          openFromDropdown(wikiIndexEntryTarget(entry));
        },
      };
    });
  }, [openFromDropdown, recentlyClosed, stages, trimmedQuery, visible]);

  return (
    <SearchCombobox
      ref={inputRef}
      className="wiki-search"
      testId="wiki-search"
      value={query}
      onChange={setQuery}
      onClear={() => setQuery("")}
      placeholder="Search wiki titles and aliases…"
      inputLabel="Search wiki pages"
      inputTitle="Search wiki page titles and aliases"
      inputTestId="wiki-search-input"
      status={statusText}
      statusTestId="wiki-search-status"
      mode="jump"
      resultsDisplay="popup"
      options={options}
      listLabel="Wiki search results"
      listTestId="wiki-search-dropdown"
      listClassName="wiki-search-dropdown"
      onRequestContentFocus={onRequestContentFocus}
    />
  );
});
