import { useEffect, useMemo, useRef, useState } from "react";

import { SearchCombobox } from "../kit/SearchCombobox";
import { searchRegistry } from "../../searchRegistry";
import type { CaseStageRow } from "../../utils/caseSession";
import type { WikiTarget } from "./wikiTabs";
import {
  applyWikiIndexStages,
  wikiIndexQuery,
  type WikiIndexEntry,
} from "../../utils/wikiIndex";
import { WikiIndexFoldTree } from "./WikiIndexFoldTree";

type WikiIndexPageProps = {
  entries: WikiIndexEntry[];
  stages?: Record<string, CaseStageRow>;
  onOpenTarget: (target: WikiTarget) => void;
  searchTabId?: string;
};

export function WikiIndexPage({
  entries,
  stages,
  onOpenTarget,
  searchTabId = "index",
}: WikiIndexPageProps) {
  const [query, setQuery] = useState("");
  const [activeChipType, setActiveChipType] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);

  const indexed = useMemo(() => applyWikiIndexStages(entries, stages), [entries, stages]);
  const { categories, matchCount } = useMemo(
    () => wikiIndexQuery(indexed, query, activeChipType),
    [activeChipType, indexed, query],
  );

  const visibleEntryCount = useMemo(() => {
    if (activeChipType) {
      const active = categories.find((category) => category.type === activeChipType);
      return active?.count ?? 0;
    }
    if (query.trim()) {
      return matchCount;
    }
    return indexed.length;
  }, [activeChipType, categories, indexed.length, matchCount, query]);

  useEffect(() => {
    if (!searchTabId) {
      return undefined;
    }
    return searchRegistry.register(searchTabId, {
      focus() {
        inputRef.current?.focus();
      },
    });
  }, [searchTabId]);

  return (
    <div className="wiki-index-page" data-testid="wiki-index-page">
      <SearchCombobox
        ref={inputRef}
        className="wiki-index-filter-combobox"
        value={query}
        onChange={setQuery}
        placeholder="Filter index…"
        inputLabel="Filter wiki index"
        inputTestId="wiki-index-filter"
        status={
          query.trim() || activeChipType
            ? `${visibleEntryCount} matches`
            : `${indexed.length} pages`
        }
        statusTestId="wiki-index-status"
        mode="filter"
        resultsDisplay="inline"
        options={[]}
        listLabel="Wiki index filter"
        autoOpenOnFocus={false}
        escapeEnabled={false}
        showClear={false}
      >
        <WikiIndexFoldTree
          entries={indexed}
          categories={categories}
          query={query}
          activeChipType={activeChipType}
          stages={stages}
          onSelectChipType={setActiveChipType}
          onOpenTarget={onOpenTarget}
        />
      </SearchCombobox>
    </div>
  );
}
