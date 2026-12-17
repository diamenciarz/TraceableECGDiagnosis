import { useMemo } from "react";

import type { CaseStageRow } from "../../utils/caseSession";
import {
  applyWikiIndexStages,
  categoryChildren,
  wikiEntryReady,
  wikiIndexCategories,
  wikiIndexChipLabel,
  wikiIndexEntryTarget,
  type WikiIndexEntry,
} from "../../utils/wikiIndex";
import type { WikiTarget } from "./wikiTabs";
import { stageLabel } from "../../utils/wikiStageLabel";

type WikiCategoryPageProps = {
  chipType: string;
  entries: WikiIndexEntry[];
  stages?: Record<string, CaseStageRow>;
  onOpenTarget: (target: WikiTarget) => void;
};

export function WikiCategoryPage({
  chipType,
  entries,
  stages,
  onOpenTarget,
}: WikiCategoryPageProps) {
  const indexed = useMemo(() => applyWikiIndexStages(entries, stages), [entries, stages]);
  const category = useMemo(() => {
    const match = wikiIndexCategories(indexed, "").find((item) => item.type === chipType);
    return match ?? { type: chipType, label: wikiIndexChipLabel(chipType), count: 0 };
  }, [chipType, indexed]);
  const children = useMemo(
    () => categoryChildren(category, indexed, ""),
    [category, indexed],
  );

  return (
    <div className="wiki-category-page" data-testid={`wiki-category-page-${chipType}`}>
      <div className="patient-context-pane-heading">
        <h3>{category.label}</h3>
      </div>
      <div className="patient-context-patient-list" role="tree" data-testid="wiki-category-entry-list">
        {children.map((entry) => {
          const ready = wikiEntryReady(entry, stages);
          const pendingStage = entry.stage ? stageLabel(entry.stage) : "";
          return (
            <div key={`${entry.type}:${entry.id}`} className="patient-context-row" role="treeitem">
              {ready ? (
                <button
                  type="button"
                  className="patient-context-signal"
                  data-testid={`wiki-index-entry-${entry.type}-${entry.id}`}
                  onClick={() => onOpenTarget(wikiIndexEntryTarget(entry))}
                >
                  {entry.title}
                </button>
              ) : (
                <button
                  type="button"
                  className="patient-context-signal is-disabled"
                  disabled
                  data-testid={`wiki-index-entry-${entry.type}-${entry.id}`}
                >
                  {entry.title}
                  {pendingStage ? <em> · {pendingStage}</em> : null}
                </button>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
