import { useMemo } from "react";

import type { CaseStageRow } from "../../utils/caseSession";
import {
  categoryChildren,
  wikiEntryReady,
  wikiIndexEntryTarget,
  type WikiIndexCategory,
  type WikiIndexEntry,
} from "../../utils/wikiIndex";
import type { WikiTarget } from "./wikiTabs";
import { FoldAllButtons } from "../FoldAllButtons";
import { FoldTree } from "../kit/FoldTree";
import { useFoldState } from "../../hooks/useFoldState";
import { stageLabel } from "../../utils/wikiStageLabel";

export function wikiIndexCategoryTestId(category: WikiIndexCategory): string {
  return category.type.replace(/[\s_]+/g, "-").toLowerCase();
}

type WikiIndexFoldTreeProps = {
  entries: WikiIndexEntry[];
  categories: WikiIndexCategory[];
  query: string;
  activeChipType: string | null;
  stages?: Record<string, CaseStageRow>;
  onSelectChipType: (chipType: string | null) => void;
  onOpenTarget: (target: WikiTarget) => void;
};

export function WikiIndexFoldTree({
  entries,
  categories,
  query,
  activeChipType,
  stages,
  onSelectChipType,
  onOpenTarget,
}: WikiIndexFoldTreeProps) {
  const visibleCategories = useMemo(
    () =>
      categories.filter(
        (category) => category.count > 0 && (!activeChipType || category.type === activeChipType),
      ),
    [activeChipType, categories],
  );

  const categoryFoldIds = useMemo(
    () => visibleCategories.map((category) => category.type),
    [visibleCategories],
  );

  const { isOpen, toggle, foldAll, unfoldAll } = useFoldState(() => categoryFoldIds);

  const toggleCategoryFold = (categoryType: string, shiftKey: boolean) => {
    toggle(categoryType, {
      recursive: shiftKey,
      descendants: shiftKey ? categoryFoldIds.filter((id) => id !== categoryType) : undefined,
    });
  };

  return (
    <>
      <div className="patient-context-pane-heading">
        <h3>Index</h3>
        <FoldAllButtons
          onFoldAll={foldAll}
          onUnfoldAll={() => unfoldAll(categoryFoldIds)}
          foldTestId="wiki-index-fold-all"
          unfoldTestId="wiki-index-unfold-all"
        />
      </div>
      <div className="patient-context-patient-list" role="tree" data-testid="wiki-index-fold-tree">
        {visibleCategories.map((category) => {
          const expanded = isOpen(category.type);
          const selected = activeChipType === category.type;
          const children = categoryChildren(category, entries, query);
          const testId = wikiIndexCategoryTestId(category);
          return (
            <FoldTree
              key={category.type}
              nodeTestId={`wiki-index-node-${testId}`}
              expanded={expanded}
              onToggleFold={(shiftKey) => toggleCategoryFold(category.type, shiftKey)}
              foldTestId={`wiki-index-fold-${testId}`}
              foldAriaLabel={
                expanded ? `Collapse ${category.label}` : `Expand ${category.label}`
              }
              label={category.label}
              count={category.count}
              countTestId={`wiki-index-count-${testId}`}
              selected={selected}
              onSelect={() => {
                onSelectChipType(selected ? null : category.type);
              }}
              selectTestId={`wiki-index-row-${testId}`}
              selectClassName="patient-context-patient"
            >
              {children.map((entry) => {
                const ready = wikiEntryReady(entry, stages);
                const pendingStage = entry.stage ? stageLabel(entry.stage) : "";
                const signalId = `${entry.type}:${entry.id}`;
                return (
                  <div key={signalId} className="patient-context-row" role="treeitem">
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
            </FoldTree>
          );
        })}
      </div>
    </>
  );
}
