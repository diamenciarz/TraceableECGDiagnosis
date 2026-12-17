import {
  WIKI_INDEX_PANELS_CHIP_TYPE,
  wikiIndexChipLabel,
} from "../../utils/wikiIndex";
import type { WikiTab } from "./wikiTabs";
import {
  WIKI_CATEGORY_PAGE_TYPE,
  isWikiCategoryTarget,
  isWikiPanelKind,
  wikiCategoryTarget,
  wikiPanelRootTarget,
  wikiTabLabel,
  wikiTargetLabel,
  type WikiTarget,
} from "./wikiTabs";

export type WikiBreadcrumbSegment = {
  label: string;
  target?: WikiTarget;
};

export function wikiTargetChipType(target: WikiTarget): string {
  if (isWikiCategoryTarget(target)) {
    return target.id.trim();
  }
  if (isWikiPanelKind(target.type)) {
    const root = wikiPanelRootTarget(target.type);
    if (target.id === root.id) {
      return WIKI_INDEX_PANELS_CHIP_TYPE;
    }
  }
  return target.type;
}

export function wikiHeaderBreadcrumb(tab: WikiTab): WikiBreadcrumbSegment[] {
  if (tab.kind === "category") {
    const current = tab.history[tab.cursor];
    if (current && isWikiCategoryTarget(current)) {
      return [{ label: wikiTargetLabel(current) }];
    }
    const chipType = wikiTargetChipType(current ?? { type: WIKI_CATEGORY_PAGE_TYPE, id: tab.id.split(":")[1] ?? "" });
    return [{ label: wikiIndexChipLabel(chipType) }];
  }
  if (isWikiPanelKind(tab.kind)) {
    return [{ label: wikiTabLabel(tab) }];
  }
  const current = tab.history[tab.cursor];
  if (!current) {
    return [];
  }
  const chipType = wikiTargetChipType(current);
  const categoryLabel = wikiIndexChipLabel(chipType);
  return [
    { label: categoryLabel, target: wikiCategoryTarget(chipType, categoryLabel) },
    { label: wikiTargetLabel(current) },
  ];
}
