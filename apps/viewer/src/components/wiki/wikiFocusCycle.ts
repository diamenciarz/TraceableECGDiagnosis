import { collectDockLeafGroups, type WikiDockLayoutSnapshot } from "./wikiDockLayout";

export const WIKI_HEADER_SEARCH_LANDMARK = 0;

export function wikiLandmarkCount(groupCount: number): number {
  return 1 + Math.max(0, groupCount);
}

export function cycleWikiLandmarkIndex(current: number, count: number, delta: number): number {
  if (count <= 0) {
    return 0;
  }
  return ((current % count) + count + (delta % count) + count) % count;
}

export function nextTabInDockGroup(
  views: readonly string[],
  activeId: string,
  delta: number,
): string {
  if (views.length === 0) {
    return activeId;
  }
  const index = views.indexOf(activeId);
  const from = index < 0 ? 0 : index;
  const next = (from + delta + views.length) % views.length;
  return views[next] ?? activeId;
}

export function dockGroupAt(
  layout: WikiDockLayoutSnapshot | undefined,
  index: number,
): string[] | undefined {
  const groups = collectDockLeafGroups(layout);
  return groups[index];
}

export function dockGroupContaining(
  layout: WikiDockLayoutSnapshot | undefined,
  tabId: string,
): string[] | undefined {
  return collectDockLeafGroups(layout).find((views) => views.includes(tabId));
}

export function isHeaderSearchLandmark(index: number): boolean {
  return index === WIKI_HEADER_SEARCH_LANDMARK;
}

export function dockGroupLandmarkIndex(groupIndex: number): number {
  return WIKI_HEADER_SEARCH_LANDMARK + 1 + groupIndex;
}
