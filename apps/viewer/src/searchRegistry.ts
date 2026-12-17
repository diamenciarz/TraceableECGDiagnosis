import { wikiShellModalOpen } from "./components/wiki/WikiSearch";

export type TabSearchBox = {
  focus: () => void;
};

const boxes = new Map<string, TabSearchBox>();

export const searchRegistry = {
  register(tabId: string, box: TabSearchBox): () => void {
    const id = tabId.trim();
    if (!id) {
      return () => undefined;
    }
    boxes.set(id, box);
    return () => {
      if (boxes.get(id) === box) {
        boxes.delete(id);
      }
    };
  },
  get(tabId: string | null | undefined): TabSearchBox | undefined {
    if (!tabId) {
      return undefined;
    }
    return boxes.get(tabId);
  },
  clear(): void {
    boxes.clear();
  },
};

export function isFindShortcut(event: KeyboardEvent): boolean {
  return (event.ctrlKey || event.metaKey) && !event.shiftKey && event.key.toLowerCase() === "f";
}

/**
 * Focus the search box registered for `focusedTabId`.
 * Calls preventDefault only when that tab registered a box.
 */
export function handleTabFindShortcut(event: KeyboardEvent, focusedTabId: string | null | undefined): boolean {
  if (!isFindShortcut(event)) {
    return false;
  }
  if (wikiShellModalOpen()) {
    return false;
  }
  const box = searchRegistry.get(focusedTabId);
  if (!box) {
    return false;
  }
  event.preventDefault();
  box.focus();
  return true;
}
