import {
  forwardRef,
  useCallback,
  useEffect,
  useImperativeHandle,
  useRef,
  type ReactNode,
} from "react";
import { createRoot, type Root } from "react-dom/client";

import {
  createWikiDockHost,
  type WikiDockHost,
} from "./wikiDockHost";
import {
  collectDockLeafGroups,
  wikiDockLayoutStructure,
  type WikiDockLayoutSnapshot,
} from "./wikiDockLayout";
import {
  nextTabInDockGroup,
} from "./wikiFocusCycle";
import {
  wikiTabScroll,
  type WikiTabScroll,
  type WikiTabState,
} from "./wikiTabs";

export type WikiDockHandle = {
  groupCount: () => number;
  focusGroup: (index: number) => void;
  switchTabInGroup: (delta: number, tabId?: string) => string | null;
  focusActivePanel: () => void;
  groupIndexForTab: (tabId: string) => number;
};

const INNER_SCROLL_ATTR = "data-wiki-inner-scroll";

type WikiDockProps = {
  state: WikiTabState;
  layout: WikiDockLayoutSnapshot | undefined;
  fallbackLayout?: WikiDockLayoutSnapshot;
  onLayoutChange: (layout: WikiDockLayoutSnapshot) => void;
  onLayoutDrop?: (layout: WikiDockLayoutSnapshot) => void;
  onActivateTab: (tabId: string) => void;
  onCloseTab: (tabId: string) => void;
  onTabScroll?: (tabId: string, scroll: WikiTabScroll) => void;
  layoutEpoch?: number;
  renderTabBody: (tabId: string) => ReactNode;
};

function readInnerScroll(container: HTMLElement): Record<string, number> | undefined {
  const inner: Record<string, number> = {};
  for (const node of container.querySelectorAll<HTMLElement>(`[${INNER_SCROLL_ATTR}]`)) {
    const name = node.getAttribute(INNER_SCROLL_ATTR)?.trim();
    if (!name) {
      continue;
    }
    inner[name] = node.scrollTop;
  }
  return Object.keys(inner).length ? inner : undefined;
}

function applyInnerScroll(container: HTMLElement, inner: Record<string, number> | undefined): void {
  if (!inner) {
    return;
  }
  for (const [name, top] of Object.entries(inner)) {
    const escaped = typeof CSS !== "undefined" && typeof CSS.escape === "function" ? CSS.escape(name) : name.replace(/"/g, '\\"');
    const node = container.querySelector<HTMLElement>(`[${INNER_SCROLL_ATTR}="${escaped}"]`);
    if (node && node.scrollTop !== top) {
      node.scrollTop = top;
    }
  }
}

export const WikiDock = forwardRef<WikiDockHandle, WikiDockProps>(function WikiDock({
  state,
  layout,
  fallbackLayout,
  onLayoutChange,
  onLayoutDrop,
  onActivateTab,
  onCloseTab,
  onTabScroll,
  layoutEpoch = 0,
  renderTabBody,
}, ref) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const hostRef = useRef<WikiDockHost | null>(null);
  const panelRootsRef = useRef(new Map<string, Root>());
  const panelElementsRef = useRef(new Map<string, HTMLElement>());
  const innerScrollDisposersRef = useRef(new Map<string, () => void>());
  const renderTabBodyRef = useRef(renderTabBody);
  renderTabBodyRef.current = renderTabBody;
  const onActivateTabRef = useRef(onActivateTab);
  const onCloseTabRef = useRef(onCloseTab);
  const onLayoutChangeRef = useRef(onLayoutChange);
  const onLayoutDropRef = useRef(onLayoutDrop);
  const onTabScrollRef = useRef(onTabScroll);
  const layoutStructureRef = useRef(wikiDockLayoutStructure(layout));
  const stateRef = useRef(state);
  const layoutRef = useRef(layout);
  const fallbackLayoutRef = useRef(fallbackLayout);
  const skipSyncRef = useRef(false);
  const scrollRafRef = useRef(0);
  const pendingScrollRef = useRef<Map<string, WikiTabScroll>>(new Map());
  stateRef.current = state;
  layoutRef.current = layout;
  fallbackLayoutRef.current = fallbackLayout;
  onActivateTabRef.current = onActivateTab;
  onCloseTabRef.current = onCloseTab;
  onLayoutChangeRef.current = onLayoutChange;
  onLayoutDropRef.current = onLayoutDrop;
  onTabScrollRef.current = onTabScroll;

  const applyTabScroll = useCallback(() => {
    for (const tab of stateRef.current.tabs) {
      const element = panelElementsRef.current.get(tab.id);
      if (!element) {
        continue;
      }
      const scroll = wikiTabScroll(tab);
      if (element.scrollTop !== scroll.top) {
        element.scrollTop = scroll.top;
      }
      if (element.scrollLeft !== scroll.left) {
        element.scrollLeft = scroll.left;
      }
      applyInnerScroll(element, scroll.inner);
    }
  }, []);

  const scheduleApplyTabScroll = useCallback(() => {
    window.requestAnimationFrame(applyTabScroll);
  }, [applyTabScroll]);

  const emitScroll = useCallback((tabId: string, container: HTMLElement) => {
    pendingScrollRef.current.set(tabId, {
      top: container.scrollTop,
      left: container.scrollLeft,
      inner: readInnerScroll(container),
    });
    if (scrollRafRef.current) {
      return;
    }
    scrollRafRef.current = window.requestAnimationFrame(() => {
      scrollRafRef.current = 0;
      const pending = pendingScrollRef.current;
      pendingScrollRef.current = new Map();
      for (const [id, scroll] of pending) {
        onTabScrollRef.current?.(id, scroll);
      }
    });
  }, []);

  const bindInnerScroll = useCallback((tabId: string, container: HTMLElement) => {
    innerScrollDisposersRef.current.get(tabId)?.();
    const nodes = [...container.querySelectorAll<HTMLElement>(`[${INNER_SCROLL_ATTR}]`)];
    const onInner = () => emitScroll(tabId, container);
    for (const node of nodes) {
      node.addEventListener("scroll", onInner);
    }
    innerScrollDisposersRef.current.set(tabId, () => {
      for (const node of nodes) {
        node.removeEventListener("scroll", onInner);
      }
    });
  }, [emitScroll]);

  const focusPanel = useCallback((tabId: string) => {
    const element = panelElementsRef.current.get(tabId);
    if (!element) {
      return;
    }
    element.tabIndex = -1;
    element.focus();
  }, []);

  const groupsFromHost = useCallback((): string[][] => {
    const snapshot = hostRef.current?.captureLayout() ?? layoutRef.current;
    return collectDockLeafGroups(snapshot);
  }, []);

  useImperativeHandle(ref, () => ({
    groupCount() {
      return groupsFromHost().length;
    },
    focusGroup(index: number) {
      const groups = groupsFromHost();
      const views = groups[index];
      if (!views?.length) {
        return;
      }
      const active = stateRef.current.activeTabId;
      const tabId = views.includes(active) ? active : views[0];
      onActivateTabRef.current(tabId);
      hostRef.current?.setActiveTabId(tabId);
      focusPanel(tabId);
    },
    switchTabInGroup(delta: number, tabId?: string) {
      const currentId = tabId || stateRef.current.activeTabId;
      const groups = groupsFromHost();
      const views = groups.find((group) => group.includes(currentId)) ?? groups[0];
      if (!views?.length) {
        return null;
      }
      const next = nextTabInDockGroup(views, currentId, delta);
      onActivateTabRef.current(next);
      hostRef.current?.setActiveTabId(next);
      focusPanel(next);
      return next;
    },
    focusActivePanel() {
      const tabId = stateRef.current.activeTabId;
      if (tabId) {
        focusPanel(tabId);
      }
    },
    groupIndexForTab(tabId: string) {
      return groupsFromHost().findIndex((group) => group.includes(tabId));
    },
  }), [focusPanel, groupsFromHost]);

  const mountPanel = useCallback((tabId: string, container: HTMLElement) => {
    container.replaceChildren();
    container.tabIndex = -1;
    container.dataset.wikiTabId = tabId;
    panelElementsRef.current.set(tabId, container);
    const onScroll = () => {
      emitScroll(tabId, container);
    };
    container.addEventListener("scroll", onScroll);
    const root = createRoot(container);
    panelRootsRef.current.set(tabId, root);
    root.render(renderTabBodyRef.current(tabId));
    bindInnerScroll(tabId, container);
    scheduleApplyTabScroll();
    return () => {
      container.removeEventListener("scroll", onScroll);
      innerScrollDisposersRef.current.get(tabId)?.();
      innerScrollDisposersRef.current.delete(tabId);
      panelElementsRef.current.delete(tabId);
      panelRootsRef.current.delete(tabId);
      queueMicrotask(() => {
        root.unmount();
      });
    };
  }, [bindInnerScroll, emitScroll, scheduleApplyTabScroll]);

  const rerenderPanels = useCallback(() => {
    for (const [tabId, root] of [...panelRootsRef.current.entries()]) {
      if (panelRootsRef.current.get(tabId) !== root) {
        continue;
      }
      try {
        root.render(renderTabBodyRef.current(tabId));
        const element = panelElementsRef.current.get(tabId);
        if (element) {
          bindInnerScroll(tabId, element);
        }
      } catch (error) {
        const message = error instanceof Error ? error.message : "";
        if (message.includes("unmounted root")) {
          panelRootsRef.current.delete(tabId);
          continue;
        }
        throw error;
      }
    }
  }, [bindInnerScroll]);

  useEffect(() => {
    rerenderPanels();
    scheduleApplyTabScroll();
  }, [renderTabBody, rerenderPanels, scheduleApplyTabScroll, state]);

  useEffect(() => {
    const element = containerRef.current;
    if (!element) {
      return undefined;
    }
    const host = createWikiDockHost(element, {
      onActiveTabId: (tabId) => onActivateTabRef.current(tabId),
      onCloseTabId: (tabId) => onCloseTabRef.current(tabId),
      onLayoutSnapshot: (snapshot) => onLayoutChangeRef.current(snapshot),
      onLayoutDrop: (snapshot) => {
        const structure = wikiDockLayoutStructure(snapshot);
        if (structure === layoutStructureRef.current) {
          return;
        }
        layoutStructureRef.current = structure;
        onLayoutDropRef.current?.(snapshot);
      },
      renderPanel: mountPanel,
    });
    hostRef.current = host;
    skipSyncRef.current = true;
    host.restoreLayout(layout, state, fallbackLayout);
    scheduleApplyTabScroll();

    const resize = new ResizeObserver(() => {
      const rect = element.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        host.api.layout(rect.width, rect.height);
      }
    });
    resize.observe(element);

    return () => {
      resize.disconnect();
      if (scrollRafRef.current) {
        window.cancelAnimationFrame(scrollRafRef.current);
        scrollRafRef.current = 0;
      }
      const roots = [...panelRootsRef.current.values()];
      panelRootsRef.current.clear();
      host.dispose();
      hostRef.current = null;
      queueMicrotask(() => {
        for (const root of roots) {
          root.unmount();
        }
      });
    };
    // Mount-only dockview host; tab/layout updates use dedicated effects.
  }, [mountPanel, scheduleApplyTabScroll]);

  useEffect(() => {
    if (!layoutEpoch) {
      return;
    }
    skipSyncRef.current = true;
    hostRef.current?.restoreLayout(layoutRef.current, stateRef.current, fallbackLayoutRef.current);
    layoutStructureRef.current = wikiDockLayoutStructure(layoutRef.current);
    scheduleApplyTabScroll();
  }, [layoutEpoch, scheduleApplyTabScroll]);

  useEffect(() => {
    if (skipSyncRef.current) {
      skipSyncRef.current = false;
      return;
    }
    hostRef.current?.syncTabs(state);
  }, [state]);

  useEffect(() => {
    hostRef.current?.setActiveTabId(state.activeTabId);
  }, [state.activeTabId]);

  return (
    <div
      ref={containerRef}
      className="wiki-dock-host"
      data-testid="wiki-dock"
    />
  );
});
