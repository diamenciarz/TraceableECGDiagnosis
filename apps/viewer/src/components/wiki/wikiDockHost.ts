import {
  createDockHost,
  type DockHost,
  type DockHostCallbacks,
  type DockLayoutSnapshot,
  type DockTabState,
} from "../dock/dockHost";
import {
  WIKI_DOCK_PANEL_COMPONENT,
  WIKI_DOCK_TAB_COMPONENT,
  sanitizeWikiDockLayout,
  wikiDockPanelClosable,
  type WikiDockLayoutSnapshot,
} from "./wikiDockLayout";
import { wikiTabLabel, type WikiTabState } from "./wikiTabs";

export type WikiDockHostCallbacks = {
  onActiveTabId: (tabId: string) => void;
  onCloseTabId: (tabId: string) => void;
  onLayoutSnapshot: (snapshot: WikiDockLayoutSnapshot) => void;
  onLayoutDrop?: (snapshot: WikiDockLayoutSnapshot) => void;
  onWillDrag?: () => void;
  renderPanel: (tabId: string, container: HTMLElement) => () => void;
};

export type WikiDockHost = {
  api: DockHost["api"];
  dispose: () => void;
  syncTabs: (state: WikiTabState) => void;
  setActiveTabId: (tabId: string) => void;
  restoreLayout: (
    layout: WikiDockLayoutSnapshot | undefined,
    state: WikiTabState,
    fallback?: WikiDockLayoutSnapshot,
  ) => void;
  captureLayout: () => WikiDockLayoutSnapshot;
};

function toDockState(state: WikiTabState): DockTabState {
  return {
    tabs: state.tabs.map((tab) => ({ id: tab.id, title: wikiTabLabel(tab) })),
    activeTabId: state.activeTabId,
  };
}

function toWikiCallbacks(callbacks: WikiDockHostCallbacks): DockHostCallbacks {
  return {
    onActiveTabId: callbacks.onActiveTabId,
    onCloseTabId: callbacks.onCloseTabId,
    onLayoutSnapshot: (snapshot) => {
      callbacks.onLayoutSnapshot(snapshot as WikiDockLayoutSnapshot);
    },
    onLayoutDrop: callbacks.onLayoutDrop
      ? (snapshot) => callbacks.onLayoutDrop?.(snapshot as WikiDockLayoutSnapshot)
      : undefined,
    onWillDrag: callbacks.onWillDrag,
    renderPanel: callbacks.renderPanel,
  };
}

export function createWikiDockHost(
  container: HTMLElement,
  callbacks: WikiDockHostCallbacks,
): WikiDockHost {
  const host = createDockHost(container, toWikiCallbacks(callbacks), {
    className: "wiki-dockview",
    panelRootClassName: "wiki-dock-panel-root",
    panelShellClassName: "wiki-dock-panel-shell",
    tabChipClassName: "wiki-tab-chip wiki-dock-tab-chip",
    tabLabelClassName: "wiki-tab-chip-label",
    tabCloseClassName: "wiki-tab-chip-close",
    panelComponent: WIKI_DOCK_PANEL_COMPONENT,
    tabComponent: WIKI_DOCK_TAB_COMPONENT,
    tabTestIdPrefix: "wiki-tab-",
    panelIdDatasetKey: "wikiTabId",
    isClosable: wikiDockPanelClosable,
    sanitizeLayout: (layout: DockLayoutSnapshot) => (
      sanitizeWikiDockLayout(layout as WikiDockLayoutSnapshot)
    ),
    restoreFailedMessage: "Wiki dock restore failed; using default layout",
  });

  return {
    api: host.api,
    dispose: host.dispose,
    syncTabs: (state) => host.syncTabs(toDockState(state)),
    setActiveTabId: host.setActiveTabId,
    restoreLayout: (layout, state, fallback) => {
      host.restoreLayout(layout, toDockState(state), fallback);
    },
    captureLayout: () => host.captureLayout() as WikiDockLayoutSnapshot,
  };
}
