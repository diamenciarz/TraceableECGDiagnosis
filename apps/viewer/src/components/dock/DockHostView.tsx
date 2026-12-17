import {
  useCallback,
  useEffect,
  useRef,
  type ReactNode,
} from "react";
import { createRoot, type Root } from "react-dom/client";

import {
  createDockHost,
  type DockHost,
  type DockHostCallbacks,
  type DockHostOptions,
  type DockLayoutSnapshot,
  type DockTabState,
} from "./dockHost";

type DockHostViewProps = {
  state: DockTabState;
  options: DockHostOptions;
  className: string;
  testId: string;
  onActivateTab: (tabId: string) => void;
  onCloseTab?: (tabId: string) => void;
  onLayoutChange?: (layout: DockLayoutSnapshot) => void;
  renderTabBody: (tabId: string) => ReactNode;
};

export function DockHostView({
  state,
  options,
  className,
  testId,
  onActivateTab,
  onCloseTab,
  onLayoutChange,
  renderTabBody,
}: DockHostViewProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const hostRef = useRef<DockHost | null>(null);
  const panelRootsRef = useRef(new Map<string, Root>());
  const renderTabBodyRef = useRef(renderTabBody);
  renderTabBodyRef.current = renderTabBody;
  const onActivateTabRef = useRef(onActivateTab);
  onActivateTabRef.current = onActivateTab;
  const onCloseTabRef = useRef(onCloseTab);
  onCloseTabRef.current = onCloseTab;
  const onLayoutChangeRef = useRef(onLayoutChange);
  onLayoutChangeRef.current = onLayoutChange;
  const stateRef = useRef(state);
  stateRef.current = state;
  const skipSyncRef = useRef(false);

  const mountPanel = useCallback((tabId: string, container: HTMLElement) => {
    container.replaceChildren();
    container.tabIndex = -1;
    const root = createRoot(container);
    panelRootsRef.current.set(tabId, root);
    root.render(renderTabBodyRef.current(tabId));
    return () => {
      panelRootsRef.current.delete(tabId);
      queueMicrotask(() => {
        root.unmount();
      });
    };
  }, []);

  const rerenderPanels = useCallback(() => {
    for (const [tabId, root] of [...panelRootsRef.current.entries()]) {
      if (panelRootsRef.current.get(tabId) !== root) {
        continue;
      }
      try {
        root.render(renderTabBodyRef.current(tabId));
      } catch (error) {
        const message = error instanceof Error ? error.message : "";
        if (message.includes("unmounted root")) {
          panelRootsRef.current.delete(tabId);
          continue;
        }
        throw error;
      }
    }
  }, []);

  useEffect(() => {
    rerenderPanels();
  }, [renderTabBody, rerenderPanels, state]);

  useEffect(() => {
    const element = containerRef.current;
    if (!element) {
      return undefined;
    }
    const callbacks: DockHostCallbacks = {
      onActiveTabId: (tabId) => onActivateTabRef.current(tabId),
      onCloseTabId: (tabId) => onCloseTabRef.current?.(tabId),
      onLayoutSnapshot: (snapshot) => onLayoutChangeRef.current?.(snapshot),
      renderPanel: mountPanel,
    };
    const host = createDockHost(element, callbacks, options);
    hostRef.current = host;
    skipSyncRef.current = true;
    host.restoreLayout(undefined, stateRef.current);
    const resize = new ResizeObserver(() => {
      const rect = element.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        host.api.layout(rect.width, rect.height);
      }
    });
    resize.observe(element);
    return () => {
      resize.disconnect();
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
  }, [mountPanel, options]);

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

  return <div ref={containerRef} className={className} data-testid={testId} />;
}
