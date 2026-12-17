import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";

import { FloatingWindow } from "../FloatingWindow";
import type { IconName } from "../kit/Icon";
import { WikiBreadcrumb } from "../wiki/WikiBreadcrumb";
import type { WikiBreadcrumbSegment } from "../wiki/wikiHeaderBreadcrumb";
import { Taskbar, type TaskbarEntry } from "./Taskbar";

export type OpenWindowOptions = {
  id: string;
  title: string;
  breadcrumbSegments?: WikiBreadcrumbSegment[];
  icon?: IconName;
  render: () => ReactNode;
};

export type DetachWidgetOptions = {
  widgetId: string;
  title: string;
};

type ManagedWindow = {
  id: string;
  title: string;
  breadcrumbSegments: WikiBreadcrumbSegment[];
  icon?: IconName;
  render: () => ReactNode;
  minimized: boolean;
  zOrder: number;
};

type WindowManagerContextValue = {
  openWindow: (options: OpenWindowOptions) => void;
  closeWindow: (id: string) => void;
  minimizeWindow: (id: string) => void;
  restoreWindow: (id: string) => void;
  focusWindow: (id: string) => void;
  detachWidget: (options: DetachWidgetOptions) => void;
  registerWidgetRenderer: (widgetId: string, render: () => ReactNode) => void;
};

const WindowManagerContext = createContext<WindowManagerContextValue | null>(null);

type WindowManagerProviderProps = {
  breadcrumbSegments: WikiBreadcrumbSegment[];
  topInset?: number;
  onHasTaskbarChange?: (hasTaskbar: boolean) => void;
  children: ReactNode;
};

export function WindowManagerProvider({
  breadcrumbSegments,
  topInset = 0,
  onHasTaskbarChange,
  children,
}: WindowManagerProviderProps) {
  const [windows, setWindows] = useState<ManagedWindow[]>([]);
  const zCounterRef = useRef(1);
  const widgetRenderersRef = useRef<Map<string, () => ReactNode>>(new Map());

  const bumpZ = useCallback((id: string) => {
    zCounterRef.current += 1;
    const next = zCounterRef.current;
    setWindows((current) =>
      current.map((window) => (window.id === id ? { ...window, zOrder: next } : window)),
    );
  }, []);

  const openWindow = useCallback(
    (options: OpenWindowOptions) => {
      zCounterRef.current += 1;
      const zOrder = zCounterRef.current;
      setWindows((current) => {
        const existing = current.find((window) => window.id === options.id);
        if (existing) {
          return current.map((window) =>
            window.id === options.id
              ? {
                  ...window,
                  title: options.title,
                  breadcrumbSegments: options.breadcrumbSegments ?? breadcrumbSegments,
                  icon: options.icon,
                  render: options.render,
                  minimized: false,
                  zOrder,
                }
              : window,
          );
        }
        return [
          ...current,
          {
            id: options.id,
            title: options.title,
            breadcrumbSegments: options.breadcrumbSegments ?? breadcrumbSegments,
            icon: options.icon,
            render: options.render,
            minimized: false,
            zOrder,
          },
        ];
      });
    },
    [breadcrumbSegments],
  );

  const closeWindow = useCallback((id: string) => {
    setWindows((current) => current.filter((window) => window.id !== id));
  }, []);

  const minimizeWindow = useCallback((id: string) => {
    setWindows((current) =>
      current.map((window) => (window.id === id ? { ...window, minimized: true } : window)),
    );
  }, []);

  const restoreWindow = useCallback((id: string) => {
    zCounterRef.current += 1;
    const zOrder = zCounterRef.current;
    setWindows((current) =>
      current.map((window) =>
        window.id === id ? { ...window, minimized: false, zOrder } : window,
      ),
    );
  }, []);

  const focusWindow = useCallback(
    (id: string) => {
      bumpZ(id);
    },
    [bumpZ],
  );

  const registerWidgetRenderer = useCallback((widgetId: string, render: () => ReactNode) => {
    widgetRenderersRef.current.set(widgetId, render);
  }, []);

  const detachWidget = useCallback(
    ({ widgetId, title }: DetachWidgetOptions) => {
      const windowId = `widget:${widgetId}`;
      openWindow({
        id: windowId,
        title,
        icon: "detach",
        render: () => widgetRenderersRef.current.get(widgetId)?.() ?? null,
      });
    },
    [openWindow],
  );

  const value = useMemo<WindowManagerContextValue>(
    () => ({
      openWindow,
      closeWindow,
      minimizeWindow,
      restoreWindow,
      focusWindow,
      detachWidget,
      registerWidgetRenderer,
    }),
    [
      closeWindow,
      detachWidget,
      focusWindow,
      minimizeWindow,
      openWindow,
      registerWidgetRenderer,
      restoreWindow,
    ],
  );

  const taskbarEntries: TaskbarEntry[] = windows
    .filter((window) => window.minimized)
    .map((window) => ({ id: window.id, title: window.title, icon: window.icon }));

  useEffect(() => {
    onHasTaskbarChange?.(taskbarEntries.length > 0);
  }, [onHasTaskbarChange, taskbarEntries.length]);

  return (
    <WindowManagerContext.Provider value={value}>
      {children}
      {windows.map((window) =>
        window.minimized ? null : (
          <FloatingWindow
            key={window.id}
            open
            title={window.title}
            headerLeading={(
              <WikiBreadcrumb segments={window.breadcrumbSegments} testIdPrefix="floating-window" />
            )}
            topInset={topInset}
            maximizedLeftInset={0}
            maximizedRightInset={0}
            maximizeMode="fullScreen"
            minimizeBehavior="taskbar"
            windowsChrome
            zIndex={60 + window.zOrder}
            testId={`managed-window-${window.id}`}
            onClose={() => closeWindow(window.id)}
            onMinimizedChange={(minimized) => {
              if (minimized) {
                minimizeWindow(window.id);
              }
            }}
            onFocusRequest={() => focusWindow(window.id)}
          >
            {window.render()}
          </FloatingWindow>
        ),
      )}
      <Taskbar entries={taskbarEntries} onRestore={restoreWindow} />
    </WindowManagerContext.Provider>
  );
}

export function useWindowManager(): WindowManagerContextValue {
  const value = useContext(WindowManagerContext);
  if (!value) {
    throw new Error("useWindowManager must be used within WindowManagerProvider");
  }
  return value;
}

export function useWindowManagerOptional(): WindowManagerContextValue | null {
  return useContext(WindowManagerContext);
}
