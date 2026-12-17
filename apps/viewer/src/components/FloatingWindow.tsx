import {
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type MouseEvent as ReactMouseEvent,
  type ReactNode,
} from "react";

import { useEscapeToClose } from "../hooks/useEscapeToClose";
import { Icon } from "./kit/Icon";
import {
  clamp,
  computeFullScreenMaximizedRect,
  computeInitialRect,
  computeLeftPaneMaximizedRect,
  computeMaximizedRect,
  type WindowRect,
} from "../utils/windowGeometry";

export type FloatingMaximizeMode = "center" | "leftPane" | "fullScreen";
export type FloatingMinimizeBehavior = "shrink" | "taskbar";

type FloatingWindowProps = {
  open: boolean;
  title: string;
  subtitle?: string;
  headerLeading?: ReactNode;
  headerExtra?: ReactNode;
  isHeaderDragTarget?: (target: EventTarget | null) => boolean;
  topInset: number;
  maximizedLeftInset: number;
  maximizedRightInset: number;
  leftPaneWidth?: number;
  maximizeMode?: FloatingMaximizeMode;
  minimizeBehavior?: FloatingMinimizeBehavior;
  windowsChrome?: boolean;
  zIndex?: number;
  maximizeRequestToken?: number;
  expandRequestToken?: number;
  openMaximized?: boolean;
  headerRef?: { current: HTMLDivElement | null };
  embedded?: boolean;
  minWidth?: number;
  minHeight?: number;
  minimizedWidth?: number;
  minimizedHeight?: number;
  testId?: string;
  className?: string;
  onClose: () => void;
  onMinimizedChange?: (minimized: boolean) => void;
  onFocusRequest?: () => void;
  children: ReactNode;
};

const DEFAULT_MIN_WIDTH = 420;
const DEFAULT_MIN_HEIGHT = 320;
const DEFAULT_MINIMIZED_WIDTH = 380;
const DEFAULT_MINIMIZED_HEIGHT = 60;

export function FloatingWindow({
  open,
  title,
  subtitle,
  headerLeading,
  headerExtra,
  isHeaderDragTarget,
  topInset,
  maximizedLeftInset,
  maximizedRightInset,
  leftPaneWidth = 0,
  maximizeMode = "center",
  minimizeBehavior = "shrink",
  windowsChrome = false,
  zIndex,
  maximizeRequestToken = 0,
  expandRequestToken = 0,
  openMaximized = false,
  headerRef,
  embedded = false,
  minWidth = DEFAULT_MIN_WIDTH,
  minHeight = DEFAULT_MIN_HEIGHT,
  minimizedWidth = DEFAULT_MINIMIZED_WIDTH,
  minimizedHeight = DEFAULT_MINIMIZED_HEIGHT,
  testId,
  className,
  onClose,
  onMinimizedChange,
  onFocusRequest,
  children,
}: FloatingWindowProps) {
  useEscapeToClose(open && !embedded, onClose);
  const startsMaximized = Boolean(open && openMaximized && !embedded);
  const [windowRect, setWindowRect] = useState<WindowRect>(() => {
    if (startsMaximized && maximizeMode === "leftPane") {
      return computeLeftPaneMaximizedRect(topInset, leftPaneWidth);
    }
    if (startsMaximized) {
      return computeMaximizedRect(topInset, maximizedLeftInset, maximizedRightInset);
    }
    return computeInitialRect(topInset, maximizedLeftInset, maximizedRightInset, minWidth, minHeight);
  });
  const [isMinimized, setIsMinimized] = useState(false);
  const [isMaximized, setIsMaximized] = useState(startsMaximized);
  const dragStateRef = useRef<{ startX: number; startY: number; originX: number; originY: number } | null>(null);
  const resizeStateRef = useRef<{
    startX: number;
    startY: number;
    originWidth: number;
    originHeight: number;
  } | null>(null);
  const previousRectRef = useRef<WindowRect | null>(null);
  const lastMaximizeTokenRef = useRef(maximizeRequestToken);
  const lastExpandTokenRef = useRef(expandRequestToken);
  const wasOpenRef = useRef(false);

  function maximizedRect(): WindowRect {
    if (maximizeMode === "fullScreen") {
      return computeFullScreenMaximizedRect(topInset);
    }
    if (maximizeMode === "leftPane") {
      return computeLeftPaneMaximizedRect(topInset, leftPaneWidth);
    }
    return computeMaximizedRect(topInset, maximizedLeftInset, maximizedRightInset);
  }

  useLayoutEffect(() => {
    if (!open || !isMaximized || embedded) {
      return;
    }
    setWindowRect(maximizedRect());
  }, [open, isMaximized, topInset, maximizedLeftInset, maximizedRightInset, leftPaneWidth, maximizeMode, embedded]);

  useLayoutEffect(() => {
    if (!open || embedded) {
      wasOpenRef.current = open;
      return;
    }
    const opened = !wasOpenRef.current && open;
    wasOpenRef.current = open;
    const tokenChanged = lastMaximizeTokenRef.current !== maximizeRequestToken;
    lastMaximizeTokenRef.current = maximizeRequestToken;
    if (!tokenChanged && !(openMaximized && opened)) {
      return;
    }
    const nextRect = maximizedRect();
    setIsMinimized(false);
    onMinimizedChange?.(false);
    setIsMaximized(true);
    setWindowRect(nextRect);
    previousRectRef.current = nextRect;
  }, [open, maximizeRequestToken, embedded, openMaximized]);

  useEffect(() => {
    if (!open || embedded || lastExpandTokenRef.current === expandRequestToken) {
      lastExpandTokenRef.current = expandRequestToken;
      return;
    }
    lastExpandTokenRef.current = expandRequestToken;
    if (isMinimized && previousRectRef.current) {
      setWindowRect(previousRectRef.current);
    }
    setIsMinimized(false);
    onMinimizedChange?.(false);
  }, [expandRequestToken, embedded, open]);

  useEffect(() => {
    if (!open || embedded) {
      return;
    }

    function handleMouseMove(event: MouseEvent) {
      if (dragStateRef.current) {
        const nextX = dragStateRef.current.originX + (event.clientX - dragStateRef.current.startX);
        const nextY = dragStateRef.current.originY + (event.clientY - dragStateRef.current.startY);
        setWindowRect((previous) => ({
          ...previous,
          x: nextX,
          y: Math.max(topInset, nextY),
        }));
      }
      if (resizeStateRef.current && !isMinimized) {
        const maxWidth = Math.max(minWidth, window.innerWidth);
        const maxHeight = Math.max(minHeight, window.innerHeight - topInset);
        const nextWidth = resizeStateRef.current.originWidth + (event.clientX - resizeStateRef.current.startX);
        const nextHeight = resizeStateRef.current.originHeight + (event.clientY - resizeStateRef.current.startY);
        setWindowRect((previous) => ({
          ...previous,
          width: clamp(nextWidth, minWidth, maxWidth),
          height: clamp(nextHeight, minHeight, maxHeight),
        }));
      }
    }

    function handleMouseUp() {
      dragStateRef.current = null;
      resizeStateRef.current = null;
    }

    window.addEventListener("mousemove", handleMouseMove);
    window.addEventListener("mouseup", handleMouseUp);
    return () => {
      window.removeEventListener("mousemove", handleMouseMove);
      window.removeEventListener("mouseup", handleMouseUp);
    };
  }, [embedded, isMinimized, minHeight, minWidth, open, topInset]);

  if (!open) {
    return null;
  }

  function onHeaderMouseDown(event: ReactMouseEvent<HTMLDivElement>) {
    if (embedded || event.button !== 0) {
      return;
    }
    if (isHeaderDragTarget && !isHeaderDragTarget(event.target)) {
      return;
    }
    event.preventDefault();
    if (isMaximized) {
      const safeWidth = Math.max(1, windowRect.width);
      const cursorRatioX = clamp((event.clientX - windowRect.x) / safeWidth, 0, 1);
      const nextX = event.clientX - windowRect.width * cursorRatioX;
      const nextY = Math.max(topInset, event.clientY - 18);
      const nextRect = { ...windowRect, x: nextX, y: nextY };
      setIsMaximized(false);
      setWindowRect(nextRect);
      previousRectRef.current = nextRect;
      dragStateRef.current = {
        startX: event.clientX,
        startY: event.clientY,
        originX: nextRect.x,
        originY: nextRect.y,
      };
      return;
    }
    dragStateRef.current = {
      startX: event.clientX,
      startY: event.clientY,
      originX: windowRect.x,
      originY: windowRect.y,
    };
  }

  function handleMinimizeToggle() {
    if (minimizeBehavior === "taskbar") {
      onMinimizedChange?.(true);
      return;
    }
    if (isMinimized) {
      if (previousRectRef.current) {
        setWindowRect(previousRectRef.current);
      }
      setIsMinimized(false);
      onMinimizedChange?.(false);
      return;
    }
    if (!isMaximized) {
      previousRectRef.current = windowRect;
    }
    setIsMaximized(false);
    setIsMinimized(true);
    onMinimizedChange?.(true);
    setWindowRect((previous) => ({
      ...previous,
      width: minimizedWidth,
      height: minimizedHeight,
    }));
  }

  function handleMaximizeToggle() {
    if (isMaximized) {
      setIsMaximized(false);
      if (previousRectRef.current) {
        setWindowRect(previousRectRef.current);
      }
      return;
    }
    if (!isMinimized) {
      previousRectRef.current = windowRect;
    }
    setIsMinimized(false);
    onMinimizedChange?.(false);
    setIsMaximized(true);
    setWindowRect(maximizedRect());
  }

  const classes = [
    "source-viewer",
    "floating-window",
    isMinimized ? "minimized" : "",
    embedded ? "is-embedded" : "",
    windowsChrome ? "is-windows-chrome" : "",
    className ?? "",
  ].filter(Boolean).join(" ");

  return (
    <section
      className={classes}
      style={embedded ? undefined : {
        left: `${windowRect.x}px`,
        top: `${windowRect.y}px`,
        width: `${windowRect.width}px`,
        height: `${windowRect.height}px`,
        ...(zIndex !== undefined ? { zIndex } : {}),
      }}
      data-testid={testId}
      onMouseDown={() => onFocusRequest?.()}
    >
      <div
        className="source-viewer-header"
        ref={(node) => {
          if (headerRef) {
            headerRef.current = node;
          }
        }}
        onMouseDown={onHeaderMouseDown}
      >
        {headerLeading}
        <div className="source-viewer-drag-handle">
          <h3>{title}</h3>
          {subtitle && !isMinimized ? <p>{subtitle}</p> : null}
        </div>
        {headerExtra}
        <div className="source-viewer-actions">
          {!embedded && (
            <>
              <button
                type="button"
                className="is-icon-only"
                onClick={handleMinimizeToggle}
                aria-label={minimizeBehavior === "taskbar" || !isMinimized ? "Minimize" : "Expand"}
                title={minimizeBehavior === "taskbar" || !isMinimized ? "Minimize" : "Expand"}
              >
                <Icon
                  name={minimizeBehavior !== "taskbar" && isMinimized ? "maximise" : "minimise"}
                  label={minimizeBehavior === "taskbar" || !isMinimized ? "Minimize" : "Expand"}
                  showLabel={false}
                />
              </button>
              <button
                type="button"
                className="is-icon-only"
                onClick={handleMaximizeToggle}
                aria-label={isMaximized ? "Restore" : "Maximize"}
                title={isMaximized ? "Restore" : "Maximize"}
              >
                <Icon
                  name={isMaximized ? "restore" : "maximise"}
                  label={isMaximized ? "Restore" : "Maximize"}
                  showLabel={false}
                />
              </button>
              <button
                type="button"
                className={`is-icon-only${windowsChrome ? " is-window-close" : ""}`}
                onClick={onClose}
                aria-label="Close"
                title="Close"
              >
                <Icon name="close" label="Close" showLabel={false} />
              </button>
            </>
          )}
        </div>
      </div>
      {!isMinimized && (
        <>
          <div className="source-viewer-body">{children}</div>
          {!embedded && (
            <div
              className="source-viewer-resize-handle"
              onMouseDown={(event: ReactMouseEvent<HTMLDivElement>) => {
                event.preventDefault();
                if (isMaximized) {
                  setIsMaximized(false);
                  previousRectRef.current = windowRect;
                }
                resizeStateRef.current = {
                  startX: event.clientX,
                  startY: event.clientY,
                  originWidth: windowRect.width,
                  originHeight: windowRect.height,
                };
              }}
            />
          )}
        </>
      )}
    </section>
  );
}
