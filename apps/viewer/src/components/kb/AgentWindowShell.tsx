import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type PointerEvent,
  type ReactNode,
  type RefObject,
} from "react";

import { PaneSplit } from "../PaneSplit";
import {
  clampLeftWidth,
  clampRightWidth,
  clampUnitRatio,
  snapColumnLayout,
  snapUnitRatio,
  threePaneColumnTemplate,
} from "../../utils/uiPreferences";

export type AgentWindowLayout = { left: number; right: number };

type DragKind = "left" | "right";

export function useAgentWindowPaneDrag({
  layout,
  showSidePanes,
  onLayoutChange,
  onLayoutCommit,
}: {
  layout: AgentWindowLayout;
  /** When true, left and right splits resize the three-pane layout. */
  showSidePanes: boolean;
  onLayoutChange: (next: AgentWindowLayout) => void;
  onLayoutCommit?: (next: AgentWindowLayout) => void;
}) {
  const [drag, setDrag] = useState<DragKind | null>(null);
  const bodyRef = useRef<HTMLDivElement | null>(null);
  const dragRef = useRef<DragKind | null>(null);
  const layoutRef = useRef(layout);
  layoutRef.current = layout;

  const applyDrag = useCallback(
    (clientX: number) => {
      const kind = dragRef.current;
      if (!kind) {
        return;
      }
      const rect = bodyRef.current?.getBoundingClientRect();
      if (!rect || rect.width <= 0) {
        return;
      }
      const ratio = clampUnitRatio((clientX - rect.left) / rect.width);
      const current = layoutRef.current;
      const next = !showSidePanes
        ? { left: clampUnitRatio(ratio), right: current.right }
        : kind === "left"
          ? { left: clampLeftWidth(ratio, current.right), right: current.right }
          : { left: current.left, right: clampRightWidth(1 - ratio, current.left) };
      layoutRef.current = next;
      onLayoutChange(next);
    },
    [onLayoutChange, showSidePanes],
  );

  const endDrag = useCallback(() => {
    const kind = dragRef.current;
    if (!kind) {
      return;
    }
    dragRef.current = null;
    setDrag(null);
    const dragged = kind === "right" ? "right" : "left";
    const current = layoutRef.current;
    const snapped = showSidePanes
      ? snapColumnLayout(current.left, current.right, dragged)
      : { left: snapUnitRatio(current.left), right: current.right };
    layoutRef.current = snapped;
    onLayoutChange(snapped);
    onLayoutCommit?.(snapped);
  }, [onLayoutChange, onLayoutCommit, showSidePanes]);

  const beginDrag = useCallback(
    (kind: DragKind, event: PointerEvent<HTMLButtonElement>) => {
      event.preventDefault();
      event.stopPropagation();
      dragRef.current = kind;
      setDrag(kind);
      applyDrag(event.clientX);
      event.currentTarget.setPointerCapture?.(event.pointerId);
    },
    [applyDrag],
  );

  useEffect(() => {
    if (!drag) {
      return;
    }
    function handleMove(event: globalThis.PointerEvent) {
      event.preventDefault();
      applyDrag(event.clientX);
    }
    function handleUp() {
      endDrag();
    }
    window.addEventListener("pointermove", handleMove);
    window.addEventListener("pointerup", handleUp);
    window.addEventListener("pointercancel", handleUp);
    return () => {
      window.removeEventListener("pointermove", handleMove);
      window.removeEventListener("pointerup", handleUp);
      window.removeEventListener("pointercancel", handleUp);
    };
  }, [applyDrag, drag, endDrag]);

  return { drag, bodyRef, beginDrag, applyDrag, endDrag };
}

export function AgentWindowShell({
  drag,
  bodyRef,
  layout,
  showSidePanes,
  showRightPane = showSidePanes,
  leftSplitTestId = "builder-left-split",
  rightSplitTestId = "builder-right-split",
  leftSplitLabel = "Resize builder left pane",
  rightSplitLabel = "Resize builder right pane",
  beginDrag,
  applyDrag,
  endDrag,
  left,
  centerToolbar,
  center,
  rightToolbar,
  right,
  rightPaneRef,
}: {
  drag: DragKind | null;
  bodyRef: RefObject<HTMLDivElement | null>;
  layout: AgentWindowLayout;
  showSidePanes: boolean;
  showRightPane?: boolean;
  leftSplitTestId?: string;
  rightSplitTestId?: string;
  leftSplitLabel?: string;
  rightSplitLabel?: string;
  beginDrag: (kind: DragKind, event: PointerEvent<HTMLButtonElement>) => void;
  applyDrag: (clientX: number) => void;
  endDrag: () => void;
  left?: ReactNode;
  centerToolbar?: ReactNode;
  center: ReactNode;
  rightToolbar?: ReactNode;
  right?: ReactNode;
  rightPaneRef?: RefObject<HTMLElement | null>;
}) {
  const leftCollapsed = layout.left <= 0;
  const rightCollapsed = !showRightPane || layout.right <= 0;
  const centerCollapsed = showSidePanes && layout.left + layout.right >= 0.999;

  return (
    <div
      className="kb-builder-body"
      ref={bodyRef}
      style={{
        gridTemplateColumns: showSidePanes
          ? threePaneColumnTemplate(layout.left, layout.right)
          : "1fr",
      }}
    >
      {showSidePanes && left ? (
        <aside className={`kb-builder-left ${leftCollapsed ? "is-collapsed" : ""}`}>
          {!leftCollapsed ? left : null}
        </aside>
      ) : null}
      {showSidePanes ? (
        <PaneSplit
          axis="vertical"
          label={leftSplitLabel}
          valueNow={Math.round(layout.left * 100)}
          testId={leftSplitTestId}
          dragging={drag === "left"}
          onPointerDown={(event) => beginDrag("left", event)}
          onPointerMove={(event) => applyDrag(event.clientX)}
          onPointerUp={endDrag}
        />
      ) : null}
      <AgentWindowCenterPane collapsed={centerCollapsed} toolbar={centerToolbar}>
        {center}
      </AgentWindowCenterPane>
      {showRightPane && right ? (
        <>
          <PaneSplit
            axis="vertical"
            label={rightSplitLabel}
            valueNow={Math.round(layout.right * 100)}
            testId={rightSplitTestId}
            dragging={drag === "right"}
            onPointerDown={(event) => beginDrag("right", event)}
            onPointerMove={(event) => applyDrag(event.clientX)}
            onPointerUp={endDrag}
          />
          <AgentWindowRightPane
            collapsed={rightCollapsed}
            toolbar={rightToolbar}
            paneRef={rightPaneRef}
          >
            {right}
          </AgentWindowRightPane>
        </>
      ) : null}
    </div>
  );
}

export function AgentWindowCenterPane({
  collapsed,
  toolbar,
  children,
}: {
  collapsed: boolean;
  toolbar?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className={`kb-builder-center ${collapsed ? "is-collapsed" : ""}`}>
      {!collapsed ? (
        <>
          {toolbar}
          {children}
        </>
      ) : null}
    </section>
  );
}

export function AgentWindowCenterToolbar({
  children,
  testId = "builder-center-toolbar",
}: {
  children: ReactNode;
  testId?: string;
}) {
  return (
    <div className="kb-builder-center-toolbar" data-testid={testId}>
      {children}
    </div>
  );
}

export function AgentWindowRightPane({
  collapsed,
  toolbar,
  children,
  paneRef,
}: {
  collapsed: boolean;
  toolbar?: ReactNode;
  children: ReactNode;
  paneRef?: RefObject<HTMLElement | null>;
}) {
  return (
    <aside
      ref={paneRef}
      className={`kb-builder-right ${collapsed ? "is-collapsed" : ""}`}
    >
      {!collapsed ? (
        <>
          {toolbar}
          <div className="kb-builder-right-body">{children}</div>
        </>
      ) : null}
    </aside>
  );
}

export function AgentWindowRightToolbar({
  children,
  testId = "builder-right-toolbar",
}: {
  children: ReactNode;
  testId?: string;
}) {
  return (
    <div className="kb-builder-right-toolbar" data-testid={testId}>
      {children}
    </div>
  );
}
