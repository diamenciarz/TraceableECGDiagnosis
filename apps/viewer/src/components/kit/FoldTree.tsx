import type { DragEvent, ReactNode } from "react";

import { FoldTriangle } from "../FoldTriangle";

export type FoldTreeProps = {
  label: ReactNode;
  expanded: boolean;
  onToggleFold: (shiftKey: boolean) => void;
  selected?: boolean;
  onSelect?: () => void;
  disabled?: boolean;
  foldTestId?: string;
  selectTestId?: string;
  selectClassName?: string;
  disabledDetail?: ReactNode;
  leading?: ReactNode;
  actions?: ReactNode;
  children?: ReactNode;
  nodeTestId?: string;
  foldAriaLabel?: string;
  count?: ReactNode;
  countTestId?: string;
  rowDraggable?: boolean;
  onRowDragStart?: () => void;
  onRowDragOver?: (event: DragEvent<HTMLDivElement>) => void;
  onRowDrop?: () => void;
};

/** Generic foldable tree row: triangle, selectable label, optional actions, nested body. */
export function FoldTree({
  label,
  expanded,
  onToggleFold,
  selected = false,
  onSelect,
  disabled = false,
  foldTestId,
  selectTestId,
  selectClassName = "",
  disabledDetail,
  leading,
  actions,
  children,
  nodeTestId,
  foldAriaLabel,
  count,
  countTestId,
  rowDraggable = false,
  onRowDragStart,
  onRowDragOver,
  onRowDrop,
}: FoldTreeProps) {
  const labelContent =
    count == null ? (
      label
    ) : (
      <span className="patient-context-row-label">
        <span>{label}</span>
        <span className="patient-context-row-count" data-testid={countTestId}>
          {count}
        </span>
      </span>
    );

  return (
    <div
      className="patient-context-tree-node"
      role="treeitem"
      aria-expanded={expanded}
      data-testid={nodeTestId}
    >
      <div
        className="patient-context-row"
        draggable={rowDraggable}
        onDragStart={() => {
          if (rowDraggable) {
            onRowDragStart?.();
          }
        }}
        onDragOver={(event) => {
          if (!onRowDrop) {
            return;
          }
          event.preventDefault();
          onRowDragOver?.(event);
        }}
        onDrop={(event) => {
          if (!onRowDrop) {
            return;
          }
          event.preventDefault();
          onRowDrop();
        }}
      >
        <button
          type="button"
          className="fold-toggle"
          data-testid={foldTestId}
          aria-expanded={expanded}
          title="Shift+click to fold or unfold all nested children"
          aria-label={foldAriaLabel}
          onClick={(event) => {
            event.stopPropagation();
            onToggleFold(event.shiftKey);
          }}
        >
          <FoldTriangle expanded={expanded} />
        </button>
        {leading}
        {onSelect && !disabled ? (
          <button
            type="button"
            className={`${selectClassName}${selected ? " is-selected" : ""}`.trim()}
            aria-pressed={selected}
            data-testid={selectTestId}
            onClick={onSelect}
          >
            {labelContent}
          </button>
        ) : (
          <span
            className={`${selectClassName}${disabled ? " is-disabled" : ""}`.trim()}
            data-testid={selectTestId}
          >
            {labelContent}
            {disabled ? disabledDetail : null}
          </span>
        )}
        {actions}
      </div>
      {expanded && children ? (
        <div className="patient-context-signals" role="group">
          {children}
        </div>
      ) : null}
    </div>
  );
}
