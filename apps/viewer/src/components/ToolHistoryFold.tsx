import { useState, type ReactNode } from "react";

import { FoldTriangle } from "./FoldTriangle";

export type ToolHistoryFoldProps = {
  open?: boolean;
  defaultOpen?: boolean;
  onToggle?: (shiftKey: boolean) => void;
  className?: string;
  testId?: string;
  articleDataset?: Record<string, string>;
  nested?: boolean;
  header: ReactNode;
  preview?: ReactNode;
  onHeaderClick?: () => void;
  ariaPressed?: boolean;
  bodyTestId?: string;
  children?: ReactNode;
};

function useFoldOpen({
  open,
  defaultOpen,
  onToggle,
}: Pick<ToolHistoryFoldProps, "open" | "defaultOpen" | "onToggle">) {
  const [internalOpen, setInternalOpen] = useState(Boolean(defaultOpen));
  const controlled = open !== undefined;
  const isOpen = controlled ? open : internalOpen;
  function toggle(shiftKey: boolean) {
    if (controlled) {
      onToggle?.(shiftKey);
      return;
    }
    setInternalOpen((value) => !value);
  }
  return { isOpen, toggle };
}

/** Foldable row shared by run progress, subagents, and reasoning tool history. */
export function ToolHistoryFold({
  open,
  defaultOpen = false,
  onToggle,
  className,
  testId,
  articleDataset,
  nested = false,
  header,
  preview,
  onHeaderClick,
  ariaPressed,
  bodyTestId,
  children,
}: ToolHistoryFoldProps) {
  const { isOpen, toggle } = useFoldOpen({ open, defaultOpen, onToggle });
  const bodyClass = nested
    ? "kb-builder-event-body kb-builder-event-children tool-history-value"
    : "kb-builder-event-body tool-history-value";

  return (
    <article
      className={`kb-builder-event${className ? ` ${className}` : ""}`}
      data-testid={testId}
      {...articleDataset}
    >
      <button
        type="button"
        className="kb-builder-event-header"
        title="Shift+click to fold or unfold all nested children"
        onClick={(event) => {
          toggle(event.shiftKey);
          onHeaderClick?.();
        }}
        aria-expanded={isOpen}
        aria-pressed={ariaPressed}
      >
        <span className="fold-toggle kb-builder-event-fold" aria-hidden="true">
          <FoldTriangle expanded={isOpen} />
        </span>
        {header}
        {preview}
      </button>
      {isOpen && children != null ? (
        <div className={bodyClass} data-testid={bodyTestId}>
          {children}
        </div>
      ) : null}
    </article>
  );
}
