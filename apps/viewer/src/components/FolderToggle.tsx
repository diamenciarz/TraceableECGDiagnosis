import type { ReactNode } from "react";

import { FoldTriangle } from "./FoldTriangle";

type FolderToggleProps = {
  expanded: boolean;
  label: string;
  content?: ReactNode;
  testId: string;
  onToggle: (shiftKey: boolean) => void;
  selected?: boolean;
  onSelect?: () => void;
  selectTestId?: string;
  trailing?: ReactNode;
};

export function FolderToggle({
  expanded,
  label,
  content,
  testId,
  onToggle,
  selected = false,
  onSelect,
  selectTestId,
  trailing,
}: FolderToggleProps) {
  return (
    <div className={`signal-browser-header-row${selected ? " is-selected" : ""}`}>
      <button
        type="button"
        className="signal-browser-toggle"
        data-testid={testId}
        title="Shift+click to fold or unfold all nested children"
        aria-expanded={expanded}
        aria-label={expanded ? `Collapse ${label}` : `Expand ${label}`}
        onClick={(event) => {
          event.stopPropagation();
          onToggle(event.shiftKey);
        }}
      >
        <FoldTriangle expanded={expanded} />
      </button>
      <button
        type="button"
        className="signal-browser-folder-title"
        data-testid={onSelect ? selectTestId : undefined}
        aria-pressed={onSelect ? selected : undefined}
        onClick={(event) => {
          if (onSelect) {
            event.stopPropagation();
            onSelect();
            return;
          }
          onToggle(event.shiftKey);
        }}
      >
        {content ?? label}
      </button>
      {trailing}
    </div>
  );
}
