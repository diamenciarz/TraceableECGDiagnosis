import { useLayoutEffect, useRef, useState } from "react";

import { FoldTriangle } from "../FoldTriangle";

export const USER_PROMPT_EXAMPLES = [
  "e.g. Prefer the 2023 update over inherited nodes when they contradict.",
  "e.g. Encode new chapters from this run's sources and delete contradicted trees.",
  "e.g. Keep inherited nodes that still hold; only rewrite what these sources contradict.",
].join("\n");

export const SOURCE_NOTE_EXAMPLES = [
  "e.g. 2023 update; prefer this over the parent edition.",
  "e.g. This fork added a new chapter on MINOCA.",
  "e.g. Use this edition's tables; the parent PDF is missing pages 40–48.",
].join("\n");

type OperatorNoteFieldProps = {
  title: string;
  value: string;
  onChange: (value: string) => void;
  placeholder: string;
  titleTestId: string;
  toggleTestId: string;
  fieldTestId: string;
  disabled?: boolean;
  emptyHint?: string;
  defaultOpen?: boolean;
  open?: boolean;
  onToggle?: (shiftKey: boolean) => void;
};

export function OperatorNoteField({
  title,
  value,
  onChange,
  placeholder,
  titleTestId,
  toggleTestId,
  fieldTestId,
  disabled = false,
  emptyHint,
  defaultOpen = true,
  open,
  onToggle,
}: OperatorNoteFieldProps) {
  const [internalOpen, setInternalOpen] = useState(defaultOpen);
  const isOpen = open ?? internalOpen;
  const areaRef = useRef<HTMLTextAreaElement | null>(null);

  useLayoutEffect(() => {
    const node = areaRef.current;
    if (!node || !isOpen) {
      return;
    }
    node.style.height = "0px";
    node.style.height = `${Math.max(node.scrollHeight, 72)}px`;
  }, [isOpen, value, disabled, emptyHint]);

  function toggle(shiftKey = false) {
    if (onToggle) {
      onToggle(shiftKey);
      return;
    }
    setInternalOpen((current) => !current);
  }

  return (
    <div className={`book-tree-node ${isOpen ? "active" : ""}`}>
      <div className="book-tree-header-row">
        <button
          type="button"
          className="book-tree-toggle"
          data-testid={toggleTestId}
          title="Shift+click to fold or unfold all nested children"
          aria-expanded={isOpen}
          aria-label={isOpen ? `Collapse ${title}` : `Expand ${title}`}
          onClick={(event) => {
            event.stopPropagation();
            toggle(event.shiftKey);
          }}
        >
          <FoldTriangle expanded={isOpen} />
        </button>
        <button
          type="button"
          className="book-section-title heading-level-1"
          data-testid={titleTestId}
          onClick={(event) => toggle(event.shiftKey)}
        >
          <span className="book-section-title-main">{title}</span>
        </button>
      </div>
      {isOpen ? (
        <div className="book-tree-content">
          {disabled && emptyHint ? (
            <p className="kb-builder-progress-note">{emptyHint}</p>
          ) : (
            <textarea
              ref={areaRef}
              className="kb-operator-note"
              data-testid={fieldTestId}
              value={value}
              placeholder={placeholder}
              disabled={disabled}
              rows={3}
              spellCheck
              onChange={(event) => onChange(event.target.value)}
            />
          )}
        </div>
      ) : null}
    </div>
  );
}
