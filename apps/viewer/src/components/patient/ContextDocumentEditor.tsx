import { type ChangeEvent, type ReactNode, type Ref } from "react";

import { useUnsavedInput } from "../../hooks/useUnsavedInput";
import { Icon } from "../kit/Icon";

type ContextDocumentEditorProps = {
  canEdit: boolean;
  editing: boolean;
  draft: string;
  savedText: string;
  editorRef?: Ref<HTMLTextAreaElement>;
  testIdPrefix?: string;
  onToggle: () => void;
  onRevert: () => void;
  onChange: (text: string) => void;
  children?: ReactNode;
};

export function ContextDocumentEditor({
  canEdit,
  editing,
  draft,
  savedText,
  editorRef,
  testIdPrefix = "patient-document",
  onToggle,
  onRevert,
  onChange,
  children,
}: ContextDocumentEditorProps) {
  const dirty = draft !== savedText;
  useUnsavedInput(canEdit && editing && dirty);
  return (
    <>
      {canEdit ? (
        <div className="patient-document-editbar">
          <button
            type="button"
            role="switch"
            className={`docs-mode-toggle ${editing ? "is-left" : "is-right"}`}
            data-testid={`${testIdPrefix}-mode-toggle`}
            aria-checked={editing}
            aria-label={editing ? "Show the document" : "Edit the document"}
            title={editing ? "Show the document" : "Edit the document"}
            onClick={onToggle}
          >
            <span className="docs-mode-toggle-knob" aria-hidden="true" />
          </button>
          <button
            type="button"
            className="raw-source-refresh"
            data-testid={`${testIdPrefix}-revert`}
            aria-label="Revert to the uploaded document"
            title="Revert to the uploaded document"
            onClick={onRevert}
          >
            <Icon name="reset" label="Reset" showLabel={false} />
          </button>
          <span
            className={`raw-source-dirty${dirty ? " is-visible" : ""}`}
            data-testid={`${testIdPrefix}-dirty`}
          />
        </div>
      ) : null}
      {canEdit && editing ? (
        <div className="patient-document-preview is-editor">
          <textarea
            ref={editorRef}
            className="patient-document-editor"
            data-testid={`${testIdPrefix}-editor`}
            aria-label="Edit document"
            value={draft}
            spellCheck={false}
            onChange={(event: ChangeEvent<HTMLTextAreaElement>) => onChange(event.target.value)}
          />
        </div>
      ) : (
        children
      )}
    </>
  );
}
