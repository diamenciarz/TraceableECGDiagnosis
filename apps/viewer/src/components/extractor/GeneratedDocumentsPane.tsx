import { useCallback, useRef, useState } from "react";

import { useEscapeToClose } from "../../hooks/useEscapeToClose";
import { fetchExtractorSourceDocx, rebuildExtractorDocuments, saveExtractorSourceDocx } from "../../services/api";
import type { BookFile } from "../../types";
import { LiteraturePreviewPane } from "../literature/LiteraturePreviewPane";
import { DocxTextEditor, type DocxTextEditorHandle } from "./DocxTextEditor";

type GeneratedDocumentsPaneProps = {
  packageName: string;
  version: string | null;
  bookFiles: BookFile[];
  bookError: string | null;
  searchFocusToken: number;
  reloadToken?: number;
  onDocumentsRebuilt: () => Promise<void> | void;
};

export function GeneratedDocumentsPane({
  packageName,
  version,
  bookFiles,
  bookError,
  searchFocusToken,
  reloadToken = 0,
  onDocumentsRebuilt,
}: GeneratedDocumentsPaneProps) {
  const [mode, setMode] = useState<"tree" | "text">("tree");
  const [rebuilding, setRebuilding] = useState(false);
  const [needsRebuild, setNeedsRebuild] = useState(false);
  const [switchError, setSwitchError] = useState<string | null>(null);
  const editorRef = useRef<DocxTextEditorHandle>(null);
  useEscapeToClose(switchError !== null, () => setSwitchError(null));

  const load = useCallback(
    () => fetchExtractorSourceDocx(packageName, version ?? undefined),
    [packageName, version],
  );

  const save = useCallback(
    (text: string, loadedVersion?: string) =>
      saveExtractorSourceDocx(packageName, text, loadedVersion ?? version ?? undefined),
    [packageName, version],
  );

  const toggle = useCallback(async () => {
    if (mode === "tree") {
      setMode("text");
      return;
    }
    const wasDirty = Boolean(editorRef.current?.isDirty());
    const saved = await editorRef.current?.saveIfDirty() ?? true;
    if (!saved) {
      return;
    }
    const shouldRebuild = needsRebuild || wasDirty;
    if (shouldRebuild) {
      setRebuilding(true);
      try {
        await rebuildExtractorDocuments(packageName, version ?? undefined);
        setNeedsRebuild(false);
        await onDocumentsRebuilt();
      } catch (error) {
        const detail = (error as { response?: { data?: { detail?: string } }; message?: string })
          .response?.data?.detail
          || (error instanceof Error ? error.message : "Could not rebuild documents.");
        setSwitchError(String(detail));
        setRebuilding(false);
        return;
      }
      setRebuilding(false);
    }
    setMode("tree");
  }, [mode, needsRebuild, onDocumentsRebuilt, packageName, version]);

  const modeButton = (
    <button
      type="button"
      role="switch"
      className={`docs-mode-toggle ${mode === "text" ? "is-left" : "is-right"}`}
      data-testid="docs-mode-toggle"
      aria-checked={mode === "text"}
      aria-label={mode === "tree" ? "Show source.docx text" : "Show folder structure"}
      title={mode === "tree" ? "Edit source.docx" : "Show folder structure"}
      disabled={rebuilding}
      onClick={() => void toggle()}
    >
      <span className="docs-mode-toggle-knob" aria-hidden="true" />
    </button>
  );

  return (
    <div className="generated-docs-pane" data-testid="generated-docs-pane">
      {mode === "text" ? (
        <DocxTextEditor
          ref={editorRef}
          title="Generated Documents"
          testId="source-docx-editor"
          packageName={packageName}
          searchAriaLabel="Search source.docx"
          editorAriaLabel="source.docx editor"
          extraLocked={rebuilding}
          searchFocusToken={searchFocusToken}
          load={load}
          save={save}
          onSaved={() => setNeedsRebuild(true)}
          reloadToken={reloadToken}
          headerLeading={modeButton}
        />
      ) : (
        <LiteraturePreviewPane
          version={version}
          bookFiles={bookFiles}
          bookError={bookError}
          loading={rebuilding}
          searchFocusToken={searchFocusToken}
          title="Generated Documents"
          headerLeading={modeButton}
        />
      )}
      {switchError && (
        <div className="extractor-modal" role="alertdialog">
          <div className="extractor-modal-card">
            <h3>Could not rebuild documents</h3>
            <p>{switchError}</p>
            <button type="button" onClick={() => setSwitchError(null)}>OK</button>
          </div>
        </div>
      )}
    </div>
  );
}
