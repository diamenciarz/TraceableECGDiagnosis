import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent } from "react";

import {
  fetchExtractorDocuments,
  fetchExtractorSources,
  type ExtractorSource,
} from "../../services/api";
import type { BookFile } from "../../types";
import { formatApiError } from "../../utils/apiError";
import { sanitizeBuilderSourceSelection } from "../../utils/builderSources";
import {
  clampUnitRatio,
  DEFAULT_BUILDER_SOURCE_NOTES_RATIO,
  snapColumnLayout,
  threePaneColumnTemplate,
  type BuilderSourceNotes,
} from "../../utils/uiPreferences";
import { SourceExtractorList } from "../extractor/SourceExtractorList";
import { LiteraturePreviewPane } from "../literature/LiteraturePreviewPane";
import { PaneSplit } from "../PaneSplit";
import { OperatorNoteField, SOURCE_NOTE_EXAMPLES } from "./OperatorNoteField";

export type BuilderSourceSelectionState = {
  selected: string;
  versions: Record<string, string>;
  enabled: string[];
};

type DragKind = "list" | "notes";

type SourceSelectionPanelProps = {
  selected: string;
  versions: Record<string, string>;
  enabled: string[] | undefined;
  listRatio: number;
  notesRatio?: number;
  sourceNotes?: BuilderSourceNotes;
  onListRatioChange: (ratio: number) => void;
  onListRatioCommit?: (ratio: number) => void;
  onNotesRatioChange?: (ratio: number) => void;
  onNotesRatioCommit?: (ratio: number) => void;
  onSelectionChange: (next: BuilderSourceSelectionState) => void;
  onSourceNotesChange?: (notes: BuilderSourceNotes) => void;
};

function publishNotes(
  current: BuilderSourceNotes,
  name: string,
  version: string,
  note: string,
): BuilderSourceNotes {
  const versions = { ...(current[name] ?? {}) };
  if (note.trim()) {
    versions[version] = note;
  } else {
    delete versions[version];
  }
  const next = { ...current };
  if (Object.keys(versions).length > 0) {
    next[name] = versions;
  } else {
    delete next[name];
  }
  return next;
}

export function SourceSelectionPanel({
  selected,
  versions,
  enabled,
  listRatio,
  notesRatio = DEFAULT_BUILDER_SOURCE_NOTES_RATIO,
  sourceNotes = {},
  onListRatioChange,
  onListRatioCommit,
  onNotesRatioChange,
  onNotesRatioCommit,
  onSelectionChange,
  onSourceNotesChange,
}: SourceSelectionPanelProps) {
  const [sources, setSources] = useState<ExtractorSource[]>([]);
  const [bookFiles, setBookFiles] = useState<BookFile[]>([]);
  const [bookError, setBookError] = useState<string | null>(null);
  const [bookLoading, setBookLoading] = useState(false);
  const [drag, setDrag] = useState<DragKind | null>(null);
  const bodyRef = useRef<HTMLElement | null>(null);
  const dragRef = useRef<DragKind | null>(null);
  const liveRef = useRef({ list: listRatio, notes: notesRatio });
  if (!dragRef.current) {
    liveRef.current = { list: listRatio, notes: notesRatio };
  }

  const persistSanitized = useCallback(
    (nextSources: ExtractorSource[], nextSelected: string, nextVersions: Record<string, string>, nextEnabled: string[] | undefined) => {
      const sanitized = sanitizeBuilderSourceSelection(nextSources, nextSelected, nextVersions, nextEnabled);
      onSelectionChange(sanitized);
      return sanitized;
    },
    [onSelectionChange],
  );

  useEffect(() => {
    let cancelled = false;
    void fetchExtractorSources().then((next) => {
      if (cancelled) {
        return;
      }
      setSources(next);
    }).catch(() => {
      if (!cancelled) {
        setSources([]);
      }
    });
    return () => {
      cancelled = true;
    };
  }, []);

  const sourcesRef = useRef(false);
  useEffect(() => {
    if (!sources.length || sourcesRef.current) {
      return;
    }
    sourcesRef.current = true;
    persistSanitized(sources, selected, versions, enabled);
  }, [enabled, persistSanitized, selected, sources, versions]);

  const sanitized = useMemo(
    () => sanitizeBuilderSourceSelection(sources, selected, versions, enabled),
    [enabled, selected, sources, versions],
  );
  const enabledSet = useMemo(() => new Set(sanitized.enabled), [sanitized.enabled]);
  const previewVersion = sanitized.selected ? sanitized.versions[sanitized.selected] || null : null;
  const notesReady = Boolean(sanitized.selected && previewVersion);

  useEffect(() => {
    if (!sanitized.selected) {
      setBookFiles([]);
      setBookError(null);
      setBookLoading(false);
      return;
    }
    let cancelled = false;
    setBookLoading(true);
    void fetchExtractorDocuments(sanitized.selected, previewVersion ?? undefined).then((payload) => {
      if (cancelled) {
        return;
      }
      setBookFiles(payload.documents || []);
      setBookError(null);
    }).catch((error) => {
      if (cancelled) {
        return;
      }
      setBookFiles([]);
      setBookError(formatApiError(error));
    }).finally(() => {
      if (!cancelled) {
        setBookLoading(false);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [previewVersion, sanitized.selected]);

  const publishLayout = useCallback((next: { list: number; notes: number }) => {
    liveRef.current = next;
    onListRatioChange(next.list);
    onNotesRatioChange?.(next.notes);
  }, [onListRatioChange, onNotesRatioChange]);

  const applyDrag = useCallback((clientX: number) => {
    const kind = dragRef.current;
    const bounds = bodyRef.current?.getBoundingClientRect();
    if (!kind || !bounds || bounds.width <= 0) {
      return;
    }
    const ratio = (clientX - bounds.left) / bounds.width;
    const live = liveRef.current;
    const next = kind === "list"
      ? {
        list: clampUnitRatio(Math.min(ratio, 1 - live.notes)),
        notes: live.notes,
      }
      : {
        list: live.list,
        notes: clampUnitRatio(Math.min(1 - ratio, 1 - live.list)),
      };
    publishLayout(next);
  }, [publishLayout]);

  const endDrag = useCallback(() => {
    const kind = dragRef.current;
    dragRef.current = null;
    setDrag(null);
    if (!kind) {
      return;
    }
    const snapped = snapColumnLayout(
      liveRef.current.list,
      liveRef.current.notes,
      kind === "list" ? "left" : "right",
    );
    publishLayout({ list: snapped.left, notes: snapped.right });
    onListRatioCommit?.(snapped.left);
    onNotesRatioCommit?.(snapped.right);
  }, [onListRatioCommit, onNotesRatioCommit, publishLayout]);

  const beginDrag = useCallback((kind: DragKind, event: PointerEvent<HTMLButtonElement>) => {
    event.preventDefault();
    event.stopPropagation();
    dragRef.current = kind;
    liveRef.current = { list: listRatio, notes: notesRatio };
    setDrag(kind);
    applyDrag(event.clientX);
    event.currentTarget.setPointerCapture?.(event.pointerId);
  }, [applyDrag, listRatio, notesRatio]);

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

  const listCollapsed = listRatio <= 0;
  const previewCollapsed = listRatio + notesRatio >= 0.999;
  const notesCollapsed = notesRatio <= 0;

  return (
    <section
      className={`kb-source-selection${drag ? " is-dragging" : ""}`}
      data-testid="builder-source-selection"
      ref={bodyRef}
      style={{ gridTemplateColumns: threePaneColumnTemplate(listRatio, notesRatio) }}
    >
      <aside className={`kb-source-list ${listCollapsed ? "is-collapsed" : ""}`}>
        {!listCollapsed && (
          <SourceExtractorList
            sources={sources}
            selected={sanitized.selected}
            selectedVersionByPackage={sanitized.versions}
            readOnly
            enabledNames={enabledSet}
            listTestId="builder-source-list"
            onSelectSource={(name) => persistSanitized(sources, name, sanitized.versions, sanitized.enabled)}
            onSelectVersion={(packageName, version) => persistSanitized(
              sources,
              packageName,
              { ...sanitized.versions, [packageName]: version },
              sanitized.enabled,
            )}
            onToggleEnabled={(name, nextEnabled) => {
              const names = nextEnabled
                ? [...sanitized.enabled, name].filter((item, index, all) => all.indexOf(item) === index)
                : sanitized.enabled.filter((item) => item !== name);
              persistSanitized(sources, sanitized.selected, sanitized.versions, names);
            }}
          />
        )}
      </aside>
      <PaneSplit
        axis="vertical"
        label="Resize source list"
        valueNow={Math.round(listRatio * 100)}
        testId="builder-source-list-split"
        dragging={drag === "list"}
        onPointerDown={(event) => beginDrag("list", event)}
        onPointerMove={(event) => applyDrag(event.clientX)}
        onPointerUp={endDrag}
      />
      <div className={`kb-source-preview ${previewCollapsed ? "is-collapsed" : ""}`}>
        {!previewCollapsed && (
          <LiteraturePreviewPane
            version={previewVersion}
            bookFiles={bookFiles}
            bookError={bookError}
            loading={bookLoading}
            title={sanitized.selected ? `${sanitized.selected} ${previewVersion || ""}`.trim() : "Source"}
          />
        )}
      </div>
      <PaneSplit
        axis="vertical"
        label="Resize source notes"
        valueNow={Math.round(notesRatio * 100)}
        testId="builder-source-notes-split"
        dragging={drag === "notes"}
        onPointerDown={(event) => beginDrag("notes", event)}
        onPointerMove={(event) => applyDrag(event.clientX)}
        onPointerUp={endDrag}
      />
      <aside
        className={`kb-source-notes ${notesCollapsed ? "is-collapsed" : ""}`}
        aria-label="Source notes"
      >
        {!notesCollapsed && (
          <OperatorNoteField
            title="Source Notes"
            value={notesReady ? (sourceNotes[sanitized.selected]?.[previewVersion ?? ""] ?? "") : ""}
            onChange={(note) => {
              if (!notesReady || !previewVersion) {
                return;
              }
              onSourceNotesChange?.(publishNotes(sourceNotes, sanitized.selected, previewVersion, note));
            }}
            placeholder={SOURCE_NOTE_EXAMPLES}
            titleTestId="builder-source-notes-title"
            toggleTestId="builder-source-notes-toggle"
            fieldTestId="builder-source-note"
            disabled={!notesReady}
            emptyHint="Select a source and version to add notes for the agent."
          />
        )}
      </aside>
    </section>
  );
}
