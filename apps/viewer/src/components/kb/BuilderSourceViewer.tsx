import { useEffect, useMemo, useState } from "react";

import { fetchBuilderBook } from "../../services/api";
import type { BookFile, BookResponse } from "../../types";
import { SourceViewer } from "../SourceViewer";

function usableBuilderBookPath(path: string): string {
  const raw = (path || "").trim().replace(/\\/g, "/");
  if (!raw || raw === "empty" || raw === "new") {
    return "";
  }
  return raw;
}

export function BuilderSourceViewer({
  open,
  runPath,
  sectionId,
  focusToken,
  topInset,
  maximizedLeftInset,
  maximizedRightInset,
  onClose,
}: {
  open: boolean;
  runPath: string;
  sectionId: string | null;
  focusToken: number;
  topInset: number;
  maximizedLeftInset: number;
  maximizedRightInset: number;
  onClose: () => void;
}) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [book, setBook] = useState<BookResponse | null>(null);

  const bookPath = usableBuilderBookPath(runPath);

  useEffect(() => {
    if (!open || !bookPath) {
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);
    void fetchBuilderBook(bookPath)
      .then((payload) => {
        if (cancelled) {
          return;
        }
        setBook(payload);
      })
      .catch(() => {
        if (!cancelled) {
          setBook(null);
          setError("Could not load the selected sources for this run.");
        }
      })
      .finally(() => {
        if (!cancelled) {
          setLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [open, bookPath]);

  const documents = useMemo<BookFile[]>(() => book?.documents ?? [], [book]);
  const emptyMessage = !bookPath
    ? "Click a section in a heatmap or a section_id link."
    : !loading && !error && documents.length === 0
      ? "No sources were selected for this run."
      : null;
  const title = sectionId ? `Source Viewer · ${sectionId}` : "Source Viewer";

  return (
    <SourceViewer
      isOpen={open}
      loading={loading}
      error={error}
      sections={book?.sections ?? []}
      documents={documents}
      sourceUsageIds={new Set()}
      targetSectionIndex={null}
      targetSourceId={sectionId}
      focusRequestToken={focusToken}
      searchFocusRequestToken={0}
      maximizeRequestToken={0}
      topInset={topInset}
      maximizedLeftInset={maximizedLeftInset}
      maximizedRightInset={maximizedRightInset}
      onIndexClick={() => undefined}
      onClose={onClose}
      enableCompare={false}
      enableLinkedNodes={false}
      enableSectionHistory={false}
      title={title}
      emptyMessage={emptyMessage}
      openMaximized={false}
    />
  );
}
