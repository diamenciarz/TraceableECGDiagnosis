import type { ReactNode } from "react";

import type { BookFile } from "../../types";
import { LiteratureTree } from "./LiteratureTree";

type LiteraturePreviewPaneProps = {
  version: string | null;
  bookFiles: BookFile[];
  bookError: string | null;
  loading?: boolean;
  searchFocusToken?: number;
  title?: string;
  headerLeading?: ReactNode;
};

export function LiteraturePreviewPane({
  version,
  bookFiles,
  bookError,
  loading = false,
  searchFocusToken = 0,
  title = "Source",
  headerLeading,
}: LiteraturePreviewPaneProps) {
  return (
    <LiteratureTree
      isOpen
      loading={loading}
      error={bookError}
      sections={[]}
      documents={bookFiles}
      sourceUsageIds={new Set()}
      targetSectionIndex={null}
      focusRequestToken={0}
      searchFocusRequestToken={searchFocusToken}
      searchHotkeyEnabled={false}
      maximizeRequestToken={0}
      topInset={0}
      maximizedLeftInset={0}
      maximizedRightInset={0}
      onIndexClick={() => undefined}
      onClose={() => undefined}
      embedded
      enableCompare
      compareBaseVersion={version}
      enableLinkedNodes={false}
      enableSectionHistory={false}
      title={title}
      headerLeading={headerLeading}
    />
  );
}
