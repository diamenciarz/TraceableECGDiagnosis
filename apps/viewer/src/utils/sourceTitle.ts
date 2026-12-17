import type { SourcePayload } from "../types";

/** Human-readable section title, matching Node History quote headings. */
export function sectionTitleForSource(
  source: SourcePayload | null | undefined,
  sourceId: string,
): string {
  const title = source?.title?.trim();
  if (title) {
    return title;
  }
  const headingPath = source?.heading_path?.trim();
  if (headingPath) {
    const parts = headingPath.split(">").map((part) => part.trim()).filter(Boolean);
    return parts[parts.length - 1] || headingPath;
  }
  return sourceId;
}
