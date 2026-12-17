const VERSION_RE = /^V(\d+)(?:_(.*))?$/i;

export type ParsedSourceId = {
  fileName: string;
  version: string;
  index: number;
};

/** Parse `file_name/version/index` the same way the builder stores section ids. */
export function parseSourceId(sourceId: string | null | undefined): ParsedSourceId | null {
  const text = String(sourceId || "").trim();
  if (!text || text === "-1") {
    return null;
  }
  const last = text.lastIndexOf("/");
  if (last <= 0) {
    return null;
  }
  const middle = text.lastIndexOf("/", last - 1);
  if (middle <= 0) {
    return null;
  }
  const fileName = text.slice(0, middle);
  const version = text.slice(middle + 1, last);
  const indexText = text.slice(last + 1);
  if (!fileName || !VERSION_RE.test(version)) {
    return null;
  }
  if (!/^-?\d+$/.test(indexText)) {
    return null;
  }
  return { fileName, version, index: Number(indexText) };
}

export function isSectionIdField(key: string): boolean {
  return key === "section_id" || key === "source_id" || key === "section_ids" || key === "source_ids";
}
