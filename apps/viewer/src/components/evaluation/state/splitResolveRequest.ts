/** A saved split version the server will accept. Anything else is treated as missing. */
export const SPLIT_VERSION = /^sp1-[0-9a-f]{12}$/;

export type SplitVersionMap = Record<string, string | null>;

export type MalformedSplit = {
  dataset: string;
  version: string;
};

/** Drop malformed versions before resolve so one bad value does not blank every dataset. */
export function splitResolveRequest(splits: SplitVersionMap | null | undefined): {
  request: SplitVersionMap;
  malformed: MalformedSplit[];
} {
  const request: SplitVersionMap = {};
  const malformed: MalformedSplit[] = [];
  for (const [dataset, version] of Object.entries(splits ?? {})) {
    if (version == null || String(version).trim() === "") {
      request[dataset] = null;
      continue;
    }
    const text = String(version).trim();
    if (!SPLIT_VERSION.test(text)) {
      malformed.push({ dataset, version: text });
      request[dataset] = null;
      continue;
    }
    request[dataset] = text;
  }
  return { request, malformed };
}

export function missingSplitWarnings(malformed: MalformedSplit[]): {
  dataset: string;
  code: string;
  message: string;
}[] {
  return malformed.map((item) => ({
    dataset: item.dataset,
    code: "missing_version",
    message: `split ${item.version} no longer exists`,
  }));
}
