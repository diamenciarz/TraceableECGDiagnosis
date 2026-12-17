import type { ExtractorSource } from "../services/api";

export type BuilderSourceSelection = {
  selected: string;
  versions: Record<string, string>;
  enabled: string[];
};

export function resolveSourceVersion(
  item: Pick<ExtractorSource, "versions" | "latest_version">,
  saved?: string,
): string {
  if (saved && item.versions.includes(saved)) {
    return saved;
  }
  if (item.latest_version && item.versions.includes(item.latest_version)) {
    return item.latest_version;
  }
  return item.versions[item.versions.length - 1] || "";
}

export function sanitizeBuilderSourceSelection(
  sources: ExtractorSource[],
  selected: string,
  versions: Record<string, string>,
  enabled: string[] | undefined,
): BuilderSourceSelection {
  const names = new Set(sources.map((item) => item.name));
  const nextVersions: Record<string, string> = {};
  for (const item of sources) {
    const version = resolveSourceVersion(item, versions[item.name]);
    if (version) {
      nextVersions[item.name] = version;
    }
  }
  const nextEnabled = enabled === undefined
    ? sources.map((item) => item.name)
    : enabled.filter((name) => names.has(name));
  const nextSelected = names.has(selected)
    ? selected
    : nextEnabled[0] || sources[0]?.name || "";
  return { selected: nextSelected, versions: nextVersions, enabled: nextEnabled };
}
