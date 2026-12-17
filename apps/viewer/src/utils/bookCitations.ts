import type { BookFile, BookReferenceIndex, BookCitationLocation, BookSection } from "../types";
import { sectionNodeId } from "./bookTree";

export const CITE_PATTERN = /\\cite\{([^}]*)\}/g;
export const ARTICLE_PATTERN = /\\article\{(\d+)\}/g;
export const BOOK_MARKUP_PATTERN = /(\\cite\{[^}]*\}|\\article\{\d+\})/g;

export type BookMarkupPart =
  | { kind: "text"; text: string }
  | { kind: "cite"; ids: string[]; raw: string }
  | { kind: "article"; id: string; raw: string };

export function parseCiteIds(body: string): string[] {
  return String(body)
    .split(",")
    .map((part) => part.trim())
    .filter(Boolean);
}

export function parseBookMarkup(text: string): BookMarkupPart[] {
  const parts: BookMarkupPart[] = [];
  const source = String(text ?? "");
  const pattern = new RegExp(BOOK_MARKUP_PATTERN.source, "g");
  let cursor = 0;
  let match = pattern.exec(source);
  while (match) {
    if (match.index > cursor) {
      parts.push({ kind: "text", text: source.slice(cursor, match.index) });
    }
    const raw = match[0];
    const citeBody = raw.match(/^\\cite\{([^}]*)\}$/);
    const articleBody = raw.match(/^\\article\{(\d+)\}$/);
    if (citeBody) {
      parts.push({ kind: "cite", ids: parseCiteIds(citeBody[1] ?? ""), raw });
    } else if (articleBody) {
      parts.push({ kind: "article", id: articleBody[1] ?? "", raw });
    } else {
      parts.push({ kind: "text", text: raw });
    }
    cursor = match.index + raw.length;
    match = pattern.exec(source);
  }
  if (cursor < source.length) {
    parts.push({ kind: "text", text: source.slice(cursor) });
  }
  return parts;
}

function locationFromSection(section: BookSection): BookCitationLocation {
  return {
    section_id: sectionNodeId(section),
    title: section.metadata.title,
    heading_path: section.metadata.heading_path,
    index: section.metadata.index,
    file_name: section.metadata.file_name,
    version: section.metadata.version,
  };
}

export function emptyReferenceIndex(): BookReferenceIndex {
  return { articles: {}, cited_from: {} };
}

export function buildReferenceIndex(sections: BookSection[]): BookReferenceIndex {
  const articles: Record<string, BookCitationLocation> = {};
  const citedFrom: Record<string, BookCitationLocation[]> = {};
  const seen: Record<string, Set<string>> = {};

  for (const section of sections) {
    const location = locationFromSection(section);
    const content = section.page_content ?? "";
    for (const match of content.matchAll(ARTICLE_PATTERN)) {
      const id = match[1];
      if (id && !articles[id]) {
        articles[id] = location;
      }
    }
    for (const match of content.matchAll(CITE_PATTERN)) {
      for (const id of parseCiteIds(match[1] ?? "")) {
        const used = seen[id] ?? new Set<string>();
        seen[id] = used;
        if (used.has(location.section_id)) {
          continue;
        }
        used.add(location.section_id);
        (citedFrom[id] ??= []).push(location);
      }
    }
  }

  return { articles, cited_from: citedFrom };
}

export function referenceIndexFor(
  file: BookFile | undefined,
  version: string | undefined,
  fallbackSections: BookSection[],
): BookReferenceIndex {
  const selectedVersion = version || file?.version || "";
  const provided = selectedVersion ? file?.references_by_version?.[selectedVersion] : undefined;
  if (provided && (Object.keys(provided.articles).length || Object.keys(provided.cited_from).length)) {
    return provided;
  }
  const versionSections = (
    selectedVersion && file?.sections_by_version?.[selectedVersion]
  ) || file?.sections || fallbackSections;
  return buildReferenceIndex(versionSections);
}

export function articleAnchorId(fileName: string, version: string, articleId: string): string {
  return `book-article-${fileName}-${version}-${articleId}`;
}

function sectionMatchesSource(section: BookSection, sourceId: string): boolean {
  const needle = sourceId.trim();
  if (!needle) {
    return false;
  }
  if ((section.metadata.source_id || "").trim() === needle) {
    return true;
  }
  const tail = needle.split("/").pop() ?? needle;
  const sourceTail = (section.metadata.source_id || "").split("/").pop() ?? "";
  if (tail && (sourceTail === tail || String(section.metadata.index) === tail)) {
    return true;
  }
  return false;
}

function findSourceSection(
  book: { sections: BookSection[]; documents?: BookFile[] },
  sourceId: string | null | undefined,
): BookSection | null {
  const needle = (sourceId || "").trim();
  if (!needle) {
    return null;
  }
  const pools: BookSection[] = [
    ...book.sections,
    ...(book.documents ?? []).flatMap((file) => file.sections),
  ];
  return pools.find((section) => sectionMatchesSource(section, needle)) ?? null;
}

export function findArticleLocation(
  book: { sections: BookSection[]; documents?: BookFile[] } | null | undefined,
  articleId: string,
  options?: {
    sourceId?: string | null;
    fileName?: string | null;
    version?: string | null;
  },
): BookCitationLocation | null {
  if (!book) {
    return null;
  }
  const id = articleId.trim();
  if (!id) {
    return null;
  }

  const sourceSection = findSourceSection(book, options?.sourceId);
  const fileName = (options?.fileName || sourceSection?.metadata.file_name || "").trim();
  const version = (options?.version || sourceSection?.metadata.version || "").trim();
  const documents = book.documents ?? [];

  const lookup = (file: BookFile | undefined, fileVersion: string | undefined, fallback: BookSection[]) => {
    const index = referenceIndexFor(file, fileVersion, fallback);
    return index.articles[id] ?? null;
  };

  if (fileName) {
    const file = documents.find((item) => item.file_name === fileName);
    const versionSections = (
      (version && file?.sections_by_version?.[version])
      || file?.sections
      || book.sections.filter((section) => (section.metadata.file_name || "") === fileName)
    );
    const match = lookup(file, version || file?.version, versionSections);
    if (match) {
      return match;
    }
  }

  for (const file of documents) {
    const match = lookup(file, file.version, file.sections);
    if (match) {
      return match;
    }
  }

  return buildReferenceIndex(book.sections).articles[id] ?? null;
}
