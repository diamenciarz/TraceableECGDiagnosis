import type { BookFile, BookSection } from "../types";
import { buildSearchSnippet, sectionParagraphs, stringifyDetails } from "./bookText";
import { sectionNodeId } from "./bookTree";
import {
  isVisitMessage,
  joinVisitSearchFields,
  visitFieldAnchorBase,
  visitFromMessage,
  visitSearchFields,
  VISIT_SEARCH_FIELD_ORDER,
  type VisitSearchField,
  type VisitSearchFieldKind,
} from "./sectionReasoning";

export type SearchResult = {
  key: string;
  sectionId: string;
  sectionIndex: number;
  snippet: string;
  matchField: "title" | "content" | "reasoning";
  matchStart: number;
  paragraphIndex?: number;
  reasoningMessageIndex?: number;
  reasoningPart?: "content" | "details" | VisitSearchFieldKind;
};

export type ReasoningSearchMode = "exclude" | "include" | "only";

const DATE_DETAIL_KEYS = new Set([
  "updated_at",
  "created_at",
  "timestamp",
  "date",
  "time",
]);

export function sectionsForSearch(files: BookFile[]): BookSection[] {
  const sections: BookSection[] = [];
  for (const file of files) {
    if (file.sections?.length) {
      sections.push(...file.sections);
    }
  }
  return sections;
}

export function findQueryMatches(
  haystack: string,
  normalizedQuery: string,
): Array<{ start: number; length: number }> {
  if (!normalizedQuery) {
    return [];
  }
  const lower = haystack.toLowerCase();
  const matches: Array<{ start: number; length: number }> = [];
  let from = 0;
  while (from < lower.length) {
    const start = lower.indexOf(normalizedQuery, from);
    if (start === -1) {
      break;
    }
    matches.push({ start, length: normalizedQuery.length });
    from = start + normalizedQuery.length;
  }
  return matches;
}

export function overlapInField(
  fieldStart: number,
  fieldEnd: number,
  match: { start: number; length: number },
): { start: number; length: number } | null {
  const overlapStart = Math.max(fieldStart, match.start);
  const overlapEnd = Math.min(fieldEnd, match.start + match.length);
  if (overlapEnd <= overlapStart) {
    return null;
  }
  return { start: overlapStart - fieldStart, length: overlapEnd - overlapStart };
}

export function fieldOverlapsForMatches(
  fieldStart: number,
  fieldEnd: number,
  matches: Array<{ start: number; length: number }>,
): Array<{ start: number; length: number }> {
  const ranges: Array<{ start: number; length: number }> = [];
  for (const match of matches) {
    const overlap = overlapInField(fieldStart, fieldEnd, match);
    if (overlap) {
      ranges.push(overlap);
    }
  }
  return ranges;
}

function stringifySearchableDetails(details: Record<string, unknown>): string {
  const filtered = Object.fromEntries(
    Object.entries(details ?? {}).filter(([key]) => !DATE_DETAIL_KEYS.has(key)),
  );
  return stringifyDetails(filtered);
}

function pushMatches(
  results: SearchResult[],
  text: string,
  normalizedQuery: string,
  base: Omit<SearchResult, "key" | "snippet" | "matchStart"> & { keyPrefix: string },
) {
  const matches = findQueryMatches(text, normalizedQuery);
  for (const match of matches) {
    results.push({
      ...base,
      key: `${base.keyPrefix}-${match.start}`,
      snippet: buildSearchSnippet(text, match.start, match.length),
      matchStart: match.start,
    });
  }
}

function collectVisitSearchResults(
  sectionId: string,
  sectionIndex: number,
  visitIndex: number,
  fields: VisitSearchField[],
  normalizedQuery: string,
): SearchResult[] {
  const joined = joinVisitSearchFields(fields);
  const matches = findQueryMatches(joined.haystack, normalizedQuery);
  const results: SearchResult[] = [];
  for (const match of matches) {
    const firstField = joined.ranges.find((range) => overlapInField(range.start, range.end, match));
    if (!firstField) {
      continue;
    }
    const local = overlapInField(firstField.start, firstField.end, match);
    if (!local) {
      continue;
    }
    results.push({
      key: `${visitFieldAnchorBase(sectionId, visitIndex, firstField.field)}-${local.start}`,
      sectionId,
      sectionIndex,
      snippet: buildSearchSnippet(joined.haystack, match.start, match.length),
      matchField: "reasoning",
      matchStart: match.start,
      reasoningMessageIndex: visitIndex,
      reasoningPart: firstField.field.kind,
    });
  }
  return results;
}

export function compareSearchResults(left: SearchResult, right: SearchResult): number {
  if (left.sectionIndex !== right.sectionIndex) {
    return left.sectionIndex - right.sectionIndex;
  }
  if (left.sectionId !== right.sectionId) {
    if (left.sectionId < right.sectionId) return -1;
    if (left.sectionId > right.sectionId) return 1;
  }

  if (left.matchField !== right.matchField) {
    const fieldOrder: Record<SearchResult["matchField"], number> = {
      title: 0,
      content: 1,
      reasoning: 2,
    };
    return fieldOrder[left.matchField] - fieldOrder[right.matchField];
  }

  if (left.paragraphIndex !== right.paragraphIndex) {
    return (left.paragraphIndex ?? -1) - (right.paragraphIndex ?? -1);
  }

  if (left.reasoningMessageIndex !== right.reasoningMessageIndex) {
    return (left.reasoningMessageIndex ?? -1) - (right.reasoningMessageIndex ?? -1);
  }

  if (left.reasoningPart !== right.reasoningPart) {
    const partOrder = (part: SearchResult["reasoningPart"]): number => {
      if (!part) {
        return 99;
      }
      if (part in VISIT_SEARCH_FIELD_ORDER) {
        return VISIT_SEARCH_FIELD_ORDER[part as VisitSearchFieldKind];
      }
      if (part === "content") {
        return 20;
      }
      if (part === "details") {
        return 21;
      }
      return 99;
    };
    return partOrder(left.reasoningPart) - partOrder(right.reasoningPart);
  }

  return left.matchStart - right.matchStart;
}

export function collectSectionSearchResults(
  section: BookSection,
  normalizedQuery: string,
  includeBookText: boolean,
  includeReasoning: boolean,
): SearchResult[] {
  const sectionIndex = section.metadata.index;
  const sectionId = sectionNodeId(section);
  const results: SearchResult[] = [];

  if (includeBookText) {
    const title = section.metadata.title ?? "";
    pushMatches(results, title, normalizedQuery, {
      keyPrefix: `${sectionId}-title`,
      sectionId,
      sectionIndex,
      matchField: "title",
    });

    const paragraphs = sectionParagraphs(section.page_content ?? "");
    for (let paragraphIndex = 0; paragraphIndex < paragraphs.length; paragraphIndex += 1) {
      pushMatches(results, paragraphs[paragraphIndex], normalizedQuery, {
        keyPrefix: `${sectionId}-content-${paragraphIndex}`,
        sectionId,
        sectionIndex,
        matchField: "content",
        paragraphIndex,
      });
    }
  }

  if (includeReasoning) {
    const reasoningMessages = section.agent_reasoning ?? [];
    const allVisits = reasoningMessages.length > 0 && reasoningMessages.every(isVisitMessage);
    if (allVisits) {
      reasoningMessages.forEach((message, visitIndex) => {
        results.push(
          ...collectVisitSearchResults(
            sectionId,
            sectionIndex,
            visitIndex,
            visitSearchFields(visitFromMessage(message)),
            normalizedQuery,
          ),
        );
      });
      return results;
    }

    for (let reasoningMessageIndex = 0; reasoningMessageIndex < reasoningMessages.length; reasoningMessageIndex += 1) {
      const reasoningMessage = reasoningMessages[reasoningMessageIndex];
      const reasoningContent = (reasoningMessage.content ?? "").toString();
      pushMatches(results, reasoningContent, normalizedQuery, {
        keyPrefix: `${sectionId}-reasoning-content-${reasoningMessageIndex}`,
        sectionId,
        sectionIndex,
        matchField: "reasoning",
        reasoningMessageIndex,
        reasoningPart: "content",
      });

      const detailsRaw = stringifySearchableDetails(reasoningMessage.details ?? {});
      pushMatches(results, detailsRaw, normalizedQuery, {
        keyPrefix: `${sectionId}-reasoning-details-${reasoningMessageIndex}`,
        sectionId,
        sectionIndex,
        matchField: "reasoning",
        reasoningMessageIndex,
        reasoningPart: "details",
      });
    }
  }

  return results;
}
