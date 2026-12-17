import type { BookSection } from "../types";
import { alignKey, sectionNodeId } from "./bookTree";

export type Presence = "both" | "added" | "deleted";

export type UnionSection = {
  id: string;
  display: BookSection;
  left: BookSection | null;
  right: BookSection | null;
  presence: Presence;
};

function keyOf(section: BookSection): string {
  return alignKey(section);
}

export function indexByAlignKey(sections: BookSection[]): Map<string, BookSection> {
  const map = new Map<string, BookSection>();
  for (const section of sections) {
    map.set(keyOf(section), section);
  }
  return map;
}

export function mergeVersionSections(left: BookSection[], right: BookSection[]): UnionSection[] {
  const rightKeys = new Set(right.map(keyOf));
  const leftByKey = indexByAlignKey(left);
  const merged: UnionSection[] = [];
  const emittedDeleted = new Set<string>();
  let leftPtr = 0;

  const push = (leftSection: BookSection | null, rightSection: BookSection | null) => {
    const display = rightSection ?? leftSection;
    if (!display) {
      return;
    }
    const presence: Presence = leftSection && rightSection ? "both" : rightSection ? "added" : "deleted";
    merged.push({
      id: sectionNodeId(display),
      display,
      left: leftSection,
      right: rightSection,
      presence,
    });
  };

  for (const rightSection of right) {
    const rightKey = keyOf(rightSection);
    while (leftPtr < left.length) {
      const leftKey = keyOf(left[leftPtr]);
      if (leftKey === rightKey) {
        leftPtr += 1;
        break;
      }
      if (rightKeys.has(leftKey)) {
        break;
      }
      if (!emittedDeleted.has(leftKey)) {
        push(left[leftPtr], null);
        emittedDeleted.add(leftKey);
      }
      leftPtr += 1;
    }
    push(leftByKey.get(rightKey) ?? null, rightSection);
  }

  while (leftPtr < left.length) {
    const leftKey = keyOf(left[leftPtr]);
    if (!rightKeys.has(leftKey) && !emittedDeleted.has(leftKey)) {
      push(left[leftPtr], null);
    }
    leftPtr += 1;
  }

  return merged;
}

export function lookupAligned(
  sections: BookSection[] | undefined,
  target: BookSection,
): BookSection | null {
  if (!sections?.length) {
    return null;
  }
  const key = keyOf(target);
  return sections.find((section) => keyOf(section) === key) ?? null;
}

export function resolveComparedSides(
  section: BookSection,
  union: UnionSection | undefined,
  leftSections: BookSection[] | undefined,
  rightSections: BookSection[] | undefined,
  rightVersion: string,
): { left: BookSection | null; right: BookSection | null } {
  const left = union?.left ?? lookupAligned(leftSections, section);
  const alignedRight = union?.right ?? lookupAligned(rightSections, section);
  if (alignedRight) {
    return { left, right: alignedRight };
  }
  if (union?.presence === "deleted" || (left && !alignedRight)) {
    return { left, right: null };
  }
  const sectionVersion = (section.metadata.version || "").trim();
  if (sectionVersion && sectionVersion === rightVersion) {
    return { left, right: section };
  }
  if (sectionVersion && sectionVersion !== rightVersion) {
    return { left: left ?? section, right: null };
  }
  return { left, right: section };
}
