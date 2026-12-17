import type { BookSection } from "../types";

export type SectionTree = {
  sectionById: Map<string, BookSection>;
  childrenById: Map<string, string[]>;
  parentById: Map<string, string | null>;
  rootIds: string[];
  collectDescendants: (sectionId: string) => string[];
};

export function fileRootId(fileName: string): string {
  return `file:${fileName}`;
}

export function isFileRootId(sectionId: string): boolean {
  return sectionId.startsWith("file:");
}

export function fileNameFromRootId(sectionId: string): string {
  return sectionId.startsWith("file:") ? sectionId.slice("file:".length) : sectionId;
}

export function sectionNodeId(section: BookSection): string {
  const sourceId = (section.metadata.source_id || "").trim();
  if (sourceId) {
    return sourceId;
  }
  const fileName = section.metadata.file_name || "";
  const version = section.metadata.version || "";
  return `${fileName}/${version}/${section.metadata.index}`;
}

export function alignKey(section: BookSection): string {
  const path = (section.metadata.heading_path || "").trim();
  if (path) {
    return path;
  }
  return `#${section.metadata.index}`;
}

export function createSectionTree(sections: BookSection[]): SectionTree {
  const sectionById = new Map<string, BookSection>();
  const childrenById = new Map<string, string[]>();
  const parentById = new Map<string, string | null>();
  const rootIds: string[] = [];
  const stack: Array<{ id: string; level: number }> = [];

  for (const section of sections) {
    const sectionId = sectionNodeId(section);
    const level = Math.max(1, Number(section.metadata.heading_level || 1));

    sectionById.set(sectionId, section);
    childrenById.set(sectionId, []);

    while (stack.length && stack[stack.length - 1].level >= level) {
      stack.pop();
    }

    let parentId: string | null = null;
    for (let i = stack.length - 1; i >= 0; i -= 1) {
      if (stack[i].level === level - 1) {
        parentId = stack[i].id;
        break;
      }
    }

    if (parentId === null && stack.length > 0) {
      parentId = stack[stack.length - 1].id;
    }

    parentById.set(sectionId, parentId);
    if (parentId === null) {
      rootIds.push(sectionId);
    } else {
      const siblings = childrenById.get(parentId);
      if (siblings) {
        siblings.push(sectionId);
      } else {
        childrenById.set(parentId, [sectionId]);
      }
    }

    stack.push({ id: sectionId, level });
  }

  const collectDescendants = (sectionId: string): string[] => {
    const descendants: string[] = [];
    const queue = [...(childrenById.get(sectionId) ?? [])];

    while (queue.length) {
      const current = queue.shift();
      if (current === undefined) continue;
      descendants.push(current);
      queue.push(...(childrenById.get(current) ?? []));
    }

    return descendants;
  };

  return {
    sectionById,
    childrenById,
    parentById,
    rootIds,
    collectDescendants,
  };
}
