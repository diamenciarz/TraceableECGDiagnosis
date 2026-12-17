import { useCallback, useState } from "react";

export type FoldToggleOptions = {
  recursive?: boolean;
  descendants?: Iterable<string>;
};

export function sameFoldSet(left: ReadonlySet<string>, right: ReadonlySet<string>): boolean {
  if (left === right) {
    return true;
  }
  if (left.size !== right.size) {
    return false;
  }
  for (const id of left) {
    if (!right.has(id)) {
      return false;
    }
  }
  return true;
}

export function applyFoldToggle(
  current: ReadonlySet<string>,
  id: string,
  options: FoldToggleOptions = {},
): Set<string> {
  const next = new Set(current);
  const open = next.has(id);
  const extras = options.recursive ? options.descendants : undefined;
  if (open) {
    next.delete(id);
    if (extras) {
      for (const extra of extras) {
        next.delete(extra);
      }
    }
  } else {
    next.add(id);
    if (extras) {
      for (const extra of extras) {
        next.add(extra);
      }
    }
  }
  return next;
}

export function collectTreeIds<T>(
  nodes: readonly T[],
  getId: (node: T) => string,
  getChildren: (node: T) => readonly T[] | undefined,
): string[] {
  const ids: string[] = [];
  function walk(list: readonly T[]) {
    for (const node of list) {
      ids.push(getId(node));
      const children = getChildren(node);
      if (children?.length) {
        walk(children);
      }
    }
  }
  walk(nodes);
  return ids;
}

export function collectDescendantIds<T>(
  nodes: readonly T[],
  id: string,
  getId: (node: T) => string,
  getChildren: (node: T) => readonly T[] | undefined,
): string[] {
  function find(list: readonly T[]): T | null {
    for (const node of list) {
      if (getId(node) === id) {
        return node;
      }
      const children = getChildren(node);
      if (children?.length) {
        const found = find(children);
        if (found) {
          return found;
        }
      }
    }
    return null;
  }
  const node = find(nodes);
  if (!node) {
    return [];
  }
  return collectTreeIds(getChildren(node) ?? [], getId, getChildren);
}

export function useFoldState(initiallyOpen?: Iterable<string> | (() => Iterable<string>)) {
  const [openIds, setOpenIds] = useState<Set<string>>(() => {
    if (initiallyOpen == null) {
      return new Set();
    }
    const seed = typeof initiallyOpen === "function" ? initiallyOpen() : initiallyOpen;
    return new Set(seed);
  });

  const isOpen = useCallback((id: string) => openIds.has(id), [openIds]);

  const toggle = useCallback((id: string, options: FoldToggleOptions = {}) => {
    setOpenIds((current) => applyFoldToggle(current, id, options));
  }, []);

  const foldAll = useCallback(() => {
    setOpenIds((current) => (current.size === 0 ? current : new Set()));
  }, []);

  const unfoldAll = useCallback((ids: Iterable<string>) => {
    setOpenIds((current) => {
      const next = new Set(ids);
      return sameFoldSet(current, next) ? current : next;
    });
  }, []);

  return { openIds, isOpen, toggle, foldAll, unfoldAll, setOpenIds };
}
