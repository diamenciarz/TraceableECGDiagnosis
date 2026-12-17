import type { ReactNode } from "react";

export type SelectionTreeActionIcon = "edit" | "delete" | "broom" | "add";

export type SelectionTreeAction = {
  label: string;
  testId?: string;
  onClick: () => void;
  icon?: SelectionTreeActionIcon;
  danger?: boolean;
};

export type SelectionTreeItem = {
  key: string;
  label: string;
  value?: string;
  children?: SelectionTreeItem[];
  disabled?: boolean;
  note?: string;
  emptyMessage?: string;
  folderTestId?: string;
  toggleTestId?: string;
  leafTestId?: string;
  action?: SelectionTreeAction;
  actions?: SelectionTreeAction[];
  /** Optional row body. Defaults to `label`. */
  content?: ReactNode;
};

export function isSelectionFolder(item: SelectionTreeItem): boolean {
  return item.children !== undefined;
}

export function collectFolderKeys(items: SelectionTreeItem[]): Set<string> {
  const keys = new Set<string>();
  function walk(list: SelectionTreeItem[]) {
    for (const item of list) {
      if (isSelectionFolder(item)) {
        keys.add(item.key);
        walk(item.children ?? []);
      }
    }
  }
  walk(items);
  return keys;
}

export function descendantFolderKeys(item: SelectionTreeItem): string[] {
  const keys: string[] = [];
  for (const child of item.children ?? []) {
    if (isSelectionFolder(child)) {
      keys.push(child.key, ...descendantFolderKeys(child));
    }
  }
  return keys;
}

function collectAncestors(items: SelectionTreeItem[], selectedValue: string, trail: string[] = []): string[] | null {
  for (const item of items) {
    if (item.value === selectedValue) {
      return trail;
    }
    if (item.children) {
      const found = collectAncestors(item.children, selectedValue, [...trail, item.key]);
      if (found) {
        return found;
      }
    }
  }
  return null;
}

export function revealKeysForValue(items: SelectionTreeItem[], selectedValue: string): string[] {
  return collectAncestors(items, selectedValue) ?? [];
}

export function defaultExpandedKeys(items: SelectionTreeItem[], selectedValue: string): Set<string> {
  const keys = new Set<string>();
  for (const item of items) {
    if (isSelectionFolder(item)) {
      keys.add(item.key);
    }
  }
  const ancestors = collectAncestors(items, selectedValue);
  if (ancestors) {
    for (const key of ancestors) {
      keys.add(key);
    }
  }
  return keys;
}

export function itemsFromPaths(paths: string[]): SelectionTreeItem[] {
  type Mutable = { name: string; key: string; path?: string; children: Map<string, Mutable> };
  const root = new Map<string, Mutable>();

  function normalize(path: string): string {
    return path.replace(/\\/g, "/").replace(/^\/+/, "").replace(/\/+$/, "");
  }

  for (const raw of paths) {
    const path = normalize(raw);
    if (!path) {
      continue;
    }
    const parts = path.split("/").filter(Boolean);
    let level = root;
    let prefix = "";
    for (let index = 0; index < parts.length; index += 1) {
      const name = parts[index];
      prefix = prefix ? `${prefix}/${name}` : name;
      let node = level.get(name);
      if (!node) {
        node = { name, key: prefix, children: new Map() };
        level.set(name, node);
      }
      if (index === parts.length - 1) {
        node.path = path;
      }
      level = node.children;
    }
  }

  function freeze(map: Map<string, Mutable>): SelectionTreeItem[] {
    return [...map.values()]
      .sort((left, right) => {
        const leftLeaf = left.children.size === 0 ? 1 : 0;
        const rightLeaf = right.children.size === 0 ? 1 : 0;
        if (leftLeaf !== rightLeaf) {
          return leftLeaf - rightLeaf;
        }
        return left.name.localeCompare(right.name);
      })
      .map((node) => {
        if (node.children.size === 0 && node.path) {
          return { key: node.key, label: node.name, value: node.path };
        }
        return {
          key: node.key,
          label: node.name,
          children: freeze(node.children),
        };
      });
  }

  return freeze(root);
}
