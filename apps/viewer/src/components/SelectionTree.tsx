import { useEffect, useState } from "react";

import {
  collectFolderKeys,
  defaultExpandedKeys,
  descendantFolderKeys,
  isSelectionFolder,
  revealKeysForValue,
  type SelectionTreeAction,
  type SelectionTreeItem,
} from "../utils/selectionTree";
import { FoldAllButtons } from "./FoldAllButtons";
import { FolderToggle } from "./FolderToggle";
import { Icon, iconNameForTreeAction } from "./kit/Icon";

type SelectionTreeProps = {
  items: SelectionTreeItem[];
  selectedValue: string;
  onSelect: (value: string) => void;
  testIdPrefix: string;
  emptyLabel?: string;
  className?: string;
};

export function SelectionTree({
  items,
  selectedValue,
  onSelect,
  testIdPrefix,
  emptyLabel = "Nothing to select",
  className,
}: SelectionTreeProps) {
  const [expandedKeys, setExpandedKeys] = useState<Set<string>>(() => (
    defaultExpandedKeys(items, selectedValue)
  ));

  useEffect(() => {
    setExpandedKeys((current) => {
      const defaults = defaultExpandedKeys(items, selectedValue);
      if (current.size === 0) {
        return defaults;
      }
      const valid = collectFolderKeys(items);
      const next = new Set<string>();
      for (const key of current) {
        if (valid.has(key)) {
          next.add(key);
        }
      }
      for (const key of revealKeysForValue(items, selectedValue)) {
        next.add(key);
      }
      const resolved = next.size > 0 ? next : defaults;
      if (resolved.size === current.size) {
        let same = true;
        for (const key of resolved) {
          if (!current.has(key)) {
            same = false;
            break;
          }
        }
        if (same) {
          return current;
        }
      }
      return resolved;
    });
  }, [items, selectedValue]);

  function isExpanded(key: string): boolean {
    return expandedKeys.has(key);
  }

  function setKey(key: string, expanded: boolean, extra?: Iterable<string>) {
    setExpandedKeys((current) => {
      const next = new Set(current);
      if (expanded) {
        next.add(key);
        if (extra) {
          for (const item of extra) {
            next.add(item);
          }
        }
      } else {
        next.delete(key);
        if (extra) {
          for (const item of extra) {
            next.delete(item);
          }
        }
      }
      return next;
    });
  }

  function toggleFolder(item: SelectionTreeItem, shiftKey: boolean) {
    const expanded = isExpanded(item.key);
    if (shiftKey) {
      setKey(item.key, !expanded, descendantFolderKeys(item));
      return;
    }
    setKey(item.key, !expanded);
  }

  function foldAll() {
    setExpandedKeys(new Set());
  }

  function unfoldAll() {
    setExpandedKeys(collectFolderKeys(items));
  }

  function leafActions(item: SelectionTreeItem): SelectionTreeAction[] {
    return [...(item.actions ?? []), ...(item.action ? [item.action] : [])];
  }

  function renderItem(item: SelectionTreeItem) {
    if (!isSelectionFolder(item)) {
      const selected = Boolean(item.value) && item.value === selectedValue;
      return (
        <div
          key={item.key}
          className={`signal-browser-row ${item.disabled ? "is-corrupt" : ""} ${selected ? "is-selected" : ""}`}
          role="treeitem"
        >
          {item.value && !item.disabled ? (
            <button
              type="button"
              className="signal-browser-name"
              data-testid={item.leafTestId ?? `${testIdPrefix}-file-${item.value}`}
              aria-label={item.content ? item.label : undefined}
              onClick={() => onSelect(item.value as string)}
            >
              {item.content ?? item.label}
            </button>
          ) : (
            <span className="signal-browser-name is-disabled">
              {item.content ?? item.label}
              {item.note ? <em> {item.note}</em> : null}
            </span>
          )}
          {leafActions(item).length > 0 ? (
            <div className="signal-browser-actions">
              {leafActions(item).map((action) => (
                <TreeActionButton key={action.testId ?? action.label} action={action} />
              ))}
            </div>
          ) : null}
        </div>
      );
    }

    const expanded = isExpanded(item.key);
    const selected = Boolean(item.value) && item.value === selectedValue;
    const actions = leafActions(item);
    return (
      <div
        key={item.key}
        className="signal-browser-node"
        role="treeitem"
        aria-expanded={expanded}
        data-testid={item.folderTestId ?? `${testIdPrefix}-folder-${item.key}`}
      >
        <FolderToggle
          expanded={expanded}
          label={item.label}
          content={item.content}
          testId={item.toggleTestId ?? `${testIdPrefix}-toggle-${item.key}`}
          onToggle={(shiftKey) => toggleFolder(item, shiftKey)}
          selected={selected}
          onSelect={item.value && !item.disabled ? () => onSelect(item.value as string) : undefined}
          selectTestId={item.leafTestId ?? (item.value ? `${testIdPrefix}-file-${item.value}` : undefined)}
          trailing={actions.length > 0 ? (
            <div className="signal-browser-actions">
              {actions.map((action) => (
                <TreeActionButton key={action.testId ?? action.label} action={action} />
              ))}
            </div>
          ) : null}
        />
        {expanded && (
          <div className="signal-browser-children" role="group">
            {(item.children ?? []).length === 0 ? (
              <p className="signal-browser-empty">{item.emptyMessage ?? emptyLabel}</p>
            ) : (
              item.children?.map((child) => renderItem(child))
            )}
          </div>
        )}
      </div>
    );
  }

  if (items.length === 0) {
    return (
      <div className={`selection-tree ${className ?? ""}`.trim()}>
        <p className="selection-tree-empty">{emptyLabel}</p>
      </div>
    );
  }

  const folderCount = collectFolderKeys(items).size;

  return (
    <div className={`selection-tree ${className ?? ""}`.trim()}>
      {folderCount > 0 ? (
        <div className="selection-tree-tools">
          <FoldAllButtons
            onFoldAll={foldAll}
            onUnfoldAll={unfoldAll}
            foldTestId={`${testIdPrefix}-fold-all`}
            unfoldTestId={`${testIdPrefix}-unfold-all`}
          />
        </div>
      ) : null}
      <div className="selection-tree-list signal-browser-tree" role="tree">
        {items.map((item) => renderItem(item))}
      </div>
    </div>
  );
}

function TreeActionButton({ action }: { action: SelectionTreeAction }) {
  if (!action.icon) {
    return (
      <button
        type="button"
        className="signal-browser-reset"
        data-testid={action.testId}
        onClick={action.onClick}
      >
        {action.label}
      </button>
    );
  }
  return (
    <button
      type="button"
      className={`source-extractor-icon-btn${action.danger ? " is-danger" : ""}`}
      data-testid={action.testId}
      aria-label={action.label}
      title={action.label}
      onClick={action.onClick}
    >
      {action.icon ? (() => {
        const name = iconNameForTreeAction(action.icon);
        return name ? <Icon name={name} label={action.label} showLabel={false} /> : null;
      })() : null}
    </button>
  );
}
