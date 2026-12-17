import { useMemo } from "react";

import { useEscapeToClose } from "../hooks/useEscapeToClose";
import { itemsFromPaths, type SelectionTreeItem } from "../utils/selectionTree";
import { SelectionTree } from "./SelectionTree";

type GraphBrowserDialogProps = {
  open: boolean;
  graphs: string[];
  selectedGraphPath: string;
  title?: string;
  emptyLabel?: string;
  allowEmpty?: boolean;
  onSelect: (graphPath: string) => void;
  onClose: () => void;
};

export function GraphBrowserDialog({
  open,
  graphs,
  selectedGraphPath,
  title = "Open Knowledge Base",
  emptyLabel = "No graphs",
  allowEmpty = false,
  onSelect,
  onClose,
}: GraphBrowserDialogProps) {
  const items = useMemo((): SelectionTreeItem[] => {
    const tree = itemsFromPaths(graphs);
    if (!allowEmpty) {
      return tree;
    }
    return [
      {
        key: "empty",
        label: "Empty graph",
        value: "empty",
        leafTestId: "graph-browser-empty",
      },
      ...tree,
    ];
  }, [graphs, allowEmpty]);
  useEscapeToClose(open, onClose);
  if (!open) {
    return null;
  }

  return (
    <div
      className="signal-settings-backdrop"
      role="presentation"
      onClick={onClose}
      data-testid="graph-browser-backdrop"
    >
      <div
        className="signal-browser-dialog"
        role="dialog"
        aria-labelledby="graph-browser-title"
        aria-modal="true"
        data-testid="graph-browser-dialog"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="signal-settings-modal-header">
          <h2 id="graph-browser-title">{title}</h2>
          <button type="button" className="signal-settings-close" aria-label="Close graph browser" onClick={onClose}>
            ×
          </button>
        </div>
        <SelectionTree
          items={items}
          selectedValue={selectedGraphPath}
          testIdPrefix="graph-browser"
          emptyLabel={emptyLabel}
          onSelect={(path) => {
            onSelect(path);
            onClose();
          }}
        />
      </div>
    </div>
  );
}
