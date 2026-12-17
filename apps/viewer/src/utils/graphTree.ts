import {
  defaultExpandedKeys,
  descendantFolderKeys as selectionDescendantFolderKeys,
  itemsFromPaths,
  type SelectionTreeItem,
} from "./selectionTree";

export type GraphTreeNode = {
  name: string;
  key: string;
  graphPath?: string;
  children: GraphTreeNode[];
};

function toGraphNode(item: SelectionTreeItem): GraphTreeNode {
  return {
    name: item.label,
    key: item.key,
    graphPath: item.value,
    children: (item.children ?? []).map(toGraphNode),
  };
}

function fromGraphNode(node: GraphTreeNode): SelectionTreeItem {
  if (node.children.length === 0 && node.graphPath) {
    return { key: node.key, label: node.name, value: node.graphPath };
  }
  return {
    key: node.key,
    label: node.name,
    children: node.children.map(fromGraphNode),
  };
}

export function buildGraphTree(paths: string[]): GraphTreeNode[] {
  return itemsFromPaths(paths).map(toGraphNode);
}

export function isGraphFolder(node: GraphTreeNode): boolean {
  return node.children.length > 0;
}

export function descendantFolderKeys(node: GraphTreeNode): string[] {
  return selectionDescendantFolderKeys(fromGraphNode(node));
}

export function defaultExpandedGraphKeys(nodes: GraphTreeNode[], selectedPath: string): Set<string> {
  return defaultExpandedKeys(nodes.map(fromGraphNode), selectedPath);
}
