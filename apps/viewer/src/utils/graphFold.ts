import { canonicalNodeType, nodeTypeColor } from "../constants";
import type { GraphEdge, GraphNode, GraphResponse } from "../types";
import { filterSourceMap } from "./filterSourceMap";

export const FOLD_COUNTER_TYPE = "FoldCounter";
export const FOLD_COUNTER_ID_PREFIX = "__fold_counter__:";
export const FOLD_PARENT_COUNTER_ID_PREFIX = "__fold_parent_counter__:";
export const FOLD_COUNTER_EDGE_PREFIX = "__fold_counter_edge__:";
export const FOLD_PARENT_COUNTER_EDGE_PREFIX = "__fold_parent_counter_edge__:";

export const FOLD_CHILD_TYPE_ORDER = ["Rule", "ECG", "Patient", "Diagnosis", "Qualifier"] as const;

export const FOLD_COUNTER_SEGMENT_WIDTH = 42;
export const FOLD_COUNTER_HEIGHT = 36;

export type FoldNeighborSide = "children" | "parents";

export type FoldChildTypeCount = {
  type: string;
  count: number;
  childIds: string[];
};

export type FoldSideExpansion = Record<string, string[]>;

export type FoldExpansion = {
  children: FoldSideExpansion;
  parents: FoldSideExpansion;
};

export function emptyFoldExpansion(): FoldExpansion {
  return { children: {}, parents: {} };
}

function normalizeExpansion(expansion: FoldExpansion | undefined | null): FoldExpansion {
  return {
    children: expansion?.children ?? {},
    parents: expansion?.parents ?? {},
  };
}

export type FoldCounterNode = GraphNode & {
  type: typeof FOLD_COUNTER_TYPE;
  attrs: {
    parentId: string;
    side: FoldNeighborSide;
    segments: FoldChildTypeCount[];
  };
};

function emptyGraph(graph: GraphResponse): GraphResponse {
  return {
    ...graph,
    meta: {
      ...graph.meta,
      node_count: 0,
      edge_count: 0,
    },
    nodes: [],
    edges: [],
    source_to_nodes: {},
    source_to_edges: {},
  };
}

export function isFoldCounterId(id: string | null | undefined): boolean {
  return (
    typeof id === "string"
    && (id.startsWith(FOLD_PARENT_COUNTER_ID_PREFIX) || id.startsWith(FOLD_COUNTER_ID_PREFIX))
  );
}

export function foldCounterId(ownerId: string, side: FoldNeighborSide = "children"): string {
  if (side === "parents") {
    return `${FOLD_PARENT_COUNTER_ID_PREFIX}${ownerId}`;
  }
  return `${FOLD_COUNTER_ID_PREFIX}${ownerId}`;
}

export function foldCounterParentId(counterId: string): string | null {
  if (counterId.startsWith(FOLD_PARENT_COUNTER_ID_PREFIX)) {
    return counterId.slice(FOLD_PARENT_COUNTER_ID_PREFIX.length) || null;
  }
  if (counterId.startsWith(FOLD_COUNTER_ID_PREFIX)) {
    return counterId.slice(FOLD_COUNTER_ID_PREFIX.length) || null;
  }
  return null;
}

export function foldCounterSide(counterId: string | GraphNode | null | undefined): FoldNeighborSide {
  if (typeof counterId === "string") {
    return counterId.startsWith(FOLD_PARENT_COUNTER_ID_PREFIX) ? "parents" : "children";
  }
  if (counterId && typeof counterId === "object") {
    if (counterId.attrs?.side === "parents" || foldCounterSide(counterId.id) === "parents") {
      return "parents";
    }
  }
  return "children";
}

export function foldCounterEdgeId(ownerId: string, side: FoldNeighborSide = "children"): string {
  if (side === "parents") {
    return `${FOLD_PARENT_COUNTER_EDGE_PREFIX}${ownerId}`;
  }
  return `${FOLD_COUNTER_EDGE_PREFIX}${ownerId}`;
}

export function isFoldCounterNode(node: GraphNode | null | undefined): node is FoldCounterNode {
  return !!node && (node.type === FOLD_COUNTER_TYPE || isFoldCounterId(node.id));
}

/** Existing node a newly unfolded node should spawn away from. */
export function unfoldParentId(
  graph: GraphResponse,
  nodeId: string,
  existingIds: Set<string>,
): string | null {
  const counterParent = foldCounterParentId(nodeId);
  if (counterParent) {
    return counterParent;
  }
  for (const edge of graph.edges) {
    if (isFoldCounterId(edge.to) || isFoldCounterId(edge.from)) {
      continue;
    }
    if (edge.from === nodeId && existingIds.has(edge.to)) {
      return edge.to;
    }
    if (edge.to === nodeId && existingIds.has(edge.from)) {
      return edge.from;
    }
  }
  return null;
}

export function unfoldSpawnSide(
  graph: GraphResponse,
  nodeId: string,
  existingIds: Set<string>,
): FoldNeighborSide {
  if (foldCounterSide(nodeId) === "parents") {
    return "parents";
  }
  if (isFoldCounterId(nodeId)) {
    return "children";
  }
  for (const edge of graph.edges) {
    if (isFoldCounterId(edge.to) || isFoldCounterId(edge.from)) {
      continue;
    }
    if (edge.from === nodeId && existingIds.has(edge.to)) {
      return "children";
    }
    if (edge.to === nodeId && existingIds.has(edge.from)) {
      return "parents";
    }
  }
  return "children";
}

export function counterWidth(
  segmentCount: number,
  segmentWidth: number = FOLD_COUNTER_SEGMENT_WIDTH,
): number {
  return Math.max(1, segmentCount) * segmentWidth;
}

function typeRank(type: string): number {
  const index = FOLD_CHILD_TYPE_ORDER.indexOf(type as (typeof FOLD_CHILD_TYPE_ORDER)[number]);
  return index >= 0 ? index : FOLD_CHILD_TYPE_ORDER.length;
}

function hiddenNeighborSegments(
  groups: FoldChildTypeCount[],
  visibleIds: Set<string>,
): FoldChildTypeCount[] {
  return groups
    .map((group) => {
      const childIds = group.childIds.filter((id) => !visibleIds.has(id));
      return { type: group.type, childIds, count: childIds.length };
    })
    .filter((group) => group.count > 0);
}

export function hiddenChildSegments(
  graph: GraphResponse,
  nodeId: string,
  visibleIds: Set<string>,
): FoldChildTypeCount[] {
  return hiddenNeighborSegments(incomingChildrenByType(graph, nodeId), visibleIds);
}

export function hiddenParentSegments(
  graph: GraphResponse,
  nodeId: string,
  visibleIds: Set<string>,
): FoldChildTypeCount[] {
  return hiddenNeighborSegments(outgoingParentsByType(graph, nodeId), visibleIds);
}

function neighborsByType(
  graph: GraphResponse,
  nodeId: string,
  direction: FoldNeighborSide,
): FoldChildTypeCount[] {
  const nodesById = new Map(graph.nodes.map((node) => [node.id, node]));
  const grouped = new Map<string, string[]>();

  for (const edge of graph.edges) {
    if (isFoldCounterId(edge.from) || isFoldCounterId(edge.to)) {
      continue;
    }
    const neighborId = direction === "children"
      ? (edge.to === nodeId ? edge.from : null)
      : (edge.from === nodeId ? edge.to : null);
    if (!neighborId) {
      continue;
    }
    const neighbor = nodesById.get(neighborId);
    if (!neighbor || isFoldCounterNode(neighbor)) {
      continue;
    }
    const type = canonicalNodeType(neighbor.type);
    const ids = grouped.get(type) ?? [];
    if (!ids.includes(neighbor.id)) {
      ids.push(neighbor.id);
    }
    grouped.set(type, ids);
  }

  return Array.from(grouped.entries())
    .map(([type, childIds]) => ({ type, count: childIds.length, childIds }))
    .sort((left, right) => {
      const rankDelta = typeRank(left.type) - typeRank(right.type);
      if (rankDelta !== 0) {
        return rankDelta;
      }
      return left.type.localeCompare(right.type);
    });
}

export function incomingChildrenByType(
  graph: GraphResponse,
  nodeId: string,
): FoldChildTypeCount[] {
  return neighborsByType(graph, nodeId, "children");
}

export function outgoingParentsByType(
  graph: GraphResponse,
  nodeId: string,
): FoldChildTypeCount[] {
  return neighborsByType(graph, nodeId, "parents");
}

function pruneSideExpansion(
  side: FoldSideExpansion,
  visible: Set<string>,
): FoldSideExpansion {
  const next: FoldSideExpansion = {};
  for (const [nodeId, types] of Object.entries(side)) {
    if (!visible.has(nodeId) || types.length === 0) {
      continue;
    }
    next[nodeId] = Array.from(new Set(types));
  }
  return next;
}

export function pruneFoldExpansion(
  graph: GraphResponse,
  rootId: string,
  expansion: FoldExpansion,
): FoldExpansion {
  const normalized = normalizeExpansion(expansion);
  const visible = collectVisibleNodeIds(graph, rootId, normalized);
  return {
    children: pruneSideExpansion(normalized.children, visible),
    parents: pruneSideExpansion(normalized.parents, visible),
  };
}

export function expandFoldType(
  expansion: FoldExpansion,
  nodeId: string,
  type: string,
  side: FoldNeighborSide = "children",
): FoldExpansion {
  const normalized = normalizeExpansion(expansion);
  const bucket = normalized[side];
  const current = bucket[nodeId] ?? [];
  if (current.includes(type)) {
    return normalized;
  }
  return {
    children: side === "children" ? { ...bucket, [nodeId]: [...current, type] } : normalized.children,
    parents: side === "parents" ? { ...bucket, [nodeId]: [...current, type] } : normalized.parents,
  };
}

export function foldNodeExpansion(
  graph: GraphResponse,
  rootId: string,
  expansion: FoldExpansion,
  nodeId: string,
): FoldExpansion {
  const normalized = normalizeExpansion(expansion);
  const children = { ...normalized.children };
  const parents = { ...normalized.parents };
  delete children[nodeId];
  delete parents[nodeId];
  return pruneFoldExpansion(graph, rootId, { children, parents });
}

export function foldNodeLocal(expansion: FoldExpansion, nodeId: string): FoldExpansion {
  const normalized = normalizeExpansion(expansion);
  const children = { ...normalized.children };
  const parents = { ...normalized.parents };
  delete children[nodeId];
  delete parents[nodeId];
  return { children, parents };
}

export function idsRevealedByNode(
  graph: GraphResponse,
  expansion: FoldExpansion,
  nodeId: string,
): string[] {
  const normalized = normalizeExpansion(expansion);
  const ids: string[] = [];
  const childTypes = new Set(normalized.children[nodeId] ?? []);
  for (const group of incomingChildrenByType(graph, nodeId)) {
    if (childTypes.has(group.type)) {
      ids.push(...group.childIds);
    }
  }
  const parentTypes = new Set(normalized.parents[nodeId] ?? []);
  for (const group of outgoingParentsByType(graph, nodeId)) {
    if (parentTypes.has(group.type)) {
      ids.push(...group.childIds);
    }
  }
  return ids;
}

/** Nodes that disappear when `nodeId` is folded, without hiding `keepIds`. */
export function expansionFromVisibleNodes(
  graph: GraphResponse,
  visibleIds: Iterable<string>,
): FoldExpansion {
  const visible = new Set(
    [...visibleIds].filter((id) => id && !isFoldCounterId(id)),
  );
  const children: FoldSideExpansion = {};
  const parents: FoldSideExpansion = {};
  for (const nodeId of visible) {
    const childTypes = incomingChildrenByType(graph, nodeId)
      .filter((group) => group.childIds.some((id) => visible.has(id)))
      .map((group) => group.type);
    const parentTypes = outgoingParentsByType(graph, nodeId)
      .filter((group) => group.childIds.some((id) => visible.has(id)))
      .map((group) => group.type);
    if (childTypes.length > 0) {
      children[nodeId] = childTypes;
    }
    if (parentTypes.length > 0) {
      parents[nodeId] = parentTypes;
    }
  }
  return { children, parents };
}

export function foldAwayIds(
  graph: GraphResponse,
  expansion: FoldExpansion,
  nodeId: string,
  visibleIds: Set<string>,
  keepIds: Set<string> = new Set(),
): Set<string> {
  const hide = new Set<string>();
  const blocked = new Set(keepIds);
  blocked.add(nodeId);
  const queue = idsRevealedByNode(graph, expansion, nodeId).filter(
    (id) => visibleIds.has(id) && !blocked.has(id),
  );
  for (const id of queue) {
    hide.add(id);
  }
  let index = 0;
  while (index < queue.length) {
    const current = queue[index];
    index += 1;
    for (const group of [
      ...incomingChildrenByType(graph, current),
      ...outgoingParentsByType(graph, current),
    ]) {
      for (const id of group.childIds) {
        if (!visibleIds.has(id) || blocked.has(id) || hide.has(id)) {
          continue;
        }
        hide.add(id);
        queue.push(id);
      }
    }
  }
  return hide;
}

function undirectedVisibleNeighbors(
  graph: GraphResponse,
  nodeId: string,
  allowedIds: Set<string>,
): string[] {
  const neighbors: string[] = [];
  for (const edge of graph.edges) {
    if (isFoldCounterId(edge.from) || isFoldCounterId(edge.to)) {
      continue;
    }
    let other: string | null = null;
    if (edge.from === nodeId) {
      other = edge.to;
    } else if (edge.to === nodeId) {
      other = edge.from;
    }
    if (!other || !allowedIds.has(other) || isFoldCounterId(other)) {
      continue;
    }
    if (!neighbors.includes(other)) {
      neighbors.push(other);
    }
  }
  return neighbors;
}

/** Shortest undirected path from any visible node to `targetId`. */
export function shortestPathFromVisible(
  graph: GraphResponse,
  visibleIds: Iterable<string>,
  targetId: string,
): string[] | null {
  const target = targetId.trim();
  if (!target) {
    return null;
  }
  const realIds = new Set(
    graph.nodes.filter((node) => !isFoldCounterNode(node)).map((node) => node.id),
  );
  if (!realIds.has(target)) {
    return null;
  }
  const visible = new Set<string>();
  for (const id of visibleIds) {
    if (realIds.has(id)) {
      visible.add(id);
    }
  }
  if (visible.has(target)) {
    return [target];
  }
  if (visible.size === 0) {
    return null;
  }

  const parent = new Map<string, string | null>();
  const queue: string[] = [];
  for (const id of visible) {
    parent.set(id, null);
    queue.push(id);
  }
  let index = 0;
  while (index < queue.length) {
    const current = queue[index];
    index += 1;
    if (current === target) {
      break;
    }
    for (const neighbor of undirectedVisibleNeighbors(graph, current, realIds)) {
      if (parent.has(neighbor)) {
        continue;
      }
      parent.set(neighbor, current);
      if (neighbor === target) {
        queue.length = 0;
        break;
      }
      queue.push(neighbor);
    }
  }
  if (!parent.has(target)) {
    return null;
  }
  const path: string[] = [];
  let cursor: string | null = target;
  while (cursor) {
    path.push(cursor);
    cursor = parent.get(cursor) ?? null;
  }
  path.reverse();
  return path;
}

function reachableWithoutNode(
  graph: GraphResponse,
  roots: Iterable<string>,
  allowedIds: Set<string>,
): Set<string> {
  const reachable = new Set<string>();
  const queue: string[] = [];
  for (const rootId of roots) {
    if (!allowedIds.has(rootId) || reachable.has(rootId)) {
      continue;
    }
    reachable.add(rootId);
    queue.push(rootId);
  }
  let index = 0;
  while (index < queue.length) {
    const current = queue[index];
    index += 1;
    for (const neighbor of undirectedVisibleNeighbors(graph, current, allowedIds)) {
      if (reachable.has(neighbor)) {
        continue;
      }
      reachable.add(neighbor);
      queue.push(neighbor);
    }
  }
  return reachable;
}

/**
 * Hide `nodeId` and every currently visible node that would lose its last
 * undirected path to `keepIds` (the fold root) after `nodeId` is removed.
 * Parent/child direction is ignored; only connectivity to the root matters.
 * Nodes that still reach the root on another path stay visible.
 */
export function foldClusterAwayFromRoot(
  graph: GraphResponse,
  nodeId: string,
  visibleIds: Set<string>,
  keepIds: Set<string>,
): Set<string> {
  const hide = new Set<string>();
  if (!nodeId) {
    return hide;
  }
  if (keepIds.has(nodeId)) {
    for (const id of visibleIds) {
      if (!keepIds.has(id)) {
        hide.add(id);
      }
    }
    return hide;
  }

  const allowed = new Set<string>();
  for (const id of visibleIds) {
    if (id !== nodeId) {
      allowed.add(id);
    }
  }
  for (const id of keepIds) {
    allowed.add(id);
  }

  const reachable = reachableWithoutNode(graph, keepIds, allowed);
  hide.add(nodeId);
  for (const id of visibleIds) {
    if (!keepIds.has(id) && !reachable.has(id)) {
      hide.add(id);
    }
  }
  return hide;
}

export function expansionForIncomingSubtree(
  graph: GraphResponse,
  seedId: string,
): FoldExpansion {
  const children: FoldSideExpansion = {};
  const visited = new Set<string>();
  const queue = [seedId];

  while (queue.length > 0) {
    const currentId = queue.shift();
    if (!currentId || visited.has(currentId)) {
      continue;
    }
    visited.add(currentId);
    const groups = incomingChildrenByType(graph, currentId);
    if (groups.length > 0) {
      children[currentId] = groups.map((group) => group.type);
    }
    for (const group of groups) {
      for (const childId of group.childIds) {
        if (!visited.has(childId)) {
          queue.push(childId);
        }
      }
    }
  }

  return { children, parents: {} };
}

function mergeSideExpansions(
  base: FoldSideExpansion,
  extra: FoldSideExpansion,
): FoldSideExpansion {
  const next: FoldSideExpansion = { ...base };
  for (const [nodeId, types] of Object.entries(extra)) {
    const current = next[nodeId] ?? [];
    next[nodeId] = Array.from(new Set([...current, ...types]));
  }
  return next;
}

export function mergeFoldExpansions(
  base: FoldExpansion,
  extra: FoldExpansion,
): FoldExpansion {
  const left = normalizeExpansion(base);
  const right = normalizeExpansion(extra);
  return {
    children: mergeSideExpansions(left.children, right.children),
    parents: mergeSideExpansions(left.parents, right.parents),
  };
}

function enqueueVisible(
  ids: string[],
  visible: Set<string>,
  visited: Set<string>,
  queue: string[],
): void {
  for (const id of ids) {
    visible.add(id);
    if (!visited.has(id)) {
      visited.add(id);
      queue.push(id);
    }
  }
}

export function collectVisibleNodeIds(
  graph: GraphResponse,
  rootId: string,
  expansion: FoldExpansion,
): Set<string> {
  const normalized = normalizeExpansion(expansion);
  const visible = new Set<string>([rootId]);
  const queue = [rootId];
  const visited = new Set<string>([rootId]);

  while (queue.length > 0) {
    const currentId = queue.shift();
    if (!currentId) {
      continue;
    }
    const expandedChildren = new Set(normalized.children[currentId] ?? []);
    const expandedParents = new Set(normalized.parents[currentId] ?? []);
    if (expandedChildren.size > 0) {
      for (const group of incomingChildrenByType(graph, currentId)) {
        if (expandedChildren.has(group.type)) {
          enqueueVisible(group.childIds, visible, visited, queue);
        }
      }
    }
    if (expandedParents.size > 0) {
      for (const group of outgoingParentsByType(graph, currentId)) {
        if (expandedParents.has(group.type)) {
          enqueueVisible(group.childIds, visible, visited, queue);
        }
      }
    }
  }

  return visible;
}

export function buildFoldedDisplayGraph(
  graph: GraphResponse | null,
  rootId: string | null | undefined,
  expansion: FoldExpansion = emptyFoldExpansion(),
  pinnedIds: Iterable<string> = [],
): GraphResponse | null {
  if (!graph) {
    return null;
  }

  const root = rootId?.trim() ?? "";
  if (!root || !graph.nodes.some((node) => node.id === root)) {
    return emptyGraph(graph);
  }

  const normalized = normalizeExpansion(expansion);
  const pinned = [...pinnedIds].filter((id) => id && graph.nodes.some((node) => node.id === id));
  const visibleIds = pinned.length > 0
    ? new Set<string>([root, ...pinned])
    : collectVisibleNodeIds(graph, root, normalized);
  const nodes = graph.nodes.filter((node) => visibleIds.has(node.id) && !isFoldCounterNode(node));
  const edges = graph.edges.filter(
    (edge) =>
      visibleIds.has(edge.from)
      && visibleIds.has(edge.to)
      && !isFoldCounterId(edge.from)
      && !isFoldCounterId(edge.to),
  );

  const counters: FoldCounterNode[] = [];
  const counterEdges: GraphEdge[] = [];

  const addCounter = (
    ownerId: string,
    side: FoldNeighborSide,
    remaining: FoldChildTypeCount[],
  ) => {
    if (remaining.length === 0) {
      return;
    }
    const counter: FoldCounterNode = {
      id: foldCounterId(ownerId, side),
      label: remaining.map((group) => String(group.count)).join("|"),
      type: FOLD_COUNTER_TYPE,
      sources: [],
      attrs: {
        parentId: ownerId,
        side,
        segments: remaining,
      },
    };
    counters.push(counter);
    counterEdges.push({
      id: foldCounterEdgeId(ownerId, side),
      from: side === "parents" ? ownerId : counter.id,
      to: side === "parents" ? counter.id : ownerId,
      sources: [],
      attrs: { fold_counter: true, side },
    });
  };

  for (const node of nodes) {
    addCounter(
      node.id,
      "children",
      hiddenChildSegments(graph, node.id, visibleIds),
    );
    addCounter(
      node.id,
      "parents",
      hiddenParentSegments(graph, node.id, visibleIds),
    );
  }

  const visibleNodeIds = new Set(nodes.map((node) => node.id));
  const visibleEdgeIds = new Set(edges.map((edge) => edge.id));

  return {
    ...graph,
    meta: {
      ...graph.meta,
      node_count: nodes.length + counters.length,
      edge_count: edges.length + counterEdges.length,
    },
    nodes: [...nodes, ...counters],
    edges: [...edges, ...counterEdges],
    source_to_nodes: filterSourceMap(graph.source_to_nodes ?? {}, visibleNodeIds),
    source_to_edges: filterSourceMap(graph.source_to_edges ?? {}, visibleEdgeIds),
  };
}

export function foldCounterSegments(node: GraphNode | null | undefined): FoldChildTypeCount[] {
  if (!isFoldCounterNode(node)) {
    return [];
  }
  const segments = node.attrs?.segments;
  return Array.isArray(segments) ? segments : [];
}

export function hitTestCounterSegmentEntry(
  pointerX: number,
  nodeX: number,
  segments: FoldChildTypeCount[],
  segmentWidth: number = FOLD_COUNTER_SEGMENT_WIDTH,
): FoldChildTypeCount | null {
  if (segments.length === 0) {
    return null;
  }
  const width = counterWidth(segments.length, segmentWidth);
  const left = nodeX - width / 2;
  const rel = pointerX - left;
  if (rel < 0 || rel > width) {
    return null;
  }
  const index = Math.min(segments.length - 1, Math.floor(rel / segmentWidth));
  return segments[index] ?? null;
}

export function hitTestCounterSegment(
  pointerX: number,
  nodeX: number,
  segments: FoldChildTypeCount[],
  segmentWidth: number = FOLD_COUNTER_SEGMENT_WIDTH,
): string | null {
  return hitTestCounterSegmentEntry(pointerX, nodeX, segments, segmentWidth)?.type ?? null;
}

export type CounterPopupNode = {
  id: string;
  label: string;
  color: string;
};

export type PopupBox = { left: number; right: number; top: number; bottom: number };

export function counterPopupPlacement(
  box: PopupBox,
  canvasWidth: number,
): { side: "left" | "right"; x: number; y: number } {
  const y = (box.top + box.bottom) / 2;
  const centerX = (box.left + box.right) / 2;
  if (Number.isFinite(canvasWidth) && canvasWidth > 0 && centerX >= canvasWidth / 2) {
    return { side: "left", x: box.left, y };
  }
  return { side: "right", x: box.right, y };
}

/** Keep the hover list open while the pointer crosses from the counter onto it. */
export function pointInCounterPopupKeepAlive(
  x: number,
  y: number,
  counterBox: PopupBox,
  popupBox: PopupBox,
  pad = 12,
): boolean {
  const left = Math.min(counterBox.left, popupBox.left) - pad;
  const right = Math.max(counterBox.right, popupBox.right) + pad;
  const top = Math.min(counterBox.top, popupBox.top) - pad;
  const bottom = Math.max(counterBox.bottom, popupBox.bottom) + pad;
  return x >= left && x <= right && y >= top && y <= bottom;
}

export function counterPopupNodes(
  segment: FoldChildTypeCount,
  nodesById: Map<string, GraphNode>,
): CounterPopupNode[] {
  return segment.childIds
    .map((id) => {
      const node = nodesById.get(id);
      const type = canonicalNodeType(node?.type || segment.type);
      return {
        id,
        label: node?.label || id,
        color: nodeTypeColor(type),
      };
    })
    .sort((left, right) => left.label.localeCompare(right.label));
}

export function foldCounterSegmentColor(type: string): string {
  return nodeTypeColor(type);
}
