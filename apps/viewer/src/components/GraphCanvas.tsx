import { useEffect, useMemo, useRef, useState } from "react";

import { DataSet } from "vis-data";
import { Network } from "vis-network/standalone";

import { CounterSegmentPopup } from "./CounterSegmentPopup";
import { canonicalNodeType, nodeTypeColor } from "../constants";
import type { GraphEdge, GraphNode, GraphNodeFocusRequest, GraphResponse } from "../types";
import { fitNetwork, focusNetworkOnNode, shouldApplyCameraToken } from "../utils/graphCameraFocus";
import { edgeRelation } from "../utils/graphEdgeRelation";
import { NODE_FONT_SIZE_DEFAULT, nodeLabelDrawThreshold, nodeSizeScale } from "../utils/graphNodeLabels";
import {
  PHYSICS_DAMPING_ACTIVE,
  PHYSICS_TIMESTEP_ACTIVE,
  applyNetworkFriction,
  frictionRampMsForNodeCount,
  spawnPositionsForFoldChange,
  type GraphPoint,
  type NetworkPhysicsHandle,
} from "../utils/graphPhysics";
import {
  FOLD_COUNTER_HEIGHT,
  FOLD_COUNTER_SEGMENT_WIDTH,
  counterPopupNodes,
  counterPopupPlacement,
  pointInCounterPopupKeepAlive,
  counterWidth,
  foldCounterParentId,
  foldCounterSegmentColor,
  foldCounterSegments,
  hitTestCounterSegment,
  hitTestCounterSegmentEntry,
  isFoldCounterId,
  isFoldCounterNode,
  unfoldParentId,
  unfoldSpawnSide,
  foldCounterId,
  foldCounterSide,
  type CounterPopupNode,
  type FoldChildTypeCount,
  type FoldNeighborSide,
  type PopupBox,
} from "../utils/graphFold";

const DARKEN_HEX_DEFAULT_AMOUNT = 34;
const NODE_SIZE_DEFAULT = 16;
const NODE_SIZE_LARGE = 20;
const NODE_BORDER_WIDTH = 3;
const NODE_FONT_COLOR = "#f6f4ef";
const EDGE_WIDTH_DEFAULT = 1.5;
const EDGE_OR_NODE_INTERACTIVE_BOOST = 2;
const HIGHLIGHT_STROKE_COLOR = "#ffffff";
const COUNTER_EDGE_COLOR = "#c5c0b4";
const ROOT_PIN_COLOR = "#E53935";
const ROOT_PIN_STROKE = "#7f1212";

const PHYSICS_SOLVER = "forceAtlas2Based";
const PHYSICS_GRAVITATIONAL_CONSTANT = -90;
const PHYSICS_CENTRAL_GRAVITY = 0;
const PHYSICS_SPRING_LENGTH = 115;
const PHYSICS_SPRING_CONSTANT = 0.02;
const PHYSICS_AVOID_OVERLAP = 0.2;


const PHYSICS_FORCE_REST = {
  timestep: PHYSICS_TIMESTEP_ACTIVE,
  damping: PHYSICS_DAMPING_ACTIVE,
  springConstant: PHYSICS_SPRING_CONSTANT,
  gravitationalConstant: PHYSICS_GRAVITATIONAL_CONSTANT,
  centralGravity: PHYSICS_CENTRAL_GRAVITY,
};

const FIT_ANIMATION_DURATION_INITIAL_MS = 250;
const FIT_ANIMATION_DURATION_INTERACTION_MS = 280;
const FIT_ANIMATION_EASING = "easeInOutQuad";

type GraphCanvasProps = {
  graph: GraphResponse | null;
  layoutKey?: string;
  foldRootId?: string | null;
  highlightedNodeIds: Set<string>;
  highlightedEdgeIds: Set<string>;
  selectedNodeId: string | null;
  selectedEdgeId: string | null;
  nodeFocusRequest: GraphNodeFocusRequest;
  fitRequest: { ids: string[]; token: number };
  onNodeClick: (nodeId: string) => void;
  onNodeDoubleClick?: (nodeId: string) => void;
  onNodeMiddleClick?: (nodeId: string) => void;
  onNodeRightClick?: (nodeId: string) => void;
  onCounterSegmentClick?: (parentId: string, type: string, side?: FoldNeighborSide) => void;
  onCounterNodeClick?: (parentId: string, nodeId: string, side?: FoldNeighborSide) => void;
  /** Full graph used to label folded neighbors that are not in `graph`. */
  nodeCatalog?: GraphResponse | null;
  onEdgeClick: (edgeId: string) => void;
  onCanvasClick: () => void;
  nodeFontSize?: number;
};

type CounterSegmentHover = {
  counterId: string;
  parentId: string;
  type: string;
  side: FoldNeighborSide;
  popupSide: "left" | "right";
  x: number;
  y: number;
  counterBox: PopupBox;
  nodes: CounterPopupNode[];
};

const counterSegmentCache = new Map<string, FoldChildTypeCount[]>();
const liveCounterScale = { current: 1 };

type VisNode = {
  id: string;
  label: string;
  shape: "dot" | "box" | "diamond" | "custom";
  size: number;
  borderWidth: number;
  font: { size: number; color: string; vadjust?: number };
  x?: number;
  y?: number;
  fixed?: boolean | { x: boolean; y: boolean };
  ctxRenderer?: (params: {
    ctx: CanvasRenderingContext2D;
    x: number;
    y: number;
    state: { selected: boolean; hover: boolean };
    style: Record<string, unknown>;
    label?: string;
  }) => {
    drawNode: () => void;
    nodeDimensions: { width: number; height: number };
  };
  color: {
    background: string;
    border: string;
    highlight: { background: string; border: string };
    hover: { background: string; border: string };
  };
};

type VisEdge = {
  id: string;
  from: string;
  to: string;
  label?: string;
  dashes: boolean | number[];
  arrows: string;
  width: number;
  color: {
    color: string;
    highlight: string;
    hover: string;
  };
};

function shapeFor(type: string): "dot" | "box" | "diamond" {
  if (type === "ECG" || type === "Patient") return "dot";
  if (type === "Diagnosis") return "box";
  return "diamond";
}

function darkenHex(hex: string, amount = DARKEN_HEX_DEFAULT_AMOUNT): string {
  const normalized = hex.replace("#", "");
  const r = Math.max(0, parseInt(normalized.slice(0, 2), 16) - amount);
  const g = Math.max(0, parseInt(normalized.slice(2, 4), 16) - amount);
  const b = Math.max(0, parseInt(normalized.slice(4, 6), 16) - amount);
  return `#${r.toString(16).padStart(2, "0")}${g.toString(16).padStart(2, "0")}${b
    .toString(16)
    .padStart(2, "0")}`;
}

function liveCounterSegments(nodeId: string): FoldChildTypeCount[] {
  return counterSegmentCache.get(nodeId) ?? [];
}

function datasetIdSet(dataset: { getIds: () => Array<string | number> }): Set<string> {
  return new Set(dataset.getIds().map(String));
}

function updateExistingNodes(nodes: DataSet<VisNode>, updates: VisNode[]): void {
  const existing = datasetIdSet(nodes);
  const kept = updates.filter((node) => existing.has(String(node.id)));
  if (kept.length) {
    nodes.update(kept);
  }
}

function updateExistingEdges(edges: DataSet<VisEdge>, updates: VisEdge[]): void {
  const existing = datasetIdSet(edges);
  const kept = updates.filter((edge) => existing.has(String(edge.id)));
  if (kept.length) {
    edges.update(kept);
  }
}

function snapshotPositions(
  raw: Record<string, GraphPoint> | undefined,
): Record<string, GraphPoint> {
  const out: Record<string, GraphPoint> = {};
  if (!raw) {
    return out;
  }
  for (const [id, point] of Object.entries(raw)) {
    if (point && Number.isFinite(point.x) && Number.isFinite(point.y)) {
      out[String(id)] = { x: point.x, y: point.y };
    }
  }
  return out;
}

function makeCounterRenderer(nodeId: string): VisNode["ctxRenderer"] {
  return ({ ctx, x, y }) => {
    const scale = liveCounterScale.current;
    const height = FOLD_COUNTER_HEIGHT * scale;
    const segmentWidth = FOLD_COUNTER_SEGMENT_WIDTH * scale;
    const radius = 9 * scale;
    const segments = liveCounterSegments(nodeId);
    const width = counterWidth(Math.max(1, segments.length), segmentWidth);
    return {
      drawNode() {
        const left = x - width / 2;
        const top = y - height / 2;
        ctx.save();
        ctx.beginPath();
        ctx.roundRect(left, top, width, height, radius);
        ctx.clip();
        let cursor = left;
        for (const segment of segments) {
          ctx.fillStyle = foldCounterSegmentColor(segment.type);
          ctx.fillRect(cursor, top, segmentWidth, height);
          ctx.fillStyle = NODE_FONT_COLOR;
          ctx.font = `600 ${Math.round(18 * scale)}px "Segoe UI", sans-serif`;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(String(segment.count), cursor + segmentWidth / 2, y);
          cursor += segmentWidth;
        }
        ctx.restore();
        ctx.strokeStyle = "rgba(255, 255, 255, 0.55)";
        ctx.lineWidth = 1.5 * scale;
        ctx.beginPath();
        ctx.roundRect(left, top, width, height, radius);
        ctx.stroke();
      },
      nodeDimensions: { width, height },
    };
  };
}

function nodeLabelOptions(fontSize: number) {
  return {
    font: { size: fontSize, color: NODE_FONT_COLOR },
    scaling: {
      label: {
        enabled: false,
        maxVisible: 100,
        drawThreshold: nodeLabelDrawThreshold(fontSize),
      },
    },
  };
}

export function drawRootPin(ctx: CanvasRenderingContext2D, x: number, y: number): void {
  ctx.save();
  ctx.fillStyle = ROOT_PIN_COLOR;
  ctx.strokeStyle = ROOT_PIN_STROKE;
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(x - 6, y - 11);
  ctx.lineTo(x + 6, y - 11);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(x, y - 15, 6, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = "rgba(255, 255, 255, 0.4)";
  ctx.beginPath();
  ctx.arc(x - 1.8, y - 16.5, 2, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

export function nodeStyle(
  node: GraphNode,
  fontSize: number = NODE_FONT_SIZE_DEFAULT,
  isRoot = false,
): VisNode {
  if (isFoldCounterNode(node)) {
    const segments = foldCounterSegments(node);
    counterSegmentCache.set(node.id, segments);
    const scale = nodeSizeScale(fontSize);
    liveCounterScale.current = scale;
    const segmentWidth = FOLD_COUNTER_SEGMENT_WIDTH * scale;
    return {
      id: node.id,
      label: "",
      shape: "custom",
      size: Math.max(NODE_SIZE_DEFAULT * scale, counterWidth(Math.max(1, segments.length), segmentWidth) / 2),
      borderWidth: 0,
      font: { size: 1, color: "transparent" },
      ctxRenderer: makeCounterRenderer(node.id),
      color: {
        background: "transparent",
        border: "transparent",
        highlight: { background: "transparent", border: "transparent" },
        hover: { background: "transparent", border: "transparent" },
      },
    };
  }

  const type = canonicalNodeType(node.type);
  const bg = nodeTypeColor(type);
  const border = darkenHex(bg);

  return {
    id: node.id,
    label: node.label,
    shape: shapeFor(type),
    size: (type === "Diagnosis" || type === "Rule" ? NODE_SIZE_LARGE : NODE_SIZE_DEFAULT) * nodeSizeScale(fontSize),
    borderWidth: NODE_BORDER_WIDTH,
    font: { size: fontSize, color: NODE_FONT_COLOR },
    ...(isRoot ? { x: 0, y: 0, fixed: { x: true, y: true } } : { fixed: { x: false, y: false } }),
    color: {
      background: bg,
      border,
      highlight: { background: bg, border },
      hover: { background: bg, border },
    },
  };
}

const SUBTYPE_HULL_PAD = 16;
const SUBTYPE_FAMILY_X = 260;
const SUBTYPE_FAMILY_COLUMN = 200;
const SUBTYPE_FAMILY_ROW = 78;

/** Undirected families of diagnoses linked by subtype_of. Singletons are omitted. */
export function subtypeFamilies(graph: Pick<GraphResponse, "nodes" | "edges"> | null | undefined): string[][] {
  if (!graph) {
    return [];
  }
  const diagnosis = new Set(
    graph.nodes
      .filter((node) => canonicalNodeType(node.type) === "Diagnosis")
      .map((node) => node.id),
  );
  const neighbors = new Map<string, Set<string>>();
  const link = (leftId: string, rightId: string) => {
    if (!diagnosis.has(leftId) || !diagnosis.has(rightId) || leftId === rightId) {
      return;
    }
    const left = neighbors.get(leftId) ?? new Set<string>();
    left.add(rightId);
    neighbors.set(leftId, left);
    const right = neighbors.get(rightId) ?? new Set<string>();
    right.add(leftId);
    neighbors.set(rightId, right);
  };
  for (const edge of graph.edges) {
    if (edgeRelation(edge) !== "subtype_of") {
      continue;
    }
    link(edge.from, edge.to);
  }
  const seen = new Set<string>();
  const families: string[][] = [];
  for (const start of [...diagnosis].sort()) {
    if (seen.has(start) || (neighbors.get(start)?.size ?? 0) === 0) {
      continue;
    }
    const stack = [start];
    const group: string[] = [];
    seen.add(start);
    while (stack.length) {
      const node = stack.pop();
      if (!node) {
        continue;
      }
      group.push(node);
      for (const next of neighbors.get(node) ?? []) {
        if (!seen.has(next)) {
          seen.add(next);
          stack.push(next);
        }
      }
    }
    if (group.length >= 2) {
      group.sort();
      families.push(group);
    }
  }
  families.sort((left, right) => (left[0] ?? "").localeCompare(right[0] ?? ""));
  return families;
}

export type SubtypeHullBox = { left: number; top: number; right: number; bottom: number };

export function subtypeHullBox(boxes: SubtypeHullBox[], pad = SUBTYPE_HULL_PAD): SubtypeHullBox | null {
  if (boxes.length < 2) {
    return null;
  }
  return {
    left: Math.min(...boxes.map((box) => box.left)) - pad,
    top: Math.min(...boxes.map((box) => box.top)) - pad,
    right: Math.max(...boxes.map((box) => box.right)) + pad,
    bottom: Math.max(...boxes.map((box) => box.bottom)) + pad,
  };
}

export function drawSubtypeHull(ctx: CanvasRenderingContext2D, box: SubtypeHullBox): void {
  const width = box.right - box.left;
  const height = box.bottom - box.top;
  const radius = Math.max(0, Math.min(12, width / 2, height / 2));
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(box.left + radius, box.top);
  ctx.arcTo(box.right, box.top, box.right, box.bottom, radius);
  ctx.arcTo(box.right, box.bottom, box.left, box.bottom, radius);
  ctx.arcTo(box.left, box.bottom, box.left, box.top, radius);
  ctx.arcTo(box.left, box.top, box.right, box.top, radius);
  ctx.closePath();
  ctx.fillStyle = "rgba(126, 168, 196, 0.16)";
  ctx.fill();
  ctx.strokeStyle = "rgba(186, 214, 232, 0.9)";
  ctx.lineWidth = 1.5;
  ctx.setLineDash([7, 5]);
  ctx.stroke();
  ctx.restore();
}

function subtypeSeed(graph: GraphResponse, foldRootId: string | null): Map<string, { x: number; y: number }> {
  const seed = new Map<string, { x: number; y: number }>();
  subtypeFamilies(graph).forEach((family, column) => {
    family.forEach((id, row) => {
      if (foldRootId && id === foldRootId) {
        return;
      }
      seed.set(id, {
        x: SUBTYPE_FAMILY_X + column * SUBTYPE_FAMILY_COLUMN,
        y: (row - (family.length - 1) / 2) * SUBTYPE_FAMILY_ROW,
      });
    });
  });
  return seed;
}

function drawSubtypeFamilyHulls(
  ctx: CanvasRenderingContext2D,
  network: Network,
  graph: GraphResponse | null,
): void {
  for (const family of subtypeFamilies(graph)) {
    const boxes: SubtypeHullBox[] = [];
    for (const id of family) {
      try {
        const box = network.getBoundingBox(id);
        if (box) {
          boxes.push(box);
        }
      } catch {
        // Folded-away nodes are not on the canvas.
      }
    }
    const hull = subtypeHullBox(boxes);
    if (hull) {
      drawSubtypeHull(ctx, hull);
    }
  }
}

export function edgeStyle(edge: GraphEdge, nodesById: Map<string, GraphNode>): VisEdge {
  const rawRelation = (edge.relation ?? "").trim();
  const relationLabel = rawRelation && rawRelation !== "-" ? rawRelation : undefined;
  const fromNode = nodesById.get(edge.from);
  const fromType = canonicalNodeType(fromNode?.type);
  const color = isFoldCounterNode(fromNode)
    ? COUNTER_EDGE_COLOR
    : nodeTypeColor(fromType);

  return {
    id: edge.id,
    from: edge.from,
    to: edge.to,
    label: relationLabel,
    dashes: false,
    arrows: "to",
    width: EDGE_WIDTH_DEFAULT,
    color: {
      color,
      highlight: color,
      hover: color,
    },
  };
}

type NetworkInternals = Network & {
  physics?: NetworkPhysicsHandle;
  body?: { nodes?: Record<string, { x: number; y: number }> };
};

function networkPhysics(network: Network | null | undefined): NetworkPhysicsHandle | null {
  if (!network || !("physics" in network)) {
    return null;
  }
  return (network as NetworkInternals).physics ?? null;
}

function pointerFromMouseEvent(
  container: HTMLDivElement,
  event: MouseEvent,
): { x: number; y: number } {
  const bounds = container.getBoundingClientRect();
  return {
    x: event.clientX - bounds.left,
    y: event.clientY - bounds.top,
  };
}

function canvasBoxToClient(container: HTMLElement, box: PopupBox): PopupBox {
  const rect = container.getBoundingClientRect();
  return {
    left: rect.left + box.left,
    right: rect.left + box.right,
    top: rect.top + box.top,
    bottom: rect.top + box.bottom,
  };
}

function sameSegmentHover(
  left: CounterSegmentHover | null,
  right: CounterSegmentHover | null,
): boolean {
  if (left === right) {
    return true;
  }
  if (!left || !right) {
    return false;
  }
  return (
    left.counterId === right.counterId
    && left.type === right.type
    && left.side === right.side
    && left.popupSide === right.popupSide
    && left.x === right.x
    && left.y === right.y
    && left.nodes.length === right.nodes.length
    && left.nodes.every((node, index) => node.id === right.nodes[index]?.id)
  );
}

export function GraphCanvas({
  graph,
  layoutKey = "",
  foldRootId = null,
  highlightedNodeIds,
  highlightedEdgeIds,
  selectedNodeId,
  selectedEdgeId,
  nodeFocusRequest,
  fitRequest,
  onNodeClick,
  onNodeDoubleClick,
  onNodeMiddleClick,
  onNodeRightClick,
  onCounterSegmentClick,
  onCounterNodeClick,
  nodeCatalog = null,
  onEdgeClick,
  onCanvasClick,
  nodeFontSize = NODE_FONT_SIZE_DEFAULT,
}: GraphCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const networkRef = useRef<Network | null>(null);
  const nodesRef = useRef<DataSet<VisNode> | null>(null);
  const edgesRef = useRef<DataSet<VisEdge> | null>(null);
  const graphRef = useRef(graph);
  graphRef.current = graph;
  const onNodeClickRef = useRef(onNodeClick);
  onNodeClickRef.current = onNodeClick;
  const onNodeDoubleClickRef = useRef(onNodeDoubleClick);
  onNodeDoubleClickRef.current = onNodeDoubleClick;
  const foldRootIdRef = useRef(foldRootId);
  foldRootIdRef.current = foldRootId;
  const nodeFontSizeRef = useRef(nodeFontSize);
  nodeFontSizeRef.current = nodeFontSize;
  liveCounterScale.current = nodeSizeScale(nodeFontSize);
  const onNodeMiddleClickRef = useRef(onNodeMiddleClick);
  onNodeMiddleClickRef.current = onNodeMiddleClick;
  const onNodeRightClickRef = useRef(onNodeRightClick);
  onNodeRightClickRef.current = onNodeRightClick;
  const onCounterSegmentClickRef = useRef(onCounterSegmentClick);
  onCounterSegmentClickRef.current = onCounterSegmentClick;
  const onCounterNodeClickRef = useRef(onCounterNodeClick);
  onCounterNodeClickRef.current = onCounterNodeClick;
  const nodeCatalogRef = useRef(nodeCatalog);
  nodeCatalogRef.current = nodeCatalog;
  const [segmentHover, setSegmentHover] = useState<CounterSegmentHover | null>(null);
  const segmentHoverRef = useRef(segmentHover);
  segmentHoverRef.current = segmentHover;
  const onEdgeClickRef = useRef(onEdgeClick);
  onEdgeClickRef.current = onEdgeClick;
  const onCanvasClickRef = useRef(onCanvasClick);
  onCanvasClickRef.current = onCanvasClick;
  const [hoveredNodeId, setHoveredNodeId] = useState<string | null>(null);
  const [hoveredEdgeId, setHoveredEdgeId] = useState<string | null>(null);
  const lastFitTokenRef = useRef(0);
  const lastFocusTokenRef = useRef(0);
  const resetFrictionRef = useRef<() => void>(() => {});
  const lastKnownPositionsRef = useRef<Record<string, GraphPoint>>({});

  const nodesById = useMemo(() => {
    const map = new Map<string, GraphNode>();
    for (const node of graph?.nodes ?? []) map.set(node.id, node);
    return map;
  }, [graph]);

  useEffect(() => {
    if (!containerRef.current || !graph) return;

    const seed = subtypeSeed(graph, foldRootId);
    const visNodes = graph.nodes.map((node) => {
      const styled = nodeStyle(node, nodeFontSize, Boolean(foldRootId) && node.id === foldRootId);
      const at = seed.get(node.id);
      return at ? { ...styled, x: at.x, y: at.y } : styled;
    });
    const visEdges = graph.edges.map((edge) => edgeStyle(edge, nodesById));

    const nodes = new DataSet(visNodes);
    const edges = new DataSet(visEdges);
    nodesRef.current = nodes;
    edgesRef.current = edges;
    const network = new Network(
      containerRef.current,
      { nodes, edges },
      {
        autoResize: true,
        physics: {
          enabled: true,
          stabilization: { enabled: false },
          minVelocity: 0,
          solver: PHYSICS_SOLVER,
          forceAtlas2Based: {
            gravitationalConstant: PHYSICS_GRAVITATIONAL_CONSTANT,
            centralGravity: PHYSICS_CENTRAL_GRAVITY,
            springLength: PHYSICS_SPRING_LENGTH,
            springConstant: PHYSICS_SPRING_CONSTANT,
            damping: PHYSICS_DAMPING_ACTIVE,
            avoidOverlap: PHYSICS_AVOID_OVERLAP,
          },
          wind: { x: 0, y: 0 },
        },
        interaction: {
          hover: true,
          multiselect: false,
        },
        nodes: {
          chosen: false,
          ...nodeLabelOptions(nodeFontSize),
        },
        edges: {
          chosen: false,
          smooth: false,
        },
      },
    );

    const pinRootNode = () => {
      const rootId = foldRootIdRef.current;
      if (!rootId || !nodes.get(rootId)) {
        return;
      }
      nodes.update({ id: rootId, x: 0, y: 0, fixed: { x: true, y: true } });
      network.moveNode(rootId, 0, 0);
    };
    pinRootNode();

    network.on("beforeDrawing", (ctx) => {
      drawSubtypeFamilyHulls(ctx, network, graphRef.current);
    });

    network.on("afterDrawing", (ctx) => {
      const rootId = foldRootIdRef.current;
      if (!rootId) {
        return;
      }
      let box: { top: number; left: number; right: number } | null = null;
      try {
        box = network.getBoundingBox(rootId);
      } catch {
        return;
      }
      if (!box) {
        return;
      }
      drawRootPin(ctx, (box.left + box.right) / 2, box.top);
    });

    let lastInteractAt = performance.now();
    let frictionFrame: number | null = null;
    let lastAppliedIdleMs = -1;

    const visiblePhysicsNodeCount = () => (
      (graphRef.current?.nodes ?? []).filter((node) => !isFoldCounterNode(node)).length
    );

    const applyIdleFriction = (idleMs: number) => {
      const rampMs = frictionRampMsForNodeCount(visiblePhysicsNodeCount());
      const rounded = Math.round(idleMs / 50) * 50;
      if (rounded === lastAppliedIdleMs) {
        return;
      }
      lastAppliedIdleMs = rounded;
      const physics = networkPhysics(network);
      if (physics) {
        applyNetworkFriction(physics, idleMs, PHYSICS_FORCE_REST, rampMs);
      }
    };

    const runFrictionRamp = (timestamp: number) => {
      const idleMs = timestamp - lastInteractAt;
      const rampMs = frictionRampMsForNodeCount(visiblePhysicsNodeCount());
      applyIdleFriction(idleMs);
      if (idleMs < rampMs) {
        frictionFrame = window.requestAnimationFrame(runFrictionRamp);
        return;
      }
      frictionFrame = null;
    };

    const noteGraphInteraction = () => {
      lastInteractAt = performance.now();
      lastAppliedIdleMs = -1;
      applyIdleFriction(0);
      if (frictionFrame === null) {
        frictionFrame = window.requestAnimationFrame(runFrictionRamp);
      }
    };
    resetFrictionRef.current = noteGraphInteraction;

    frictionFrame = window.requestAnimationFrame(runFrictionRamp);

    const catalogNodesById = () => {
      const catalog = nodeCatalogRef.current ?? graphRef.current;
      const map = new Map<string, GraphNode>();
      for (const node of catalog?.nodes ?? []) {
        map.set(node.id, node);
      }
      return map;
    };

    const resolveSegmentHover = (nodeId: string, pointer: { x: number; y: number }): CounterSegmentHover | null => {
      if (!isFoldCounterId(nodeId)) {
        return null;
      }
      const parentId = foldCounterParentId(nodeId);
      const counterNode = graphRef.current?.nodes.find((item) => item.id === nodeId);
      if (!parentId || !counterNode) {
        return null;
      }
      const canvasPtr = network.DOMtoCanvas(pointer);
      const pos = network.getPositions([nodeId])[nodeId];
      if (!pos) {
        return null;
      }
      const segment = hitTestCounterSegmentEntry(
        canvasPtr.x,
        pos.x,
        foldCounterSegments(counterNode),
        FOLD_COUNTER_SEGMENT_WIDTH * nodeSizeScale(nodeFontSizeRef.current),
      );
      if (!segment || segment.childIds.length === 0) {
        return null;
      }
      let box: { top: number; left: number; right: number; bottom: number } | null = null;
      try {
        box = network.getBoundingBox(nodeId);
      } catch {
        box = null;
      }
      const canvas = containerRef.current;
      const canvasWidth = canvas?.clientWidth ?? 0;
      const canvasBox: PopupBox = box
        ? (() => {
          const topLeft = network.canvasToDOM({ x: box.left, y: box.top });
          const bottomRight = network.canvasToDOM({ x: box.right, y: box.bottom });
          return { left: topLeft.x, top: topLeft.y, right: bottomRight.x, bottom: bottomRight.y };
        })()
        : { left: pointer.x, right: pointer.x, top: pointer.y, bottom: pointer.y };
      const placement = counterPopupPlacement(canvasBox, canvasWidth);
      return {
        counterId: nodeId,
        parentId,
        type: segment.type,
        side: foldCounterSide(counterNode),
        popupSide: placement.side,
        x: placement.x,
        y: placement.y,
        counterBox: canvas ? canvasBoxToClient(canvas, canvasBox) : canvasBox,
        nodes: counterPopupNodes(segment, catalogNodesById()),
      };
    };

    const applySegmentHover = (next: CounterSegmentHover | null) => {
      if (sameSegmentHover(segmentHoverRef.current, next)) {
        return;
      }
      setSegmentHover(next);
    };

    const resolveCounterClick = (nodeId: string, pointer: { x: number; y: number }): boolean => {
      if (!isFoldCounterId(nodeId)) {
        return false;
      }
      const parentId = foldCounterParentId(nodeId);
      const counterNode = graphRef.current?.nodes.find((item) => item.id === nodeId);
      if (!parentId || !counterNode) {
        return true;
      }
      const canvasPtr = network.DOMtoCanvas(pointer);
      const pos = network.getPositions([nodeId])[nodeId];
      if (!pos) {
        return true;
      }
      const type = hitTestCounterSegment(
        canvasPtr.x,
        pos.x,
        foldCounterSegments(counterNode),
        FOLD_COUNTER_SEGMENT_WIDTH * nodeSizeScale(nodeFontSizeRef.current),
      );
      if (type) {
        applySegmentHover(null);
        onCounterSegmentClickRef.current?.(parentId, type, foldCounterSide(counterNode));
      }
      return true;
    };

    const pointerOverPopup = (event: PointerEvent): boolean => {
      const target = event.target as HTMLElement | null;
      if (target?.closest(".counter-segment-popup")) {
        return true;
      }
      const under = document.elementFromPoint(event.clientX, event.clientY);
      return Boolean(under?.closest(".counter-segment-popup"));
    };

    const pointerInKeepAlive = (event: PointerEvent): boolean => {
      const current = segmentHoverRef.current;
      if (!current) {
        return false;
      }
      if (pointerOverPopup(event)) {
        return true;
      }
      const hostEl = containerRef.current?.parentElement;
      const popupEl = hostEl?.querySelector(".counter-segment-popup");
      if (!popupEl) {
        return false;
      }
      const popupBox = popupEl.getBoundingClientRect();
      return pointInCounterPopupKeepAlive(
        event.clientX,
        event.clientY,
        current.counterBox,
        popupBox,
      );
    };

    const onCounterPointerMove = (event: PointerEvent) => {
      if (pointerOverPopup(event)) {
        return;
      }
      const canvas = containerRef.current;
      if (!canvas) {
        return;
      }
      const pointer = pointerFromMouseEvent(canvas, event);
      const hoveredId = network.getNodeAt(pointer);
      const next = hoveredId ? resolveSegmentHover(String(hoveredId), pointer) : null;
      if (next) {
        applySegmentHover(next);
        return;
      }
      if (pointerInKeepAlive(event)) {
        return;
      }
      applySegmentHover(null);
    };

    const onCounterPointerLeave = (event: PointerEvent) => {
      if (pointerInKeepAlive(event) || pointerOverPopup(event)) {
        return;
      }
      const next = event.relatedTarget as HTMLElement | null;
      if (next?.closest(".counter-segment-popup") || next?.closest(".graph-canvas-host")) {
        return;
      }
      applySegmentHover(null);
    };

    network.on("click", (params) => {
      if (params.nodes.length) {
        const nodeId = String(params.nodes[0]);
        const pointer = params.pointer?.DOM ?? { x: 0, y: 0 };
        if (resolveCounterClick(nodeId, pointer)) {
          return;
        }
        onNodeClickRef.current(nodeId);
        return;
      }
      if (params.edges.length) {
        const edgeId = String(params.edges[0]);
        if (isFoldCounterId(edgeId) || edgeId.startsWith("__fold_counter_edge__:")) {
          return;
        }
        onEdgeClickRef.current(edgeId);
        return;
      }
      onCanvasClickRef.current();
    });

    network.on("doubleClick", (params) => {
      if (!params.nodes.length) {
        return;
      }
      const scale = network.getScale();
      const position = network.getViewPosition();
      const nodeId = String(params.nodes[0]);
      const targetId = isFoldCounterId(nodeId) ? foldCounterParentId(nodeId) : nodeId;
      if (targetId) {
        onNodeDoubleClickRef.current?.(targetId);
        resetFrictionRef.current();
      }
      window.requestAnimationFrame(() => {
        network.moveTo({ scale, position, animation: false });
      });
    });

    network.on("hoverNode", (params) => setHoveredNodeId(String(params.node)));
    network.on("blurNode", () => setHoveredNodeId(null));
    network.on("hoverEdge", (params) => setHoveredEdgeId(String(params.edge)));
    network.on("blurEdge", () => setHoveredEdgeId(null));

    fitNetwork(network, {
      animation: {
        duration: FIT_ANIMATION_DURATION_INITIAL_MS,
        easingFunction: FIT_ANIMATION_EASING,
      },
    });
    network.startSimulation();

    const container = containerRef.current;
    const onContextMenu = (event: MouseEvent) => {
      event.preventDefault();
      const pointer = pointerFromMouseEvent(container, event);
      const nodeId = network.getNodeAt(pointer);
      if (!nodeId) {
        return;
      }
      const id = String(nodeId);
      const targetId = isFoldCounterId(id) ? foldCounterParentId(id) : id;
      if (targetId) {
        onNodeRightClickRef.current?.(targetId);
      }
    };
    const onAuxClick = (event: MouseEvent) => {
      if (event.button !== 1) {
        return;
      }
      event.preventDefault();
      const pointer = pointerFromMouseEvent(container, event);
      const nodeId = network.getNodeAt(pointer);
      if (!nodeId) {
        return;
      }
      const id = String(nodeId);
      const targetId = isFoldCounterId(id) ? foldCounterParentId(id) : id;
      if (targetId) {
        onNodeMiddleClickRef.current?.(targetId);
      }
    };
    const onMouseDown = (event: MouseEvent) => {
      if (event.button === 1) {
        event.preventDefault();
      }
    };
    const onNodeDrag = (params: { nodes?: Array<string | number> }) => {
      const rootId = foldRootIdRef.current;
      if (rootId && params.nodes?.some((id) => String(id) === rootId)) {
        pinRootNode();
      }
      if (params.nodes && params.nodes.length > 0) {
        noteGraphInteraction();
      }
    };
    const host = container.parentElement ?? container;
    container.addEventListener("contextmenu", onContextMenu);
    container.addEventListener("auxclick", onAuxClick);
    container.addEventListener("mousedown", onMouseDown);
    host.addEventListener("pointermove", onCounterPointerMove);
    host.addEventListener("pointerleave", onCounterPointerLeave);
    network.on("dragStart", (params: { nodes?: Array<string | number> }) => {
      applySegmentHover(null);
      onNodeDrag(params);
    });
    network.on("dragging", onNodeDrag);

    networkRef.current = network;

    return () => {
      if (frictionFrame !== null) {
        window.cancelAnimationFrame(frictionFrame);
      }
      container.removeEventListener("contextmenu", onContextMenu);
      container.removeEventListener("auxclick", onAuxClick);
      container.removeEventListener("mousedown", onMouseDown);
      host.removeEventListener("pointermove", onCounterPointerMove);
      host.removeEventListener("pointerleave", onCounterPointerLeave);
      network.destroy();
      networkRef.current = null;
      nodesRef.current = null;
      edgesRef.current = null;
      setHoveredNodeId(null);
      setHoveredEdgeId(null);
      setSegmentHover(null);
    };
    // Recreate the network when the layout root changes; fold expansion syncs in the next effect.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [layoutKey, Boolean(graph)]);

  useEffect(() => {
    const network = networkRef.current;
    const nodes = nodesRef.current;
    const rootId = foldRootId;
    if (network && rootId && nodes?.get(rootId)) {
      nodes.update({ id: rootId, x: 0, y: 0, fixed: { x: true, y: true } });
      network.moveNode(rootId, 0, 0);
    }
  }, [foldRootId, graph]);

  useEffect(() => {
    const network = networkRef.current;
    const nodes = nodesRef.current;
    if (!network) {
      return;
    }
    liveCounterScale.current = nodeSizeScale(nodeFontSize);
    if (nodes && graph) {
      updateExistingNodes(
        nodes,
        graph.nodes.map((node) => (
          nodeStyle(node, nodeFontSize, Boolean(foldRootId) && node.id === foldRootId)
        )),
      );
    }
    network.setOptions({
      nodes: nodeLabelOptions(nodeFontSize),
    });
    network.redraw();
  }, [foldRootId, graph, nodeFontSize]);

  useEffect(() => {
    const nodes = nodesRef.current;
    const edges = edgesRef.current;
    const network = networkRef.current;
    if (!nodes || !edges || !graph) {
      return;
    }

    const nextNodeIds = new Set(graph.nodes.map((node) => node.id));
    const nextEdgeIds = new Set(graph.edges.map((edge) => edge.id));
    const currentIds = nodes.getIds().map(String);
    const extraNodes = currentIds.filter((id) => !nextNodeIds.has(id));
    const extraEdges = edges.getIds().filter((id) => !nextEdgeIds.has(String(id))).map(String);
    const livePositions = snapshotPositions(network?.getPositions(currentIds));
    lastKnownPositionsRef.current = { ...lastKnownPositionsRef.current, ...livePositions };

    const existingNodeIds = new Set(currentIds);
    const existingEdgeIds = new Set(edges.getIds().map(String));
    const addedNodes: VisNode[] = [];
    const updatedNodes: VisNode[] = [];
    for (const node of graph.nodes) {
      const styled = nodeStyle(
        node,
        nodeFontSizeRef.current,
        Boolean(foldRootId) && node.id === foldRootId,
      );
      if (existingNodeIds.has(node.id)) {
        updatedNodes.push(styled);
      } else {
        addedNodes.push(styled);
      }
    }
    const addedEdges: VisEdge[] = [];
    const updatedEdges: VisEdge[] = [];
    for (const edge of graph.edges) {
      const styled = edgeStyle(edge, nodesById);
      if (existingEdgeIds.has(edge.id)) {
        updatedEdges.push(styled);
      } else {
        addedEdges.push(styled);
      }
    }

    if (extraNodes.length) {
      nodes.remove(extraNodes);
      for (const id of extraNodes) {
        counterSegmentCache.delete(id);
      }
    }
    if (extraEdges.length) {
      edges.remove(extraEdges);
    }

    if (updatedNodes.length) {
      nodes.update(updatedNodes);
    }
    if (addedNodes.length) {
      const known = lastKnownPositionsRef.current;
      const spawned = spawnPositionsForFoldChange(
        known,
        addedNodes.map((visNode) => {
          const source = graph.nodes.find((node) => node.id === visNode.id);
          if (source && isFoldCounterNode(source)) {
            return {
              id: visNode.id,
              kind: "counter" as const,
              ownerId: foldCounterParentId(visNode.id),
              neighborIds: foldCounterSegments(source).flatMap((segment) => segment.childIds),
            };
          }
          const ownerId = unfoldParentId(graph, visNode.id, existingNodeIds);
          const side = unfoldSpawnSide(graph, visNode.id, existingNodeIds);
          return {
            id: visNode.id,
            kind: "node" as const,
            ownerId,
            counterId: ownerId ? foldCounterId(ownerId, side) : null,
            neighborIds: [],
          };
        }),
      );
      const positioned = addedNodes.map((node) => {
        const point = spawned[node.id];
        if (!point) {
          return node;
        }
        lastKnownPositionsRef.current[node.id] = point;
        return { ...node, x: point.x, y: point.y };
      });
      nodes.add(positioned);
      if (network) {
        for (const node of positioned) {
          if (node.x == null || node.y == null) {
            continue;
          }
          network.moveNode(node.id, node.x, node.y);
        }
      }
    }
    if (updatedEdges.length) {
      edges.update(updatedEdges);
    }
    if (addedEdges.length) {
      edges.add(addedEdges);
    }

    if (foldRootId && nextNodeIds.has(foldRootId)) {
      nodes.update({ id: foldRootId, x: 0, y: 0, fixed: { x: true, y: true } });
      network?.moveNode(foldRootId, 0, 0);
    }

    if ((addedNodes.length > 0 || extraNodes.length > 0) && nextNodeIds.size > 0) {
      resetFrictionRef.current();
      network?.startSimulation();
    }
  }, [foldRootId, graph, nodesById]);

  useEffect(() => {
    const nodes = nodesRef.current;
    if (!nodes || !graph) return;

    const updates = graph.nodes.map((node) => {
      const base = nodeStyle(
        node,
        nodeFontSizeRef.current,
        Boolean(foldRootId) && node.id === foldRootId,
      );
      if (isFoldCounterNode(node)) {
        return base;
      }
      const searchHighlighted = highlightedNodeIds.has(node.id);
      const interactiveBoost =
        selectedNodeId === node.id || hoveredNodeId === node.id
          ? EDGE_OR_NODE_INTERACTIVE_BOOST
          : 0;

      if (!searchHighlighted && !interactiveBoost) return base;

      const baseBorderWidth = searchHighlighted ? NODE_BORDER_WIDTH : base.borderWidth;
      const borderColor = searchHighlighted ? HIGHLIGHT_STROKE_COLOR : base.color.border;

      return {
        ...base,
        borderWidth: baseBorderWidth + interactiveBoost,
        color: {
          ...base.color,
          border: borderColor,
          highlight: {
            background: base.color.background,
            border: borderColor,
          },
          hover: {
            background: base.color.background,
            border: borderColor,
          },
        },
      };
    });

    updateExistingNodes(nodes, updates);
  }, [foldRootId, graph, highlightedNodeIds, hoveredNodeId, selectedNodeId]);

  useEffect(() => {
    const edges = edgesRef.current;
    if (!edges || !graph) return;

    const updates = graph.edges.map((edge) => {
      const base = edgeStyle(edge, nodesById);
      const searchHighlighted = highlightedEdgeIds.has(edge.id);
      const interactiveBoost =
        selectedEdgeId === edge.id || hoveredEdgeId === edge.id
          ? EDGE_OR_NODE_INTERACTIVE_BOOST
          : 0;

      if (!searchHighlighted && !interactiveBoost) return base;

      const baseWidth = searchHighlighted ? NODE_BORDER_WIDTH : base.width;
      const color = searchHighlighted ? HIGHLIGHT_STROKE_COLOR : base.color.color;

      return {
        ...base,
        width: baseWidth + interactiveBoost,
        color: {
          color,
          highlight: color,
          hover: color,
        },
      };
    });

    updateExistingEdges(edges, updates);
  }, [graph, highlightedEdgeIds, selectedEdgeId, hoveredEdgeId, nodesById]);

  useEffect(() => {
    const network = networkRef.current;
    if (!network || !graph) return;
    if (!shouldApplyCameraToken(lastFitTokenRef.current, fitRequest.token)) return;
    lastFitTokenRef.current = fitRequest.token;

    const visibleNodeIds = new Set(
      graph.nodes.filter((node) => !isFoldCounterNode(node)).map((node) => node.id),
    );
    const fitNodeIds = fitRequest.ids.filter((id) => visibleNodeIds.has(id));

    if (fitNodeIds.length) {
      fitNetwork(network, {
        nodes: fitNodeIds,
        animation: {
          duration: FIT_ANIMATION_DURATION_INTERACTION_MS,
          easingFunction: FIT_ANIMATION_EASING,
        },
      });
      return;
    }

    // Avoid fitting to missing/hidden IDs (e.g. filtered single nodes or unresolved names).
    if (fitRequest.ids.length > 0 && fitNodeIds.length === 0) {
      return;
    }

    fitNetwork(network, {
      animation: {
        duration: FIT_ANIMATION_DURATION_INTERACTION_MS,
        easingFunction: FIT_ANIMATION_EASING,
      },
    });
  }, [fitRequest, graph]);

  useEffect(() => {
    if (!graph) return;
    if (!shouldApplyCameraToken(lastFocusTokenRef.current, nodeFocusRequest.token)) return;
    lastFocusTokenRef.current = nodeFocusRequest.token;
    const knownIds = new Set(
      graph.nodes.filter((node) => !isFoldCounterNode(node)).map((node) => node.id),
    );
    focusNetworkOnNode(networkRef.current, nodeFocusRequest.id, knownIds);
  }, [nodeFocusRequest, graph]);

  useEffect(() => {
    setSegmentHover((current) => {
      if (!current) {
        return current;
      }
      const counter = graph?.nodes.find((node) => node.id === current.counterId);
      if (!counter) {
        return null;
      }
      const segment = foldCounterSegments(counter).find((item) => item.type === current.type);
      return segment ? current : null;
    });
  }, [graph]);

  return (
    <div className="graph-canvas-host">
      <div className="graph-canvas" ref={containerRef} />
      {segmentHover ? (
        <CounterSegmentPopup
          side={segmentHover.popupSide}
          x={segmentHover.x}
          y={segmentHover.y}
          nodes={segmentHover.nodes}
          onNodeClick={(nodeId) => {
            onCounterNodeClickRef.current?.(
              segmentHover.parentId,
              nodeId,
              segmentHover.side,
            );
            setSegmentHover(null);
          }}
        />
      ) : null}
    </div>
  );
}
