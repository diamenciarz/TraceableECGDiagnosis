/** Damping while the user is interacting with the graph. */
export const PHYSICS_DAMPING_ACTIVE = 0.4;

/** Damping after the friction ramp finishes. */
export const PHYSICS_DAMPING_REST = 1;

/** vis-network timestep while the graph is being dragged or clicked. */
export const PHYSICS_TIMESTEP_ACTIVE = 0.5;

/** Time after the last graph interaction for friction to reach 100%. */
export const PHYSICS_FRICTION_RAMP_MS = 5000;
export const PHYSICS_FRICTION_RAMP_MS_MIN = 2000;
export const PHYSICS_FRICTION_RAMP_MS_MAX = 10000;
export const PHYSICS_FRICTION_RAMP_NODE_COUNT_MIN = 6;
export const PHYSICS_FRICTION_RAMP_NODE_COUNT_MAX = 150;

/** Longer settle time when more nodes are visible. */
export function frictionRampMsForNodeCount(nodeCount: number): number {
  const count = Number.isFinite(nodeCount) ? Math.max(0, nodeCount) : 0;
  const span = PHYSICS_FRICTION_RAMP_NODE_COUNT_MAX - PHYSICS_FRICTION_RAMP_NODE_COUNT_MIN;
  const t = span <= 0
    ? 1
    : (count - PHYSICS_FRICTION_RAMP_NODE_COUNT_MIN) / span;
  const clamped = Math.min(1, Math.max(0, t));
  return Math.round(
    PHYSICS_FRICTION_RAMP_MS_MIN
    + clamped * (PHYSICS_FRICTION_RAMP_MS_MAX - PHYSICS_FRICTION_RAMP_MS_MIN),
  );
}

export function physicsFriction(
  idleMs: number,
  rampMs: number = PHYSICS_FRICTION_RAMP_MS,
): number {
  if (idleMs <= 0 || rampMs <= 0) {
    return 0;
  }
  return Math.min(1, idleMs / rampMs);
}

export function physicsDampingForIdle(
  idleMs: number,
  rampMs: number = PHYSICS_FRICTION_RAMP_MS,
): number {
  const friction = physicsFriction(idleMs, rampMs);
  return PHYSICS_DAMPING_ACTIVE + (PHYSICS_DAMPING_REST - PHYSICS_DAMPING_ACTIVE) * friction;
}

export function physicsTimestepForIdle(
  idleMs: number,
  rampMs: number = PHYSICS_FRICTION_RAMP_MS,
): number {
  return PHYSICS_TIMESTEP_ACTIVE * (1 - physicsFriction(idleMs, rampMs));
}

export type PhysicsForceRest = {
  timestep: number;
  damping: number;
  springConstant: number;
  gravitationalConstant: number;
  centralGravity: number;
};

export type PhysicsForceOptions = {
  damping?: number;
  springConstant?: number;
  gravitationalConstant?: number;
  centralGravity?: number;
};

export type NetworkPhysicsHandle = {
  timestep: number;
  options?: {
    timestep?: number;
    wind?: unknown;
    forceAtlas2Based?: PhysicsForceOptions;
    barnesHut?: PhysicsForceOptions;
  };
  modelOptions?: PhysicsForceOptions;
  physicsBody?: { velocities?: Record<string, { x: number; y: number }> };
};

function scalePull(rest: number, pull: number): number {
  return rest * pull;
}

/**
 * Apply idle friction on the live vis-network physics engine.
 * vis-network copies `options.timestep` every tick, so that value must be
 * scaled too. Spring/gravity/repulsion are scaled so connected clusters stop.
 */
export function applyNetworkFriction(
  physics: NetworkPhysicsHandle,
  idleMs: number,
  rest: PhysicsForceRest,
  rampMs: number = PHYSICS_FRICTION_RAMP_MS,
): void {
  const friction = physicsFriction(idleMs, rampMs);
  const pull = 1 - friction;
  const timestep = rest.timestep * pull;
  physics.timestep = timestep;
  if (physics.options) {
    physics.options.timestep = timestep;
  }

  const model =
    physics.modelOptions
    ?? physics.options?.barnesHut
    ?? physics.options?.forceAtlas2Based;
  if (model) {
    model.damping = physicsDampingForIdle(idleMs, rampMs);
    model.springConstant = scalePull(rest.springConstant, pull);
    model.gravitationalConstant = scalePull(rest.gravitationalConstant, pull);
    model.centralGravity = scalePull(rest.centralGravity, pull);
  }

  if (friction < 1) {
    return;
  }
  const velocities = physics.physicsBody?.velocities;
  if (!velocities) {
    return;
  }
  for (const velocity of Object.values(velocities)) {
    velocity.x = 0;
    velocity.y = 0;
  }
}

export type GraphPoint = { x: number; y: number };

export type FoldSpawnNode = {
  id: string;
  kind: "counter" | "node";
  ownerId: string | null;
  /** Counter the node is unfolding from, if any. */
  counterId?: string | null;
  /** Hidden neighbors a new counter represents (children or parents). */
  neighborIds: string[];
};

/** How far from a counter to place newly unfolded siblings. */
export const SPAWN_NEAR_RADIUS = 48;

export function centroidOf(points: GraphPoint[]): GraphPoint {
  if (points.length === 0) {
    return { x: 0, y: 0 };
  }
  let x = 0;
  let y = 0;
  for (const point of points) {
    x += point.x;
    y += point.y;
  }
  return { x: x / points.length, y: y / points.length };
}

function ringAround(
  ids: string[],
  center: GraphPoint,
  radius: number,
): Record<string, GraphPoint> {
  const placed: Record<string, GraphPoint> = {};
  if (ids.length === 0) {
    return placed;
  }
  ids.forEach((id, index) => {
    const angle = (2 * Math.PI * index) / ids.length - Math.PI / 2;
    placed[id] = {
      x: center.x + radius * Math.cos(angle),
      y: center.y + radius * Math.sin(angle),
    };
  });
  return placed;
}

function knownPoint(
  known: Record<string, GraphPoint>,
  id: string | null | undefined,
): GraphPoint | null {
  if (!id) {
    return null;
  }
  return known[id] ?? known[String(id)] ?? null;
}

/**
 * Place newly added fold nodes:
 * - a new counter at the last position of the node(s) it replaces
 * - unfolded nodes in a ring around the counter they came from
 */
export function spawnPositionsForFoldChange(
  known: Record<string, GraphPoint>,
  added: FoldSpawnNode[],
  nearRadius = SPAWN_NEAR_RADIUS,
): Record<string, GraphPoint> {
  if (added.length === 0) {
    return {};
  }

  const result: Record<string, GraphPoint> = {};
  const placed: Record<string, GraphPoint> = { ...known };
  const fallback = centroidOf(Object.values(known));
  const counters = added.filter((item) => item.kind === "counter");
  const nodes = added.filter((item) => item.kind === "node");

  for (const counter of counters) {
    const points = counter.neighborIds
      .map((id) => knownPoint(placed, id))
      .filter((point): point is GraphPoint => point != null);
    if (points.length === 0) {
      continue;
    }
    const average = centroidOf(points);
    result[counter.id] = average;
    placed[counter.id] = average;
  }

  const groups = new Map<string, string[]>();
  for (const node of nodes) {
    const key = node.counterId || node.ownerId || "";
    const ids = groups.get(key) ?? [];
    ids.push(node.id);
    groups.set(key, ids);
  }
  for (const [key, ids] of groups) {
    const sample = nodes.find((node) => (node.counterId || node.ownerId || "") === key);
    const anchor =
      knownPoint(placed, key)
      || knownPoint(placed, sample?.counterId)
      || knownPoint(placed, sample?.ownerId)
      || fallback;
    const ring = ringAround(ids, anchor, nearRadius);
    for (const id of ids) {
      result[id] = ring[id];
      placed[id] = ring[id];
    }
  }

  for (const counter of counters) {
    if (result[counter.id]) {
      continue;
    }
    const ownerPos = knownPoint(placed, counter.ownerId);
    result[counter.id] = ownerPos ? { x: ownerPos.x, y: ownerPos.y } : { ...fallback };
    placed[counter.id] = result[counter.id];
  }

  return result;
}
