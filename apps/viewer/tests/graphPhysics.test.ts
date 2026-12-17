import { describe, expect, it } from "vitest";

import {
  PHYSICS_DAMPING_ACTIVE,
  PHYSICS_DAMPING_REST,
  PHYSICS_FRICTION_RAMP_MS,
  PHYSICS_FRICTION_RAMP_MS_MAX,
  PHYSICS_FRICTION_RAMP_MS_MIN,
  PHYSICS_TIMESTEP_ACTIVE,
  applyNetworkFriction,
  frictionRampMsForNodeCount,
  physicsDampingForIdle,
  physicsFriction,
  physicsTimestepForIdle,
  SPAWN_NEAR_RADIUS,
  spawnPositionsForFoldChange,
} from "../src/utils/graphPhysics";

describe("graph physics friction", () => {
  it("is zero at the last interaction and 100% after 5 seconds", () => {
    expect(physicsFriction(0)).toBe(0);
    expect(physicsFriction(PHYSICS_FRICTION_RAMP_MS / 2)).toBe(0.5);
    expect(physicsFriction(PHYSICS_FRICTION_RAMP_MS)).toBe(1);
    expect(physicsFriction(PHYSICS_FRICTION_RAMP_MS * 2)).toBe(1);
  });

  it("lengthens the friction ramp as more nodes are visible", () => {
    expect(frictionRampMsForNodeCount(1)).toBe(PHYSICS_FRICTION_RAMP_MS_MIN);
    expect(frictionRampMsForNodeCount(6)).toBe(PHYSICS_FRICTION_RAMP_MS_MIN);
    expect(frictionRampMsForNodeCount(150)).toBe(PHYSICS_FRICTION_RAMP_MS_MAX);
    expect(frictionRampMsForNodeCount(400)).toBe(PHYSICS_FRICTION_RAMP_MS_MAX);
    const mid = frictionRampMsForNodeCount(78);
    expect(mid).toBeGreaterThan(PHYSICS_FRICTION_RAMP_MS_MIN);
    expect(mid).toBeLessThan(PHYSICS_FRICTION_RAMP_MS_MAX);
    expect(physicsFriction(1000, 2000)).toBe(0.5);
    expect(physicsFriction(2000, 2000)).toBe(1);
    expect(physicsFriction(5000, 10000)).toBe(0.5);
  });

  it("ramps damping from active to rest over the friction window", () => {
    expect(physicsDampingForIdle(0)).toBe(PHYSICS_DAMPING_ACTIVE);
    expect(physicsDampingForIdle(PHYSICS_FRICTION_RAMP_MS)).toBe(PHYSICS_DAMPING_REST);
    expect(physicsDampingForIdle(PHYSICS_FRICTION_RAMP_MS / 2)).toBe(
      (PHYSICS_DAMPING_ACTIVE + PHYSICS_DAMPING_REST) / 2,
    );
  });

  it("scales the physics timestep to zero at full friction", () => {
    expect(physicsTimestepForIdle(0)).toBe(PHYSICS_TIMESTEP_ACTIVE);
    expect(physicsTimestepForIdle(PHYSICS_FRICTION_RAMP_MS / 2)).toBe(PHYSICS_TIMESTEP_ACTIVE / 2);
    expect(physicsTimestepForIdle(PHYSICS_FRICTION_RAMP_MS)).toBe(0);
  });

  it("writes timestep onto the live physics engine and clears leftover velocity", () => {
    const rest = {
      timestep: PHYSICS_TIMESTEP_ACTIVE,
      damping: PHYSICS_DAMPING_ACTIVE,
      springConstant: 0.018,
      gravitationalConstant: -90,
      centralGravity: 0,
    };
    const physics = {
      timestep: PHYSICS_TIMESTEP_ACTIVE,
      options: {
        timestep: PHYSICS_TIMESTEP_ACTIVE,
        forceAtlas2Based: {
          damping: PHYSICS_DAMPING_ACTIVE,
          springConstant: 0.018,
          gravitationalConstant: -90,
          centralGravity: 0,
        },
      },
      modelOptions: {
        damping: PHYSICS_DAMPING_ACTIVE,
        springConstant: 0.018,
        gravitationalConstant: -90,
        centralGravity: 0,
      },
      physicsBody: { velocities: { n1: { x: 4, y: -2 } } },
    };
    applyNetworkFriction(physics, PHYSICS_FRICTION_RAMP_MS / 2, rest);
    expect(physics.timestep).toBe(PHYSICS_TIMESTEP_ACTIVE / 2);
    expect(physics.options.timestep).toBe(PHYSICS_TIMESTEP_ACTIVE / 2);
    expect(physics.modelOptions.springConstant).toBeCloseTo(0.009);
    expect(physics.modelOptions.gravitationalConstant).toBeCloseTo(-45);
    expect(physics.physicsBody.velocities.n1).toEqual({ x: 4, y: -2 });
    applyNetworkFriction(physics, PHYSICS_FRICTION_RAMP_MS, rest);
    expect(physics.timestep).toBe(0);
    expect(physics.options.timestep).toBe(0);
    expect(physics.modelOptions.springConstant).toBe(0);
    expect(physics.modelOptions.gravitationalConstant).toBeCloseTo(0);
    expect(physics.modelOptions.centralGravity).toBe(0);
    expect(physics.modelOptions.damping).toBe(PHYSICS_DAMPING_REST);
    expect(physics.physicsBody.velocities.n1).toEqual({ x: 0, y: 0 });
  });
});

describe("spawnPositionsForFoldChange", () => {
  it("places unfolded nodes around the counter they came from, not the graph center", () => {
    const spawned = spawnPositionsForFoldChange(
      {
        owner: { x: 0, y: 0 },
        counter: { x: 120, y: 40 },
      },
      [
        {
          id: "child",
          kind: "node",
          ownerId: "owner",
          counterId: "counter",
          neighborIds: [],
        },
      ],
    );
    expect(spawned.child).toEqual({ x: 120, y: 40 - SPAWN_NEAR_RADIUS });
    expect(spawned.child).not.toEqual({ x: 0, y: 0 });
  });

  it("rings several unfolded nodes around the counter", () => {
    const spawned = spawnPositionsForFoldChange(
      {
        owner: { x: 0, y: 0 },
        counter: { x: 200, y: 80 },
      },
      ["a", "b"].map((id) => ({
        id,
        kind: "node" as const,
        ownerId: "owner",
        counterId: "counter",
        neighborIds: [],
      })),
    );
    expect(spawned.a).toEqual({ x: 200, y: 80 - SPAWN_NEAR_RADIUS });
    expect(spawned.b).toEqual({ x: 200, y: 80 + SPAWN_NEAR_RADIUS });
  });

  it("places a new counter where the folded node was, not on the owner", () => {
    const spawned = spawnPositionsForFoldChange(
      {
        owner: { x: 0, y: 0 },
        folded: { x: 140, y: -30 },
      },
      [
        {
          id: "counter",
          kind: "counter",
          ownerId: "owner",
          neighborIds: ["folded"],
        },
      ],
    );
    expect(spawned.counter).toEqual({ x: 140, y: -30 });
  });

  it("places a new counter at the average of its direct children", () => {
    const spawned = spawnPositionsForFoldChange(
      {
        owner: { x: 0, y: 0 },
        a: { x: 10, y: 0 },
        b: { x: 30, y: 20 },
      },
      [
        {
          id: "counter",
          kind: "counter",
          ownerId: "owner",
          neighborIds: ["a", "b"],
        },
      ],
    );
    expect(spawned.counter).toEqual({ x: 20, y: 10 });
  });
});
