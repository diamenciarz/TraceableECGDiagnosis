import type { Network } from "vis-network/standalone";

import type { GraphNodeFocusRequest } from "../types";

export const EMPTY_NODE_FOCUS_REQUEST: GraphNodeFocusRequest = { id: null, token: 0 };

export const NODE_FOCUS_OPTIONS = {
  scale: 1.1,
  animation: {
    duration: 300,
    easingFunction: "easeInOutQuad" as const,
  },
};

/** True when a new fit/focus token should move the camera (not on fold/unfold). */
export function shouldApplyCameraToken(previousToken: number, nextToken: number): boolean {
  return nextToken > 0 && nextToken !== previousToken;
}

/** Bump token so repeated clicks on the same node re-fire camera focus. */
export function nextNodeFocusRequest(
  previous: GraphNodeFocusRequest,
  nodeId: string,
): GraphNodeFocusRequest {
  return {
    id: nodeId,
    token: previous.token + 1,
  };
}

type NodeIdLookup = {
  has: (id: string) => boolean;
};

type CameraRedrawHandler = (...args: unknown[]) => void;

type NetworkCameraView = {
  viewFunction?: CameraRedrawHandler;
  easingTime?: number;
  body?: {
    emitter?: {
      off: (event: string, handler: CameraRedrawHandler) => void;
    };
  };
};

function getNetworkCameraView(
  network: object,
): NetworkCameraView | undefined {
  if (!("view" in network)) {
    return undefined;
  }

  const view = (network as { view?: unknown }).view;
  if (view == null || typeof view !== "object") {
    return undefined;
  }

  return view as NetworkCameraView;
}

/**
 * Drop the current vis-network camera animation listener.
 * animateView binds a new initRedraw handler without off when easingTime is 0.
 */
export function stopNetworkCameraAnimation(
  network: Network | null | undefined,
): void {
  if (!network) {
    return;
  }

  const view = getNetworkCameraView(network);
  if (!view) {
    return;
  }

  const handler = view.viewFunction;
  const emitter = view.body?.emitter;
  if (typeof handler === "function") {
    if (emitter && typeof emitter.off === "function") {
      emitter.off("initRedraw", handler);
    }
    view.viewFunction = undefined;
  }
  view.easingTime = 0;
}

/**
 * Center the vis-network camera on a single node.
 * Returns true when focus was applied.
 */
export function focusNetworkOnNode(
  network: Network | null | undefined,
  nodeId: string | null | undefined,
  knownNodeIds?: NodeIdLookup | Iterable<string> | null,
): boolean {
  if (!network || !nodeId) {
    return false;
  }

  if (knownNodeIds) {
    const lookup: NodeIdLookup =
      typeof (knownNodeIds as NodeIdLookup).has === "function"
        ? (knownNodeIds as NodeIdLookup)
        : {
            has: (id: string) => {
              for (const candidate of knownNodeIds as Iterable<string>) {
                if (candidate === id) return true;
              }
              return false;
            },
          };

    if (!lookup.has(nodeId)) {
      return false;
    }
  }

  stopNetworkCameraAnimation(network);
  network.focus(nodeId, NODE_FOCUS_OPTIONS);
  return true;
}

/** Fit the camera after cancelling any in-flight vis-network animation. */
export function fitNetwork(
  network: Network | null | undefined,
  options?: Parameters<Network["fit"]>[0],
): boolean {
  if (!network) {
    return false;
  }

  stopNetworkCameraAnimation(network);
  network.fit(options);
  return true;
}
