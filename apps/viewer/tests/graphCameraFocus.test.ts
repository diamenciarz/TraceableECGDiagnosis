import { describe, expect, it, vi } from "vitest";

import type { Network } from "vis-network/standalone";

import {
  EMPTY_NODE_FOCUS_REQUEST,
  fitNetwork,
  focusNetworkOnNode,
  nextNodeFocusRequest,
  shouldApplyCameraToken,
  stopNetworkCameraAnimation,
} from "../src/utils/graphCameraFocus";

type CameraRedrawHandler = (...args: unknown[]) => void;

function createStackedAnimationNetwork() {
  const on = vi.fn();
  const off = vi.fn();
  const order: string[] = [];
  const view: {
    viewFunction?: CameraRedrawHandler;
    easingTime: number;
    body: { emitter: { on: typeof on; off: typeof off } };
  } = {
    viewFunction: undefined,
    easingTime: 0,
    body: { emitter: { on, off } },
  };

  const startCameraAnimation = () => {
    // vis-network only offs the previous listener when easingTime != 0.
    if (view.easingTime !== 0 && typeof view.viewFunction === "function") {
      view.body.emitter.off("initRedraw", view.viewFunction);
    }
    const viewFunction: CameraRedrawHandler = () => {};
    view.viewFunction = viewFunction;
    view.body.emitter.on("initRedraw", viewFunction);
  };

  const focus = vi.fn(() => {
    order.push("focus");
    startCameraAnimation();
  });
  const fit = vi.fn(() => {
    order.push("fit");
    startCameraAnimation();
  });

  off.mockImplementation(() => {
    order.push("off");
  });

  const network = { focus, fit, view } as unknown as Network & {
    view: typeof view;
  };

  return { network, view, on, off, order, startCameraAnimation, focus, fit };
}

describe("graphCameraFocus", () => {
  it("does not apply the camera when the fit/focus token is unchanged", () => {
    expect(shouldApplyCameraToken(0, 0)).toBe(false);
    expect(shouldApplyCameraToken(3, 3)).toBe(false);
    expect(shouldApplyCameraToken(2, 3)).toBe(true);
  });

  it("bumps token on every next focus request", () => {
    const first = nextNodeFocusRequest(EMPTY_NODE_FOCUS_REQUEST, "n1");
    const second = nextNodeFocusRequest(first, "n1");

    expect(first).toEqual({ id: "n1", token: 1 });
    expect(second).toEqual({ id: "n1", token: 2 });
  });

  it("focuses the network when the node is known", () => {
    const focus = vi.fn();
    const network = { focus } as unknown as Network;

    expect(focusNetworkOnNode(network, "n1", new Set(["n1", "n2"]))).toBe(true);
    expect(focus).toHaveBeenCalledWith(
      "n1",
      expect.objectContaining({ scale: 1.1 }),
    );
  });

  it("skips focus when the node is unknown", () => {
    const focus = vi.fn();
    const network = { focus } as unknown as Network;

    expect(focusNetworkOnNode(network, "missing", new Set(["n1"]))).toBe(false);
    expect(focus).not.toHaveBeenCalled();
  });

  it("offs the current vis-network camera listener and focuses after stop", () => {
    const { network, view, off, order, startCameraAnimation } =
      createStackedAnimationNetwork();

    startCameraAnimation();
    startCameraAnimation();
    const stackedHandler = view.viewFunction;

    stopNetworkCameraAnimation(network);

    expect(off).toHaveBeenCalledWith("initRedraw", stackedHandler);
    expect(view.viewFunction).toBeUndefined();
    expect(view.easingTime).toBe(0);

    expect(focusNetworkOnNode(network, "n1")).toBe(true);
    expect(order).toEqual(["off", "focus"]);
  });

  it("stops the previous camera animation before each sequential focus", () => {
    const { network, order, startCameraAnimation } =
      createStackedAnimationNetwork();

    startCameraAnimation();
    expect(focusNetworkOnNode(network, "n1")).toBe(true);
    expect(focusNetworkOnNode(network, "n2")).toBe(true);
    expect(order).toEqual(["off", "focus", "off", "focus"]);
  });

  it("stops the previous camera animation before fit", () => {
    const { network, view, off, order, startCameraAnimation, fit } =
      createStackedAnimationNetwork();

    startCameraAnimation();
    const stackedHandler = view.viewFunction;

    expect(fitNetwork(network, { animation: { duration: 280, easingFunction: "easeInOutQuad" } })).toBe(true);
    expect(off).toHaveBeenCalledWith("initRedraw", stackedHandler);
    expect(fit).toHaveBeenCalledWith({ animation: { duration: 280, easingFunction: "easeInOutQuad" } });
    expect(order).toEqual(["off", "fit"]);
  });
});
