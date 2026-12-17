import { describe, expect, it, vi } from "vitest";

import { createWikiEventBus } from "../src/components/wiki/wikiEventBus";

describe("wikiEventBus", () => {
  it("delivers events on a topic and ignores the publisher's own tab", () => {
    const bus = createWikiEventBus();
    const signal = vi.fn();
    const timeline = vi.fn();
    bus.subscribe("x-domain", "signal", signal);
    bus.subscribe("x-domain", "timeline", timeline);
    bus.publish({ topic: "x-domain", tabId: "signal", domain: [0, 10] });
    expect(signal).not.toHaveBeenCalled();
    expect(timeline).toHaveBeenCalledWith({ topic: "x-domain", tabId: "signal", domain: [0, 10] });
  });

  it("stops delivering after unsubscribe", () => {
    const bus = createWikiEventBus();
    const listener = vi.fn();
    const unsubscribe = bus.subscribe("x-domain", "timeline", listener);
    bus.publish({ topic: "x-domain", tabId: "signal", domain: [1, 2] });
    unsubscribe();
    bus.publish({ topic: "x-domain", tabId: "signal", domain: [3, 4] });
    expect(listener).toHaveBeenCalledTimes(1);
    expect(bus.subscriberCount("x-domain")).toBe(0);
  });

  it("replays the last value of a still-open publisher to a late subscriber", () => {
    const bus = createWikiEventBus();
    bus.publish({ topic: "x-domain", tabId: "signal", domain: [5, 15] });
    const late = vi.fn();
    bus.subscribe("x-domain", "timeline", late);
    expect(late).toHaveBeenCalledWith({ topic: "x-domain", tabId: "signal", domain: [5, 15] });
    bus.closePublisher("signal");
    const afterClose = vi.fn();
    bus.subscribe("x-domain", "timeline-2", afterClose);
    expect(afterClose).not.toHaveBeenCalled();
  });

  it("replays pinned card state but not graph-focus tokens to a late subscriber", () => {
    const bus = createWikiEventBus();
    bus.publish({
      topic: "card-pin",
      tabId: "rule_cards",
      overlays: [{ lead: "V2", points: [1], ranges: [] }],
      selection: { kind: "rule", ruleName: "STEMI_rule", diagnosisName: "STEMI" },
      highlightedNodeIds: ["STEMI_rule"],
    });
    bus.publish({
      topic: "graph-focus",
      tabId: "rule_cards",
      request: { id: "STEMI_rule", token: 3 },
    });
    const pin = vi.fn();
    const focus = vi.fn();
    bus.subscribe("card-pin", "signal", pin);
    bus.subscribe("graph-focus", "graph", focus);
    expect(pin).toHaveBeenCalledTimes(1);
    expect(focus).not.toHaveBeenCalled();
  });
});
