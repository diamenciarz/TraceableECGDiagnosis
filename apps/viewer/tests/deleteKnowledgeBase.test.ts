import { afterEach, describe, expect, it, vi } from "vitest";

const http = vi.hoisted(() => ({
  delete: vi.fn(),
  post: vi.fn(),
}));

vi.mock("axios", () => ({
  default: {
    create: () => http,
  },
}));

import { deleteKnowledgeBase, saveActiveKb } from "../src/services/api";
import {
  resetCacheInputsChangedForTests,
  subscribeCacheInputsChanged,
} from "../src/cacheInputEvents";

describe("active KB cache-input notify", () => {
  afterEach(() => {
    resetCacheInputsChangedForTests();
    http.delete.mockReset();
    http.post.mockReset();
  });

  it("notifies cache-input listeners when switching the active KB", async () => {
    http.post.mockResolvedValue({ data: { path: "b.graphml", source: "stored" } });
    const seen: number[] = [];
    const stop = subscribeCacheInputsChanged((generation) => {
      seen.push(generation);
    });
    await expect(saveActiveKb("b.graphml")).resolves.toEqual({
      path: "b.graphml",
      source: "stored",
    });
    expect(http.post).toHaveBeenCalledWith("/api/active-kb", { path: "b.graphml" });
    expect(seen).toEqual([1]);
    stop();
  });

  it("notifies cache-input listeners after a successful delete", async () => {
    http.delete.mockResolvedValue({ data: { path: "b.graphml", graphs: ["a.graphml"] } });
    const seen: number[] = [];
    const stop = subscribeCacheInputsChanged((generation) => {
      seen.push(generation);
    });
    await expect(deleteKnowledgeBase("b.graphml")).resolves.toEqual({
      path: "b.graphml",
      graphs: ["a.graphml"],
    });
    expect(http.delete).toHaveBeenCalledWith("/api/graphs", { params: { path: "b.graphml" } });
    expect(seen).toEqual([1]);
    stop();
  });
});
