import { describe, expect, it } from "vitest";

import { compareWorkerIds } from "../src/utils/workerSort";

describe("compareWorkerIds", () => {
  it("sorts numeric suffixes so worker-2 comes before worker-10", () => {
    const ids = ["worker-10", "worker-2", "worker-1"];
    ids.sort(compareWorkerIds);
    expect(ids).toEqual(["worker-1", "worker-2", "worker-10"]);
  });

  it("sorts zero-padded ids by numeric value", () => {
    const ids = ["worker-010", "worker-002", "worker-001"];
    ids.sort(compareWorkerIds);
    expect(ids).toEqual(["worker-001", "worker-002", "worker-010"]);
  });
});
