import { describe, expect, it } from "vitest";

import {
  buildGraphTree,
  defaultExpandedGraphKeys,
  descendantFolderKeys,
} from "../src/utils/graphTree";

describe("buildGraphTree", () => {
  it("nests run and checkpoint folders and keeps root graphml files as leaves", () => {
    const tree = buildGraphTree([
      "b.graphml",
      "run_x/Graph.graphml",
      "run_x/checkpoints/0002_phase/Graph.graphml",
      "run_x/checkpoints/0001_phase/Graph.graphml",
    ]);

    expect(tree.map((node) => node.name)).toEqual(["run_x", "b.graphml"]);
    const run = tree[0];
    expect(run.children.map((node) => node.name)).toEqual(["checkpoints", "Graph.graphml"]);
    expect(run.children[1].graphPath).toBe("run_x/Graph.graphml");
    expect(run.children[0].children.map((node) => node.name)).toEqual([
      "0001_phase",
      "0002_phase",
    ]);
  });

  it("expands top-level folders and the selected graph path", () => {
    const tree = buildGraphTree([
      "run_x/Graph.graphml",
      "run_x/checkpoints/0002_phase/Graph.graphml",
    ]);
    const keys = defaultExpandedGraphKeys(tree, "run_x/checkpoints/0002_phase/Graph.graphml");
    expect(keys).toEqual(new Set([
      "run_x",
      "run_x/checkpoints",
      "run_x/checkpoints/0002_phase",
    ]));
    expect(descendantFolderKeys(tree[0])).toEqual([
      "run_x/checkpoints",
      "run_x/checkpoints/0002_phase",
    ]);
  });
});
