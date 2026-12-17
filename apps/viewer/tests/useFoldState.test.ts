import { describe, expect, it } from "vitest";

import {
  applyFoldToggle,
  collectDescendantIds,
  collectTreeIds,
  sameFoldSet,
} from "../src/hooks/useFoldState";

type Node = { id: string; children?: Node[] };

const tree: Node[] = [
  {
    id: "root",
    children: [
      { id: "child", children: [{ id: "leaf" }] },
      { id: "other" },
    ],
  },
];

const getId = (node: Node) => node.id;
const getChildren = (node: Node) => node.children;

describe("applyFoldToggle", () => {
  it("toggles a single id", () => {
    const opened = applyFoldToggle(new Set(), "root");
    expect([...opened]).toEqual(["root"]);
    expect([...applyFoldToggle(opened, "root")]).toEqual([]);
  });

  it("shift-click folds or unfolds descendants", () => {
    const opened = applyFoldToggle(new Set(), "root", {
      recursive: true,
      descendants: ["child", "leaf", "other"],
    });
    expect(opened.has("root")).toBe(true);
    expect(opened.has("child")).toBe(true);
    expect(opened.has("leaf")).toBe(true);
    const closed = applyFoldToggle(opened, "root", {
      recursive: true,
      descendants: ["child", "leaf", "other"],
    });
    expect(closed.size).toBe(0);
  });

  it("plain click leaves descendants alone", () => {
    const opened = applyFoldToggle(new Set(["root", "child"]), "root");
    expect(opened.has("root")).toBe(false);
    expect(opened.has("child")).toBe(true);
  });
});

describe("sameFoldSet", () => {
  it("compares fold id sets by contents", () => {
    expect(sameFoldSet(new Set(["a", "b"]), new Set(["b", "a"]))).toBe(true);
    expect(sameFoldSet(new Set(["a"]), new Set(["a", "b"]))).toBe(false);
  });
});

describe("collectTreeIds", () => {
  it("walks nested nodes and descendants of one id", () => {
    expect(collectTreeIds(tree, getId, getChildren)).toEqual(["root", "child", "leaf", "other"]);
    expect(collectDescendantIds(tree, "root", getId, getChildren)).toEqual(["child", "leaf", "other"]);
    expect(collectDescendantIds(tree, "child", getId, getChildren)).toEqual(["leaf"]);
    expect(collectDescendantIds(tree, "missing", getId, getChildren)).toEqual([]);
  });
});
