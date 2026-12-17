import { createElement } from "react";

import { cleanup, render } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { MarkdownView } from "../src/components/MarkdownView";
import { ReportMarkdown } from "../src/components/ReportMarkdown";
import { parseBraceHref } from "../src/utils/reportLinks";
import {
  isTableSeparator,
  normalizeMarkdown,
  parseBlocks,
  parseInline,
  safeMarkdownHref,
  type Block,
  type Inline,
  type Span,
} from "../src/utils/markdownTokens";

function textOf(nodes: Inline[]): string {
  return nodes.map((node) => {
    if (node.kind === "text") {
      return node.text;
    }
    if (node.kind === "strong" || node.kind === "em") {
      return textOf(node.children);
    }
    if (node.kind === "code") {
      return node.text;
    }
    if (node.kind === "link") {
      return textOf(node.label);
    }
    if (node.kind === "brace") {
      return node.body;
    }
    if (node.kind === "cite") {
      return node.ids.map((entry) => entry.id).join(",");
    }
    if (node.kind === "article") {
      return node.id;
    }
    return "";
  }).join("");
}

function assertTextOffsets(nodes: Inline[], source: string): void {
  for (const node of nodes) {
    if (node.kind === "text") {
      expect(source.slice(node.offset, node.offset + node.text.length)).toBe(node.text);
    } else if (node.kind === "strong" || node.kind === "em") {
      assertTextOffsets(node.children, source);
    } else if (node.kind === "link") {
      assertTextOffsets(node.label, source);
    } else if (node.kind === "code") {
      expect(source.slice(node.offset + 1, node.offset + 1 + node.text.length)).toBe(node.text);
    }
  }
}

function assertSpan(span: Span, source: string): void {
  expect(source.slice(span.offset, span.offset + span.raw.length)).toBe(span.raw);
  assertTextOffsets(span.inline, source);
}

function assertBlocks(blocks: Block[], source: string): void {
  const normalized = normalizeMarkdown(source);
  for (const block of blocks) {
    if (block.kind === "heading") {
      assertSpan(block.span, normalized);
    } else if (block.kind === "paragraph") {
      block.lines.forEach((line) => assertSpan(line, normalized));
    } else if (block.kind === "list") {
      block.items.forEach((item) => assertSpan(item, normalized));
    } else if (block.kind === "table") {
      block.header.forEach((cell) => assertSpan(cell, normalized));
      block.rows.forEach((row) => row.forEach((cell) => assertSpan(cell, normalized)));
    } else if (block.kind === "fence") {
      for (const line of block.lines) {
        expect(normalized.slice(line.offset, line.offset + line.text.length)).toBe(line.text);
      }
    }
  }
}

describe("isTableSeparator", () => {
  it("detects markdown table divider rows", () => {
    expect(isTableSeparator("| --- | --- |")).toBe(true);
    expect(isTableSeparator("not a table")).toBe(false);
  });
});

describe("parseInline", () => {
  it("keeps raw HTML as text", () => {
    const html = "<img src=x onerror=alert(1)>";
    expect(parseInline(html)).toEqual([{ kind: "text", text: html, offset: 0 }]);
  });

  it("never treats underscores as emphasis", () => {
    expect(parseInline("rule_type_4a_mi")).toEqual([
      { kind: "text", text: "rule_type_4a_mi", offset: 0 },
    ]);
    expect(parseInline("_not_italic_").every((node) => node.kind === "text")).toBe(true);
  });

  it("nests em inside strong, including a run of three asterisks", () => {
    const nested = parseInline("**bold *em* bold**");
    expect(nested[0]).toMatchObject({ kind: "strong" });
    if (nested[0]?.kind === "strong") {
      expect(nested[0].children.map((node) => node.kind)).toEqual(["text", "em", "text"]);
      expect(textOf(nested[0].children)).toBe("bold em bold");
    }
    const triple = parseInline("***x***");
    expect(triple[0]).toMatchObject({ kind: "strong" });
    if (triple[0]?.kind === "strong") {
      expect(triple[0].children[0]).toMatchObject({ kind: "em" });
      if (triple[0].children[0]?.kind === "em") {
        expect(triple[0].children[0].children).toEqual([{ kind: "text", text: "x", offset: 3 }]);
      }
    }
  });

  it("leaves an unclosed emphasis mark literal", () => {
    expect(parseInline("*foo")).toEqual([{ kind: "text", text: "*foo", offset: 0 }]);
    expect(parseInline("**foo")).toEqual([{ kind: "text", text: "**foo", offset: 0 }]);
  });

  it("lets code win over braces and links", () => {
    expect(parseInline("`{x}`")).toEqual([
      { kind: "code", text: "{x}", raw: "`{x}`", offset: 0 },
    ]);
    expect(parseInline("`[x](y)`")).toEqual([
      { kind: "code", text: "[x](y)", raw: "`[x](y)`", offset: 0 },
    ]);
  });

  it("parses a link label and one level of parentheses, and leaves deeper nesting literal", () => {
    const link = parseInline("[**x**](rule:a(b))");
    expect(link[0]).toMatchObject({ kind: "link", href: "rule:a(b)" });
    if (link[0]?.kind === "link") {
      expect(link[0].label[0]).toMatchObject({ kind: "strong" });
    }
    expect(parseInline("[x](javascript:alert(1))")[0]).toMatchObject({
      kind: "link",
      href: "javascript:alert(1)",
    });
    expect(parseInline("[x](a(b(c)))").every((node) => node.kind === "text")).toBe(true);
  });

  it("leaves footnote markers literal", () => {
    expect(parseInline("[^1]")).toEqual([{ kind: "text", text: "[^1]", offset: 0 }]);
    expect(parseInline("[^1]:")).toEqual([{ kind: "text", text: "[^1]:", offset: 0 }]);
  });

  it("(a) keeps a colon-less brace as a node link body", () => {
    expect(parseInline("{rule_type_4a_mi}")).toEqual([
      { kind: "brace", body: "rule_type_4a_mi", raw: "{rule_type_4a_mi}", offset: 0 },
    ]);
    expect(parseBraceHref("rule_type_4a_mi")).toMatchObject({
      scheme: "node",
      href: "node:rule_type_4a_mi",
    });
  });

  it("(b) matches cite and article before a brace, and {{x}} still braces the inner {x}", () => {
    const cite = parseInline("\\cite{a, b}");
    expect(cite).toHaveLength(1);
    expect(cite[0]).toMatchObject({ kind: "cite" });
    if (cite[0]?.kind === "cite") {
      expect(cite[0].ids.map((entry) => entry.id)).toEqual(["a", "b"]);
      expect("\\cite{a, b}".slice(cite[0].ids[0]?.offset, (cite[0].ids[0]?.offset ?? 0) + 1)).toBe("a");
      expect("\\cite{a, b}".slice(cite[0].ids[1]?.offset, (cite[0].ids[1]?.offset ?? 0) + 1)).toBe("b");
    }
    expect(parseInline("\\article{12}")[0]).toMatchObject({ kind: "article", id: "12" });
    const doubled = parseInline("{{x}}");
    expect(doubled.map((node) => node.kind)).toEqual(["text", "brace", "text"]);
    expect(doubled[1]).toMatchObject({ kind: "brace", body: "x", raw: "{x}" });
    expect(parseBraceHref("x").href).toBe("node:x");
  });

  it("(g) gives an escaped character its own text token at backslash offset + 1", () => {
    expect(parseInline("a\\*b")).toEqual([
      { kind: "text", text: "a", offset: 0 },
      { kind: "text", text: "*", offset: 2 },
      { kind: "text", text: "b", offset: 3 },
    ]);
    const kept = parseInline("a\\*b", 0, { escapes: false });
    expect(kept.some((node) => node.kind === "text" && node.text === "*" && node.offset === 2)).toBe(false);
    expect(textOf(kept)).toBe("a\\*b");
  });

  it("checks the offset invariant on every text token", () => {
    const source = "See **bold *em*** and `code` plus [**x**](https://example.com) {node} \\cite{a, b}.";
    assertTextOffsets(parseInline(source), source);
  });

  it("keeps nested brackets in the label up to the first closing bracket", () => {
    expect(parseInline("[outer [inner](http://in.example) tail](http://out.example)")).toEqual([
      {
        kind: "link",
        label: [{ kind: "text", text: "outer [inner", offset: 1 }],
        href: "http://in.example",
        raw: "[outer [inner](http://in.example)",
        offset: 0,
      },
      { kind: "text", text: " tail](http://out.example)", offset: 33 },
    ]);
    expect(parseInline("[[inner](http://in.example)]")).toEqual([
      {
        kind: "link",
        label: [{ kind: "text", text: "[inner", offset: 1 }],
        href: "http://in.example",
        raw: "[[inner](http://in.example)",
        offset: 0,
      },
      { kind: "text", text: "]", offset: 27 },
    ]);
    expect(parseInline("[a [b](c) d](e)")).toEqual([
      {
        kind: "link",
        label: [{ kind: "text", text: "a [b", offset: 1 }],
        href: "c",
        raw: "[a [b](c)",
        offset: 0,
      },
      { kind: "text", text: " d](e)", offset: 9 },
    ]);
    expect(parseInline("[[[closed](http://example.com)")).toEqual([
      {
        kind: "link",
        label: [{ kind: "text", text: "[[closed", offset: 1 }],
        href: "http://example.com",
        raw: "[[[closed](http://example.com)",
        offset: 0,
      },
    ]);
  });

  it("treats escaped brackets as text and still parses a later link", () => {
    const source = "see \\[x\\] and [y](http://example.com)";
    expect(parseInline(source)).toEqual([
      { kind: "text", text: "see ", offset: 0 },
      { kind: "text", text: "[", offset: 5 },
      { kind: "text", text: "x", offset: 6 },
      { kind: "text", text: "]", offset: 8 },
      { kind: "text", text: " and ", offset: 9 },
      {
        kind: "link",
        label: [{ kind: "text", text: "y", offset: 15 }],
        href: "http://example.com",
        raw: "[y](http://example.com)",
        offset: 14,
      },
    ]);
    expect(parseInline(source, 0, { escapes: false })).toEqual([
      { kind: "text", text: "see \\[x\\] and ", offset: 0 },
      {
        kind: "link",
        label: [{ kind: "text", text: "y", offset: 15 }],
        href: "http://example.com",
        raw: "[y](http://example.com)",
        offset: 14,
      },
    ]);
    expect(parseInline("[a\\]b](http://example.com)")).toEqual([
      { kind: "text", text: "[a", offset: 0 },
      { kind: "text", text: "]", offset: 3 },
      { kind: "text", text: "b](http://example.com)", offset: 4 },
    ]);
    assertTextOffsets(parseInline(source), source);
  });

  it("parses an image as a bang plus a link, and leaves an empty alt literal", () => {
    expect(parseInline("![alt](http://example.com/a.png)")).toEqual([
      { kind: "text", text: "!", offset: 0 },
      {
        kind: "link",
        label: [{ kind: "text", text: "alt", offset: 2 }],
        href: "http://example.com/a.png",
        raw: "[alt](http://example.com/a.png)",
        offset: 1,
      },
    ]);
    expect(parseInline("A ![bold *alt*](https://example.com/i.png) end")).toEqual([
      { kind: "text", text: "A !", offset: 0 },
      {
        kind: "link",
        label: [
          { kind: "text", text: "bold ", offset: 4 },
          {
            kind: "em",
            children: [{ kind: "text", text: "alt", offset: 10 }],
            raw: "*alt*",
            offset: 9,
          },
        ],
        href: "https://example.com/i.png",
        raw: "[bold *alt*](https://example.com/i.png)",
        offset: 3,
      },
      { kind: "text", text: " end", offset: 42 },
    ]);
    expect(parseInline("![](http://example.com/empty.png)")).toEqual([
      { kind: "text", text: "![](http://example.com/empty.png)", offset: 0 },
    ]);
  });

  it("leaves an unclosed opener literal when a later link closes", () => {
    expect(parseInline("[a](no-close [ok](http://example.com)")).toEqual([
      { kind: "text", text: "[a](no-close ", offset: 0 },
      {
        kind: "link",
        label: [{ kind: "text", text: "ok", offset: 14 }],
        href: "http://example.com",
        raw: "[ok](http://example.com)",
        offset: 13,
      },
    ]);
    const mixed = "[[[x] [ok](http://example.com) and ![alt](http://example.com/a.png)";
    expect(parseInline(mixed)).toEqual([
      { kind: "text", text: "[[[x] ", offset: 0 },
      {
        kind: "link",
        label: [{ kind: "text", text: "ok", offset: 7 }],
        href: "http://example.com",
        raw: "[ok](http://example.com)",
        offset: 6,
      },
      { kind: "text", text: " and !", offset: 30 },
      {
        kind: "link",
        label: [{ kind: "text", text: "alt", offset: 37 }],
        href: "http://example.com/a.png",
        raw: "[alt](http://example.com/a.png)",
        offset: 36,
      },
    ]);
    assertTextOffsets(parseInline(mixed), mixed);
  });

  it("finds the next ']' per opener when a shallow empty label breaks a deeper match", () => {
    expect(parseInline("[](a) [b](c)")).toEqual([
      { kind: "text", text: "[](a) ", offset: 0 },
      {
        kind: "link",
        label: [{ kind: "text", text: "b", offset: 7 }],
        href: "c",
        raw: "[b](c)",
        offset: 6,
      },
    ]);
    expect(parseInline("[]](x)")).toEqual([{ kind: "text", text: "[]](x)", offset: 0 }]);
    assertTextOffsets(parseInline("[](a) [b](c)"), "[](a) [b](c)");
  });
});

describe("parseBlocks", () => {
  it("gives CRLF and a lone CR the same blocks as LF", () => {
    expect(parseBlocks("a\r\nb")).toEqual(parseBlocks("a\nb"));
    expect(parseBlocks("a\rb")).toEqual(parseBlocks("a\nb"));
  });

  it("(d) treats a line of only *** as a rule", () => {
    expect(parseBlocks("***")).toEqual([{ kind: "rule" }]);
    expect(parseBlocks("---")).toEqual([{ kind: "rule" }]);
  });

  it("stops a paragraph at an ordered list, a heading, a fence, a rule and a table", () => {
    const blocks = parseBlocks("hello\n1. item\n\n# Title\n\nstill\n---\n\n| A | B |\n| --- | --- |\n| 1 | 2 |\n\n```\n**no**\n```");
    expect(blocks.map((block) => block.kind)).toEqual([
      "paragraph",
      "list",
      "heading",
      "paragraph",
      "rule",
      "table",
      "fence",
    ]);
    const list = blocks[1];
    expect(list).toMatchObject({ kind: "list", ordered: true });
    if (list?.kind === "list") {
      expect(list.items.map((item) => item.raw)).toEqual(["item"]);
    }
    const fence = blocks[6];
    expect(fence).toMatchObject({ kind: "fence", lang: "" });
    if (fence?.kind === "fence") {
      expect(fence.lines.map((line) => line.text)).toEqual(["**no**"]);
    }
  });

  it("pads short table rows, cuts long ones, and keeps a pipe inside {{ }}", () => {
    const [table] = parseBlocks("| A | B |\n| --- | --- |\n| only |\n| 1 | 2 | 3 |\n| {{value a|b}} | x |");
    expect(table?.kind).toBe("table");
    if (table?.kind === "table") {
      expect(table.header.map((cell) => cell.raw)).toEqual(["A", "B"]);
      expect(table.rows[0]?.map((cell) => cell.raw)).toEqual(["only", ""]);
      expect(table.rows[1]?.map((cell) => cell.raw)).toEqual(["1", "2"]);
      expect(table.rows[2]?.map((cell) => cell.raw)).toEqual(["{{value a|b}}", "x"]);
    }
  });

  it("treats \\| as a literal pipe in a cell even when escapes are off", () => {
    const [table] = parseBlocks("| a \\| b | c |\n| --- | --- |", { escapes: false });
    expect(table?.kind).toBe("table");
    if (table?.kind === "table") {
      expect(table.header.map((cell) => cell.raw)).toEqual(["a \\| b", "c"]);
      expect(textOf(table.header[0]?.inline ?? [])).toBe("a | b");
    }
  });

  it("keeps MarkdownView escapes off so a windows path stays byte-identical", () => {
    const source = "C:\\data\\{x}";
    const [block] = parseBlocks(source, { escapes: false });
    expect(block?.kind).toBe("paragraph");
    if (block?.kind === "paragraph") {
      const visible = block.lines[0]?.inline.map((node) => (
        node.kind === "brace" ? node.raw : node.kind === "text" ? node.text : ""
      )).join("");
      expect(visible).toBe(source);
    }
  });

  it("ends a list when a fence line starts", () => {
    const blocks = parseBlocks("- item\n```\ncode\n```");
    expect(blocks.map((block) => block.kind)).toEqual(["list", "fence"]);
  });

  it("checks span.raw against the normalized source", () => {
    const source = "# Title\n\n- item\n\n| A | B |\n| --- | --- |\n| 1 | 2 |\n\n```js\nconst x = 1;\n```\n";
    assertBlocks(parseBlocks(source), source);
  });
});

describe("safeMarkdownHref", () => {
  it("rejects unsafe, protocol-relative and undecodable hrefs", () => {
    const rejected = [
      "//evil.example",
      "/\\evil.example",
      "\\\\evil",
      "\\evil",
      "JaVaScRiPt%3A",
      "JaVaScRiPt%3A%E0",
      "a%E0b",
      "&#106;avascript:",
      "data:",
      "vbscript:",
      "javascript:alert(1)",
      "node:",
    ];
    for (const href of rejected) {
      expect(safeMarkdownHref(href)).toBeNull();
    }
  });

  it("allows http(s), mailto and relative hrefs, and grammar schemes only with the flag", () => {
    expect(safeMarkdownHref("https:")).toBe("https:");
    expect(safeMarkdownHref("mailto:")).toBe("mailto:");
    expect(safeMarkdownHref("./a")).toBe("./a");
    expect(safeMarkdownHref(" https://example.com ")).toBe("https://example.com");
    expect(safeMarkdownHref("node:y")).toBeNull();
    expect(safeMarkdownHref("node:y", { grammar: true })).toBe("node:y");
    expect(safeMarkdownHref("Rule:x", { grammar: true })).toBe("Rule:x");
    expect(safeMarkdownHref(" rule:x", { grammar: true })).toBe("rule:x");
  });
});

describe("emphasis matching stays near-linear", () => {
  function covered(nodes: Inline[]): string {
    return nodes.map((node) => (node.kind === "text" ? node.text : node.raw)).join("");
  }

  const probes: Array<[string, string]> = [
    ["5000 asterisks", "*".repeat(5000)],
    ["masked ids repeated 500 times", "ID ****1234 ".repeat(500)],
    ["mixed openers repeated 1000 times", "**a *".repeat(1000)],
    ["40 asterisks", "*".repeat(40)],
    ["80 asterisks", "*".repeat(80)],
    ["500 asterisks", "*".repeat(500)],
    ["masked ids repeated 18 times", "ID ****1234 ".repeat(18)],
    ["mixed openers repeated 30 times", "**a *".repeat(30)],
    ["star words repeated 8000 times", "*a ".repeat(8000)],
    ["open brackets repeated 8000 times", "[".repeat(8000)],
    ["unclosed links repeated 2000 times", "[a](".repeat(2000)],
    ["open braces repeated 8000 times", "{".repeat(8000)],
    ["strong words repeated 8000 times", "**x ".repeat(8000)],
    ["estimate sentences repeated 400 times", "Values marked * are estimates; ".repeat(400)],
    ["heart-rate notes repeated 800 times", ("**HR** 80 bpm * ").repeat(800)],
    ["statistic stars repeated 400 times", "p<0.05* vs p<0.01** ".repeat(400)],
    ["footnote marks repeated 400 times", "dose* and route** ".repeat(400)],
    ["320 asterisks inside a sentence", `Note: ${"*".repeat(320)} end`],
    ["unclosed strong repeated 800 times", "**a ".repeat(800)],
    ["trailing strong marks repeated 800 times", "*a **".repeat(800)],
    ["trailing asterisks repeated 8000 times", "a*".repeat(8000)],
  ];

  it.each(probes)("%s parses in under 300 ms without throwing", (_label, source) => {
    const started = performance.now();
    const nodes = parseInline(source);
    expect(performance.now() - started).toBeLessThan(300);
    expect(covered(nodes)).toBe(source);
  });
});

function emphasisDepth(nodes: Inline[]): number {
  let deepest = 0;
  for (const node of nodes) {
    if (node.kind === "strong" || node.kind === "em") {
      deepest = Math.max(deepest, 1 + emphasisDepth(node.children));
    } else if (node.kind === "link") {
      deepest = Math.max(deepest, emphasisDepth(node.label));
    }
  }
  return deepest;
}

describe("unclosed '[' stays linear", () => {
  function timeUnclosed(count: number): number {
    const source = "[".repeat(count);
    const started = performance.now();
    const nodes = parseInline(source);
    const elapsed = performance.now() - started;
    expect(textOf(nodes)).toBe(source);
    return elapsed;
  }

  function bestTime(count: number): number {
    let best = Number.POSITIVE_INFINITY;
    for (let run = 0; run < 3; run += 1) {
      best = Math.min(best, timeUnclosed(count));
    }
    return best;
  }

  it("grows much slower than the square of a run of '[' and finishes a long run quickly", () => {
    const count = 50_000;
    timeUnclosed(count);
    const small = bestTime(count);
    const grown = bestTime(count * 4);
    // 4x length is about 4x time when the scan is linear, and about 16x when
    // each '[' walks to the end. 10 sits between those, with room for CI noise.
    expect(small).toBeGreaterThan(0);
    expect(grown).toBeLessThan(small * 10);
    expect(timeUnclosed(800_000)).toBeLessThan(1_000);
  }, 30_000);

  function staggeredBrackets(count: number): string {
    return "[".repeat(count) + "a](" + "(y)".repeat(count);
  }

  function bestTimeSource(build: (count: number) => string, count: number): number {
    const source = build(count);
    let best = Number.POSITIVE_INFINITY;
    for (let run = 0; run < 3; run += 1) {
      const started = performance.now();
      const nodes = parseInline(source);
      const elapsed = performance.now() - started;
      expect(textOf(nodes)).toBe(source);
      best = Math.min(best, elapsed);
    }
    return best;
  }

  it("reuses href-close results across many paired parens after a long '[' run", () => {
    const count = 5_000;
    const source = staggeredBrackets(count);
    parseInline(source);
    const small = bestTimeSource(staggeredBrackets, count);
    const grown = bestTimeSource(staggeredBrackets, count * 4);
    expect(small).toBeGreaterThan(0);
    expect(grown).toBeLessThan(small * 10);
  }, 30_000);
});

describe("emphasis nesting stays within the renderer stack", () => {
  const deepStars = `${"*".repeat(10000)}a${"*".repeat(10000)}`;

  it("keeps a ten-thousand-star nest at most 32 levels deep", () => {
    expect(emphasisDepth(parseInline(deepStars))).toBeLessThanOrEqual(32);
  });

  it("renders a ten-thousand-star nest through ReportMarkdown and MarkdownView", () => {
    expect(() => {
      render(createElement(MarkdownView, { source: deepStars }));
    }).not.toThrow();
    cleanup();
    expect(() => {
      render(createElement(ReportMarkdown, {
        blocks: [{ type: "text" as const, markdown: deepStars }],
      }));
    }).not.toThrow();
    cleanup();
  });
});
