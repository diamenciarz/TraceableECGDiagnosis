import { describe, expect, it } from "vitest";

import { parseMotivationLinks } from "../src/utils/motivationLinks";

describe("parseMotivationLinks", () => {
  it("turns brace tokens into citation hyperlinks", () => {
    const parts = parseMotivationLinks(
      "The values of {ST_deviation_J_point_lead_V3} are too low for a {43} year old patient.",
      [
        { kind: "symptom", id: "ST_deviation_J_point_lead_V3" },
        { kind: "patient", field: "age", value: "43" },
      ],
    );
    const links = parts.filter((part) => part.kind === "link");
    expect(links).toHaveLength(2);
    expect(links[0]).toMatchObject({ text: "ST_deviation_J_point_lead_V3", citation: { id: "ST_deviation_J_point_lead_V3" } });
    expect(links[1]).toMatchObject({ text: "43", citation: { field: "age", value: "43" } });
  });

  it("leaves an unmatched brace token as text", () => {
    const parts = parseMotivationLinks("See {missing} here", [{ kind: "symptom", id: "other" }]);
    expect(parts).toEqual([
      { kind: "text", text: "See " },
      { kind: "text", text: "{missing}" },
      { kind: "text", text: " here" },
    ]);
  });

  it("indexes a numeric token into the citation list and keeps trailing text", () => {
    const citations = [
      { kind: "symptom", id: "zero" },
      { kind: "symptom", id: "one" },
    ];
    expect(parseMotivationLinks("{1} remains", citations)).toEqual([
      { kind: "link", text: "1", citation: citations[1] },
      { kind: "text", text: " remains" },
    ]);
    expect(parseMotivationLinks("{0}", citations)).toEqual([
      { kind: "link", text: "0", citation: citations[0] },
    ]);
  });
});
