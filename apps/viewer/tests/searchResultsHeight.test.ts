import { describe, expect, it } from "vitest";

import { splitTrackTemplate } from "../src/utils/uiPreferences";

describe("search results split tracks", () => {
  it("keeps the splitter on-screen when the list is collapsed or fully open", () => {
    expect(splitTrackTemplate(0)).toBe("0px 6px minmax(0, 1fr)");
    expect(splitTrackTemplate(1)).toBe("minmax(0, 1fr) 6px 0px");
    expect(splitTrackTemplate(0.25)).toBe("minmax(0, 0.25fr) 6px minmax(0, 0.75fr)");
  });
});
