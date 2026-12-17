import { describe, expect, it } from "vitest";

import {
  missingSplitWarnings,
  splitResolveRequest,
} from "../src/components/evaluation/state/splitResolveRequest";

describe("splitResolveRequest", () => {
  it("keeps a real version and treats a malformed one as missing", () => {
    const version = "sp1-0123456789ab";
    const { request, malformed } = splitResolveRequest({
      tiny: version,
      old: "holdout",
      gone: null,
      blank: "",
    });
    expect(request).toEqual({ tiny: version, old: null, gone: null, blank: null });
    expect(malformed).toEqual([{ dataset: "old", version: "holdout" }]);
    expect(missingSplitWarnings(malformed)).toEqual([
      {
        dataset: "old",
        code: "missing_version",
        message: "split holdout no longer exists",
      },
    ]);
  });
});
