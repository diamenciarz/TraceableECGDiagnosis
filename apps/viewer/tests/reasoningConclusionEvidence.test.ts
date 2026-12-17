import { describe, expect, it } from "vitest";

import { parseConclusionEvidenceLine } from "../src/components/reasoning/reasoningConclusionEvidence";

describe("parseConclusionEvidenceLine", () => {
  it("splits evidence preview lines into id and bullet parts", () => {
    const parsed = parseConclusionEvidenceLine(
      "[E47: wide_qrs_rule fired on all; st_deviation_j_point:@2,9:V1; doc:referral_note]",
    );
    expect(parsed?.evidenceId).toBe("E47");
    expect(parsed?.bullets).toHaveLength(3);
    expect(parsed?.bullets[0].ruleRef?.id).toBe("wide_qrs_rule");
    expect(parsed?.bullets[1].featureRef?.id).toBe("st_deviation_j_point");
  });
});
