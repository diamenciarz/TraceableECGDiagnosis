import { describe, expect, it } from "vitest";

import {
  LEDGER_STATUS_BG_HEX,
  LEDGER_STATUS_CONTRAST_TARGETS,
  LEDGER_STATUS_TEXT_HEX,
  contrastRatio,
  ledgerStatusButtonBgHex,
  mixLedgerStatusButtonBg,
} from "../src/components/reasoning/reasoningCoverageStatus";

describe("reasoningCoverageStatus contrast", () => {
  it("mixes diagnosis button backgrounds darker than the status colour", () => {
    for (const [status, bgHex] of Object.entries(LEDGER_STATUS_BG_HEX)) {
      const buttonHex = mixLedgerStatusButtonBg(bgHex);
      expect(ledgerStatusButtonBgHex(status)).toBe(buttonHex);
      expect(buttonHex.toLowerCase()).not.toBe(bgHex.toLowerCase());
    }
  });

  it("keeps ledger text at WCAG AA contrast on every status and button shade", () => {
    for (const target of LEDGER_STATUS_CONTRAST_TARGETS) {
      expect(contrastRatio(LEDGER_STATUS_TEXT_HEX, target.backgroundHex)).toBeGreaterThanOrEqual(4.5);
      expect(contrastRatio(LEDGER_STATUS_TEXT_HEX, target.buttonHex)).toBeGreaterThanOrEqual(4.5);
    }
  });
});
