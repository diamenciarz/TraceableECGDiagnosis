export type DelineationMarkerKind = "onset" | "peak" | "offset";
export type DelineationWave = "P" | "Q" | "R" | "S" | "T";
export type DelineationGroup = "P" | "QRS" | "T";

export const DELINEATION_COLOR_P = "#1874cd";
export const DELINEATION_COLOR_Q = "#22c55e";
export const DELINEATION_COLOR_R = "#dc2626";
export const DELINEATION_COLOR_S = "#7c3aed";
export const DELINEATION_COLOR_T = "#f97316";

export const DELINEATION_FEATURE_STYLES: Record<
  string,
  { wave: DelineationWave; kind: DelineationMarkerKind; color: string }
> = {
  P_onsets: { wave: "P", kind: "onset", color: DELINEATION_COLOR_P },
  P_peaks: { wave: "P", kind: "peak", color: DELINEATION_COLOR_P },
  P2_peaks: { wave: "P", kind: "peak", color: DELINEATION_COLOR_P },
  P_offsets: { wave: "P", kind: "offset", color: DELINEATION_COLOR_P },
  Q_peaks: { wave: "Q", kind: "peak", color: DELINEATION_COLOR_Q },
  R_onsets: { wave: "R", kind: "onset", color: DELINEATION_COLOR_R },
  R_peaks: { wave: "R", kind: "peak", color: DELINEATION_COLOR_R },
  R_offsets: { wave: "R", kind: "offset", color: DELINEATION_COLOR_R },
  S_peaks: { wave: "S", kind: "peak", color: DELINEATION_COLOR_S },
  T_onsets: { wave: "T", kind: "onset", color: DELINEATION_COLOR_T },
  T_peaks: { wave: "T", kind: "peak", color: DELINEATION_COLOR_T },
  T2_peaks: { wave: "T", kind: "peak", color: DELINEATION_COLOR_T },
  T_offsets: { wave: "T", kind: "offset", color: DELINEATION_COLOR_T },
};

export function delineationGroupName(wave: DelineationWave): DelineationGroup {
  if (wave === "P" || wave === "T") {
    return wave;
  }
  return "QRS";
}

export function delineationGroupColor(wave: DelineationWave): string {
  if (wave === "P") {
    return DELINEATION_COLOR_P;
  }
  if (wave === "T") {
    return DELINEATION_COLOR_T;
  }
  return DELINEATION_COLOR_R;
}
