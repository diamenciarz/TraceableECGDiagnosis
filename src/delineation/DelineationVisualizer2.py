import matplotlib.pyplot as plt
from delineation.delineation_utils import Signal
from symptom_detection.beat_ir import HeartbeatRecord
from typing import Dict, List
import numpy as np

class DelineationVisualizer2:
    _STYLE_MAP = {
        "R_onsets": dict(marker="^", c="red", s=22),
        "R_peaks": dict(marker="o", c="red", s=22),
        "R_offsets": dict(marker="v", c="red", s=22),
        "P_onsets": dict(marker="^", c="blue", s=22),
        "P_peaks": dict(marker="o", c="blue", s=22),
        "P2_peaks": dict(marker="o", c="blue", s=22),
        "P_offsets": dict(marker="v", c="blue", s=22),
        "Q_onsets": dict(marker="^", c="purple", s=22),
        "Q_peaks": dict(marker="o", c="purple", s=22),
        "Q_offsets": dict(marker="v", c="purple", s=22),
        "S_onsets": dict(marker="^", c="magenta", s=22),
        "S_peaks": dict(marker="o", c="magenta", s=22),
        "S_offsets": dict(marker="v", c="magenta", s=22),
        "T_onsets": dict(marker="^", c="gold", s=22),
        "T_peaks": dict(marker="o", c="gold", s=22),
        "T2_peaks": dict(marker="o", c="gold", s=22),
        "T_offsets": dict(marker="v", c="gold", s=22),
    }

    @staticmethod
    def _valid_x(values, n):
        arr = np.asarray(values, dtype=float).reshape(-1)
        arr = arr[np.isfinite(arr)]
        return arr[(arr >= 0) & (arr <= n - 1)]

    @classmethod
    def _style_for(cls, feature_name):
        return cls._STYLE_MAP.get(feature_name, dict(marker="o", c="gray", s=14))

    def visualize(
        self,
        signal: Signal,
        delineation: list[HeartbeatRecord] | None = None,
        heartbeat_boundaries: List[int] | np.ndarray | None = None,
        leads: List[str] | None = None,
        height_per_channel: float = 1.8,
        width: float = 16,
        title: str = "ECG delineation",
    ):
        """
        Visualize ECG signal with delineation features.
        
        Args:
        ------
        - signal: Signal dictionary containing 'sampling_rate' and 'channels'.
        - delineation: Optional list of HeartbeatRecord values.
        - heartbeat_boundaries: Optional list or array of global heartbeat boundary indices.
        - leads: Optional list of lead names to visualize. If None, all leads are visualized.
        - height_per_channel: Height of each channel subplot.
        - width: Width of the entire figure.
        - title: Title of the figure.
        """
        
        channels = signal["channels"]
        lead_order = leads if leads is not None else list(channels.keys())

        # Build lead -> feature -> sample indices from beat-grouped delineation.
        per_lead_features: Dict[str, Dict[str, List[int]]] = {}
        if delineation:
            for beat in delineation:
                for lead_name, feature_map in beat.leads.items():
                    lead_bucket = per_lead_features.setdefault(lead_name, {})
                    for feature_name, sample in feature_map.items():
                        lead_bucket.setdefault(feature_name, []).append(int(sample))

        signal_len = len(next(iter(channels.values())))
        x_axis = np.arange(signal_len)

        fig, axes = plt.subplots(
            len(lead_order), 1, figsize=(width, max(3, len(lead_order) * height_per_channel)), sharex=True
        )
        if len(lead_order) == 1:
            axes = [axes]

        for i, lead in enumerate(lead_order):
            ax = axes[i]
            sig = np.asarray(channels[lead], dtype=float)
            ax.plot(x_axis, sig, color="black", linewidth=0.8)

            feats = per_lead_features.get(lead, {})

            # Plot feature points + per-lead boundaries if provided
            for feature_name, values in feats.items():
                if values is None:
                    continue

                if "boundar" in feature_name.lower():
                    bxs = self._valid_x(values, len(sig))
                    for bx in bxs:
                        ax.axvline(bx, color="green", linestyle="--", linewidth=0.7, alpha=0.6, label=feature_name)
                    continue

                xs = self._valid_x(values, len(sig))
                if len(xs) == 0:
                    continue
                ys = np.interp(xs, x_axis, sig)
                ax.scatter(xs, ys, label=feature_name, zorder=3, **self._style_for(feature_name))

            # Plot global heartbeat boundaries if provided
            if heartbeat_boundaries is not None:
                bxs = self._valid_x(heartbeat_boundaries, len(sig))
                for bx in bxs:
                    ax.axvline(bx, color="green", linestyle="--", linewidth=0.7, alpha=0.6, label="heartbeat_boundaries")

            ax.set_ylabel(lead, rotation=0, labelpad=22, va="center")
            ax.grid(True, axis="x", alpha=0.2)
            ax.tick_params(axis="y", left=False, labelleft=False)

        # Deduplicate legend entries across axes
        all_handles, all_labels = [], []
        for ax in axes:
            h, l = ax.get_legend_handles_labels()
            all_handles.extend(h)
            all_labels.extend(l)

        unique = {}
        for h, l in zip(all_handles, all_labels):
            if l not in unique:
                unique[l] = h

        if unique:
            fig.legend(unique.values(), unique.keys(), loc="upper right")

        axes[-1].set_xlabel("Sample index")
        fig.suptitle(title, y=0.995)
        plt.tight_layout()
        plt.show()