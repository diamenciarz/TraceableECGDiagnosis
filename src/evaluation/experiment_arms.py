"""The six delineation-experiment setups. Prominence and drift are not arms."""

from __future__ import annotations

ARMS = (
    ("ground_truth", "GroundTruthLudb"),
    ("neurokit_dwt", "NeurokitDwt"),
    ("openecg", "OpenEcg"),
)
MODES = ("rules_only", "reasoning")


def arm_specs() -> list[dict[str, str]]:
    return [
        {"arm": arm, "strategy": strategy, "mode": mode}
        for arm, strategy in ARMS
        for mode in MODES
    ]
