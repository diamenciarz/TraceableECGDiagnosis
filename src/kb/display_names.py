"""Display titles for built-KB node ids (tests, builtins, pack labels)."""

from __future__ import annotations

import re

_KEEP_UPPER = {
    "rca": "RCA",
    "lad": "LAD",
    "lcx": "LCx",
    "cx": "CX",
    "mi": "MI",
    "av": "AV",
    "lv": "LV",
    "rv": "RV",
    "stemi": "STEMI",
    "nstemi": "NSTEMI",
    "lbbb": "LBBB",
    "rbbb": "RBBB",
    "minoca": "MINOCA",
    "ecg": "ECG",
    "ste": "STE",
    "std": "STD",
    "qtc": "QTc",
    "qrs": "QRS",
    "hrv": "HRV",
    "sdnn": "SDNN",
    "rmssd": "RMSSD",
    "sbp": "SBP",
    "dbp": "DBP",
    "bp": "BP",
    "url": "URL",
    "avr": "aVR",
    "avl": "aVL",
    "avf": "aVF",
    "ii": "II",
    "iii": "III",
}

_GLOBAL_DISPLAY_NAMES = {
    "heart_rate": "Heart Rate",
    "hr_min": "HR Min",
    "hr_max": "HR Max",
    "PR_interval": "PR Interval",
    "RR_interval": "RR Interval",
    "QRS_duration": "QRS Duration",
    "QT_interval": "QT Interval",
    "JT_interval": "JT Interval",
    "QTc_Bazett": "QTc Bazett",
    "QTc_Fridericia": "QTc Fridericia",
}


def default_display_name(node_name: str) -> str:
    """Title used when the caller does not supply Name (tests, builtins)."""
    key = str(node_name or "").strip()
    if not key:
        return ""
    if key in _GLOBAL_DISPLAY_NAMES:
        return _GLOBAL_DISPLAY_NAMES[key]
    match = re.match(
        r"^(ST_deviation_J_point|ST_deviation_60ms|ST_deviation_80ms)_lead_(.+)$",
        key,
    )
    if match:
        titles = {
            "ST_deviation_J_point": "ST-deviation J-point",
            "ST_deviation_60ms": "ST-deviation 60ms",
            "ST_deviation_80ms": "ST-deviation 80ms",
        }
        return f"{titles[match.group(1)]} lead-{match.group(2)}"
    match = re.match(r"^([PRST])_amplitude_lead_(.+)$", key)
    if match:
        return f"{match.group(1)} amplitude lead-{match.group(2)}"
    words = []
    for part in key.split("_"):
        if not part:
            continue
        mapped = _KEEP_UPPER.get(part.lower())
        words.append(mapped if mapped else part[:1].upper() + part[1:])
    return " ".join(words) or key
