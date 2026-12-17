"""CPU derivation of troponin yes/no fields from clinician lab rows.

Thresholds follow UDMI-4 (Thygesen 2018, doi:10.1016/j.jacc.2018.08.1038).
The URL is sex-specific and comes from the entry. 14 ng/L is never a default.
Values are converted to ng/L before any ratio. Results from different assays
are not compared. Fields this module cannot derive are left out of the result
so they stay missing.

Not derived, even when the samples would look decisive:
``elevated_baseline_stable_or_falling``, ``stable_or_falling_troponin_after_prior_mi``,
and ``dynamic_troponin_rise_or_fall``.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

NOT_DERIVED = frozenset({
    "elevated_baseline_stable_or_falling",
    "stable_or_falling_troponin_after_prior_mi",
    "troponin_elevated_stable_or_falling_after_prior_mi",
    "dynamic_troponin_rise_or_fall",
})

_NG_L = frozenset({"ng/l", "pg/ml"})
_TIMES_1000 = frozenset({"ng/ml", "ug/l", "µg/l"})


def derive_troponin_fields(labs: Sequence[Mapping[str, Any]] | None) -> dict[str, bool]:
    """Return only the troponin fields the rows can support."""
    samples = [row for row in (_normalize(item) for item in (labs or [])) if row is not None]
    derived: dict[str, bool] = {}
    _above_url(samples, derived)
    _baseline_normal(samples, derived)
    _rise_over_20(samples, derived)
    _cabg_stable(samples, derived)
    _type5_over_10(samples, derived)
    _type4a_over_5(samples, derived)
    _cabg_rising_below_10(samples, derived)
    _arc2(samples, derived)
    for name in NOT_DERIVED:
        derived.pop(name, None)
    return derived


def apply_derived_labs(
    values: Mapping[str, Any] | None,
    labs: Sequence[Mapping[str, Any]] | None,
) -> dict[str, Any]:
    """Copy ``values`` and set derived troponin fields. Undeived names are not written."""
    merged = dict(values or {})
    for name in NOT_DERIVED:
        merged.pop(name, None)
    merged.update(derive_troponin_fields(labs))
    for name in NOT_DERIVED:
        merged.pop(name, None)
    return merged


def _normalize(row: Mapping[str, Any]) -> dict[str, Any] | None:
    if not isinstance(row, Mapping):
        return None
    metric = str(row.get("metric") or "").strip().casefold()
    if metric and "troponin" not in metric and metric not in {"ctn", "hs-ctn", "hstn"}:
        return None
    value = _float(row.get("value"))
    if value is None:
        return None
    unit = _unit(row.get("unit"))
    ng_l = _to_ng_l(value, unit)
    if ng_l is None:
        return None
    url_raw = row.get("url", row.get("URL"))
    url_value = _float(url_raw)
    url_unit = _unit(row.get("url_unit") or row.get("unit"))
    url_ng_l = _to_ng_l(url_value, url_unit) if url_value is not None else None
    role = str(row.get("role") or row.get("timing") or "").strip().casefold()
    if role in {"pre", "pre_procedure", "pre-procedure", "baseline"}:
        role = "baseline"
    elif role in {"post", "post_procedure", "post-procedure"}:
        role = "post"
    return {
        "ng_l": ng_l,
        "url_ng_l": url_ng_l,
        "assay": str(row.get("assay") or "").strip(),
        "role": role,
        "hours": _float(row.get("hours_after_procedure", row.get("hours"))),
    }


def _unit(value: Any) -> str:
    return str(value or "").strip().casefold().replace("μ", "µ")


def _float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _to_ng_l(value: float | None, unit: str) -> float | None:
    if value is None:
        return None
    if unit in _NG_L:
        return float(value)
    if unit in _TIMES_1000:
        return float(value) * 1000.0
    return None


def _with_url(samples: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [row for row in samples if row.get("url_ng_l") is not None]


def _above_url(samples: Sequence[Mapping[str, Any]], derived: dict[str, bool]) -> None:
    usable = _with_url(samples)
    if usable:
        derived["troponin_above_99th_percentile_url"] = any(
            float(row["ng_l"]) > float(row["url_ng_l"]) for row in usable
        )
    posts = [row for row in usable if row.get("role") == "post"]
    if posts:
        derived["procedural_troponin_above_url"] = any(
            float(row["ng_l"]) > float(row["url_ng_l"]) for row in posts
        )


def _baseline_normal(samples: Sequence[Mapping[str, Any]], derived: dict[str, bool]) -> None:
    baselines = [row for row in _with_url(samples) if row.get("role") == "baseline"]
    if not baselines:
        return
    normal = all(float(row["ng_l"]) <= float(row["url_ng_l"]) for row in baselines)
    derived["normal_baseline_procedure_troponin"] = normal
    derived["normal_baseline_cabg_troponin"] = normal


def _same_assay(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    a = str(left.get("assay") or "").strip().casefold()
    b = str(right.get("assay") or "").strip().casefold()
    return bool(a) and a == b


def _baseline_post_pair(samples: Sequence[Mapping[str, Any]]) -> tuple[Mapping[str, Any], Mapping[str, Any]] | None:
    baselines = [row for row in samples if row.get("role") == "baseline"]
    posts = [row for row in samples if row.get("role") == "post"]
    for base in baselines:
        for post in posts:
            if _same_assay(base, post) and float(base["ng_l"]) > 0:
                return base, post
    return None


def _rise_over_20(samples: Sequence[Mapping[str, Any]], derived: dict[str, bool]) -> None:
    pair = _baseline_post_pair(samples)
    if pair is None:
        return
    base, post = pair
    rise = (float(post["ng_l"]) - float(base["ng_l"])) / float(base["ng_l"])
    fired = rise > 0.20
    derived["procedural_troponin_rise_gt_20_percent"] = fired
    derived["cabg_troponin_rise_gt_20_percent"] = fired
    derived["troponin_rise_gt_20_after_prior_mi"] = fired


def _cabg_stable(samples: Sequence[Mapping[str, Any]], derived: dict[str, bool]) -> None:
    groups: dict[str, list[float]] = {}
    for row in samples:
        if row.get("role") != "baseline":
            continue
        assay = str(row.get("assay") or "").strip().casefold()
        if not assay:
            continue
        groups.setdefault(assay, []).append(float(row["ng_l"]))
    for values in groups.values():
        if len(values) < 2:
            continue
        lo = min(values)
        hi = max(values)
        if lo <= 0:
            continue
        variation = (hi - lo) / lo
        derived["cabg_baseline_elevated_stable_or_falling"] = variation <= 0.20
        return


def _type5_over_10(samples: Sequence[Mapping[str, Any]], derived: dict[str, bool]) -> None:
    posts = [row for row in _with_url(samples) if row.get("role") == "post" and row.get("hours") is not None]
    if not posts:
        return
    within = [row for row in posts if float(row["hours"]) <= 48.0]
    if not within:
        derived["cabg_troponin_gt_10_url"] = False
        return
    derived["cabg_troponin_gt_10_url"] = any(
        float(row["ng_l"]) > 10.0 * float(row["url_ng_l"]) for row in within
    )


def _type4a_over_5(samples: Sequence[Mapping[str, Any]], derived: dict[str, bool]) -> None:
    posts = [row for row in _with_url(samples) if row.get("role") == "post"]
    if not posts:
        return
    # UDMI-4 summary box: strictly greater than 5× URL. Exactly 5.0× is false.
    derived["type4a_postprocedure_troponin_gt_5_url"] = any(
        float(row["ng_l"]) > 5.0 * float(row["url_ng_l"]) for row in posts
    )


def _cabg_rising_below_10(samples: Sequence[Mapping[str, Any]], derived: dict[str, bool]) -> None:
    pair = _baseline_post_pair(_with_url(samples))
    if pair is None:
        return
    base, post = pair
    if post.get("url_ng_l") is None:
        return
    below = float(post["ng_l"]) < 10.0 * float(post["url_ng_l"])
    rising = float(post["ng_l"]) > float(base["ng_l"])
    derived["cabg_troponin_rising_below_10_url"] = below and rising


def _arc2(samples: Sequence[Mapping[str, Any]], derived: dict[str, bool]) -> None:
    posts = [row for row in _with_url(samples) if row.get("role") == "post"]
    if not posts:
        return
    at_35 = any(float(row["ng_l"]) >= 35.0 * float(row["url_ng_l"]) for row in posts)
    at_70 = any(float(row["ng_l"]) >= 70.0 * float(row["url_ng_l"]) for row in posts)
    derived["arc2_procedural_mi_troponin_threshold"] = at_35
    derived["arc2_procedural_troponin_ge_35_url"] = at_35
    derived["arc2_procedural_injury_troponin_threshold"] = at_70
    derived["arc2_procedural_troponin_ge_70_url"] = at_70
