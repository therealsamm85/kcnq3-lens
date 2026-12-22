"""Extract trend time-series from multiple stored entries.

Given a list of StoredEntry objects sorted by date, produce a tidy table:
one row per recording date, one column per metric. Suitable for plotting
or exporting.

Tracked metrics (each present only if the underlying analysis ran):
- spike rate per minute (morphology)
- spindle density per minute
- posterior dominant rhythm Hz
- SWI N3 percentage
- activation factor (NREM / wake)
- bursts ≥10s count
- sleep efficiency %
- REM latency minutes
- first-cycle N3 minutes
"""

from __future__ import annotations

from typing import Any

from ..measurement_v2 import (
    PROTOCOL_V2, comparison_reasons, explain_reasons, recording_reasons,
)
from .storage import StoredEntry


# ASTRA plan, step 6: the ACTIVE longitudinal series reads the v2 measurement
# record only. The v1 keys below stay listed so archived entries still render in
# the separate legacy chart — they must never share an axis with v2 values,
# because they count a different thing on a threshold that inverts.
METRICS_V2 = [
    ("candidate_swi_n3_pct", ["measurement_v2_summary", "metrics", "N3",
                              "candidate_swi_pct"]),
    ("candidate_rate_n3_per_min", ["measurement_v2_summary", "metrics", "N3",
                                   "candidate_rate_per_min"]),
    ("candidate_swi_nrem_pct", ["measurement_v2_summary", "metrics", "NREM",
                                "candidate_swi_pct"]),
    ("candidate_rate_nrem_per_min", ["measurement_v2_summary", "metrics", "NREM",
                                     "candidate_rate_per_min"]),
]

# Stage whose coverage the comparison gate must check for each v2 metric.
V2_STAGE = {label: path[2] for label, path in METRICS_V2}

LEGACY_LABEL = "Legacy (v1)"

# Spike numbers and the findings section that must state the current detector.
# Values saved before the shared fixed-threshold detector used one that fell as
# the burden rose; they are listed under a legacy name and never joined to these.
_SPIKE_SECTION = {
    "spike_rate_per_min": "morphology", "activation_factor": "state_split",
    "nrem_rate_per_min": "state_split", "wake_rate_per_min": "state_split",
    "bursts_10s_count": "bursts", "bursts_10s_per_hour": "bursts",
}
# Everything whose change is only meaningful between comparable recordings.
SPIKE_METRICS = frozenset(_SPIKE_SECTION) | {label for label, _ in METRICS_V2}


def is_v2_entry(entry) -> bool:
    """True when this stored night carries a v2 measurement record."""
    f = getattr(entry, "findings", None) or {}
    m = f.get("measurement_v2_summary") or f.get("measurement_v2") or {}
    return bool(m.get("available")) and m.get("schema_version") == 2


METRICS = [
    # (display_label, [path], formatter_function or None)
    ("spike_rate_per_min", ["morphology", "events_per_minute"]),
    ("spindle_density_per_min", ["spindles", "density_per_minute"]),
    ("pdr_hz", ["background", "posterior_dominant_rhythm_hz"]),
    ("delta_alpha_ratio", ["background", "delta_alpha_ratio"]),
    ("swi_n3_pct", ["swi", "swi_n3_only_pct"]),
    ("swi_nrem_combined_pct", ["swi", "swi_nrem_combined_pct"]),
    ("activation_factor", ["state_split", "activation_factor"]),
    ("nrem_rate_per_min", ["state_split", "nrem_rate_per_min"]),
    ("wake_rate_per_min", ["state_split", "wake_rate_per_min"]),
    ("bursts_10s_count", ["bursts", "n_bursts_10s_or_longer"]),
    ("bursts_10s_per_hour", ["bursts", "bursts_10s_per_hour"]),
    ("sleep_efficiency_pct", ["sleep_stages", "sleep_efficiency_pct"]),
    ("rem_latency_minutes", ["sleep_architecture", "rem_latency_minutes"]),
    ("first_cycle_n3_minutes", ["sleep_architecture", "first_cycle_n3_minutes"]),
    ("fragmentation_index", ["sleep_architecture", "fragmentation_index_per_hour"]),
]


def _safe_path(d: dict, path: list[str]) -> Any:
    cur = d
    for k in path:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    return cur


# The v1 SWI columns are shown under a legacy name so they can never be read
# as the v2 candidate SWI that sits next to them.
_LEGACY_SWI = {"swi_n3_pct": "legacy_v1_swi_n3_pct",
               "swi_nrem_combined_pct": "legacy_v1_swi_nrem_combined_pct"}
LEGACY_METRICS = tuple(_LEGACY_SWI) + tuple(_SPIKE_SECTION)


def _is_current(findings: dict, metric: str) -> bool:
    section = _SPIKE_SECTION.get(metric)
    return section is None or _safe_path(
        findings, [section, "detector_version"]) == PROTOCOL_V2.detector_version


def _metric_value(findings: dict, metric: str, path: list[str],
                  legacy: bool = False) -> Any:
    """Value of a metric; spike numbers only from the detector asked for."""
    if metric in _SPIKE_SECTION and _is_current(findings, metric) == legacy:
        return None
    v = _safe_path(findings, path)
    # Legacy N3 SWI is 0.0 when no N3 was staged: that is "no value", not 0 %.
    if metric == "swi_n3_pct" and _safe_path(
            findings, ["swi", "minutes_per_stage", "N3"]) == 0:
        return None
    return v


def build_trends_table(entries: list[StoredEntry]) -> list[dict]:
    """Return one dict per entry with all available metric values."""
    rows: list[dict] = []
    for e in entries:
        row: dict[str, Any] = {
            "recording_date": e.recording_date,
            "label": e.label,
        }
        for metric, path in METRICS_V2:
            row[metric] = _safe_path(e.findings, path)
        for metric, path in METRICS:
            row[_LEGACY_SWI.get(metric, metric)] = _metric_value(e.findings, metric, path)
            if metric in _SPIKE_SECTION:
                row[f"legacy_v1_{metric}"] = _metric_value(
                    e.findings, metric, path, legacy=True)
        rows.append(row)
    # Legacy columns only when some saved night actually has a legacy value.
    empty = {k for k in (rows[0] if rows else {}) if k.startswith("legacy_v1_")
             and all(r[k] is None for r in rows)}
    return [{k: v for k, v in r.items() if k not in empty} for r in rows]


def series_comparable(entries: list[StoredEntry], metric: str) -> tuple[bool, str]:
    """May consecutive points of a spike series be joined by a line?

    Returns (ok, plain-language reason). Always (True, "") for other metrics.
    """
    if metric not in SPIKE_METRICS:
        return True, ""
    if metric == "bursts_10s_count":
        return False, "a raw count depends on how long was recorded"
    path = next(p for label, p in METRICS + METRICS_V2 if label == metric)
    recs = [(e.findings or {}).get("measurement_v2_summary") or {}
            for e in entries if _metric_value(e.findings, metric, path) is not None]
    stage = V2_STAGE.get(metric)
    reasons: list[str] = []
    for a, b in zip(recs, recs[1:]):
        reasons += (comparison_reasons(a, b, stage) if stage
                    else recording_reasons(a, b))
    return not reasons, explain_reasons(reasons)


def get_metric_series(
    entries: list[StoredEntry], metric: str, legacy: bool = False
) -> tuple[list[str], list[float]]:
    """Return (dates, values) where values is not None, suitable for plotting.

    ``legacy=True`` returns the archived values of the withdrawn v1 detector.
    """
    path = next((p for label, p in METRICS + METRICS_V2 if label == metric), None)
    if path is None:
        return [], []
    dates: list[str] = []
    values: list[float] = []
    for e in entries:
        v = _metric_value(e.findings, metric, path, legacy=legacy)
        if v is None:
            continue
        try:
            values.append(float(v))
            dates.append(e.recording_date)
        except (TypeError, ValueError):
            continue
    return dates, values


def age_norm_band(
    entries: list[StoredEntry], metric: str
) -> tuple[float, float] | None:
    """Current age-norm band for a trend chart, or None.

    Uses the analysis modules' own age tables (the corrected spindle norms,
    the PDR table) — never a fixed band. Returns a band only when every saved
    night has an age and all map to the same band; otherwise None (no band).
    """
    if metric == "spindle_density_per_min":
        # The spindle norms are per minute of N2: only draw them when every
        # saved density was measured per minute of N2.
        if any(((e.findings or {}).get("spindles") or {}).get("density_basis") != "n2"
               for e in entries):
            return None
        from ..analyses.spindles import _normative_range as norm_fn
    elif metric == "pdr_hz":
        from ..analyses.background import _pdr_normative as norm_fn
    else:
        return None
    bands = {norm_fn((e.metadata or {}).get("age_years")) for e in entries}
    if len(bands) != 1 or None in bands:
        return None
    return next(iter(bands))
