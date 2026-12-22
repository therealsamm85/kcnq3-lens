"""Pre/post-treatment comparison: diff two findings dicts.

The output is a structured comparison that can be displayed in the UI and
sent to an LLM for clinical interpretation of what changed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .. import measurement_v2 as _m2      # flag is read at call time
from ..measurement_v2 import (
    comparison_reasons, explain_reasons, recording_reasons,
)


# ─── Directionality: which way is "better"? ─────────────────────────────────
# For each metric, store the direction that means improvement so we can label
# changes as ↓ improved / ↑ worsened correctly.
BETTER_DIRECTION = {
    "spindle_density": "higher",           # more spindles = better
    "pdr_hz": "higher",                    # faster posterior rhythm = better
    "delta_alpha_ratio": "lower",          # less slowing = better
    "n_bursts": "lower",
    "n_bursts_10s_or_longer": "lower",
    "max_burst_duration_s": "lower",
    "pct_complex_spike_wave": "lower",     # less CSWS-like = better
    "events_per_minute": "lower",
    "candidate_swi_n3": "lower",
    "candidate_rate_n3": "lower",
    "candidate_rate_nrem": "lower",
}


@dataclass
class MetricDelta:
    name: str                  # human-readable label
    key: str                   # machine key (matches BETTER_DIRECTION)
    pre_value: float
    post_value: float
    absolute_change: float | None
    pct_change: float | None   # None if pre_value is 0
    direction: str             # "improved", "worsened", "unchanged", "not_evaluable"
    blocked: str = ""          # why no change is given although both values exist


def _classify(key: str, pre: float, post: float, threshold_pct: float = 5.0) -> str:
    """Classify a change as improved / worsened / unchanged.

    A change is "unchanged" if absolute pct change < threshold_pct. While the
    clinical lock is on there is no better or worse, only a number.
    """
    if not _m2.CLINICAL_INTERPRETATION_ENABLED:
        return "not_evaluable"
    if pre == 0 and post == 0:
        return "unchanged"
    if pre == 0:
        # Can't compute pct change — fall back to absolute
        return "improved" if post < pre else "worsened" if post > pre else "unchanged"
    pct = abs((post - pre) / pre * 100)
    if pct < threshold_pct:
        return "unchanged"
    better = BETTER_DIRECTION.get(key, "lower")
    if better == "lower":
        return "improved" if post < pre else "worsened"
    return "improved" if post > pre else "worsened"


def _metric(name: str, key: str, pre: float, post: float,
            blocked: list[str] | None = None) -> MetricDelta:
    """One row. With ``blocked`` reasons both values are shown, but no change."""
    if blocked:
        return MetricDelta(name=name, key=key, pre_value=pre, post_value=post,
                           absolute_change=None, pct_change=None,
                           direction="not_evaluable", blocked=explain_reasons(blocked))
    pct = None if pre == 0 else (post - pre) / pre * 100
    return MetricDelta(
        name=name,
        key=key,
        pre_value=pre,
        post_value=post,
        absolute_change=post - pre,
        pct_change=pct,
        direction=_classify(key, pre, post),
    )


def compare_findings(pre: dict[str, Any], post: dict[str, Any]) -> dict[str, Any]:
    """Compute structured deltas between two findings dicts.

    Each `findings` dict is what `runner.run_all_analyses` produces.
    """
    deltas: list[MetricDelta] = []

    # --- Spike counts (measurement v2) ---
    # Kurtosis is no longer compared: it falls when discharges become frequent,
    # so "lower" was reported as better exactly when the burden rose.
    m2_pre = pre.get("measurement_v2_summary") or {}
    m2_post = post.get("measurement_v2_summary") or {}
    for name, key, stage, field_ in (
        ("Candidate SWI, N3 (%)", "candidate_swi_n3", "N3", "candidate_swi_pct"),
        ("Candidate rate, N3 (/min)", "candidate_rate_n3", "N3", "candidate_rate_per_min"),
        ("Candidate rate, NREM (/min)", "candidate_rate_nrem", "NREM",
         "candidate_rate_per_min"),
    ):
        va, vb = (((m.get("metrics") or {}).get(stage) or {}).get(field_)
                  for m in (m2_pre, m2_post))
        if va is not None and vb is not None:
            deltas.append(_metric(name, key, va, vb,
                                  comparison_reasons(m2_pre, m2_post, stage)))
    spike_block = recording_reasons(m2_pre, m2_post)

    def _same_detector(x: dict, y: dict) -> bool:
        # Counts saved by the withdrawn detector are not shown next to new ones.
        return bool(x and y and x.get("detector_version")
                    and x.get("detector_version") == y.get("detector_version"))

    # --- Spindles ---
    pre_sp = pre.get("spindles", {})
    post_sp = post.get("spindles", {})
    # Densities per minute of N2 and per minute of the whole window are
    # different quantities; no delta across bases (missing = whole window).
    if pre_sp and post_sp and (pre_sp.get("density_basis", "whole_window")
                               == post_sp.get("density_basis", "whole_window")):
        deltas.append(_metric(
            "Spindle density (/min)", "spindle_density",
            pre_sp.get("density_per_minute", 0),
            post_sp.get("density_per_minute", 0),
        ))

    # --- Background ---
    pre_bg = pre.get("background", {})
    post_bg = post.get("background", {})
    if pre_bg and post_bg:
        # None = no posterior rhythm detected: nothing to compare.
        if (pre_bg.get("posterior_dominant_rhythm_hz", 0) is not None
                and post_bg.get("posterior_dominant_rhythm_hz", 0) is not None):
            deltas.append(_metric(
                "Posterior dominant rhythm (Hz)", "pdr_hz",
                pre_bg.get("posterior_dominant_rhythm_hz", 0),
                post_bg.get("posterior_dominant_rhythm_hz", 0),
            ))
        deltas.append(_metric(
            "Delta / Alpha ratio", "delta_alpha_ratio",
            pre_bg.get("delta_alpha_ratio", 0),
            post_bg.get("delta_alpha_ratio", 0),
        ))

    # --- Bursts ---
    pre_br = pre.get("bursts", {})
    post_br = post.get("bursts", {})
    if _same_detector(pre_br, post_br):
        h_pre, h_post = ((b.get("valid_seconds") or 0) / 3600.0
                         for b in (pre_br, post_br))
        if h_pre and h_post:
            # Per hour: a longer recording holds more bursts at equal burden.
            for name, key in (("Bursts ≥3s (/h)", "n_bursts"),
                              ("Bursts ≥10s (/h)", "n_bursts_10s_or_longer")):
                deltas.append(_metric(name, key, pre_br.get(key, 0) / h_pre,
                                      post_br.get(key, 0) / h_post, spike_block))
            # A maximum cannot be scaled; it also grows with observation time.
            unequal = max(h_pre, h_post) > 1.25 * min(h_pre, h_post)
            deltas.append(_metric(
                "Longest burst (s)", "max_burst_duration_s",
                pre_br.get("max_duration_s", 0), post_br.get("max_duration_s", 0),
                spike_block + (["observation_times_differ"] if unequal else [])))

    # --- Morphology ---
    pre_m = pre.get("morphology", {})
    post_m = post.get("morphology", {})
    if _same_detector(pre_m, post_m):
        if None not in (pre_m.get("pct_complex_spike_wave"),
                        post_m.get("pct_complex_spike_wave")):
            deltas.append(_metric(
                "% complex spike-wave", "pct_complex_spike_wave",
                pre_m["pct_complex_spike_wave"], post_m["pct_complex_spike_wave"],
                spike_block,
            ))
        deltas.append(_metric(
            "Events per minute", "events_per_minute",
            pre_m.get("events_per_minute", 0),
            post_m.get("events_per_minute", 0),
            spike_block,
        ))

    # Overall direction tally
    improved = sum(1 for d in deltas if d.direction == "improved")
    worsened = sum(1 for d in deltas if d.direction == "worsened")
    unchanged = sum(1 for d in deltas if d.direction == "unchanged")

    return {
        "deltas": [_delta_to_dict(d) for d in deltas],
        "overall": {
            "n_improved": improved,
            "n_worsened": worsened,
            "n_unchanged": unchanged,
            "verdict": _overall_verdict(improved, worsened, unchanged),
            "clinical_direction": "not_evaluable",
            "reason": "clinical_validation_pending",
        },
        "pre_findings": pre,
        "post_findings": post,
    }


def _delta_to_dict(d: MetricDelta) -> dict:
    return {
        "name": d.name,
        "key": d.key,
        "pre_value": round(d.pre_value, 3),
        "post_value": round(d.post_value, 3),
        "absolute_change": (round(d.absolute_change, 3)
                            if d.absolute_change is not None else None),
        "pct_change": round(d.pct_change, 1) if d.pct_change is not None else None,
        # ASTRA plan step 1: numeric movement and clinical meaning are separate
        # fields. `direction` was read as a clinical claim; it is only the sign.
        "comparable": not d.blocked,
        "blocked": d.blocked,
        "numeric_direction": ("not_evaluable" if d.absolute_change is None
                              else "equal" if d.absolute_change == 0
                              else ("increased" if d.absolute_change > 0
                                    else "decreased")),
        "clinical_direction": "not_evaluable",
        "direction": d.direction,
    }


def _overall_verdict(improved: int, worsened: int, unchanged: int) -> str:
    """Always 'not_evaluable' while clinical interpretation is locked.

    ASTRA plan, step 1 and 6. This used to tally how many markers moved in the
    "good" direction and call the majority a verdict — but the markers are not
    independent votes (spike rate, SWI and activation factor are three views of
    one quantity), and several of them were computed by a metric verified to
    invert at high burden. A majority of dependent, partly inverted markers is
    not evidence of improvement.
    """
    if not _m2.CLINICAL_INTERPRETATION_ENABLED:
        return "not_evaluable"
    total = improved + worsened + unchanged
    if total == 0:
        return "no_data"
    if improved > worsened * 2:
        return "clearly_improved"
    if improved > worsened:
        return "mixed_mostly_improved"
    if worsened > improved * 2:
        return "clearly_worsened"
    if worsened > improved:
        return "mixed_mostly_worsened"
    return "mixed_neutral"
