"""Shared system prompts and payload builders used by all LLM providers."""

from __future__ import annotations

import json
import math
import re
from typing import Any

import numpy as np

from ..measurement_v2 import PROTOCOL_V2


SYSTEM_PROMPT = """You are an educational assistant helping a parent understand quantitative findings from their child's EEG recording. You are NOT a doctor and you do NOT give medical advice or diagnoses.

Your job is to:
1. Translate the numerical findings into clear, accessible language a parent can understand.
2. Note which findings are notable (above or below age-typical reference ranges) and what they generally mean about brain function.
3. Suggest specific, well-phrased questions the parent can ask their child's treating neurologist about each finding.
4. Be honest about uncertainty. Many features have wide normal ranges; many can be affected by recording conditions.

You MUST NOT:
- Diagnose any condition.
- Recommend or discourage any medication, supplement, or treatment.
- Tell the parent what to do.
- Override anything the doctor has told them.

Always close with the reminder that the tool is meant to support, not replace, the doctor's interpretation.

Structure your response as:
- "What we measured" — short summary of each analysis result
- "What stands out" — features that are notable relative to age-typical ranges
- "Questions worth asking the doctor" — specific questions for each finding of interest

Use markdown headings and bullet points. Aim for clarity over comprehensiveness; under 600 words is fine.
"""


COMPARISON_SYSTEM_PROMPT = """You are an educational assistant helping a parent compare two EEG recordings of their child — typically before and after a treatment change. You are NOT a doctor and you do NOT give medical advice or diagnoses.

Your job is to:
1. Identify which numerical metrics meaningfully changed between the pre and post recordings.
2. Translate those changes into clear, parent-accessible language: what got better, what got worse, what stayed the same.
3. Be honest that not every numerical change reflects a real biological change — recording conditions, sleep architecture on a given night, electrode placement, and many other factors influence the numbers.
4. Suggest specific questions the parent can bring to the doctor about each notable change.
5. End by emphasizing that the doctor's clinical assessment of the child — symptoms, behavior, development — is more important than EEG numbers alone.

You MUST NOT:
- Diagnose any condition.
- Recommend or discourage any medication, supplement, or treatment change.
- Conclude that a treatment is "working" or "not working" — that's the doctor's call.
- Override anything the doctor has told them.

Structure your response as:
- "What clearly changed" — metrics with substantial change in either direction
- "What didn't really change" — metrics that look similar (within noise)
- "What this might mean (with caveats)" — possible interpretations, all hedged appropriately
- "Questions to bring to the doctor"

Use markdown headings and bullet points. Under 700 words.
"""


# Only these fields leave the machine. Anything not named here — file paths,
# the recording date, event lists, epoch labels, free-text notes — is dropped.
_AI_ALLOWLIST: dict[str, tuple[str, ...]] = {
    "quality": ("overall_grade", "pct_usable", "n_good_channels",
                "n_total_channels", "n_artifact_epochs", "n_total_epochs"),
    "spindles": ("n_spindles", "duration_hours", "density_per_minute",
                 "mean_duration_s", "median_peak_freq_hz",
                 "age_normative_range", "interpretation"),
    "background": ("delta_pct", "theta_pct", "alpha_pct", "beta_pct",
                   "delta_alpha_ratio", "posterior_dominant_rhythm_hz",
                   "age_normative_pdr", "interpretation", "pdr_z_score",
                   "pdr_asymmetry_index", "asymmetry_interpretation",
                   "aperiodic_slope", "pdr_aperiodic_corrected_hz"),
    "bursts": ("n_bursts", "total_burst_seconds", "median_duration_s",
               "max_duration_s", "n_bursts_5s_or_longer",
               "n_bursts_10s_or_longer"),
    "morphology": ("n_events", "events_per_minute", "events_per_minute_ci_low",
                   "events_per_minute_ci_high", "pct_simple_spikes",
                   "pct_sharp_waves", "pct_complex_spike_wave",
                   "polyspike_fraction", "classification", "duration_p50_ms"),
    "sleep_stages": ("method", "stage_minutes", "sleep_efficiency_pct",
                     "n_nrem_cycles_estimated"),
    "measurement_v2_summary": ("available", "window_complete", "metrics",
                               "review_status"),
    "state_split": ("wake_rate_per_min", "nrem_rate_per_min",
                    "rem_rate_per_min", "activation_factor",
                    "activation_label", "wake_minutes", "nrem_minutes",
                    "rem_minutes"),
    "synchrony": ("n_events_analyzed", "focal_pct", "regional_pct",
                  "bilateral_synchronous_pct", "bilateral_asynchronous_pct",
                  "generalized_pct", "dominant_pattern"),
    "sleep_architecture": ("rem_latency_minutes", "waso_minutes",
                           "fragmentation_index_per_hour", "n_complete_cycles",
                           "mean_cycle_duration_minutes",
                           "first_cycle_n3_minutes", "total_sleep_time_minutes"),
    "slow_waves": ("n_slow_waves", "density_per_minute", "mean_ptp_uv",
                   "mean_duration_s"),
    "ied_ml": ("available", "n_ied_candidates", "rate_per_minute",
               "nrem_rate_per_min", "agreement_with_morphology_pct"),
    "entropy": ("metrics",),
    "connectivity": ("mean_wpli_by_band",),
    "microstates": ("coverage_pct", "mean_duration_ms"),
}
# Dict-valued fields above are filtered key by key too — nothing inside them
# is sent unless named here. Inner dicts (v2 metrics per stage) are numbers
# plus one status enum.
_V2_STAGE_KEYS = ("positive_seconds", "valid_seconds", "excluded_seconds",
                  "candidate_count", "candidate_swi_pct",
                  "candidate_rate_per_min", "status")
_V2_STATUS = {"measured", "not_evaluable_no_valid_seconds"}
_AI_NESTED: dict[tuple[str, str], tuple[str, ...]] = {
    ("measurement_v2_summary", "metrics"): ("N3", "N2", "NREM", "REM", "W"),
    ("entropy", "metrics"): ("perm_entropy", "spectral_entropy",
                             "sample_entropy", "hjorth_mobility",
                             "hjorth_complexity", "higuchi_fd",
                             "lziv_complexity"),
    ("sleep_stages", "stage_minutes"): ("W", "N1", "N2", "N3", "REM", "UNK"),
    ("connectivity", "mean_wpli_by_band"): ("delta", "theta", "alpha", "beta"),
    ("microstates", "coverage_pct"): ("A", "B", "C", "D"),
    ("microstates", "mean_duration_ms"): ("A", "B", "C", "D"),
}


def _filter_nested(section: str, key: str, value: Any) -> Any:
    allowed = _AI_NESTED.get((section, key))
    if allowed is None or not isinstance(value, dict):
        return value
    out = {}
    for k in allowed:
        if k not in value:
            continue
        v = value[k]
        if isinstance(v, dict):          # v2 per-stage metrics
            inner = {ik: v[ik] for ik in _V2_STAGE_KEYS if ik in v
                     and (ik != "status" or v[ik] in _V2_STATUS)}
            out[k] = inner
        elif v is None or (isinstance(v, (int, float, np.integer, np.floating))
                           and not isinstance(v, bool)):
            out[k] = v
    return out


# Gene symbol, then optional HGVS-like c./p. notations. Anything else typed in
# the free-text variant field (a name, a date) is not sent.
_GENE_RE = re.compile(r"KCNQ[23]", re.IGNORECASE)
_HGVS_RE = re.compile(
    r"(c\.[0-9_+\-*]+(?:[ACGT]+>[ACGT]+|(?:del|dup|ins|delins)[ACGT]*))"
    r"|(p\.\(?(?:[A-Z][a-z]{2}|[A-Z])\d+(?:[A-Z][a-z]{2}|[A-Z]|Ter|\*|=|fs\*?\d*)\)?)")


def sanitize_variant(variant: str | None) -> str | None:
    """Return the variant only if it is a KCNQ2/KCNQ3 gene/variant string."""
    if not variant or len(variant) > 80:
        return None
    tokens = [t.strip("()[],;") for t in variant.replace(",", " ").split()]
    tokens = [t for t in tokens if t]
    if not tokens or not _GENE_RE.fullmatch(tokens[0]):
        return None
    if not all(_HGVS_RE.fullmatch(t) or _HGVS_RE.fullmatch(t + ")")
               for t in tokens[1:]):
        return None
    return variant.strip()


_SPIKE_SECTIONS = {"morphology", "state_split", "bursts", "synchrony", "ied_ml"}
_AI_DELTA_KEYS = ("name", "key", "pre_value", "post_value", "absolute_change",
                  "pct_change", "numeric_direction", "comparable")
_SAFE_LABEL = re.compile(r"[A-Za-z0-9_]{1,40}")
_SAFE_NAME = re.compile(r"[A-Za-z0-9 _()/%≥\-]{1,40}")
_DROP = object()


def _clean_value(v: Any, depth: int = 0) -> Any:
    """Numbers, booleans and enum-like labels only; nested dicts two deep."""
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, (int, float, np.integer, np.floating)):
        f = float(v)
        return (int(v) if isinstance(v, (int, np.integer)) else f) if math.isfinite(f) else None
    if isinstance(v, str):
        return v if _SAFE_LABEL.fullmatch(v) else _DROP
    if isinstance(v, dict) and depth < 2:
        out = {}
        for k, x in v.items():
            if isinstance(k, str) and _SAFE_LABEL.fullmatch(k.replace("->", "_")):
                c = _clean_value(x, depth + 1)
                if c is not _DROP:
                    out[k] = c
        return out
    if isinstance(v, (list, tuple)) and len(v) <= 4 and all(
            isinstance(x, (int, float, np.integer, np.floating))
            and not isinstance(x, bool) for x in v):
        return [_clean_value(x) for x in v]
    return _DROP


def sanitize_findings_for_ai(findings: dict[str, Any] | None) -> dict[str, Any]:
    """Explicit allowlist of numeric metrics — the only findings sent to an AI."""
    out: dict[str, Any] = {}
    for section, keys in _AI_ALLOWLIST.items():
        sec = (findings or {}).get(section)
        if not isinstance(sec, dict):
            continue
        # Spike values without the current detector's stamp are archive: the old
        # counter fell as the burden rose.
        if section in _SPIKE_SECTIONS and sec.get(
                "detector_version") != PROTOCOL_V2.detector_version:
            continue
        kept = {}
        for k in keys:
            if k in sec:
                c = _clean_value(_filter_nested(section, k, sec[k]))
                if c is not _DROP:
                    kept[k] = c
        if kept:
            out[section] = kept
    return out


def _sanitize_deltas(deltas: Any) -> list[dict[str, Any]]:
    out = []
    for d in deltas or []:
        if not isinstance(d, dict):
            continue
        row = {}
        for k in _AI_DELTA_KEYS:
            if k not in d:
                continue
            v = d[k]
            if k == "name" and isinstance(v, str) and _SAFE_NAME.fullmatch(v):
                row[k] = v
            elif k != "name":
                c = _clean_value(v)
                if c is not _DROP:
                    row[k] = c
        out.append(row)
    return out


def build_findings_payload(
    findings: dict[str, Any],
    age_years: float | None = None,
    variant: str | None = None,
) -> dict[str, Any]:
    """Sanitized payload for single-recording interpretation."""
    return {
        "child_age_years": age_years,
        "known_variant": sanitize_variant(variant),
        "analyses": sanitize_findings_for_ai(findings),
    }


def build_comparison_payload(
    comparison: dict[str, Any],
    age_years: float | None = None,
    variant: str | None = None,
    pre_label: str = "pre-treatment",
    post_label: str = "post-treatment",
) -> dict[str, Any]:
    """Sanitized payload for pre/post comparison interpretation."""
    return {
        "child_age_years": age_years,
        "known_variant": sanitize_variant(variant),
        "pre_label": pre_label,
        "post_label": post_label,
        "deltas": _sanitize_deltas(comparison.get("deltas", [])),
        "overall_summary": _clean_value(comparison.get("overall", {}) or {}),
        "raw_pre_findings": sanitize_findings_for_ai(comparison.get("pre_findings", {})),
        "raw_post_findings": sanitize_findings_for_ai(comparison.get("post_findings", {})),
    }


def build_user_message(payload: dict[str, Any], task: str = "single") -> str:
    """Format the payload as a user-facing prompt string."""
    if task == "compare":
        intro = (
            "Below are quantitative comparisons between two EEG recordings — "
            "typically before and after a treatment change. Please interpret "
            "what changed and what didn't, following your system prompt's "
            "structure. Rows with \"comparable\": false were measured under "
            "different or unknown recording conditions: state both values, but "
            "do not say or imply that they rose, fell, improved or worsened. "
            "Spike counts are unconfirmed automatic detections."
        )
    else:
        intro = (
            "Here are quantitative findings from a pediatric EEG analysis. "
            "Please interpret them for the parent following the structure in "
            "your system prompt."
        )
    return f"{intro}\n\n```json\n{_safe_json(payload)}\n```"


def _safe_json(obj: Any) -> str:
    def _default(o):
        if isinstance(o, tuple):
            return list(o)
        return str(o)

    return json.dumps(obj, default=_default, indent=2)


def build_copy_paste_prompt(
    findings: dict[str, Any],
    age_years: float | None = None,
    variant: str | None = None,
    task: str = "single",
    pre_label: str | None = None,
    post_label: str | None = None,
) -> str:
    """Build a complete, self-contained prompt that a family can paste into
    any free chat interface (ChatGPT / Claude / Gemini web) — no API key
    required.

    The returned string includes:
    - The full role / scope / safety instructions
    - The findings JSON payload (no raw EEG, just metrics)
    - A user-facing closing question

    Use task='single' for single-recording interpretation, 'compare' for
    pre/post comparison.
    """
    if task == "compare":
        system = COMPARISON_SYSTEM_PROMPT
        payload = build_comparison_payload(
            findings, age_years=age_years, variant=variant,
            pre_label=pre_label or "pre-treatment",
            post_label=post_label or "post-treatment",
        )
        closing = (
            "Please interpret these comparison findings for a parent "
            "following the structure described above."
        )
    else:
        system = SYSTEM_PROMPT
        payload = build_findings_payload(
            findings, age_years=age_years, variant=variant,
        )
        closing = (
            "Please interpret these findings for a parent following the "
            "structure described above."
        )

    return (
        "# Instructions for the AI\n\n"
        f"{system}\n\n"
        "---\n\n"
        "# Findings to interpret\n\n"
        "```json\n"
        f"{_safe_json(payload)}\n"
        "```\n\n"
        "---\n\n"
        f"{closing}"
    )
