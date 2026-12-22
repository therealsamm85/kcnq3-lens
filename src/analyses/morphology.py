"""Spike morphology classification.

Classifies detected sharp transients by their broadband width:
- < 70 ms: classic simple spike (e.g. Rolandic)
- 70-200 ms: sharp wave
- ≥ 200 ms: spike followed by aftercoming slow wave (CSWS/atypical absence morphology)

The distribution matters clinically: predominantly simple spikes (>60%) suggest
benign focal epilepsy patterns; predominantly complex spike-wave (>50%) suggests
atypical absence / CSWS spectrum, which has different prognostic and treatment
implications.

Detection
---------
Events come from the shared fixed-threshold register (measurement_v2). Up to
v0.19 this module used its own threshold, max(6 × MAD, 3 × RMS) per 30 s epoch.
Both terms rise with the discharges being counted: at 4 spikes/s the threshold
exceeded the spikes and the rate read 0/min. No amplitude-relative threshold may
be reintroduced here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import butter, sosfiltfilt

from ..readers.base import EEGRecording
from ..measurement_v2 import EventRegister, build_event_register, valid_events


@dataclass
class MorphologyResult:
    channel: str
    n_events_detected: int
    n_events_per_minute: float
    pct_simple_spikes: float | None       # < 70 ms
    pct_sharp_waves: float | None         # 70-200 ms
    pct_complex_spike_wave: float | None  # ≥ 200 ms
    polyspike_fraction: float | None      # peaks <250 ms apart
    classification: str            # "predominantly_simple", "mixed", "predominantly_complex"
    duration_percentiles_ms: tuple[float, float, float] | None  # p25, p50, p75
    rate_ci_low_per_min: float | None = None   # 95% CI lower bound for events/min
    rate_ci_high_per_min: float | None = None  # 95% CI upper bound for events/min
    # C4: spike event times for HFO co-occurrence coupling (v0.13.1)
    # Each dict has {"time_s": float} — analogous to _slow_waves_events convention.
    events: list[dict] = field(default_factory=list)
    detector_version: str = ""
    threshold_uv: float | None = None
    valid_minutes: float = 0.0


def compute_spike_morphology(
    rec: EEGRecording,
    start_epoch: int,
    end_epoch: int,
    epoch_seconds: float = 30.0,
    target_channel: str = "Pz",
    morphology_bandpass: tuple[float, float] = (1.0, 35.0),
    register: EventRegister | None = None,
) -> MorphologyResult:
    """Classify spike morphology on the highest-burden channel.

    Returns the distribution of broadband widths (FWHM) of detected events.

    ``register`` is the recording's shared event register; without one it is
    built here. Raises ValueError when detection was not evaluable — a rate of
    0/min always means "measured, none found".
    """
    reg = (register or build_event_register(
        rec, target_channel, epoch_seconds=epoch_seconds)).require()
    target_channel = reg.channel
    t0 = start_epoch * epoch_seconds
    seconds = reg.window(t0, end_epoch * epoch_seconds)
    n_valid = sum(1 for b in seconds if b.valid)
    if n_valid == 0:
        raise ValueError("No technically valid data in window.")
    peaks_abs = valid_events(seconds)

    lo = int(t0 * rec.sfreq)
    hi = min(len(reg.signal), int(end_epoch * epoch_seconds * rec.sfreq))
    trace = np.nan_to_num(reg.signal[lo:hi], nan=0.0, posinf=0.0, neginf=0.0)
    sos_bb = butter(4, list(morphology_bandpass), btype="band", fs=rec.sfreq, output="sos")
    bb = sosfiltfilt(sos_bb, trace)
    peaks = peaks_abs - lo

    # Candidates per valid minute of each epoch, for the bootstrap CI.
    per_epoch_counts: list[float] = []
    n_ep_s = int(epoch_seconds)
    for k in range(0, len(seconds), n_ep_s):
        ok = [b for b in seconds[k:k + n_ep_s] if b.valid]
        if len(ok) >= n_ep_s / 2:
            per_epoch_counts.append(
                sum(len(b.candidate_sample_indices) for b in ok) * epoch_seconds / len(ok))

    # ── Morphology measurement on broadband ─────────────────────────────────
    # v0.18.17: the half-amplitude search window must be a fixed TIME span, not
    # a fixed sample count. A ±100-sample window is ±200 ms at 500 Hz but only
    # ±100 ms at 1000 Hz, making the simple/sharp/complex duration
    # classification sample-rate-dependent (a true 550 ms complex measured 398
    # ms at 500 Hz and 199 ms — misclassified "sharp" — at 1000 Hz). Use ±300 ms
    # so the window comfortably contains the longest events the classifier bins.
    half_win = int(0.3 * rec.sfreq)
    sample_every = max(1, len(peaks) // 3000) if len(peaks) > 0 else 1
    durations_ms: list[float] = []
    for p in peaks[::sample_every]:
        win_l = max(0, p - half_win)
        win_r = min(len(bb), p + half_win)
        seg = bb[win_l:win_r]
        rel_p = p - win_l
        if rel_p < 0 or rel_p >= len(seg):
            continue
        half = abs(seg[rel_p]) * 0.5
        l = rel_p
        while l > 0 and abs(seg[l]) > half:
            l -= 1
        r = rel_p
        while r < len(seg) - 1 and abs(seg[r]) > half:
            r += 1
        dur_ms = (r - l) * 1000 / rec.sfreq
        if 20 < dur_ms < 600:
            durations_ms.append(dur_ms)

    # Absolute seconds from recording start, per the runner's event contract.
    morph_events = [{"time_s": float(p) / rec.sfreq} for p in peaks_abs]
    common = dict(detector_version=reg.detector_version,
                  threshold_uv=reg.threshold_uv, valid_minutes=n_valid / 60.0,
                  events=morph_events)
    if len(peaks) and not durations_ms:
        # Candidates exist but none has a measurable width: the count stands,
        # only the shape is unknown.
        return MorphologyResult(
            channel=target_channel, n_events_detected=len(peaks),
            n_events_per_minute=60.0 * len(peaks) / n_valid,
            pct_simple_spikes=None, pct_sharp_waves=None,
            pct_complex_spike_wave=None, polyspike_fraction=None,
            classification="not_evaluable", duration_percentiles_ms=None, **common)
    if not durations_ms:
        return MorphologyResult(
            channel=target_channel,
            n_events_detected=0,
            n_events_per_minute=0.0,
            pct_simple_spikes=0.0,
            pct_sharp_waves=0.0,
            pct_complex_spike_wave=0.0,
            polyspike_fraction=0.0,
            classification="no_events",
            duration_percentiles_ms=(0.0, 0.0, 0.0), **common)

    durs = np.array(durations_ms)
    pct_simple = 100 * float(np.mean(durs < 70))
    pct_sharp = 100 * float(np.mean((durs >= 70) & (durs < 200)))
    pct_complex = 100 * float(np.mean(durs >= 200))

    inter_peak_ms = np.diff(peaks) * 1000 / rec.sfreq if len(peaks) > 1 else np.array([])
    poly_frac = float(np.mean(inter_peak_ms < 250)) if len(inter_peak_ms) > 0 else 0.0

    events_per_min = 60.0 * len(peaks) / n_valid

    if pct_simple > 60:
        classification = "predominantly_simple"
    elif pct_complex > 50:
        classification = "predominantly_complex"
    else:
        classification = "mixed"

    p25, p50, p75 = np.percentile(durs, [25, 50, 75])

    # Bootstrap 95% CI on rate (per-epoch resampling)
    rate_ci_low = rate_ci_high = None
    if len(per_epoch_counts) >= 2:
        try:
            from ..utils.bootstrap import bootstrap_count_ci
            # Rate = mean count per epoch × (epochs per minute)
            epochs_per_min = 60.0 / epoch_seconds
            ci = bootstrap_count_ci(
                per_epoch_counts, aggregate="mean", n_bootstrap=500,
            )
            rate_ci_low = float(ci.ci_low * epochs_per_min)
            rate_ci_high = float(ci.ci_high * epochs_per_min)
        except Exception:
            pass

    return MorphologyResult(
        channel=target_channel,
        n_events_detected=len(peaks),
        n_events_per_minute=float(events_per_min),
        pct_simple_spikes=pct_simple,
        pct_sharp_waves=pct_sharp,
        pct_complex_spike_wave=pct_complex,
        polyspike_fraction=poly_frac,
        classification=classification,
        duration_percentiles_ms=(float(p25), float(p50), float(p75)),
        rate_ci_low_per_min=rate_ci_low,
        rate_ci_high_per_min=rate_ci_high,
        **common,
    )


def _r1(v: float | None, scale: float = 1.0) -> float | None:
    return None if v is None else round(scale * v, 1)


def summarize_morphology(result: MorphologyResult) -> dict:
    durs = result.duration_percentiles_ms
    return {
        "detector_version": result.detector_version,
        "threshold_uv": result.threshold_uv,
        "valid_minutes": round(result.valid_minutes, 1),
        "channel": result.channel,
        "n_events": result.n_events_detected,
        "events_per_minute": round(result.n_events_per_minute, 1),
        "events_per_minute_ci_low": (
            round(result.rate_ci_low_per_min, 1)
            if result.rate_ci_low_per_min is not None else None
        ),
        "events_per_minute_ci_high": (
            round(result.rate_ci_high_per_min, 1)
            if result.rate_ci_high_per_min is not None else None
        ),
        "pct_simple_spikes": _r1(result.pct_simple_spikes),
        "pct_sharp_waves": _r1(result.pct_sharp_waves),
        "pct_complex_spike_wave": _r1(result.pct_complex_spike_wave),
        "polyspike_fraction": _r1(result.polyspike_fraction, 100),
        "classification": result.classification,
        "duration_p25_ms": round(durs[0]) if durs else None,
        "duration_p50_ms": round(durs[1]) if durs else None,
        "duration_p75_ms": round(durs[2]) if durs else None,
    }
