"""Sustained rhythmic burst detection.

Looks for periods of sustained high-amplitude rhythmic activity (≥3 seconds)
that may represent subclinical electrographic events. These are particularly
relevant in KCNQ3-spectrum patients where the standard "no behavioral seizure"
read can miss real cortical events.

Detection strategy:
1. Bandpass filter to 5-25 Hz (sensitive to spike-wave components)
2. Compute amplitude envelope with smoothing
3. Find regions exceeding threshold for ≥ minimum duration
4. Verify multi-channel involvement to rule out focal artifact
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt

from ..measurement_v2 import EventRegister, build_event_register, read_span, valid_events
from ..readers.base import EEGRecording


@dataclass
class Burst:
    start_s: float          # seconds from start of recording
    duration_s: float
    peak_channel: str
    peak_amplitude: float   # peak-to-peak amplitude on peak channel
    n_channels_involved: int | None  # usable channels reaching the detection threshold
    dominant_freq_hz: float


@dataclass
class BurstResult:
    n_bursts: int
    total_burst_seconds: float
    median_duration_s: float
    max_duration_s: float
    n_bursts_5s_or_longer: int
    n_bursts_10s_or_longer: int
    longest_bursts: list[Burst]  # top 10 by duration
    primary_channel: str
    search_window_hours: float
    detector_version: str = ""
    valid_hours: float = 0.0


def compute_sustained_bursts(
    rec: EEGRecording,
    start_epoch: int,
    end_epoch: int,
    epoch_seconds: float = 30.0,
    target_channel: str = "Pz",
    min_duration_s: float = 3.0,
    max_gap_s: float = 1.0,
    bandpass: tuple[float, float] = (5.0, 25.0),
    register: EventRegister | None = None,
) -> BurstResult:
    """Find sustained runs of discharges ≥ min_duration_s.

    A burst is a run of register candidates no more than ``max_gap_s`` apart.
    Up to v0.19 it was "envelope above 4 × the median deviation of the whole
    window", which found no burst at all in a night of continuous activity.
    """
    reg = (register or build_event_register(
        rec, target_channel, epoch_seconds=epoch_seconds)).require()
    target_channel = reg.channel
    seconds = reg.window(start_epoch * epoch_seconds, end_epoch * epoch_seconds)
    if not any(b.valid for b in seconds):
        raise ValueError("No technically valid data in window.")
    ev = valid_events(seconds)
    sf = rec.sfreq
    bursts: list[Burst] = []
    if ev.size:
        cuts = np.flatnonzero(np.diff(ev) > max_gap_s * sf) + 1
        for run in np.split(ev, cuts):
            dur = (run[-1] - run[0]) / sf
            if dur >= min_duration_s:
                bursts.append(Burst(start_s=float(run[0] / sf), duration_s=float(dur),
                                    peak_channel=target_channel, peak_amplitude=0.0,
                                    n_channels_involved=None, dominant_freq_hz=0.0))

    # Spread and rhythm are described for the ten longest runs — the ones shown.
    sos = butter(4, list(bandpass), btype="band", fs=sf, output="sos")
    for b in sorted(bursts, key=lambda b: -b.duration_s)[:10]:
        lo = int(b.start_s * sf)
        hi = lo + int(min(b.duration_s, 60.0) * sf)      # one minute is enough
        eeg_idx = reg.usable_channels(rec, lo, hi, margin_s=2.0)
        seg, off = read_span(rec, eeg_idx, lo, hi, margin_s=2.0) if eeg_idx else (None, 0)
        if seg is None:
            continue
        filt = sosfiltfilt(sos, seg, axis=1)[:, off:off + (hi - lo)]
        b.n_channels_involved = int(
            (np.abs(filt).max(axis=1) >= reg.threshold_uv).sum())
        amps = np.ptp(filt, axis=1)
        b.peak_channel = str(rec.channel_names[eeg_idx[int(np.argmax(amps))]])
        b.peak_amplitude = float(amps.max())
        if reg.channel_index in eeg_idx:
            y = filt[eeg_idx.index(reg.channel_index)]
            spec = np.abs(np.fft.rfft(y))
            freqs = np.fft.rfftfreq(len(y), 1 / sf)
            band = (freqs >= 1) & (freqs <= 15)
            if band.any():
                b.dominant_freq_hz = float(freqs[band][np.argmax(spec[band])])

    durs = [b.duration_s for b in bursts]
    longest = sorted(bursts, key=lambda b: -b.duration_s)[:10]

    return BurstResult(
        n_bursts=len(bursts),
        total_burst_seconds=float(sum(durs)),
        median_duration_s=float(np.median(durs)) if durs else 0.0,
        max_duration_s=float(max(durs)) if durs else 0.0,
        n_bursts_5s_or_longer=int(sum(1 for d in durs if d >= 5)),
        n_bursts_10s_or_longer=int(sum(1 for d in durs if d >= 10)),
        longest_bursts=longest,
        primary_channel=target_channel,
        search_window_hours=(end_epoch - start_epoch) * epoch_seconds / 3600,
        detector_version=reg.detector_version,
        valid_hours=sum(1 for b in seconds if b.valid) / 3600.0,
    )


def summarize_bursts(result: BurstResult) -> dict:
    return {
        "detector_version": result.detector_version,
        "primary_channel": result.primary_channel,
        "search_window_hours": round(result.search_window_hours, 2),
        "valid_seconds": int(round(result.valid_hours * 3600)),
        "bursts_10s_per_hour": (
            round(result.n_bursts_10s_or_longer / result.valid_hours, 2)
            if result.valid_hours > 0 else None),
        "n_bursts": result.n_bursts,
        "total_burst_seconds": round(result.total_burst_seconds, 1),
        "median_duration_s": round(result.median_duration_s, 1),
        "max_duration_s": round(result.max_duration_s, 1),
        "n_bursts_5s_or_longer": result.n_bursts_5s_or_longer,
        "n_bursts_10s_or_longer": result.n_bursts_10s_or_longer,
        "longest_bursts": [
            {
                "start_s": round(b.start_s, 1),
                "duration_s": round(b.duration_s, 1),
                "peak_channel": b.peak_channel,
                "n_channels_involved": b.n_channels_involved,
                "dominant_freq_hz": round(b.dominant_freq_hz, 1),
            }
            for b in result.longest_bursts
        ],
    }
