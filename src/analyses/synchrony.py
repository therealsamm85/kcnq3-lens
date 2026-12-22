"""Bilateral synchrony and spread analysis.

For each detected spike on the primary channel, ask: which other channels
fire within ±50 ms? The pattern of co-firing tells us:

- **Focal**         — only 1–2 nearby channels (e.g. Cz + Pz only)
- **Regional**      — 3–5 adjacent channels on the same side
- **Bilateral synchronous** — homologous channels on left and right fire
                              simultaneously (e.g. C3 + C4)
- **Bilateral asynchronous** — both sides involved but offset in time
                                (suggests propagation, not generalization)
- **Generalized**   — most channels fire together (true generalized SW)

These categories have direct clinical implications:
- Generalized SW with bilateral synchrony → generalized epilepsy
- Bilateral asynchronous → multifocal pattern
- Strictly focal → can be benign focal epilepsy
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt

from ..measurement_v2 import EventRegister, build_event_register, read_span, valid_events
from ..readers.base import EEGRecording


@dataclass
class SynchronyResult:
    primary_channel: str
    n_events_analyzed: int
    # Counts per pattern category
    focal_count: int               # 1-2 channels involved
    regional_count: int            # 3-5 channels, same hemisphere
    bilateral_sync_count: int      # homologous L+R within ±50ms
    bilateral_async_count: int     # both sides but delayed
    generalized_count: int         # ≥10 channels
    # Percentages
    focal_pct: float
    regional_pct: float
    bilateral_sync_pct: float
    bilateral_async_pct: float
    generalized_pct: float
    # Dominant pattern
    dominant_pattern: str
    # Median number of channels co-firing per event
    median_channels_per_event: float
    detector_version: str = ""


# Channel pairs for bilateral-synchrony check (left, right homologue)
HOMOLOGOUS_PAIRS = [
    ("Fp1", "Fp2"), ("F3", "F4"), ("F7", "F8"),
    ("C3", "C4"), ("T3", "T4"), ("T5", "T6"),
    ("P3", "P4"), ("O1", "O2"),
]

LEFT_HEMI = {"Fp1", "F3", "F7", "C3", "T3", "T5", "P3", "O1"}
RIGHT_HEMI = {"Fp2", "F4", "F8", "C4", "T4", "T6", "P4", "O2"}
MIDLINE = {"Fz", "Cz", "Pz"}

# Readers keep the file's case ("FP1") and accept the modern 10-10 names, so
# membership is checked on casefolded names with T7/T8/P7/P8 mapped to their
# older T3/T4/T5/T6 equivalents.
_ALIASES = {"t7": "t3", "t8": "t4", "p7": "t5", "p8": "t6"}
_LEFT_CF = {c.casefold() for c in LEFT_HEMI}
_RIGHT_CF = {c.casefold() for c in RIGHT_HEMI}
_PAIRS_CF = [(a.casefold(), b.casefold()) for a, b in HOMOLOGOUS_PAIRS]


def _canon(name: str) -> str:
    n = str(name).strip().casefold()
    return _ALIASES.get(n, n)


def compute_synchrony(
    rec: EEGRecording,
    start_epoch: int,
    end_epoch: int,
    epoch_seconds: float = 30.0,
    primary_channel: str = "Pz",
    detection_bandpass: tuple[float, float] = (5.0, 25.0),
    synchrony_window_ms: float = 50.0,
    max_events_to_analyze: int = 200,
    register: EventRegister | None = None,
) -> SynchronyResult:
    """Analyze the spread / synchrony pattern of detected spikes.

    Parameters
    ----------
    rec : EEGRecording
    start_epoch, end_epoch : int
    primary_channel : str
        Channel used as the trigger (typically the highest-burden channel).
    synchrony_window_ms : float
        Half-window for co-firing detection (default ±50 ms around primary peak).
    max_events_to_analyze : int
        Cap for performance — analyses N evenly-spaced events.
    """
    reg = (register or build_event_register(
        rec, primary_channel, epoch_seconds=epoch_seconds)).require()
    primary_channel = reg.channel
    sos = butter(4, list(detection_bandpass), btype="band", fs=rec.sfreq, output="sos")
    win_samples = int(synchrony_window_ms / 1000.0 * rec.sfreq)
    all_peaks = valid_events(reg.window(
        start_epoch * epoch_seconds, end_epoch * epoch_seconds)).tolist()

    if not all_peaks:
        return SynchronyResult(
            primary_channel=primary_channel, n_events_analyzed=0,
            focal_count=0, regional_count=0, bilateral_sync_count=0,
            bilateral_async_count=0, generalized_count=0,
            focal_pct=0, regional_pct=0, bilateral_sync_pct=0,
            bilateral_async_pct=0, generalized_pct=0,
            dominant_pattern="no_events",
            median_channels_per_event=0.0,
            detector_version=reg.detector_version,
        )

    # Subsample events for performance
    if len(all_peaks) > max_events_to_analyze:
        step = len(all_peaks) // max_events_to_analyze
        all_peaks = all_peaks[::step][:max_events_to_analyze]

    # Categorize each event
    focal = regional = bilat_sync = bilat_async = generalized = 0
    channels_per_event: list[int] = []

    for p in all_peaks:
        # A channel is involved when it reaches the detection threshold itself.
        # The former 4 × MAD limit rose with the burden on that channel.
        # A loose contact would exceed it at every event, so it is left out.
        lo, hi = p - win_samples, p + win_samples + 1
        eeg_idx = reg.usable_channels(rec, lo, hi, margin_s=2.0)
        seg, off = read_span(rec, eeg_idx, lo, hi, margin_s=2.0) if eeg_idx else (None, 0)
        if seg is None:
            continue
        eeg_names = [rec.channel_names[c] for c in eeg_idx]
        near = np.abs(sosfiltfilt(sos, seg, axis=1))[:, off:off + 2 * win_samples + 1]
        involved = [eeg_names[j]
                    for j in np.flatnonzero(near.max(axis=1) >= reg.threshold_uv)]
        channels_per_event.append(len(involved))

        n_inv = len(involved)
        inv_cf = {_canon(c) for c in involved}
        left = sum(1 for c in inv_cf if c in _LEFT_CF)
        right = sum(1 for c in inv_cf if c in _RIGHT_CF)
        # Bilateral-pair detection
        pair_count = sum(
            1 for L, R in _PAIRS_CF if L in inv_cf and R in inv_cf
        )

        if n_inv >= 10:
            generalized += 1
        elif n_inv <= 2:
            focal += 1
        elif pair_count >= 2 and abs(left - right) <= 2:
            bilat_sync += 1
        elif left > 0 and right > 0 and pair_count == 0:
            bilat_async += 1
        else:
            regional += 1

    total = focal + regional + bilat_sync + bilat_async + generalized
    if total == 0:
        # Discharges exist but none could be read on the other channels.
        raise ValueError("spread not evaluable: no readable multichannel segment")

    def _pct(n): return 100 * n / total

    cats = {
        "focal": focal, "regional": regional,
        "bilateral_synchronous": bilat_sync,
        "bilateral_asynchronous": bilat_async,
        "generalized": generalized,
    }
    dominant = max(cats, key=cats.get)

    return SynchronyResult(
        primary_channel=primary_channel,
        n_events_analyzed=total,
        focal_count=focal, regional_count=regional,
        bilateral_sync_count=bilat_sync,
        bilateral_async_count=bilat_async,
        generalized_count=generalized,
        focal_pct=float(_pct(focal)),
        regional_pct=float(_pct(regional)),
        bilateral_sync_pct=float(_pct(bilat_sync)),
        bilateral_async_pct=float(_pct(bilat_async)),
        generalized_pct=float(_pct(generalized)),
        dominant_pattern=dominant,
        median_channels_per_event=float(np.median(channels_per_event)),
        detector_version=reg.detector_version,
    )


def summarize_synchrony(result: SynchronyResult) -> dict:
    return {
        "detector_version": result.detector_version,
        "primary_channel": result.primary_channel,
        "n_events_analyzed": result.n_events_analyzed,
        "focal_pct": round(result.focal_pct, 1),
        "regional_pct": round(result.regional_pct, 1),
        "bilateral_synchronous_pct": round(result.bilateral_sync_pct, 1),
        "bilateral_asynchronous_pct": round(result.bilateral_async_pct, 1),
        "generalized_pct": round(result.generalized_pct, 1),
        "dominant_pattern": result.dominant_pattern,
        "median_channels_per_event": round(result.median_channels_per_event, 1),
    }
