"""Time-of-night spike burden distribution.

For each time bin (default 30 minutes) across the recording, counts the
number of spike candidates on the highest-burden channel. This reveals:

- When during the night spike activity peaks (typical CSWS pattern peaks in
  the first NREM cycle, ~1-3 hours after sleep onset)
- Whether spikes cluster in deep sleep vs distribute uniformly
- Whether wake/sleep transitions show explosive activation

Counts come from the shared fixed-threshold register (measurement_v2), the same
detections as every other spike rate in the report.
"""

from __future__ import annotations

from dataclasses import dataclass


from ..measurement_v2 import EventRegister, build_event_register
from ..readers.base import EEGRecording


@dataclass
class TimeOfNightResult:
    target_channel: str
    bin_minutes: float
    bin_start_hours: list[float]
    bin_center_hours: list[float]
    counts_per_minute: list[float | None]   # None = no valid second in the bin
    peak_bin_hours: float
    peak_count_per_min: float
    total_events: int
    total_hours: float
    detector_version: str = ""


def compute_time_of_night(
    rec: EEGRecording,
    start_epoch: int = 0,
    end_epoch: int | None = None,
    epoch_seconds: float = 30.0,
    bin_minutes: float = 30.0,
    target_channel: str = "Pz",
    register: EventRegister | None = None,
) -> TimeOfNightResult:
    """Compute spike burden binned across the recording timeline."""
    if end_epoch is None:
        end_epoch = rec.n_epochs
    reg = (register or build_event_register(
        rec, target_channel, epoch_seconds=epoch_seconds)).require()
    seconds = reg.window(start_epoch * epoch_seconds, end_epoch * epoch_seconds)
    if not seconds:
        raise ValueError("No data in window.")

    per_bin = int(bin_minutes * 60)
    starts: list[float] = []
    centers: list[float] = []
    rates: list[float | None] = []
    total = 0
    for k in range(0, len(seconds), per_bin):
        chunk = seconds[k:k + per_bin]
        valid = [b for b in chunk if b.valid]
        n = sum(len(b.candidate_sample_indices) for b in valid)
        total += n
        start_h = chunk[0].second_index / 3600
        starts.append(start_h)
        centers.append(start_h + len(chunk) / 3600 / 2)
        # Per VALID minute: a short or partly unusable bin must not look quiet.
        rates.append(60.0 * n / len(valid) if valid else None)

    measured = [i for i, r in enumerate(rates) if r is not None]
    if not measured:
        raise ValueError("No technically valid data in window.")
    peak = max(measured, key=lambda i: rates[i])

    return TimeOfNightResult(
        target_channel=reg.channel,
        bin_minutes=bin_minutes,
        bin_start_hours=starts,
        bin_center_hours=centers,
        counts_per_minute=rates,
        peak_bin_hours=centers[peak],
        peak_count_per_min=rates[peak],
        total_events=total,
        total_hours=(end_epoch - start_epoch) * epoch_seconds / 3600,
        detector_version=reg.detector_version,
    )


def summarize_time_of_night(result: TimeOfNightResult) -> dict:
    return {
        "detector_version": result.detector_version,
        "target_channel": result.target_channel,
        "bin_minutes": result.bin_minutes,
        "total_hours": round(result.total_hours, 2),
        "total_events": result.total_events,
        "peak_bin_hours": round(result.peak_bin_hours, 2),
        "peak_count_per_min": round(result.peak_count_per_min, 1),
        "bin_centers": [round(h, 2) for h in result.bin_center_hours],
        "counts_per_min": [None if c is None else round(c, 1) for c in result.counts_per_minute],
    }
