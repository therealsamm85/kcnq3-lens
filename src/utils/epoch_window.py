"""Concatenate a channel over an epoch window while preserving absolute time.

Detectors run on a continuous trace, so they concatenate the epochs of interest
and report event positions as offsets into that concatenation. But `runner.py`
documents every `_*_events` list as **absolute** seconds from recording start.
Whenever the analysed window does not begin at epoch 0 — or an epoch in the
middle failed to read and was skipped by `iter_epochs` — those two clocks drift
apart, and downstream consumers (spike averaging, HFO/spike coupling,
SO/spindle coupling, annotated EDF export) then read the wrong samples.

`concat_channel()` keeps the mapping: it records where each source epoch
landed inside the concatenation and where it actually sits in the recording,
so a detector can translate its own indices back with `to_abs_seconds()`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np

from ..readers.base import EEGRecording


@dataclass
class EpochWindow:
    """A concatenated single-channel trace plus its absolute-time mapping."""

    trace: np.ndarray          # concatenated samples, 1-D
    concat_starts: np.ndarray  # int: where each source epoch starts in `trace`
    abs_starts: np.ndarray     # int: absolute sample index of each source epoch
    lengths: np.ndarray        # int: samples contributed by each source epoch
    sfreq: float

    def segments(self) -> Iterator[tuple[int, int]]:
        """Yield (start, end) slices in concatenated space, one per source epoch."""
        for s, n in zip(self.concat_starts, self.lengths):
            yield int(s), int(s + n)

    def to_abs_samples(self, idx) -> np.ndarray:
        """Map concatenated sample indices to absolute recording sample indices."""
        idx = np.asarray(idx, dtype=np.int64)
        seg = np.searchsorted(self.concat_starts, idx, side="right") - 1
        seg = np.clip(seg, 0, len(self.concat_starts) - 1)
        return self.abs_starts[seg] + (idx - self.concat_starts[seg])

    def to_abs_seconds(self, idx) -> np.ndarray:
        """Map concatenated sample indices to absolute seconds."""
        return self.to_abs_samples(idx) / float(self.sfreq)

    def seconds_to_abs_seconds(self, t_s) -> np.ndarray:
        """Map times measured from the start of `trace` to absolute seconds.

        For detectors (YASA) that report seconds rather than sample indices.
        """
        t = np.asarray(t_s, dtype=np.float64)
        return self.to_abs_samples(np.round(t * self.sfreq)) / float(self.sfreq)

    @property
    def abs_bounds_s(self) -> tuple[float, float]:
        """(first, last) absolute second covered by this window."""
        if len(self.abs_starts) == 0:
            return (0.0, 0.0)
        first = float(self.abs_starts[0]) / self.sfreq
        last = float(self.abs_starts[-1] + self.lengths[-1]) / self.sfreq
        return (first, last)


def concat_channel(
    rec: EEGRecording,
    ch_idx: int,
    epoch_seconds: float = 30.0,
    start: int = 0,
    end: int | None = None,
) -> EpochWindow:
    """Concatenate one channel across an epoch window, keeping absolute offsets.

    The absolute offset of each epoch comes from the epoch index that
    `iter_epochs` yields, so skipped (unreadable) epochs leave a gap in absolute
    time instead of silently shifting everything after them.
    """
    segs: list[np.ndarray] = []
    concat_starts: list[int] = []
    abs_starts: list[int] = []
    lengths: list[int] = []
    pos = 0
    for ep, d in rec.iter_epochs(epoch_seconds=epoch_seconds, start=start, end=end):
        seg = d[ch_idx]
        segs.append(seg)
        concat_starts.append(pos)
        abs_starts.append(int(round(ep * epoch_seconds * rec.sfreq)))
        lengths.append(len(seg))
        pos += len(seg)
    if not segs:
        raise ValueError("No data in window.")
    return EpochWindow(
        trace=np.concatenate(segs),
        concat_starts=np.array(concat_starts, dtype=np.int64),
        abs_starts=np.array(abs_starts, dtype=np.int64),
        lengths=np.array(lengths, dtype=np.int64),
        sfreq=float(rec.sfreq),
    )
