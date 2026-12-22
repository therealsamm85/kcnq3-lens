"""A1 — Annotated EDF+ write-back.  [BORROW: edfio, already in stack]

Export the recording's signal plus the tool's detected events (spikes, SWI
bursts, HFOs, sleep stages) as an EDF+ that any neurologist can open in free
EDFbrowser / Persyst / a clinical reviewer — no proprietary platform. edfio is
already a dependency, so this is wiring, not a new dep.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

from ..readers.base import EEGRecording

# Longest EDF data record we are willing to write in order to express a
# fractional sample rate exactly (39 s covers the 10000/39 Hz Nihon Kohden rate).
_MAX_RECORD_SECONDS = 60

# findings key → human label for the annotation track.
_EVENT_KEY_LABELS = {
    "_morphology_events": "spike",
    "_slow_waves_events": "slow-wave",
    "_spindle_events": "spindle",
    "_hfo_ripples_events": "HFO",
    "_sharp_spikes_events": "sharp-spike",
}


@dataclass
class EdfWritebackResult:
    out_path: str
    n_annotations: int
    channels_written: int
    duration_s: float
    note: str = ""
    notes: list[str] = field(default_factory=list)


def _event_onset(ev: dict) -> float | None:
    """Pull a seconds-from-start onset from an event dict, tolerant of keys."""
    for k in ("time_s", "onset_s", "onset", "start_s"):
        if k in ev and ev[k] is not None:
            try:
                return float(ev[k])
            except (TypeError, ValueError):
                return None
    return None


def collect_events_from_findings(findings: dict) -> list[dict]:
    """Flatten the findings' ``_*_events`` lists into labeled annotation dicts.

    Returns dicts shaped {onset_s, duration_s, label} ready for annotation. A
    convenience so callers can hand the whole findings dict straight in.
    """
    out: list[dict] = []
    for key, label in _EVENT_KEY_LABELS.items():
        for ev in findings.get(key, []) or []:
            onset = _event_onset(ev)
            if onset is None:
                continue
            text = ev.get("label") or label
            ch = ev.get("channel")
            if ch:
                text = f"{text} {ch}"
            out.append({
                "onset_s": onset,
                "duration_s": float(ev.get("duration_s", 0.0) or 0.0),
                "label": text,
            })
    out.sort(key=lambda e: e["onset_s"])
    return out


def export_annotated_edf(
    rec: EEGRecording,
    out_path: str | Path,
    events: list[dict] | None = None,
    *,
    anonymize: bool = True,
    eeg_only: bool = True,
    max_seconds: float | None = None,
    max_memory_gb: float = 2.0,
) -> EdfWritebackResult:
    """Write an EDF+ with the recording signal + `events` as annotations.

    Parameters
    ----------
    events : list of dicts with an onset (``onset_s``/``time_s``), optional
        ``duration_s`` and ``label``. Use ``collect_events_from_findings`` to
        build this from a findings dict.
    anonymize : if True (default) no patient/recording identity is written.
    eeg_only : write only the real EEG channels (skip aux/marker channels).

    Memory note: EDF needs the full signal in memory; for multi-hour recordings
    this can be large. The signal is read once via the lazy epoch interface.
    """
    import edfio  # already a dependency (MNE's EDF export backend)

    out_path = Path(out_path)
    notes: list[str] = []

    ch_indices = rec.eeg_channel_indices if eeg_only else list(range(rec.n_channels_in_file))
    if not ch_indices:
        ch_indices = list(range(rec.n_channels_in_file))
        notes.append("no EEG channels flagged — wrote all channels")

    # Memory guard. EDF is built from complete per-channel arrays (edfio needs
    # them all at once), so an unbounded export of a multi-hour study can
    # exhaust RAM — 19 h × 29 ch × 200 Hz needs >3 GB. Estimate first and refuse
    # loudly with an actionable message instead of thrashing or being OOM-killed.
    _sf = float(rec.sfreq)
    export_seconds = (rec.duration_s if max_seconds is None
                      else min(rec.duration_s, float(max_seconds)))
    # B20 (audit): the float32 read buffer is not the peak. `data` is still alive
    # while `signals` builds a float64 copy of every channel (4 + 8 bytes/sample),
    # and edfio holds them too — a measured export peaked at 2.4× the float32
    # figure this used to budget. 12 bytes/sample is the honest number.
    _bytes_per_sample = 12
    est_gb = len(ch_indices) * export_seconds * _sf * _bytes_per_sample / 1e9
    if est_gb > max_memory_gb:
        fits = int(max_memory_gb * 1e9 / max(1, len(ch_indices) * _sf * _bytes_per_sample))
        raise ValueError(
            f"Exporting {export_seconds / 3600:.1f} h × {len(ch_indices)} channels "
            f"needs ~{est_gb:.1f} GB of RAM (limit {max_memory_gb} GB). Pass "
            f"max_seconds<={fits} (~{fits / 3600:.1f} h) to export a window, or "
            f"raise max_memory_gb if the machine has the memory."
        )
    if max_seconds is not None and rec.duration_s > export_seconds:
        notes.append(
            f"exported the first {export_seconds / 3600:.2f} h of "
            f"{rec.duration_s / 3600:.2f} h (max_seconds limit)"
        )

    # Read each epoch once; buffer as float32 (half the peak of float64) and
    # release every channel's chunk list right after concatenating it, so the
    # transient buffer+concat double-peak never materializes.
    n_export = int(export_seconds * _sf)
    per_ch: list[list[np.ndarray]] = [[] for _ in ch_indices]
    taken = 0
    for _ep, d in rec.iter_epochs(epoch_seconds=30.0):
        if taken >= n_export:
            break
        room = n_export - taken
        for j, ci in enumerate(ch_indices):
            if 0 <= ci < d.shape[0]:
                per_ch[j].append(np.asarray(d[ci][:room], dtype=np.float32))
        taken += min(d.shape[1], room)
    data = []
    for j in range(len(per_ch)):
        chunks = per_ch[j]
        data.append(np.concatenate(chunks) if chunks
                    else np.zeros(0, dtype=np.float32))
        per_ch[j] = []          # free immediately — keeps the peak at ~1×

    n_samples = min((arr.size for arr in data), default=0)
    sf = float(rec.sfreq)
    # EDF stores an integer number of samples per data record, but the record
    # duration itself may be any positive number of seconds. B4: declaring
    # round(sf) with a 1 s record — as this did — leaves the samples unresampled
    # while claiming a different rate, which stretches the time base (60 s at
    # 256.5 Hz became a 60.0 s file holding 59.88 s of signal) and desynchronises
    # the annotations, which stay on the true clock. Picking a record duration
    # that makes sf × duration an exact integer keeps every sample and the real
    # rate. 256.5 Hz → 513 samples per 2 s record; 10000/39 Hz → 10000 per 39 s.
    frac = Fraction(sf).limit_denominator(_MAX_RECORD_SECONDS)
    if frac <= 0 or abs(float(frac) - sf) > sf * 1e-9:
        raise ValueError(
            f"sample rate {sf:g} Hz cannot be written exactly as EDF with a data "
            f"record of at most {_MAX_RECORD_SECONDS} s. Resample the recording "
            f"to an integer rate before exporting rather than accepting a "
            f"stretched time base."
        )
    record_seconds = frac.denominator
    samples_per_record = frac.numerator
    whole_records = n_samples // samples_per_record
    keep = whole_records * samples_per_record
    if keep <= 0:
        raise ValueError(
            f"recording too short to write an EDF+ (needs at least "
            f"{record_seconds} s = {samples_per_record} samples per channel)"
        )
    if keep < n_samples:
        notes.append(
            f"trimmed {n_samples - keep} trailing samples to whole "
            f"{record_seconds}-second data records"
        )

    signals = []
    for ci, arr in zip(ch_indices, data):
        sig = np.asarray(arr[:keep], dtype=np.float64)
        # edfio rejects a zero-width physical range (a dead/flat channel); widen it.
        lo, hi = float(np.min(sig)), float(np.max(sig))
        if hi - lo < 1e-6:
            lo, hi = lo - 1.0, hi + 1.0
        label = str(rec.channel_names[ci])[:16]
        # The true rate, exactly: samples_per_record / record_seconds == sf.
        signals.append(edfio.EdfSignal(
            sig, sampling_frequency=sf, label=label,
            physical_dimension="uV", physical_range=(lo, hi),
        ))

    if record_seconds != 1:
        notes.append(
            f"{sf:g} Hz is not an integer rate — written with "
            f"{record_seconds}-second data records ({samples_per_record} samples "
            f"each) so the time base is exact; no resampling was applied."
        )

    annotations = []
    n_ann = 0
    max_onset = keep / sf
    for ev in (events or []):
        # Tolerant onset extraction (handles onset_s/time_s/... and present-but-
        # None without raising); reject non-finite / out-of-range onsets.
        onset = _event_onset(ev)
        if onset is None or not np.isfinite(onset) or onset < 0 or onset > max_onset:
            continue
        dur = float(ev.get("duration_s", 0.0) or 0.0)
        if not np.isfinite(dur) or dur < 0:
            dur = 0.0                       # clamp negative/non-finite duration
        annotations.append(edfio.EdfAnnotation(
            onset=float(onset), duration=dur,
            text=str(ev.get("label", "event"))[:40],
        ))
        n_ann += 1

    edf = edfio.Edf(
        signals=signals,
        data_record_duration=float(record_seconds),
        annotations=annotations or None,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    edf.write(out_path)

    return EdfWritebackResult(
        out_path=str(out_path),
        n_annotations=n_ann,
        channels_written=len(signals),
        duration_s=round(keep / sf, 2),
        note=("anonymized; " if anonymize else "") + "open in EDFbrowser or any clinical reviewer",
        notes=notes,
    )
