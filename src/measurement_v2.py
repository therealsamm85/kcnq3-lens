"""Measurement protocol v2 — a candidate SWI that cannot invert.

Why this module exists
----------------------
Measurement v1 detected spikes with an epoch-local threshold,
``max(6 × MAD, 3 × RMS)``, and called the result a spike-wave index. Both
terms are driven by the discharges being measured, so the threshold climbed
with the burden it was supposed to quantify. Measured on synthetic epochs of
known density (Pz, 5–25 Hz):

    density   threshold   peak amplitude   detected   expected
    0.5/s      46.9 µV      120.0 µV          15         15
    2.0/s      88.0 µV      122.7 µV          60         60
    3.0/s     115.3 µV      133.2 µV          36         90
    4.0/s     134.9 µV      114.6 µV           0        120

At 4 Hz spike-wave — textbook ESES — the threshold exceeded the spikes and
nothing was detected. The resulting index did not merely lose precision, it
reversed: a worsening from 2.5/s to 3.2/s rendered as SWI 98.7 % → 0.0 %, which
reads as complete remission.

A second defect was independent of the threshold. v1 required a sustained run
of ≥1 spike/s for ≥3 s before counting any time, so a child with a discharge
every two seconds all night scored 0 %. The common clinical operationalisation
counts one-second bins containing at least one discharge; on that rule the same
night is 50 %.

What v2 does differently
------------------------
* **Fixed amplitude threshold.** ``THRESHOLD_UV`` is a constant. It cannot be
  raised by the activity it measures, and it needs no calibration period — so a
  night that is pathological from beginning to end is still measurable. This is
  a *technical protocol constant*, not a clinically validated threshold.
* **One-second bins**, anchored to recording start, no minimum run length.
* **One event register.** The SWI, the candidate rate and the morphology widths
  all read the same detections, so the numbers cannot disagree.
* **Explicit denominator.** Every second is either valid, or excluded with a
  reason. An empty denominator yields ``None``, never ``0.0``.

What v2 does NOT claim
----------------------
Amplitude peaks are not confirmed epileptiform discharges, automatic staging is
not scored sleep, and technical validity is not artefact review. The product
name for this number is "automatic candidate SWI" for exactly that reason.
Clinical interpretation stays disabled until a reviewing epileptologist has
calibrated the threshold and adjudicated a reference set.

Plan: data/_reports/_astra_plan.md, step 2–4.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field, asdict, replace
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks

SCHEMA_VERSION = 2

# Clinical interpretation is switched off wholesale for this measurement
# version (plan step 1). v1 produced verified wrong-direction statements, and
# v2's numbers are not yet clinically calibrated — neither may drive a verdict.
CLINICAL_INTERPRETATION_ENABLED = False
CLINICAL_BLOCK_REASON = "clinical_validation_pending"

_CLINICAL_SECTIONS = ("clinical_impression", "clinical_recommendations",
                      "clinical_impression_v2", "negative_findings", "score_report",
                      "pattern_recognition")


def withdraw_locked(findings: dict | None) -> dict:
    """Findings without any automatic clinical statement while the lock is on.

    New runs carry blocked containers; archived findings still hold the old texts
    and verdicts, including all-clears from a counter that read zero at the
    highest burden. Every renderer passes its findings through here.
    """
    out = dict(findings or {})
    if CLINICAL_INTERPRETATION_ENABLED:
        return out
    for k in _CLINICAL_SECTIONS:
        if k in out:
            out[k] = {"available": False, "reason": CLINICAL_BLOCK_REASON}
    if isinstance(out.get("swi"), dict):
        out["swi"] = {**out["swi"], "csws_criterion_met": None}
    if (out.get("state_split") or {}).get("activation_label"):
        out["state_split"] = {**out["state_split"], "activation_label": ""}
    return out


# ─── Detection protocol ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class DetectionProtocol:
    """Everything that decides which samples become candidate events.

    Two measurements may only be compared numerically when their protocols are
    identical — the comparison gate in ``comparison_reasons`` enforces that.
    """

    detector_version: str = "fixed50_bp5_25_v1"
    channel: str = "Pz"
    threshold_uv: float = 50.0
    low_hz: float = 5.0
    high_hz: float = 25.0
    filter_order: int = 4
    min_peak_distance_s: float = 0.080
    # Analysis interval: one hour from the first automatically staged N2/N3
    # epoch. Fixed by the clock, never chosen by where the spikes are.
    interval_seconds: float = 3600.0
    # Where that first epoch is searched. In day-long recordings automatic
    # staging can put "N3" into the afternoon, hours before the night.
    interval_rule: str = "first_n2n3_in_sleep_window"
    staging_version: str = "yasa_unscaled_v1"
    # v2: also excludes epochs in which the electrode is implausible against its
    # neighbours (see electrode_plausibility).
    mask_version: str = "technical_validity_v2"

    def key(self) -> str:
        return (f"{self.detector_version}|{self.channel}|{self.threshold_uv:g}|"
                f"{self.low_hz:g}-{self.high_hz:g}|{self.filter_order}|"
                f"{self.min_peak_distance_s:g}|{self.interval_seconds:g}|"
                f"{self.interval_rule}|"
                f"{self.staging_version}|{self.mask_version}")


PROTOCOL_V2 = DetectionProtocol()

# A µV signal whose 99th percentile is below this cannot be in µV — most likely
# it is in volts. A fixed-amplitude threshold is meaningless on the wrong scale,
# so the measurement refuses instead of silently reporting zero events.
_MIN_PLAUSIBLE_P99_UV = 1.0
_MAX_PLAUSIBLE_P99_UV = 10_000.0


@dataclass
class CandidateEvent:
    sample_index: int          # absolute, from recording start
    channel: str
    peak_abs_uv: float
    detector_version: str

    def to_dict(self) -> dict:
        return {"sample_index": int(self.sample_index), "channel": self.channel,
                "peak_abs_uv": round(float(self.peak_abs_uv), 2),
                "detector_version": self.detector_version}


def _min_detectable_samples(sfreq: float) -> int:
    """Blocks up to this length cannot be filtered, so nothing is measured."""
    return 3 * int(math.ceil(sfreq))


def detect_candidates(
    signal_uv: np.ndarray,
    sfreq: float,
    first_sample: int,
    protocol: DetectionProtocol = PROTOCOL_V2,
    channel: str | None = None,
) -> list[CandidateEvent]:
    """Detect candidate discharges in one contiguous, calibrated µV segment.

    ``first_sample`` is the segment's absolute position in the recording, so the
    returned sample indices are absolute — the same convention the rest of the
    codebase uses for event times (see runner.py's event-time contract).

    No MAD, RMS, percentile or z-score enters this function. That is the point:
    every amplitude-relative threshold rises with the discharge density and
    therefore cannot measure it.
    """
    x = np.asarray(signal_uv, dtype=np.float64)
    if x.size == 0 or not np.all(np.isfinite(x)):
        return []
    nyq = sfreq / 2.0
    if not (sfreq > 0 and nyq > protocol.high_hz):
        return []
    sos = butter(protocol.filter_order,
                 [protocol.low_hz, protocol.high_hz],
                 btype="band", fs=sfreq, output="sos")
    padlen = int(math.ceil(sfreq))
    if x.size <= _min_detectable_samples(sfreq):
        # sosfiltfilt needs room for its edge padding; too short to filter.
        return []
    filtered = sosfiltfilt(sos, x, padlen=padlen)
    distance = max(1, int(math.ceil(protocol.min_peak_distance_s * sfreq)))
    peaks, props = find_peaks(np.abs(filtered),
                              height=protocol.threshold_uv,
                              distance=distance)
    name = channel or protocol.channel
    return [
        CandidateEvent(sample_index=int(first_sample + p), channel=name,
                       peak_abs_uv=float(props["peak_heights"][i]),
                       detector_version=protocol.detector_version)
        for i, p in enumerate(peaks)
    ]


# ─── Second-level validity and staging ───────────────────────────────────────


@dataclass
class SecondBin:
    second_index: int                # absolute second from recording start
    stage: str                       # 'W','N1','N2','N3','REM','UNK'
    valid: bool
    exclusion_reasons: list[str] = field(default_factory=list)
    candidate_sample_indices: list[int] = field(default_factory=list)


def _flat_run_mask(x: np.ndarray, sfreq: float) -> np.ndarray:
    """True where a sample sits inside a ≥1 s exactly-constant run (signal loss).

    Only *exactly* constant stretches count. Anything selected by amplitude,
    variance or kurtosis would re-introduce the density dependence into the
    denominator — a busy second must never be excluded for being busy.
    """
    n = x.size
    out = np.zeros(n, dtype=bool)
    if n == 0:
        return out
    changed = np.empty(n, dtype=bool)
    changed[0] = True
    changed[1:] = x[1:] != x[:-1]
    starts = np.flatnonzero(changed)
    ends = np.append(starts[1:], n)
    min_len = int(math.ceil(sfreq))
    for k in np.flatnonzero(ends - starts >= min_len):
        out[starts[k]:ends[k]] = True
    return out


def build_second_bins(
    signal_uv: np.ndarray,
    sfreq: float,
    epoch_labels: list[str] | None,
    epoch_seconds: float,
    interval_start_s: float,
    interval_end_s: float,
    protocol: DetectionProtocol = PROTOCOL_V2,
    bad_epochs: frozenset[int] = frozenset(),
) -> tuple[list[SecondBin], list[CandidateEvent]]:
    """Split the analysis interval into one-second bins and detect within it.

    ``epoch_labels=None`` builds the table without sleep stages (nothing is
    excluded for its stage). ``bad_epochs`` are epochs in which the electrode is
    implausible against its neighbours.

    A second is technically valid when it lies inside the interval, is fully
    present, carries only finite samples, overlaps no ≥1 s signal-loss run, and
    is not a filter edge. Detection runs per contiguous valid block so a gap
    never shifts anything after it.
    """
    x = np.asarray(signal_uv, dtype=np.float64)
    n = x.size
    sps = sfreq
    first_sec = int(math.floor(interval_start_s))
    last_sec = int(math.ceil(interval_end_s))

    finite = np.isfinite(x)
    flat = _flat_run_mask(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), sfreq)

    bins: list[SecondBin] = []
    for sec in range(first_sec, last_sec):
        lo = int(round(sec * sps))
        hi = int(round((sec + 1) * sps))
        reasons: list[str] = []
        if lo < 0 or hi > n:
            reasons.append("outside_recording")
        else:
            if not finite[lo:hi].all():
                reasons.append("non_finite_samples")
            if flat[lo:hi].any():
                reasons.append("signal_loss_flatline")
        ep = int(sec // epoch_seconds)
        if ep in bad_epochs:
            reasons.append("electrode_implausible")
        if epoch_labels is None:
            stage = ""
        else:
            stage = epoch_labels[ep] if 0 <= ep < len(epoch_labels) else "UNK"
        if stage == "UNK":
            reasons.append("stage_unknown")
        bins.append(SecondBin(second_index=sec, stage=stage,
                              valid=not reasons, exclusion_reasons=reasons))

    # Contiguous blocks of seconds whose samples are usable — detect per block,
    # then drop that block's first and last second as filter edges.
    events: list[CandidateEvent] = []
    by_index = {b.second_index: b for b in bins}
    block: list[SecondBin] = []

    def _flush(blk: list[SecondBin]) -> None:
        if len(blk) < 3 or int(round((blk[-1].second_index + 1) * sps)) - int(
                round(blk[0].second_index * sps)) <= _min_detectable_samples(sfreq):
            for b in blk:
                b.valid = False
                b.exclusion_reasons.append("block_too_short_for_filter")
            return
        lo = int(round(blk[0].second_index * sps))
        hi = int(round((blk[-1].second_index + 1) * sps))
        seg = x[lo:hi]
        events.extend(detect_candidates(seg, sfreq, first_sample=lo,
                                        protocol=protocol))
        for edge in (blk[0], blk[-1]):
            edge.valid = False
            edge.exclusion_reasons.append("filter_edge")

    for b in bins:
        # Only the stage may be unknown inside a detection block.
        sample_ok = not set(b.exclusion_reasons) - {"stage_unknown"}
        if sample_ok:
            block.append(b)
        else:
            _flush(block)
            block = []
    _flush(block)

    for ev in events:
        sec = int(ev.sample_index // sps)
        b = by_index.get(sec)
        if b is not None:
            b.candidate_sample_indices.append(int(ev.sample_index))
    return bins, events


# ─── Aggregation ─────────────────────────────────────────────────────────────

NREM_STAGES = ("N1", "N2", "N3")


def aggregate_stage(bins: Iterable[SecondBin], stages: tuple[str, ...]) -> dict:
    """Candidate SWI and candidate rate for one stage set.

    SWI  = 100 × (valid seconds holding ≥1 candidate) / (valid seconds)
    rate = 60 × (candidates in valid seconds) / (valid seconds)

    With no valid seconds both are ``None``. A missing denominator is "not
    evaluable", never a clean 0 % — that substitution is what let v1 report a
    child in status epilepticus as unremarkable.
    """
    valid = [b for b in bins if b.valid and b.stage in stages]
    excluded = [b for b in bins if (not b.valid) and b.stage in stages]
    n_valid = len(valid)
    positive = sum(1 for b in valid if b.candidate_sample_indices)
    n_cand = sum(len(b.candidate_sample_indices) for b in valid)
    if n_valid == 0:
        return {"positive_seconds": 0, "valid_seconds": 0,
                "excluded_seconds": len(excluded), "candidate_count": 0,
                "candidate_swi_pct": None, "candidate_rate_per_min": None,
                "status": "not_evaluable_no_valid_seconds"}
    return {
        "positive_seconds": positive,
        "valid_seconds": n_valid,
        "excluded_seconds": len(excluded),
        "candidate_count": n_cand,
        "candidate_swi_pct": round(100.0 * positive / n_valid, 3),
        "candidate_rate_per_min": round(60.0 * n_cand / n_valid, 3),
        "status": "measured",
    }


def find_interval_start_s(epoch_labels: list[str], epoch_seconds: float,
                          first_epoch: int = 0) -> float | None:
    """Start of the first automatically staged N2/N3 epoch, in seconds.

    ``first_epoch`` is the start of the sleep window: nothing before it counts.

    Chosen by the clock, never by spike burden — picking the busiest hour would
    make every recording its own worst case and destroy comparability.
    """
    for i, lbl in enumerate(epoch_labels):
        if i >= first_epoch and lbl in ("N2", "N3"):
            return float(i * epoch_seconds)
    return None


def scale_status(signal_uv: np.ndarray) -> tuple[bool, str]:
    """Is this plausibly a calibrated µV signal? A fixed threshold demands it."""
    finite = np.asarray(signal_uv, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return False, "no_finite_samples"
    p99 = float(np.percentile(np.abs(finite), 99))
    if p99 < _MIN_PLAUSIBLE_P99_UV:
        return False, f"signal_not_in_microvolts_p99={p99:.4g}"
    if p99 > _MAX_PLAUSIBLE_P99_UV:
        return False, f"implausible_amplitude_p99={p99:.4g}"
    return True, "ok"


def measurement_id(raw_sha256: str, protocol: DetectionProtocol,
                   interval_start_s: float | None) -> str:
    """Stable identity: same file + same protocol + same interval = same id.

    Deliberately excludes the save timestamp, so recomputing a night twice does
    not append a second entry.
    """
    payload = f"{raw_sha256}|{protocol.key()}|{interval_start_s}"
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def file_sha256(path, max_bytes: int | None = None) -> str:
    """Checksum identifying the raw recording. Streams — files can be several GB."""
    h = hashlib.sha256()
    read = 0
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            read += len(chunk)
            if max_bytes is not None and read >= max_bytes:
                break
    return h.hexdigest()


# ─── Electrode plausibility ──────────────────────────────────────────────────

# 10-20 neighbours (T7/T8/P7/P8 are looked up as T3/T4/T5/T6).
_NEIGHBOURS: dict[str, tuple[str, ...]] = {
    "FP1": ("FP2", "F3", "F7", "FZ"), "FP2": ("FP1", "F4", "F8", "FZ"),
    "F3": ("FP1", "F7", "FZ", "C3"), "F4": ("FP2", "F8", "FZ", "C4"),
    "F7": ("FP1", "F3", "T3"), "F8": ("FP2", "F4", "T4"),
    "FZ": ("F3", "F4", "FP1", "FP2", "C3", "C4", "CZ"),
    "C3": ("F3", "P3", "CZ", "T3", "FZ", "PZ"),
    "C4": ("F4", "P4", "CZ", "T4", "FZ", "PZ"),
    "CZ": ("C3", "C4", "F3", "F4", "P3", "P4", "FZ", "PZ"),
    "T3": ("F7", "C3", "T5"), "T4": ("F8", "C4", "T6"),
    "T5": ("T3", "P3", "O1"), "T6": ("T4", "P4", "O2"),
    "P3": ("C3", "O1", "PZ", "T5", "CZ"), "P4": ("C4", "O2", "PZ", "T6", "CZ"),
    "PZ": ("P3", "P4", "O1", "O2", "C3", "C4", "CZ"),
    "O1": ("P3", "T5", "O2", "PZ"), "O2": ("P4", "T6", "O1", "PZ"),
}
_MODERN = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}

# Limits for band amplitude: too loud against the median neighbour, or dead
# against the median of all EEG channels. Set on a small
# number of recordings: working electrodes stayed below ~3x, a detached one sat
# well above 5x. Against NEIGHBOURS, not all channels: a genuine focal
# discharge reaches adjacent electrodes, a loose contact does not. Technical
# limits, not clinical ones.
ELECTRODE_MAX_RATIO = 4.0
ELECTRODE_MIN_RATIO = 0.1
# Loudness alone proves nothing: a strong focal discharge is loud too. But its
# field reaches the neighbours, while a loose contact follows none of them. In
# the same recordings loose contacts correlated at 0.05-0.3 with their best
# neighbour, working ones typically at 0.4-0.9.
ELECTRODE_MIN_COHERENCE = 0.5
# One matching neighbour is not enough: two loose contacts can share an artefact.
_MIN_COHERENT_NEIGHBOURS = 2
_MIN_NEIGHBOURS = 3
# A channel may carry the measurement when at least this share of its epochs is
# plausible; the implausible rest is excluded second by second.
_MIN_PLAUSIBLE_FRACTION = 0.80
_CHANNEL_ORDER = ("Pz", "Cz", "P3", "P4", "C3", "C4", "Fz")


def electrode_plausibility(
    rec, protocol: DetectionProtocol = PROTOCOL_V2, epoch_seconds: float = 30.0,
    uncertain: dict[int, np.ndarray] | None = None,
) -> dict[int, np.ndarray]:
    """{file channel index: bool array over epochs, True = implausible}.

    ``uncertain`` (if given) collects epochs that are as loud as a broken contact
    but follow at least two neighbours: possibly a strong focal field, so kept,
    but only a look at the trace can settle it.

    A broken contact passes every "is it flat?" check while producing amplitudes
    no scalp field can, and can read as SWI ~100 % for that reason alone. Channels with fewer than three known neighbours are not judged.
    """
    names = [str(n).upper() for n in rec.channel_names]
    canon = {_MODERN.get(names[i], names[i]): i for i in rec.eeg_channel_indices}
    near = {i: [canon[n] for n in _NEIGHBOURS.get(c, ()) if n in canon]
            for c, i in canon.items()}
    near = {i: ns for i, ns in near.items() if len(ns) >= _MIN_NEIGHBOURS}
    n_ep = int(rec.n_epochs)
    out = {i: np.zeros(n_ep, dtype=bool) for i in near}
    if not near or n_ep == 0:
        return out
    n = int(epoch_seconds * rec.sfreq)
    window = np.hanning(n)
    freqs = np.fft.rfftfreq(n, 1.0 / rec.sfreq)
    band = (freqs >= protocol.low_hz) & (freqs <= protocol.high_hz)
    used = sorted(set(near) | {j for ns in near.values() for j in ns})
    row = {ch: k for k, ch in enumerate(used)}

    def too_high(amp, skip: set[int]) -> set[int]:
        found = set()
        for i, ns in near.items():
            ok = [amp[row[j]] for j in ns if j not in skip]
            if len(ok) >= 2 and amp[row[i]] > ELECTRODE_MAX_RATIO * np.median(ok):
                found.add(i)
        return found

    for ep in range(n_ep):
        d = rec.read_epoch(ep, epoch_seconds)
        if d is None or d.shape[1] != n:
            continue
        x = np.nan_to_num(np.asarray(d[used], dtype=np.float64),
                          nan=0.0, posinf=0.0, neginf=0.0)
        x = x - x.mean(axis=1, keepdims=True)
        spec = np.fft.rfft(x * window, axis=1)[:, band]
        amp = np.sqrt((np.abs(spec) ** 2).sum(axis=1))
        # Dead contacts first, then loud ones, then once more without either as a
        # reference: otherwise one bad electrode condemns its healthy neighbours.
        dead = {ch for ch in used
                if amp[row[ch]] < ELECTRODE_MIN_RATIO * np.median(amp)}
        loud = too_high(amp, dead)
        loud |= too_high(amp, dead | loud)
        related = set()
        for i in loud:
            refs = [row[j] for j in near[i] if j not in dead | loud and amp[row[j]] > 0]
            r = [abs(np.vdot(spec[k], spec[row[i]]).real) / (amp[k] * amp[row[i]])
                 for k in refs]
            if sum(c >= ELECTRODE_MIN_COHERENCE for c in r) >= _MIN_COHERENT_NEIGHBOURS:
                related.add(i)
                if uncertain is not None:
                    uncertain.setdefault(i, np.zeros(n_ep, dtype=bool))[ep] = True
        for i in (dead | (loud - related)) & set(near):
            out[i][ep] = True
    return out


# ─── One event register for every spike number ───────────────────────────────


@dataclass
class EventRegister:
    """Every candidate of one recording on one channel, with its denominator.

    The single source for candidate SWI, spike rates, time-of-night, bursts and
    the spread analysis: they can no longer disagree, and none of them can fall
    because the burden rose.
    """

    available: bool
    reason: str | None = None
    channel: str | None = None
    channel_index: int | None = None
    requested_channel: str = "Pz"
    sfreq: float = 0.0
    epoch_seconds: float = 30.0
    detector_version: str = PROTOCOL_V2.detector_version
    threshold_uv: float = PROTOCOL_V2.threshold_uv
    bins: list[SecondBin] = field(default_factory=list, repr=False)
    events: list[CandidateEvent] = field(default_factory=list, repr=False)
    signal: np.ndarray | None = field(default=None, repr=False)
    # File indices of electrodes that are implausible in >20 % of epochs.
    unusable_channels: list[int] = field(default_factory=list)
    unusable_channel_names: list[str] = field(default_factory=list)
    # {file index: bool per epoch} for contacts that are loose only at times.
    bad_epochs: dict[int, np.ndarray] = field(default_factory=dict, repr=False)

    # Epochs in which the measured electrode was as loud as a broken contact but
    # matched its neighbours.
    n_uncertain_epochs: int = 0

    @property
    def uncertain(self) -> bool:
        return self.n_uncertain_epochs > 0

    def usable_channels(self, rec, lo: int, hi: int, margin_s: float = 0.0) -> list[int]:
        """EEG channels with a plausible contact throughout samples [lo, hi).

        ``margin_s`` must be the filter margin the caller reads around it.
        """
        spe = int(self.epoch_seconds * self.sfreq)
        m = int(math.ceil(margin_s * self.sfreq))
        lo, hi = max(0, lo - m), hi + m
        a, b = lo // spe, max(lo, hi - 1) // spe + 1
        return [i for i in rec.eeg_channel_indices
                if i not in self.unusable_channels
                and not (i in self.bad_epochs and self.bad_epochs[i][a:b].any())]

    @property
    def substituted(self) -> bool:
        return bool(self.available and self.channel
                    and self.channel.upper() != self.requested_channel.upper())

    def require(self) -> "EventRegister":
        if not self.available:
            raise ValueError(f"spike detection not evaluable: {self.reason}")
        return self

    def window(self, start_s: float, end_s: float) -> list[SecondBin]:
        lo, hi = max(0, int(math.ceil(start_s))), int(math.floor(end_s))
        return self.bins[lo:hi]

    def staged(self, epoch_labels: list[str], start_s: float = 0.0,
               end_s: float | None = None) -> list[SecondBin]:
        """The same seconds with their sleep stage; unknown stage = excluded."""
        out = []
        for b in self.window(start_s, len(self.bins) if end_s is None else end_s):
            ep = int(b.second_index // self.epoch_seconds)
            stage = epoch_labels[ep] if ep < len(epoch_labels) else "UNK"
            unk = stage == "UNK"
            out.append(replace(
                b, stage=stage, valid=b.valid and not unk,
                exclusion_reasons=b.exclusion_reasons + (["stage_unknown"] if unk else [])))
        return out


def valid_events(bins: Iterable[SecondBin]) -> np.ndarray:
    """Absolute sample indices of the candidates in technically valid seconds."""
    return np.array([s for b in bins if b.valid for s in b.candidate_sample_indices],
                    dtype=np.int64)


def build_event_register(
    rec, channel: str | None = None, protocol: DetectionProtocol = PROTOCOL_V2,
    epoch_seconds: float = 30.0,
) -> EventRegister:
    """Detect once over the whole recording, on the first usable channel.

    The requested channel is used whenever its electrode is plausible. If it is
    absent or broken, the next one in a FIXED order is taken — never the busiest
    — and the substitution is recorded; the comparison gate then refuses to
    subtract it from a night measured on another channel.
    """
    requested = channel or protocol.channel
    reg = EventRegister(available=False, requested_channel=requested,
                        epoch_seconds=epoch_seconds,
                        detector_version=protocol.detector_version,
                        threshold_uv=protocol.threshold_uv)
    sf = float(getattr(rec, "sfreq", 0.0) or 0.0)
    reg.sfreq = sf
    if getattr(rec, "bipolar_montage_detected", False):
        reg.reason = "bipolar_montage_not_supported"
        return reg
    if sf <= 0 or sf / 2.0 <= protocol.high_hz:
        reg.reason = f"sfreq_too_low:{sf:g}"
        return reg

    loud_but_related: dict[int, np.ndarray] = {}
    bad = electrode_plausibility(rec, protocol, epoch_seconds, loud_but_related)
    reg.bad_epochs = bad
    reg.unusable_channels = sorted(
        i for i, m in bad.items() if m.size and m.mean() > 1.0 - _MIN_PLAUSIBLE_FRACTION)
    reg.unusable_channel_names = [str(rec.channel_names[i]) for i in reg.unusable_channels]

    order = [requested] + [c for c in _CHANNEL_ORDER if c.upper() != requested.upper()]
    present = [i for i in (rec.channel_index(c) for c in order) if i is not None]
    if not present:
        reg.reason = "no_midline_central_or_parietal_channel"
        return reg
    pick = next((i for i in present
                 if i not in reg.unusable_channels and rec.is_channel_live(i)), None)
    if pick is None:
        reg.reason = "no_usable_electrode"
        return reg

    n = int(round(float(rec.duration_s) * sf))
    sig = _read_channel_span(rec, pick, 0, n, epoch_seconds)
    if sig is None or sig.size == 0:
        reg.reason = "no_data"
        return reg
    ok, why = scale_status(sig)
    if not ok:
        reg.reason = why
        return reg
    reg.channel, reg.channel_index = str(rec.channel_names[pick]), pick
    reg.signal = sig
    # Any such epoch counts: some spike numbers cover the hour, others the whole
    # recording, and a share of 24 h would hide an hour that is entirely in doubt.
    if pick in loud_but_related:
        reg.n_uncertain_epochs = int(loud_but_related[pick].sum())
    reg.bins, reg.events = build_second_bins(
        sig, sf, None, epoch_seconds, 0.0, math.floor(sig.size / sf),
        replace(protocol, channel=reg.channel),
        bad_epochs=frozenset(np.flatnonzero(bad[pick]).tolist()) if pick in bad
        else frozenset())
    reg.available = True
    return reg


# ─── Comparison gate ─────────────────────────────────────────────────────────

MIN_VALID_SECONDS_FOR_COMPARISON = 300
MIN_COVERAGE_FRACTION = 0.80

_PROTOCOL_FIELDS = ("detector_version", "channel", "threshold_uv", "low_hz",
                    "high_hz", "filter_order", "min_peak_distance_s",
                    "interval_seconds", "interval_rule", "staging_version", "mask_version")


def recording_reasons(a: dict, b: dict) -> list[str]:
    """Why NO spike count of these two recordings may be subtracted."""
    reasons: list[str] = []
    for rec, tag in ((a, "a"), (b, "b")):
        if not isinstance(rec, dict) or rec.get("schema_version") != SCHEMA_VERSION:
            reasons.append(f"{tag}_not_measurement_v2")
        elif rec.get("available") is False:
            reasons.append(f"{tag}_not_evaluable")
    if reasons:
        return reasons
    pa, pb = a.get("protocol") or {}, b.get("protocol") or {}
    for f in _PROTOCOL_FIELDS:
        if pa.get(f) != pb.get(f):
            reasons.append(f"protocol_differs:{f}")
    for rec, tag in ((a, "a"), (b, "b")):
        # An unknown reference is not a matching reference: None == None proves
        # nothing about how the two nights were actually recorded.
        if not rec.get("reference"):
            reasons.append(f"{tag}_reference_unknown")
        if not rec.get("acquisition_prefilter"):
            reasons.append(f"{tag}_prefilter_unknown")
        if rec.get("sfreq") is None:
            reasons.append(f"{tag}_sfreq_unknown")
        if rec.get("electrode_uncertain"):
            reasons.append(f"{tag}_electrode_uncertain")
    for key, name in (("sfreq", "sfreq"), ("reference", "reference"),
                      ("acquisition_prefilter", "prefilter")):
        if a.get(key) and b.get(key) and a.get(key) != b.get(key):
            reasons.append(f"{name}_differs")
    return reasons


def comparison_reasons(a: dict, b: dict, stage_key: str = "N3") -> list[str]:
    """Why two measurements may NOT be subtracted. Empty list = comparable.

    These are technical release conventions, not a clinically established limit
    of relevant change. They exist so a method change, a truncated night or an
    unknown reference cannot masquerade as a treatment effect.
    """
    reasons = recording_reasons(a, b)
    if any(r.endswith(("_not_measurement_v2", "_not_evaluable")) for r in reasons):
        return reasons
    for rec, tag in ((a, "a"), (b, "b")):
        if not rec.get("window_complete"):
            reasons.append(f"{tag}_window_incomplete")
        m = (rec.get("metrics") or {}).get(stage_key) or {}
        valid = m.get("valid_seconds") or 0
        excl = m.get("excluded_seconds") or 0
        if valid < MIN_VALID_SECONDS_FOR_COMPARISON:
            reasons.append(f"{tag}_too_few_valid_seconds:{valid}")
        total = valid + excl
        if total > 0 and valid / total < MIN_COVERAGE_FRACTION:
            reasons.append(f"{tag}_coverage_below_{int(MIN_COVERAGE_FRACTION*100)}pct")
    return reasons


_REASON_TEXT = {
    "not_measurement_v2": "recording {t} was analysed with the old method — re-run it",
    "not_evaluable": "recording {t} could not be measured",
    "reference_unknown": "the recording reference of {t} is not stated in the file",
    "prefilter_unknown": "the acquisition filter of {t} is not stated in the file",
    "electrode_uncertain": "the electrode of {t} may have been loose — check the trace",
    "sfreq_unknown": "the sampling rate of {t} is unknown",
    "window_incomplete": "recording {t} has no complete first hour of sleep",
}


def explain_reasons(reasons: list[str]) -> str:
    """Plain-language version of the gate's reason codes."""
    out: list[str] = []
    for r in reasons:
        tag, _, rest = r.partition("_")
        if tag in ("a", "b") and rest in _REASON_TEXT:
            out.append(_REASON_TEXT[rest].format(t=tag.upper()))
        elif tag in ("a", "b") and rest.startswith("too_few_valid_seconds"):
            out.append(f"recording {tag.upper()} has under "
                       f"{MIN_VALID_SECONDS_FOR_COMPARISON} s in this stage")
        elif tag in ("a", "b") and rest.startswith("coverage_below"):
            out.append(f"too much of recording {tag.upper()} was unusable")
        elif r == "protocol_differs:channel":
            out.append("the two were measured on different electrodes")
        elif r == "observation_times_differ":
            out.append("the analysed durations differ")
        elif r.startswith("protocol_differs"):
            out.append("the measurement method differs")
        elif r.endswith("_differs"):
            out.append({"sfreq": "the sampling rates differ",
                        "reference": "the recording references differ",
                        "prefilter": "the acquisition filters differ"}[r[:-8]])
        else:
            out.append(r.replace("_", " "))
    return "; ".join(dict.fromkeys(out))


def numeric_change(a: dict, b: dict, stage_key: str = "N3",
                   metric: str = "candidate_swi_pct") -> dict:
    """Difference between two measurements — numeric only, never clinical.

    ``clinical_direction`` is always ``not_evaluable`` in this version. A
    candidate SWI is a screening count of amplitude peaks; calling a change
    "improvement" needs a calibrated threshold and an adjudicated reference set,
    neither of which exists yet.
    """
    reasons = comparison_reasons(a, b, stage_key)
    out = {"metric": metric, "stage": stage_key, "comparable": not reasons,
           "blocked_reasons": reasons, "before": None, "after": None,
           "absolute_change": None, "numeric_direction": "not_evaluable",
           "clinical_direction": "not_evaluable",
           "unit": "percentage_points" if metric.endswith("_pct") else "per_min"}
    if reasons:
        return out
    va = ((a.get("metrics") or {}).get(stage_key) or {}).get(metric)
    vb = ((b.get("metrics") or {}).get(stage_key) or {}).get(metric)
    out["before"], out["after"] = va, vb
    if va is None or vb is None:
        out["comparable"] = False
        out["blocked_reasons"] = ["metric_not_evaluable"]
        return out
    d = round(float(vb) - float(va), 3)
    out["absolute_change"] = d
    out["numeric_direction"] = ("equal" if d == 0 else
                                ("increased" if d > 0 else "decreased"))
    return out


# ─── Top-level measurement ───────────────────────────────────────────────────


def measure(
    rec,
    sleep_stages,
    protocol: DetectionProtocol = PROTOCOL_V2,
    raw_sha256: str = "",
    software_version: str = "",
    register: EventRegister | None = None,
    sleep_start_epoch: int = 0,
) -> dict:
    """Run the v2 measurement over one recording; return the measurement record.

    Order matters and is fixed: staging → interval → validity mask → a single
    detection pass → aggregation. Every number below is derived from one event
    register, so the SWI and the rate can never disagree.
    """
    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "protocol": asdict(protocol),
        "raw_sha256": raw_sha256,
        "software_version": software_version,
        "review_status": "unreviewed",
        "artifact_review": "not_performed",
        "clinical_interpretation_allowed": False,
        "available": False,
        "reason": None,
        "metrics": {},
    }

    labels = list(getattr(sleep_stages, "epoch_labels", []) or [])
    epoch_seconds = float(getattr(sleep_stages, "epoch_seconds", 30.0) or 30.0)
    method = getattr(sleep_stages, "method", "")
    record["staging_method"] = method
    record["staging_version"] = protocol.staging_version
    record["staging_channel"] = getattr(sleep_stages, "channel_used", None)
    record["epoch_seconds"] = epoch_seconds
    record["epoch_labels"] = labels

    # The delta/alpha fallback labels every NREM epoch N2, so it cannot supply
    # an N3 endpoint. It stays available as technical information only.
    if method == "fallback_delta_alpha":
        record["reason"] = "staging_fallback_no_v2_metrics"
        return record

    reg = register if register is not None else build_event_register(
        rec, protocol.channel, protocol, epoch_seconds)
    record["unusable_electrodes"] = list(reg.unusable_channel_names)
    if not reg.available:
        record["reason"] = reg.reason
        return record
    # The protocol names the channel that was really measured, so the comparison
    # gate sees a substitution.
    protocol = replace(protocol, channel=reg.channel)
    record["protocol"] = asdict(protocol)
    record["channel_substituted_for"] = (reg.requested_channel if reg.substituted
                                         else None)
    record["electrode_uncertain"] = reg.uncertain
    ch_idx = reg.channel_index

    t0 = find_interval_start_s(labels, epoch_seconds, sleep_start_epoch)
    if t0 is None:
        record["reason"] = "no_n2_or_n3_epoch_found"
        return record
    t1 = t0 + protocol.interval_seconds
    actual_end = min(t1, float(len(reg.bins)))
    record["requested_interval_s"] = [t0, t1]
    record["actual_interval_s"] = [t0, actual_end]
    record["window_complete"] = bool(actual_end >= t1 - 1e-6)
    record["sfreq"] = reg.sfreq
    record["signal_unit"] = "uV"
    record["original_channel"] = reg.channel
    refs = getattr(rec, "channel_references", None) or []
    filters = getattr(rec, "channel_prefilters", None) or []
    record["reference"] = refs[ch_idx] if ch_idx < len(refs) else None
    record["acquisition_prefilter"] = filters[ch_idx] if ch_idx < len(filters) else None
    # File name only — the directory (e.g. the upload temp dir) is not provenance.
    record["source_filename"] = Path(str(getattr(rec, "path", "") or "")).name
    record["recording_start"] = getattr(rec, "start_datetime", None)

    bins = reg.staged(labels, t0, actual_end)
    lo, hi = int(t0 * reg.sfreq), int(actual_end * reg.sfreq)

    record["available"] = True
    record["events"] = [e.to_dict() for e in reg.events if lo <= e.sample_index < hi]
    record["second_bins"] = [
        {"second_index": b.second_index, "stage": b.stage, "valid": b.valid,
         "exclusion_reasons": b.exclusion_reasons,
         "n_candidates": len(b.candidate_sample_indices)}
        for b in bins
    ]
    record["metrics"] = {
        "N3": aggregate_stage(bins, ("N3",)),
        "N2": aggregate_stage(bins, ("N2",)),
        "NREM": aggregate_stage(bins, NREM_STAGES),
        "REM": aggregate_stage(bins, ("REM",)),
        "W": aggregate_stage(bins, ("W",)),
    }
    record["measurement_id"] = measurement_id(raw_sha256, protocol, t0)
    # Screening only: an amplitude peak is not a confirmed discharge, and
    # automatic staging is not scored sleep.
    record["clinical_swi_pct"] = None
    record["reviewed_seconds"] = 0
    return record


def _read_channel_span(rec, ch_idx: int, lo: int, hi: int,
                       epoch_seconds: float) -> np.ndarray | None:
    """Read absolute sample range [lo, hi) of one channel, lazily if needed."""
    full = getattr(rec, "_full_data", None)
    if full is not None:
        return np.asarray(full[ch_idx, lo:hi], dtype=np.float64)
    sf = float(rec.sfreq)
    spe = int(epoch_seconds * sf)
    first_ep, last_ep = lo // spe, (hi - 1) // spe
    chunks: list[np.ndarray] = []
    for ep in range(first_ep, last_ep + 1):
        d = rec.read_epoch(ep, epoch_seconds)
        if d is None:
            chunks.append(np.full(spe, np.nan))
            continue
        chunks.append(np.asarray(d[ch_idx], dtype=np.float64))
    if not chunks:
        return None
    joined = np.concatenate(chunks)
    off = lo - first_ep * spe
    return joined[off:off + (hi - lo)]


def read_span(rec, ch_indices: list[int], lo: int, hi: int, margin_s: float = 0.0,
              epoch_seconds: float = 30.0) -> tuple[np.ndarray | None, int]:
    """Samples [lo, hi) of several channels plus a filter margin on both sides.

    Returns (array, offset of ``lo`` inside it), or (None, 0) when any part of
    the span could not be read or is non-finite.
    """
    m = int(math.ceil(margin_s * rec.sfreq))
    total = int(round(float(rec.duration_s) * rec.sfreq))
    a, b = max(0, lo - m), min(total, hi + m)
    if lo < 0 or hi > total:
        return None, 0
    if rec._full_data is not None:
        x = np.asarray(rec._full_data[ch_indices, a:b], dtype=np.float64)
    else:
        spe = int(epoch_seconds * rec.sfreq)
        first = a // spe
        parts = [rec.read_epoch(ep, epoch_seconds) for ep in range(first, (b - 1) // spe + 1)]
        if any(p is None for p in parts):
            return None, 0
        x = np.concatenate([p[ch_indices] for p in parts], axis=1).astype(np.float64)
        x = x[:, a - first * spe:b - first * spe]
    if x.shape[1] < hi - a or not np.isfinite(x).all():
        return None, 0
    return x, lo - a


def summarize_measurement(record: dict) -> dict:
    """Compact, JSON-safe view for the UI and reports.

    Carries numerator and denominator, never a bare percentage — a reader has to
    be able to see that "0 %" and "not evaluable" are different answers.
    """
    if not record.get("available"):
        return {"available": False, "reason": record.get("reason"),
                "unusable_electrodes": record.get("unusable_electrodes") or [],
                "schema_version": record.get("schema_version"),
                "clinical_interpretation_allowed": False}
    out = {
        "available": True,
        "schema_version": record.get("schema_version"),
        "measurement_id": record.get("measurement_id"),
        "protocol": record.get("protocol"),
        "channel": (record.get("protocol") or {}).get("channel"),
        "requested_interval_s": record.get("requested_interval_s"),
        "actual_interval_s": record.get("actual_interval_s"),
        "window_complete": record.get("window_complete"),
        "staging_method": record.get("staging_method"),
        "sfreq": record.get("sfreq"),
        "reference": record.get("reference"),
        "acquisition_prefilter": record.get("acquisition_prefilter"),
        "channel_substituted_for": record.get("channel_substituted_for"),
        "electrode_uncertain": bool(record.get("electrode_uncertain")),
        "unusable_electrodes": record.get("unusable_electrodes") or [],
        "metrics": record.get("metrics"),
        "n_events": len(record.get("events") or []),
        "review_status": record.get("review_status"),
        "artifact_review": record.get("artifact_review"),
        "clinical_interpretation_allowed": False,
        "label": "Automatic candidate SWI (screening, not clinically validated)",
    }
    reasons: dict[str, int] = {}
    for b in record.get("second_bins") or []:
        for r in b.get("exclusion_reasons") or []:
            reasons[r] = reasons.get(r, 0) + 1
    out["excluded_seconds_by_reason"] = reasons
    return out
