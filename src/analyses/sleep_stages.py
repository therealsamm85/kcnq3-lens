"""Sleep stage classification using YASA.

Returns per-30s-epoch labels (W / N1 / N2 / N3 / REM) for the entire
recording. This unlocks per-stage analyses (per-stage SWI, per-stage
spindle density, sleep architecture metrics).

CAVEAT: YASA's SleepStaging model is trained on ADULT polysomnography
recordings. Applied to pediatric overnight EEG without standard PSG
channels (EOG, EMG), it provides a heuristic estimate — not a clinical
sleep stage classification. The output is flagged as `confidence='heuristic'`
for this reason.

In young children, normal NREM stage durations differ from adult
norms (more N3, less N2). Use the per-stage outputs as approximations
suitable for SWI calculation, not as a substitute for human-scored
polysomnography.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..readers.base import EEGRecording

# Shortest readable run YASA is allowed to stage (5 min at 30 s epochs). A
# shorter island gives the model no sleep context, so it stays UNK rather than
# contributing an invented stage to the SWI denominator.
MIN_STAGING_BLOCK_EPOCHS = 10


@dataclass
class SleepStageResult:
    epoch_labels: list[str]              # per-30s-epoch: 'W' | 'N1' | 'N2' | 'N3' | 'REM'
    epoch_seconds: float
    confidence: str                      # 'heuristic' | 'fallback' | 'not_possible'
    stage_minutes: dict[str, float]      # minutes per stage
    sleep_efficiency_pct: float          # % of total recording in any sleep stage
    n_nrem_cycles_estimated: int         # heuristic count
    channel_used: str
    method: str                          # 'yasa' | 'fallback_delta_alpha' | STAGING_NOT_POSSIBLE


STAGING_NOT_POSSIBLE = "not_possible_no_live_central_channel"


def _is_live(rec: EEGRecording, idx: int) -> bool:
    """Liveness check; minimal rec-like doubles without it count as live."""
    fn = getattr(rec, "is_channel_live", None)
    return True if fn is None else bool(fn(idx))


def _yasa_available() -> bool:
    try:
        import yasa  # noqa: F401
        return True
    except ImportError:
        return False


def _fallback_staging(
    rec: EEGRecording,
    epoch_seconds: float,
    target_amplitude_uv: float,
) -> tuple[list[str], str, str]:
    """Heuristic 3-state staging (W/NREM/REM) using delta/alpha ratio.

    Used when YASA is unavailable. Coarse: no N1/N2/N3 distinction —
    all NREM-like epochs are labeled 'N2' as a midline guess so SWI
    calculations still work in a degraded mode.
    """
    from scipy.signal import butter, sosfiltfilt

    central_names = ("Cz", "C3", "C4", "Fz", "Pz")
    indices = []
    for name in central_names:
        i = rec.channel_index(name)
        if i is not None and _is_live(rec, i):
            indices.append(i)
    if not indices:
        n = rec.n_epochs
        return ["UNK"] * n, "not_possible", STAGING_NOT_POSSIBLE
    channel_used = central_names[0]

    sos_d = butter(4, [0.5, 4.0], btype="band", fs=rec.sfreq, output="sos")
    sos_a = butter(4, [8.0, 13.0], btype="band", fs=rec.sfreq, output="sos")

    labels: list[str] = []
    for _, d in rec.iter_epochs(epoch_seconds=epoch_seconds):
        chans = d[indices].mean(axis=0)
        df = sosfiltfilt(sos_d, chans)
        af = sosfiltfilt(sos_a, chans)
        delta_rms = float(np.sqrt(np.mean(df ** 2)))
        alpha_rms = float(np.sqrt(np.mean(af ** 2)))
        ratio = delta_rms / max(alpha_rms, 1e-3)
        if ratio > 3.0:
            labels.append("N2")  # midline NREM guess
        elif ratio > 1.5:
            labels.append("N1")
        else:
            labels.append("W")
    return labels, "fallback", "fallback_delta_alpha"


def compute_sleep_stages(
    rec: EEGRecording,
    epoch_seconds: float = 30.0,
    target_amplitude_uv: float = 20.0,
    method: str = "auto",
    age_years: float | None = None,
    male: bool | None = None,
) -> SleepStageResult:
    """Classify each 30s epoch as W/N1/N2/N3/REM.

    Parameters
    ----------
    rec : EEGRecording
    epoch_seconds : float
    target_amplitude_uv : float
        Signal scaling target for YASA (its model assumes µV-range input).
    method : str
        'auto' (YASA if installed, else fallback), 'yasa', or 'fallback'.
    age_years, male : optional patient metadata
        Required by YASA's predict() method. Without them YASA raises
        TypeError; the wrapper falls back gracefully.
    """
    if method == "auto":
        method = "yasa" if _yasa_available() else "fallback"

    # Resolve a usable (present AND live) central channel. A flat, unplugged
    # electrode would otherwise stage the whole night.
    ch_name = None
    ch_idx = None
    for candidate in ("C4", "C3", "Cz", "Fz"):
        i = rec.channel_index(candidate)
        if i is not None and _is_live(rec, i):
            ch_idx, ch_name = i, candidate
            break
    if ch_idx is None:
        # No usable central channel: staging is not possible. Every epoch is
        # UNK — labelling the night all-wake read as "no sleep activation".
        labels = ["UNK"] * rec.n_epochs
        return _build_result(labels, epoch_seconds, "not_possible", "?",
                             STAGING_NOT_POSSIBLE)

    if method == "yasa" and _yasa_available():
        try:
            labels = _stage_with_yasa(
                rec, ch_idx, epoch_seconds, target_amplitude_uv,
                age_years=age_years, male=male,
            )
            return _build_result(labels, epoch_seconds, "heuristic", ch_name, "yasa")
        except Exception:
            # If YASA fails for any reason (model load, data issues), fall back
            pass

    labels, conf, m = _fallback_staging(rec, epoch_seconds, target_amplitude_uv)
    return _build_result(labels, epoch_seconds, conf, ch_name, m)


def _stage_with_yasa(
    rec: EEGRecording,
    ch_idx: int,
    epoch_seconds: float,
    target_amplitude_uv: float = 0.0,   # v2: unused, kept for call compatibility
    age_years: float | None = None,
    male: bool | None = None,
) -> list[str]:
    """Run YASA.SleepStaging on a central channel.

    Builds an MNE Raw object from the EEG channel only (no EOG/EMG), scaled
    to µV. YASA accepts this minimal configuration with reduced confidence.
    Newer YASA versions return a Hypnogram object; we extract the per-epoch
    label series from .hypno.
    """
    import mne
    import yasa
    mne.set_log_level("ERROR")

    # Build the trace per contiguous run of readable epochs. v2 (ASTRA plan,
    # step 3): iter_epochs SKIPS epochs it cannot read, so concatenating
    # everything and then labelling positionally shifted every later epoch's
    # stage earlier by the size of the gap — and the SWI reads those labels.
    # Blocks shorter than MIN_STAGING_BLOCK_EPOCHS stay UNK: YASA needs context.
    runs: list[tuple[int, list]] = []
    prev_ep = None
    for ep, d in rec.iter_epochs(epoch_seconds=epoch_seconds):
        if prev_ep is None or ep != prev_ep + 1:
            runs.append((ep, []))
        runs[-1][1].append(d[ch_idx])
        prev_ep = ep
    if not runs:
        raise ValueError("no readable epochs for staging")

    n_epochs = max(int(getattr(rec, "n_epochs", 0) or 0),
                   max(start + len(segs) for start, segs in runs))
    labels_out = ["UNK"] * n_epochs
    for start_ep, segs in runs:
        if len(segs) < MIN_STAGING_BLOCK_EPOCHS:
            continue
        block = _stage_block(np.concatenate(segs).astype(np.float64), rec.sfreq,
                             age_years=age_years, male=male)
        for i, lab in enumerate(block):
            if start_ep + i < n_epochs:
                labels_out[start_ep + i] = lab
    return labels_out


def _stage_block(
    x_uv: np.ndarray,
    sfreq: float,
    age_years: float | None = None,
    male: bool | None = None,
) -> list[str]:
    """Stage one contiguous block of µV samples. Returns per-epoch labels."""
    import mne
    import yasa
    mne.set_log_level("ERROR")
    # v2 (ASTRA plan, step 3): do NOT normalise before staging. YASA's model
    # uses absolute amplitude features and expects untransformed input, and the
    # scale factor previously applied here came from the whole recording's SD —
    # which itself rises with spike-wave burden. Normalising therefore fed the
    # child's disease state into the staging that forms the SWI denominator.
    # Convert µV → V for MNE (MNE expects volts internally)
    x_v = x_uv * 1e-6

    info = mne.create_info(ch_names=["EEG"], sfreq=sfreq, ch_types=["eeg"])
    raw = mne.io.RawArray(x_v[np.newaxis, :], info, verbose=False)

    # v2: do not invent demographics. A guessed age/sex is an unrecorded input
    # that silently changes the staging, and therefore the SWI denominator.
    meta = None
    if age_years is not None and male is not None:
        meta = dict(age=int(age_years), male=bool(male))
    sls = yasa.SleepStaging(
        raw, eeg_name="EEG", eog_name=None, emg_name=None, metadata=meta,
    )
    result = sls.predict()

    # Newer YASA returns a Hypnogram object with a pandas Series at .hypno
    # whose values are 'WAKE' / 'N1' / 'N2' / 'N3' / 'REM' / 'ART' / 'UNS'.
    # Older YASA returned a numpy array of strings directly.
    if hasattr(result, "hypno"):
        raw_labels = list(result.hypno)
    else:
        raw_labels = list(result)

    # Normalize to our 'W' / 'N1' / 'N2' / 'N3' / 'REM' vocabulary
    mapping = {
        "WAKE": "W", "W": "W",
        "N1": "N1", "N2": "N2", "N3": "N3",
        "REM": "REM", "R": "REM",
        # v2: artifact/unscored/unknown become UNK, never W. Calling them wake
        # silently moved unusable time into a real stage denominator.
        "ART": "UNK",
        "UNS": "UNK",
    }
    return [mapping.get(str(lab), "UNK") for lab in raw_labels]


def _build_result(
    labels: list[str],
    epoch_seconds: float,
    confidence: str,
    channel: str,
    method: str,
) -> SleepStageResult:
    minutes_per_label = epoch_seconds / 60.0
    stage_minutes = {
        "W": labels.count("W") * minutes_per_label,
        "N1": labels.count("N1") * minutes_per_label,
        "N2": labels.count("N2") * minutes_per_label,
        "N3": labels.count("N3") * minutes_per_label,
        "REM": labels.count("REM") * minutes_per_label,
        # v2: time that could not be staged is its own category, so it can
        # never be absorbed into a stage denominator.
        "UNK": labels.count("UNK") * minutes_per_label,
    }
    total_min = sum(stage_minutes.values())
    sleep_min = sum(v for k, v in stage_minutes.items() if k not in ("W", "UNK"))
    sleep_eff = 100 * sleep_min / max(total_min, 1)

    # Heuristic NREM cycle count: count NREM → REM transitions
    n_cycles = 0
    in_nrem = False
    for lab in labels:
        if lab in ("N1", "N2", "N3"):
            in_nrem = True
        elif lab == "REM" and in_nrem:
            n_cycles += 1
            in_nrem = False

    return SleepStageResult(
        epoch_labels=labels,
        epoch_seconds=epoch_seconds,
        confidence=confidence,
        stage_minutes=stage_minutes,
        sleep_efficiency_pct=float(sleep_eff),
        n_nrem_cycles_estimated=n_cycles,
        channel_used=channel,
        method=method,
    )


def relabel_acclimatization_as_wake(
    epoch_labels: list[str],
    acclim_end_epochs: int,
) -> list[str]:
    """Relabel the first acclim_end_epochs epochs as 'W'.

    Used to correct YASA's tendency to misclassify quiet wake at recording
    start as N3 in pediatric all-day recordings. This is a post-processing
    correction — apply only when acclimatization is suspected by
    detect_sleep_window() and you want to re-run stage-dependent analyses.

    Parameters
    ----------
    epoch_labels : list[str]
        Original per-epoch labels from compute_sleep_stages().
    acclim_end_epochs : int
        Number of epochs at the start to force to 'W'. Typically
        int(acclimatization_end_hours * 3600 / 30).

    Returns
    -------
    list[str]
        New labels with first acclim_end_epochs set to 'W'.
    """
    if acclim_end_epochs <= 0:
        return list(epoch_labels)
    result = list(epoch_labels)
    end = min(acclim_end_epochs, len(result))
    for i in range(end):
        result[i] = "W"
    return result


def summarize_sleep_stages(result: SleepStageResult) -> dict:
    return {
        "method": result.method,
        "confidence": result.confidence,
        "channel_used": result.channel_used,
        "stage_minutes": {k: round(v, 1) for k, v in result.stage_minutes.items()},
        "sleep_efficiency_pct": round(result.sleep_efficiency_pct, 1),
        "n_nrem_cycles_estimated": result.n_nrem_cycles_estimated,
        "n_epochs": len(result.epoch_labels),
    }
