"""EDF / EDF+ reader using MNE-Python.

Covers EDF, EDF+, BDF, BrainVision (.vhdr), and most other formats MNE supports.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import EEGRecording

_STANDARD_EEG_NAMES = {
    "Fp1", "Fp2", "F3", "F4", "Fz", "F7", "F8",
    "C3", "C4", "Cz",
    "P3", "P4", "Pz",
    "T3", "T4", "T5", "T6",
    "O1", "O2",
    # 10-20 system alternates
    "T7", "T8", "P7", "P8",
}

# Uppercased lookup of all 10-20 electrode names. Used by the bipolar-montage
# detector so it matches regardless of how the file capitalises labels
# (CHB-MIT uses "FP1", "FZ", "CZ"; standard MNE uses "Fp1", "Fz", "Cz").
_STANDARD_EEG_NAMES_UPPER = {n.upper() for n in _STANDARD_EEG_NAMES}


def _detect_bipolar_montage(
    original_names: list[str],
) -> tuple[bool, list[str]]:
    """Return (is_bipolar, examples) when channel names look like bipolar pairs.

    A bipolar channel name is two 10-20 electrode labels joined by a dash,
    e.g. 'FP1-F7', 'F7-T7', 'CZ-PZ'. We require both halves to be in the
    10-20 electrode set so we don't false-positive on names like 'Fp1-A1'
    (Fp1 referenced to ear A1 — that is monopolar with explicit reference)
    or 'EEG Fp1-REF' (monopolar with named reference).
    """
    examples: list[str] = []
    for raw in original_names:
        cleaned = raw.replace("EEG ", "").strip()
        if "-" not in cleaned:
            continue
        parts = cleaned.split("-")
        if len(parts) < 2:
            continue
        left = parts[0].strip().upper()
        right = parts[1].strip().upper()
        if left in _STANDARD_EEG_NAMES_UPPER and right in _STANDARD_EEG_NAMES_UPPER:
            examples.append(raw)
            if len(examples) >= 3:
                break
    return (len(examples) > 0, examples)


def is_edf_compatible(path: Path) -> bool:
    """Detect EDF / EDF+ / BDF / BrainVision by extension and header."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in (".edf", ".bdf", ".vhdr", ".set"):
        return True
    # EDF files start with "0       " (8 bytes, version number)
    try:
        with open(path, "rb") as fh:
            head = fh.read(8)
        return head.startswith(b"0       ") or head.startswith(b"\xff")  # BDF
    except OSError:
        return False


def _edf_prefilters(path: Path) -> dict[str, str]:
    """{signal label: prefilter text} from an EDF/BDF header; {} if unreadable."""
    try:
        with open(path, "rb") as fh:
            ns = int(fh.read(256)[252:256])
            head = fh.read(ns * 256)
        labels = [head[i * 16:(i + 1) * 16].decode("latin-1").strip() for i in range(ns)]
        # label 16, transducer 80, dimension 8, phys min/max + dig min/max 4 × 8
        off = ns * (16 + 80 + 8 + 4 * 8)
        texts = [head[off + i * 80:off + (i + 1) * 80].decode("latin-1").strip()
                 for i in range(ns)]
        return {lab: t for lab, t in zip(labels, texts) if t}
    except (OSError, ValueError):
        return {}


def _stated_reference(label: str) -> str | None:
    """'EEG Fp1-A1' → 'A1'. A missing or generic '-REF' suffix states nothing."""
    _, dash, ref = label.replace("EEG ", "").partition("-")
    ref = ref.strip().upper()
    return ref if dash and ref and ref not in ("REF", "RE", "R") else None


def read_edf(path: Path) -> EEGRecording:
    """Read EDF / EDF+ / BDF using MNE-Python and return an EEGRecording."""
    import mne

    path = Path(path)
    mne.set_log_level("WARNING")

    ext = path.suffix.lower()
    if ext == ".bdf":
        raw = mne.io.read_raw_bdf(str(path), preload=True)
    elif ext == ".vhdr":
        raw = mne.io.read_raw_brainvision(str(path), preload=True)
    elif ext == ".set":
        raw = mne.io.read_raw_eeglab(str(path), preload=True)
    else:
        raw = mne.io.read_raw_edf(str(path), preload=True)

    sfreq = float(raw.info["sfreq"])
    channel_names = list(raw.ch_names)
    n_channels = len(channel_names)
    # n/sfreq, not the time of the last sample: that is one sample short and made
    # a recording of whole epochs lose its last one.
    duration_s = float(raw.n_times / sfreq)
    prefilters = _edf_prefilters(path) if ext in (".edf", ".bdf") else {}

    # v0.18.1: detect bipolar montage BEFORE normalising. Once we split on
    # the dash we lose the second electrode and can no longer tell whether
    # 'FP1' came from 'FP1-F7' (bipolar) or 'EEG FP1-A1' (monopolar w/ ref).
    bipolar_detected, bipolar_examples = _detect_bipolar_montage(channel_names)

    # Normalize channel names: strip prefixes/suffixes like "EEG Fp1-A1"
    normalized = []
    for n in channel_names:
        # Common patterns: "EEG Fp1", "EEG Fp1-A1", "Fp1-Ref", "Fp1"
        cleaned = n.replace("EEG ", "").split("-")[0].strip()
        normalized.append(cleaned)

    # v0.18.5: case-insensitive EEG-channel detection. Many systems (and
    # CHB-MIT, and various European EEG exports) label channels in upper case
    # ("FP1", "FZ", "CZ"). Matching case-sensitively against the title-case
    # _STANDARD_EEG_NAMES silently dropped Fp1/Fz/Cz/Pz — exactly the midline
    # channels the spindle/slow-wave detectors depend on — leaving the file
    # with too few recognised EEG channels and no error.
    eeg_channel_indices = [
        i for i, name in enumerate(normalized)
        if name.upper() in _STANDARD_EEG_NAMES_UPPER
    ]

    data = raw.get_data()  # shape (n_ch, n_samples), in volts
    # Convert to microvolts for consistency with NK ADC-style numbers
    data_uv = data * 1e6

    # Extract recording start time from MNE's meas_date (timezone-aware or None)
    import datetime as _dt
    start_datetime = None
    tz_stripped = False
    meas_date = raw.info.get("meas_date")
    if meas_date is not None:
        try:
            had_tz = getattr(meas_date, "tzinfo", None) is not None
            if hasattr(meas_date, "replace"):
                start_datetime = meas_date.replace(tzinfo=None)
            tz_stripped = bool(had_tz)
        except Exception:
            start_datetime = None
            tz_stripped = False

    rec = EEGRecording(
        path=path,
        sfreq=sfreq,
        n_channels=len(eeg_channel_indices),
        duration_s=duration_s,
        channel_names=normalized,
        n_channels_in_file=n_channels,
        eeg_channel_indices=eeg_channel_indices,
        format_name=f"EDF / {ext.lstrip('.').upper()}",
        start_datetime=start_datetime,
        start_datetime_tz_stripped=tz_stripped,
        bipolar_montage_detected=bipolar_detected,
        bipolar_channel_examples=bipolar_examples,
        channel_references=[_stated_reference(n) for n in channel_names],
        channel_prefilters=[prefilters.get(n) for n in channel_names],
    )
    rec._full_data = data_uv.astype(np.float32)
    return rec
