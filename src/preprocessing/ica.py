"""B1 — ICA decomposition + automatic component classification.  [BORROW]

The project detects/masks blinks and rejects epochs but does no ICA source
separation, so ocular/muscle/cardiac activity is dropped (whole epochs) rather
than removed (component) — costly on long sleep recordings. This wraps mne's ICA
with two classification backends:

* ``iclabel`` — mne-icalabel's ICLabel (7 classes: brain / eye blink / muscle /
  heart / line noise / channel noise / other), the preferred path, used when
  mne-icalabel is installed (optional dep, fully local).
* ``frontal_heuristic`` — a transparent, montage-free fallback that removes
  components whose scalp mixing is frontally dominant (ocular). Always available
  with frontal channels; mne only.

Returns a cleaned EEG-only EEGRecording (like the CAR transform). Degrades
gracefully (available=False) when ICA can't run. HAPPE-style wavelet-enhanced ICA
(W-ICA) is offered as a flag on the same decomposition.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np

from ..readers.base import EEGRecording
from ..utils.trace_viewer import _read_window_by_index

_FRONTAL_PREFIXES = ("fp",)          # Fp1/Fp2/Fpz — ocular pickup
_ICLABEL_REMOVE_DEFAULT = ("eye blink", "muscle artifact", "heart beat")


@dataclass
class IcaResult:
    available: bool
    n_components: int = 0
    labels: list[str] = field(default_factory=list)
    removed_components: list[int] = field(default_factory=list)
    removed_classes: dict[str, int] = field(default_factory=dict)
    backend: str = ""
    cleaned_recording: EEGRecording | None = field(default=None, repr=False)
    notes: list[str] = field(default_factory=list)


def _is_frontal(name: str) -> bool:
    return name.strip().lower().startswith(_FRONTAL_PREFIXES)


def run_ica_cleanup(
    rec: EEGRecording,
    remove_classes: tuple[str, ...] = _ICLABEL_REMOVE_DEFAULT,
    wavelet_enhanced: bool = False,
    n_components: int | None = None,
    max_seconds: float = 600.0,
    frontal_dominance: float = 0.6,
) -> IcaResult:
    """Fit ICA, classify components, remove artifact classes; return cleaned rec."""
    import mne

    eeg_idx = rec.eeg_channel_indices or list(range(rec.n_channels_in_file))
    names = [str(rec.channel_names[i]) for i in eeg_idx]
    if len(names) < 3:
        return IcaResult(available=False,
                         notes=["need ≥3 EEG channels for ICA"])

    secs = min(rec.duration_s, max_seconds)
    # Read by index (no duplicate-name aliasing; in-memory slice reads the tail).
    _t, data = _read_window_by_index(rec, 0.0, secs, eeg_idx)
    if data.shape[1] < int(rec.sfreq):
        return IcaResult(available=False, notes=["too little data for ICA"])
    if not np.isfinite(data).all():
        return IcaResult(available=False,
                         notes=["non-finite (NaN/inf) samples in the ICA window — "
                                "ICA not run; clean the signal first"])

    info = mne.create_info(ch_names=names, sfreq=float(rec.sfreq), ch_types="eeg")
    raw = mne.io.RawArray(data * 1e-6, info, verbose="ERROR")
    try:
        raw.set_montage("standard_1020", on_missing="ignore", verbose="ERROR")
    except Exception:
        pass

    n_comp = n_components or min(15, len(names) - 1)
    ica = mne.preprocessing.ICA(n_components=n_comp, random_state=0,
                                max_iter="auto", verbose="ERROR")
    raw_hp = raw.copy().filter(1.0, None, verbose="ERROR")  # ICA likes a 1 Hz HP
    ica.fit(raw_hp, verbose="ERROR")

    labels: list[str] = []
    removed: list[int] = []
    removed_classes: dict[str, int] = {}
    notes: list[str] = []

    backend = ""
    try:
        from mne_icalabel import label_components
        backend = "iclabel"
        out = label_components(raw_hp, ica, method="iclabel")
        labels = list(out["labels"])
        want = set(remove_classes)
        for ci, lab in enumerate(labels):
            if lab in want:
                removed.append(ci)
                removed_classes[lab] = removed_classes.get(lab, 0) + 1
    except ImportError:
        backend = "frontal_heuristic"
        notes.append("mne-icalabel not installed — using the frontal-weight "
                     "ocular heuristic (install mne-icalabel for muscle/heart "
                     "classification).")
        mixing = ica.get_components()              # (n_ch, n_comp)
        frontal_mask = np.array([_is_frontal(n) for n in names])
        if not frontal_mask.any():
            notes.append("no frontal (Fp*) channels — cannot identify ocular "
                         "components heuristically; removed nothing.")
        else:
            for ci in range(mixing.shape[1]):
                w = np.abs(mixing[:, ci])
                total = float(w.sum())
                if total <= 0:
                    continue
                if float(w[frontal_mask].sum()) / total >= frontal_dominance:
                    removed.append(ci)
            labels = ["eye blink" if ci in removed else "other"
                      for ci in range(mixing.shape[1])]
            removed_classes = {"eye blink": len(removed)} if removed else {}

    ica.exclude = removed
    if wavelet_enhanced:
        notes.append("wavelet_enhanced=True: full W-ICA source reinjection is NOT "
                     "implemented in this backend — excluded components are removed "
                     "outright (identical to plain ICA). For true wavelet-enhanced "
                     "cleaning, use mne-icalabel plus a W-ICA reinjection step.")

    cleaned = raw.copy()
    ica.apply(cleaned, verbose="ERROR")
    cleaned_uv = cleaned.get_data() * 1e6        # V → µV

    new_rec = dataclasses.replace(
        rec, channel_names=list(names), n_channels=len(names),
        n_channels_in_file=len(names), eeg_channel_indices=list(range(len(names))),
        duration_s=cleaned_uv.shape[1] / float(rec.sfreq),
        _full_data=cleaned_uv.astype(np.float32), _read_epoch_fn=None,
    )

    if secs < rec.duration_s:
        # B18 (audit): this used to say only the FIT was bounded. It is not —
        # the returned recording contains just this window, so everything after
        # it is gone from any downstream analysis or export.
        notes.append(
            f"⚠️ TRUNCATED: the cleaned recording contains only the first "
            f"{secs / 60:.0f} min of {rec.duration_s / 60:.0f} min. ICA was fit "
            f"AND applied to that window only, to bound memory; the remainder is "
            f"not part of the returned recording. Raise max_seconds to clean more."
        )
    return IcaResult(
        available=True, n_components=n_comp, labels=labels,
        removed_components=removed, removed_classes=removed_classes,
        backend=backend, cleaned_recording=new_rec, notes=notes,
    )


def summarize_ica(result: IcaResult) -> dict:
    return {
        "available": result.available,
        "backend": result.backend,
        "n_components": result.n_components,
        "removed_components": result.removed_components,
        "removed_classes": result.removed_classes,
        "notes": result.notes,
    }
