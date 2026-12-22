"""Tests for A1 — annotated EDF+ write-back (reports/edf_writeback.py)."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.readers.base import EEGRecording
from src.reports.edf_writeback import (
    export_annotated_edf, collect_events_from_findings,
)

PASS = "\033[32m✓\033[0m"
FAIL = "\033[31m✗\033[0m"
n_pass = n_fail = 0


def check(name, cond, detail=""):
    global n_pass, n_fail
    if cond:
        n_pass += 1
        print(f"  {PASS} {name}")
    else:
        n_fail += 1
        print(f"  {FAIL} {name}  {detail}")


def _make_rec(n_ch=3, sfreq=100.0, seconds=60, eeg_idx=None):
    n = int(seconds * sfreq)
    rng = np.random.RandomState(1)
    data = (20.0 * rng.randn(n_ch, n)).astype(np.float32)
    rec = EEGRecording(
        path=Path("/tmp/syn.eeg"), sfreq=sfreq, n_channels=n_ch,
        duration_s=n / sfreq, channel_names=[f"C{i}" for i in range(n_ch)],
        n_channels_in_file=n_ch,
        eeg_channel_indices=eeg_idx if eeg_idx is not None else list(range(n_ch)),
        format_name="synthetic",
    )
    rec._full_data = data
    return rec


print("\n── A1: annotated EDF+ write-back ──────────────────────────────────")

rec = _make_rec(n_ch=3, sfreq=100.0, seconds=60)
events = [
    {"onset_s": 5.0, "duration_s": 0.0, "label": "spike C0"},
    {"time_s": 12.3, "label": "spike C1"},          # alt onset key
    {"onset_s": 40.0, "duration_s": 1.0, "label": "HFO C2"},
    {"onset_s": 999.0, "label": "out-of-range"},     # should be dropped
]

tmp = Path(tempfile.mkdtemp()) / "out.edf"
res = export_annotated_edf(rec, tmp, events)

check("EDF file written", tmp.exists() and tmp.stat().st_size > 0)
check("3 channels written", res.channels_written == 3, f"got {res.channels_written}")
check("3 in-range annotations (out-of-range dropped)", res.n_annotations == 3,
      f"got {res.n_annotations}")
check("duration ~60s", abs(res.duration_s - 60.0) < 0.01, f"got {res.duration_s}")

# Round-trip: re-read with edfio and confirm structure survived.
import edfio
back = edfio.read_edf(tmp)
check("round-trip: 3 signals", len(back.signals) == 3, f"got {len(back.signals)}")
labels = [s.label.strip() for s in back.signals]
check("round-trip: channel labels preserved", labels == ["C0", "C1", "C2"], f"got {labels}")
ann_texts = [a.text for a in back.annotations]
check("round-trip: spike annotation present", any("spike" in t for t in ann_texts),
      f"got {ann_texts}")
check("round-trip: HFO annotation present", any("HFO" in t for t in ann_texts))

# eeg_only excludes non-EEG channels.
rec2 = _make_rec(n_ch=3, eeg_idx=[0, 1])
res2 = export_annotated_edf(rec2, Path(tempfile.mkdtemp()) / "o2.edf", [], eeg_only=True)
check("eeg_only writes only the 2 EEG channels", res2.channels_written == 2,
      f"got {res2.channels_written}")

# Flat/dead channel does not crash the physical-range handling.
rec3 = _make_rec(n_ch=2, seconds=60)
rec3._full_data[1, :] = 0.0  # dead channel
res3 = export_annotated_edf(rec3, Path(tempfile.mkdtemp()) / "o3.edf", [])
check("dead/flat channel handled (no zero-width range crash)", res3.channels_written == 2)

# collect_events_from_findings flattens _*_events with type labels.
findings = {
    "_morphology_events": [{"time_s": 1.0}, {"time_s": 2.0, "channel": "Cz"}],
    "_hfo_ripples_events": [{"time_s": 3.0}],
    "background": {"posterior_dominant_rhythm_hz": 5.0},  # ignored (not an events key)
}
collected = collect_events_from_findings(findings)
check("collect: 3 events flattened from findings", len(collected) == 3, f"got {len(collected)}")
check("collect: spike label applied", any(c["label"].startswith("spike") for c in collected))
check("collect: channel appended to label", any("Cz" in c["label"] for c in collected))
check("collect: sorted by onset", [c["onset_s"] for c in collected] == [1.0, 2.0, 3.0])


print("\n── A1: audit regressions — fractional rate + bad annotations ──────")
# Non-integer sample rate must still write (rounded), not crash.
rec_frac = _make_rec(n_ch=2, sfreq=256.5, seconds=60)
res_frac = export_annotated_edf(rec_frac, Path(tempfile.mkdtemp()) / "frac.edf", [])
check("fractional sample rate writes without crashing", res_frac.channels_written == 2)
# B4 (audit): 256.5 Hz must be written exactly (513 samples per 2 s record),
# not declared as 256 Hz with unresampled data — that stretched the time base.
check("fractional-rate note surfaced",
      any("2-second data records" in n for n in res_frac.notes))
check("fractional rate: reported duration matches the source exactly",
      abs(res_frac.duration_s - 60.0) < 0.01, f"got {res_frac.duration_s}")
_frac_back = edfio.read_edf(Path(res_frac.out_path))
check("fractional rate: file keeps the true sample rate",
      abs(_frac_back.signals[0].sampling_frequency - 256.5) < 1e-6,
      f"got {_frac_back.signals[0].sampling_frequency}")
check("fractional rate: file duration equals the reported duration",
      abs(_frac_back.signals[0].data.size / _frac_back.signals[0].sampling_frequency
          - res_frac.duration_s) < 0.01)

# Malformed annotations (NaN onset, None onset, negative duration) must not abort.
bad_events = [
    {"onset_s": float("nan"), "label": "nan-onset"},
    {"onset_s": None, "label": "none-onset"},
    {"onset_s": 10.0, "duration_s": -5.0, "label": "neg-dur"},   # kept, dur clamped
    {"onset_s": 5.0, "label": "ok"},
]
res_bad = export_annotated_edf(_make_rec(n_ch=2, seconds=60),
                               Path(tempfile.mkdtemp()) / "bad.edf", bad_events)
check("malformed annotations skipped, export still succeeds; only the 2 valid kept",
      res_bad.n_annotations == 2, f"got {res_bad.n_annotations}")


print("\n── A1: memory guard + windowed export (v0.19.1 audit) ────────────")
# A long recording must be REFUSED with an actionable message, never OOM.
big = _make_rec(n_ch=8, sfreq=200.0, seconds=600)
big.duration_s = 19 * 3600           # pretend it is a 19 h study
try:
    # Budget deliberately tiny so the guard is exercised regardless of fixture
    # size — this asserts the guard LOGIC, not a particular byte threshold.
    export_annotated_edf(big, Path(tempfile.mkdtemp()) / "big.edf", [],
                         max_memory_gb=0.01)
    check("oversized export refused", False, "no error raised")
except ValueError as e:
    check("oversized export refused with an actionable message",
          "max_seconds" in str(e) and "GB" in str(e), str(e)[:90])

# B20 (audit): this used to recompute the exporter's arithmetic here and assert
# on that — so it passed while the guard itself was wrong. Drive the real guard
# instead. The 19 h × 29 ch × 200 Hz study needs ~4.8 GB at the true 12 bytes per
# sample (float32 buffer + float64 copy), so the 2 GB default must REFUSE it and
# name a window that does fit.
_rec_19h = _make_rec(n_ch=29, sfreq=200.0, seconds=60)
object.__setattr__(_rec_19h, "duration_s", 19 * 3600.0)
try:
    export_annotated_edf(_rec_19h, Path(tempfile.mkdtemp()) / "x.edf", [])
    check("real 19h/29ch study is refused by the default 2 GB budget", False,
          "no error raised")
except ValueError as e:
    check("real 19h/29ch study is refused by the default 2 GB budget",
          "GB" in str(e) and "max_seconds" in str(e), str(e)[:100])
    check("refusal names a window that actually fits",
          any(tok.isdigit() for tok in str(e).replace("<=", " ").split()), str(e)[:100])

# With max_seconds it exports the requested window and says so.
rec_w = _make_rec(n_ch=2, sfreq=100.0, seconds=300)
res_w = export_annotated_edf(rec_w, Path(tempfile.mkdtemp()) / "w.edf", [],
                             max_seconds=60.0)
check("windowed export writes only the requested 60 s",
      abs(res_w.duration_s - 60.0) < 0.01, f"got {res_w.duration_s}")
check("truncation is disclosed in notes",
      any("max_seconds" in n for n in res_w.notes), f"notes={res_w.notes}")

# Well within budget → unchanged behaviour, full duration.
res_ok = export_annotated_edf(_make_rec(n_ch=2, seconds=60),
                              Path(tempfile.mkdtemp()) / "ok.edf", [])
check("small recording still exports fully (no regression)",
      abs(res_ok.duration_s - 60.0) < 0.01 and not any(
          "max_seconds" in n for n in res_ok.notes))


print(f"\n{'='*60}\n  PASS: {n_pass}\n  FAIL: {n_fail}\n{'='*60}")
if n_fail:
    sys.exit(1)
