"""Regression checks for the Grok 4.7 review fixes (2026-09).

Each section fails on the pre-fix code at 574de68 and passes after the fix.
"""
from __future__ import annotations

import datetime as _dt
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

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


def section(title):
    print(f"\n── {title} " + "─" * max(0, 70 - len(title)))


# ─── 1. AI payload is an allowlist of numbers ────────────────────────────────
section("1. AI payload carries no path, filename, date or patient string")

from src.ai.prompt import (
    build_findings_payload, build_comparison_payload, build_user_message,
    build_copy_paste_prompt,
)

_LEAKY = {
    "spindles": {"density_per_minute": 1.3, "interpretation": "below",
                 "channel": "Cz"},
    "background": {"posterior_dominant_rhythm_hz": 7.5,
                   "interpretation": "mildly_slow"},
    "measurement_v2": {
        "raw_sha256": "/tmp/kcnq3-lens-uploads/single_Jane_Doe.edf",
        "source_filename": "/tmp/kcnq3-lens-uploads/single_Jane_Doe.edf",
        "recording_start": _dt.datetime(2024, 3, 17, 21, 4),
        "events": [{"sample_index": 1000, "peak_abs_uv": 118.68}],
        "epoch_labels": ["N2", "W"],
    },
    "measurement_v2_summary": {"metrics": {"N3": {"candidate_swi_pct": 42.0}},
                               "label": "Jane Doe night 2024-03-17"},
    "_ied_events": [{"time_s": 5.0, "peak_abs_uv": 99.9}],
    "patient_label": "Jane Doe",
    "quality": {"warnings": ["Recorded 2024-03-17 for Jane Doe"],
                "pct_usable": 88.0},
}


def _leaks(text: str) -> list[str]:
    bad = ["Jane", "Doe", ".edf", "/tmp", "kcnq3-lens-uploads", "2024",
           "peak_abs_uv", "sample_index", "epoch_labels"]
    return [b for b in bad if b in text]


try:
    p = build_findings_payload(_LEAKY, age_years=5.0, variant="KCNQ3 p.Arg227Gln")
    msg = build_user_message(p, task="single")
    check("single payload has no leak", not _leaks(msg), str(_leaks(msg)))
    check("single payload keeps numeric metrics",
          "density_per_minute" in msg and "1.3" in msg and "7.5" in msg)
    check("single payload keeps the v2 candidate SWI number", "42.0" in msg)
    cp = build_copy_paste_prompt(_LEAKY, age_years=5.0, task="single")
    check("copy-paste prompt has no leak", not _leaks(cp), str(_leaks(cp)))
    comp = {"deltas": [{"name": "Spindle density", "key": "spindle_density",
                        "pre_value": 1.0, "post_value": 1.3,
                        "numeric_direction": "increased"}],
            "overall": {"verdict": "not_evaluable"},
            "pre_findings": _LEAKY, "post_findings": _LEAKY}
    cmsg = build_user_message(build_comparison_payload(comp), task="compare")
    check("comparison payload has no leak", not _leaks(cmsg), str(_leaks(cmsg)))
    check("comparison payload keeps deltas", "1.3" in cmsg)
except Exception as e:  # noqa: BLE001
    check("AI payload builds", False, repr(e))


# ─── 2. Insights obey the clinical lock ─────────────────────────────────────
section("2. Insights: no syndrome, drug or therapy wording while locked")

import src.measurement_v2 as _m2mod
from src.insights import build_narrative

_CLINICAL_FINDINGS = {
    # Cz/Pz-dominant, multi-regional topography (SMA/CAS + KCNQ patterns)
    "topography": {"all_channels": [
        {"name": n, "median": m, "p90": m + 3, "pct_high_kurtosis": 30}
        for n, m in [("Cz", 12.0), ("Pz", 11.0), ("C4", 9.0), ("C3", 8.0),
                     ("T3", 5.0), ("F7", 4.0), ("O1", 7.0), ("Fp1", 6.0)]]},
    # CSWS gate + supports
    "bursts": {"n_bursts_10s_or_longer": 6, "n_bursts_5s_or_longer": 9},
    "morphology": {"pct_complex_spike_wave": 45, "pct_simple_spikes": 55},
    "time_of_night": {"peak_count_per_min": 30, "peak_bin_hours": 1.5,
                      "total_hours": 8},
    "spindles": {"interpretation": "below"},
    "background": {"interpretation": "mildly_slow"},
    "quality": {"overall_grade": "C"},
}
_FORBIDDEN = ["sulthiame", "levetiracetam", "benzodiazepine", "steroid", "ivig",
              "urgent treatment", "apraxia", "prompt (", "good prognosis",
              "active treatment", "csws pattern", "developmental delay"]


def _forbidden_in(obj) -> list[str]:
    txt = json.dumps(obj, default=str).lower()
    return [w for w in _FORBIDDEN if w in txt]


try:
    _was = _m2mod.CLINICAL_INTERPRETATION_ENABLED
    check("clinical lock is on in this build", _was is False)
    locked = build_narrative(_CLINICAL_FINDINGS)
    check("lock on: no clinical wording anywhere in the narrative",
          not _forbidden_in(locked), str(_forbidden_in(locked)))
    check("lock on: no pattern matches", locked["patterns"] == [])
    check("lock on: quality caveat still shown",
          any("quality" in o.lower() for o in locked["cross_modal_observations"]))
    check("lock on: anatomy table still computed",
          len(locked["anatomy"]["top_channels"]) > 0)
    _m2mod.CLINICAL_INTERPRETATION_ENABLED = True
    try:
        unlocked = build_narrative(_CLINICAL_FINDINGS)
    finally:
        _m2mod.CLINICAL_INTERPRETATION_ENABLED = _was
    check("fixture really triggers the clinical texts when unlocked",
          len(_forbidden_in(unlocked)) >= 5, str(_forbidden_in(unlocked)))
except Exception as e:  # noqa: BLE001
    _m2mod.CLINICAL_INTERPRETATION_ENABLED = False
    check("Insights lock", False, repr(e))


# ─── 3. Doctor PDF under the lock ───────────────────────────────────────────
section("3. Doctor PDF builds under the lock; missing is 'nicht berechnet'")

import io as _io
from pypdf import PdfReader
from src.reports import build_doctor_pdf

_BLOCKED = {"available": False, "reason": "clinical_validation_pending"}


def _pdf_text(pdf_bytes: bytes) -> str:
    return " ".join((pg.extract_text() or "")
                    for pg in PdfReader(_io.BytesIO(pdf_bytes)).pages)


_SPARSE_LOCKED = {
    "spindles": {"density_per_minute": 1.2, "channel": "Cz"},
    "topography": {"epochs_analyzed": 10, "all_channels": [
        {"name": "Cz", "median": 6.0, "p90": 9.0, "pct_high_kurtosis": 10.0}]},
    "swi": {"csws_criterion_met": None},
    "clinical_impression": dict(_BLOCKED),
    "clinical_recommendations": dict(_BLOCKED),
    "negative_findings": dict(_BLOCKED),
    "pattern_recognition": dict(_BLOCKED),
    "clinical_interpretation_allowed": False,
}
try:
    pdf = build_doctor_pdf(_SPARSE_LOCKED, age_years=5, variant="KCNQ3 p.Arg227Gln")
    check("doctor PDF builds with blocked containers",
          isinstance(pdf, bytes) and pdf.startswith(b"%PDF-"))
    txt = _pdf_text(pdf)
    check("no favourable default 'atypisch günstig'", "atypisch" not in txt)
    check("no 'NICHT erfüllt' verdict from a null criterion",
          "NICHT erfüllt" not in txt)
    check("missing values render as 'nicht berechnet'",
          "nicht berechnet" in txt, txt[:200])
    check("no dict keys printed as bullets",
          "• available" not in txt and "• reason" not in txt)
    check("no unsourced 'indicates epileptiform' kurtosis rule",
          "indicates epileptiform" not in txt)
except Exception as e:  # noqa: BLE001
    check("doctor PDF under lock", False, repr(e))

# OLD: a stored activation ratio was printed. NEW: pattern recognition is locked
# in archived findings too — its ratio came from the counter that fell with burden.
try:
    _real = dict(_SPARSE_LOCKED, pattern_recognition={
        "available": True, "sleep_activation": {"activation_ratio": 0.5},
        "csws_risk_score": 0.2, "spike_topography_pattern": "focal"})
    txt = _pdf_text(build_doctor_pdf(_real, age_years=5, variant="KCNQ3"))
    check("an archived pattern-recognition ratio is not printed", "0.50" not in txt)
except Exception as e:  # noqa: BLE001
    check("doctor PDF with measured ratio", False, repr(e))


# ─── 4. Quick Start under the lock ──────────────────────────────────────────
section("4. Quick Start renders under the lock; no developmental-delay text")

try:
    from streamlit.testing.v1 import AppTest
    _qs_findings = {
        "spindles": {"channel": "Cz", "interpretation": "below",
                     "density_per_minute": 0.5, "age_normative_range": [0.8, 1.5]},
        "background": {"interpretation": "mildly_slow",
                       "posterior_dominant_rhythm_hz": 6.5,
                       "age_normative_pdr": [8.0, 9.0]},
        "state_split": {"activation_factor": 2.0, "activation_label": "mild"},
        "clinical_impression": dict(_BLOCKED),
        "clinical_recommendations": dict(_BLOCKED),
        "negative_findings": dict(_BLOCKED),
        "clinical_interpretation_allowed": False,
    }
    _at = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"),
                            default_timeout=120)
    _at.session_state["language"] = "en"
    _at.session_state["qs_findings"] = _qs_findings
    _at.run()
    check("Quick Start with blocked containers renders without exception",
          not _at.exception, str(_at.exception[0].value) if _at.exception else "")
    _qs_txt = " ".join(str(getattr(e, "value", "")) for e in _at.markdown)
    _qs_help = " ".join(str(getattr(m, "help", "") or "") for m in _at.metric)
    check("Quick Start reaches the copy-paste AI section", "No API key?" in _qs_txt)
    check("Quick Start has no 'developmental delay' help text",
          "developmental delay" not in (_qs_txt + _qs_help).lower())
except Exception as e:  # noqa: BLE001
    check("Quick Start under lock", False, repr(e))


# ─── 5. Trend chart: current norms and the v2 SWI ───────────────────────────
section("5. Trend chart: no withdrawn spindle band, no fixed PDR band, v2 SWI")

try:
    from src.longitudinal.storage import StoredEntry
    from src.longitudinal import trends as _trends

    def _e(date, age, **f):
        return StoredEntry(recording_date=date, label=date, findings=f,
                           metadata={"age_years": age})

    _v2 = {"available": True, "schema_version": 2,
           "metrics": {"N3": {"candidate_swi_pct": 55.0}}}
    same_age = [_e("2026-01-01", 5.0, spindles={"density_per_minute": 1.2,
                                                "density_basis": "n2"},
                   measurement_v2_summary=_v2,
                   swi={"swi_n3_only_pct": 3.0}),
                _e("2026-02-01", 5.1, spindles={"density_per_minute": 1.1,
                                                "density_basis": "n2"})]
    mixed = [_e("2024-01-01", 3.0), _e("2031-01-01", 10.0)]

    band = getattr(_trends, "age_norm_band", lambda *a: "missing")
    check("spindle band at age 5 is the corrected 0.8–1.5/min, not 3–5",
          band(same_age, "spindle_density_per_min") == (0.8, 1.5),
          str(band(same_age, "spindle_density_per_min")))
    check("PDR band at age 5 comes from the age table (8–9 Hz)",
          band(same_age, "pdr_hz") == (8.0, 9.0))
    check("no single band when ages map to different norms",
          band(mixed, "pdr_hz") is None and band(mixed, "spindle_density_per_min") is None)
    check("no band without an age", band([_e("2026-01-01", None)], "pdr_hz") is None)
    check("no band for metrics without a sourced norm",
          band(same_age, "spike_rate_per_min") is None)
    d, v = _trends.get_metric_series(same_age, "candidate_swi_n3_pct")
    check("v2 candidate SWI series is readable", v == [55.0], str(v))

    _app_src = (Path(__file__).parent.parent / "app.py").read_text()
    check("app trend chart no longer hard-codes the 3–5/min spindle band",
          "(3.0, 5.0)" not in _app_src)
    check("app trend chart no longer plots the legacy SWI as 'SWI N3 (%)'",
          '("swi_n3_pct", "SWI N3 (%)"' not in _app_src)
except Exception as e:  # noqa: BLE001
    check("trend chart norms", False, repr(e))


# ─── 6. Spindle density: N2 denominator or not graded ───────────────────────
section("6. Spindle density uses N2 time when staged; else not graded")

try:
    from src.analyses import spindles as _sp

    # 40 epochs (20 min) of sleep window, 20 of them N2. 12 spindles, all in N2.
    _labels = (["N2"] * 10 + ["N3"] * 10 + ["N2"] * 10 + ["REM"] * 10)
    _events = [{"peak_time_s": 30.0 * ep + 10.0} for ep in
               (0, 1, 2, 3, 4, 5, 20, 21, 22, 23, 24, 25)]
    _raw = _sp.SpindleResult(
        channel="Cz", n_spindles=12, duration_hours=20 / 60,
        density_per_minute=12 / 20.0, mean_duration_s=0.8,
        median_peak_freq_hz=13.0, age_normative_range=(0.8, 1.5),
        interpretation="in", method="yasa", events=_events)
    restrict = getattr(_sp, "restrict_to_n2", None)
    check("restrict_to_n2 exists", restrict is not None)
    if restrict is not None:
        r = restrict(_raw, _labels, 30.0, 0, 40, age_years=5.0)
        # 12 spindles / 10 N2 minutes = 1.2/min → 'in' (0.8–1.5), not 0.6 'below'
        check("N2 density = spindles in N2 / N2 minutes",
              abs(r.density_per_minute - 1.2) < 1e-9, str(r.density_per_minute))
        check("graded against the N2 norm", r.interpretation == "in",
              r.interpretation)
        check("density basis stated as N2", r.density_basis == "n2")
        r0 = restrict(_raw, ["W"] * 40, 30.0, 0, 40, age_years=5.0)
        check("no N2 epochs → not graded", r0.interpretation.startswith("not_graded"),
              r0.interpretation)
    # Whole-window (no staging) density must not be graded against N2 norms.
    import types
    _rec = types.SimpleNamespace(sfreq=100.0, n_epochs=4,
                                 channel_index=lambda n: 0 if n == "Cz" else None)
    _data = np.random.RandomState(0).randn(1, 4 * 3000).astype(np.float32) * 20
    _rec.iter_epochs = lambda epoch_seconds=30.0, start=0, end=None: (
        (ep, _data[:, ep * 3000:(ep + 1) * 3000]) for ep in range(start, end or 4))
    whole = _sp.compute_spindle_density(_rec, 0, 4, age_years=5.0, method="heuristic")
    check("unstaged density is not graded against the N2 norm",
          whole.interpretation.startswith("not_graded"), whole.interpretation)
    check("unstaged density states its denominator",
          getattr(whole, "density_basis", None) == "whole_window")
except Exception as e:  # noqa: BLE001
    check("spindle denominator", False, repr(e))


# ─── 7. IED rate denominator = the window the events came from ─────────────
section("7. IED rate uses the sleep-window length; no-NREM rate is None")

try:
    import types
    from src.analyses import ied_ml as _ied
    from src.analyses.sleep_stages import SleepStageResult

    _orig_ens = _ied._run_ensemble
    _ten = [{"time_s": 60.0 + 300.0 * i, "confidence": "medium",
             "channels_involved": ["Cz"], "rules_passed_pre_pediatric": 3}
            for i in range(10)]
    _ied._run_ensemble = lambda rec, ev, age, st: ([dict(e) for e in _ten], [])
    try:
        _r = types.SimpleNamespace(duration_s=36000.0, sfreq=200.0)
        _morph = [{"time_s": e["time_s"]} for e in _ten]
        try:
            res = _ied.compute_ied_ml(_r, morphology_events=_morph,
                                      method="ensemble_heuristic",
                                      window_s=(0.0, 3600.0))
            check("rate = events / sleep-window minutes (10/60 ≈ 0.167)",
                  abs(res.rate_per_minute - 10 / 60) < 1e-3,
                  str(res.rate_per_minute))
        except TypeError as e:
            check("compute_ied_ml accepts the event window", False, repr(e))
        _wake = SleepStageResult(epoch_labels=["W"] * 1200, epoch_seconds=30.0,
                                 confidence="heuristic", stage_minutes={},
                                 sleep_efficiency_pct=0.0,
                                 n_nrem_cycles_estimated=0, channel_used="C4",
                                 method="yasa")
        res2 = _ied.compute_ied_ml(_r, sleep_stages=_wake, morphology_events=_morph,
                                   method="ensemble_heuristic")
        check("no N2/N3 epochs → NREM rate is None (not computed), not 0.0",
              res2.nrem_rate_per_min is None, str(res2.nrem_rate_per_min))
    finally:
        _ied._run_ensemble = _orig_ens
except Exception as e:  # noqa: BLE001
    check("IED denominator", False, repr(e))


# ─── 8. Pairwise comparison hints obey the lock ─────────────────────────────
section("8. Pairwise hints: numeric change only while locked")

try:
    from src.comparison.longitudinal import _build_interpretation_hints
    _bad = ("disease progression", "moderate reduction", "substantial reduction",
            "treatment response", "positive sign", "encouraging")
    for _pct in (-60.0, -30.0, 40.0):
        _h = " ".join(_build_interpretation_hints(_pct, "preserved", [], True,
                                                  -0.8, 30.0)).lower()
        _hits = [b for b in _bad if b in _h]
        check(f"locked hints at {_pct:+.0f}% carry no clinical reading",
              not _hits, str(_hits))
        check(f"locked hints at {_pct:+.0f}% still state the numeric change",
              f"{abs(round(_pct))}%" in _h, _h[:120])
    _m2mod.CLINICAL_INTERPRETATION_ENABLED = True
    try:
        _h = " ".join(_build_interpretation_hints(40.0, "preserved", [], True,
                                                  None, None)).lower()
    finally:
        _m2mod.CLINICAL_INTERPRETATION_ENABLED = False
    check("unlocked wording unchanged", "disease progression" in _h)
except Exception as e:  # noqa: BLE001
    _m2mod.CLINICAL_INTERPRETATION_ENABLED = False
    check("pairwise hints lock", False, repr(e))


# ─── 9. Nihon Kohden fallback says the layout was assumed ───────────────────
section("9. NK fallback flags 'layout assumed' for UI and report")

try:
    import os as _os
    import tempfile as _tmpf
    from src.readers.nihon_kohden import read_nihon_kohden
    _tmp = Path(_tmpf.mkdtemp()) / "fake.EEG"
    _head = b"EEG-1200A V01.00" + b"\x00" * 48
    _tmp.write_bytes(_head + b"\x00" * (0x38E3 - len(_head)) + b"\x00" * 2 * 29 * 400)
    _nk = read_nihon_kohden(_tmp)
    check("fallback reader sets layout_assumed",
          getattr(_nk, "layout_assumed", False) is True)
    check("format name says the layout was assumed",
          "assumed" in _nk.format_name.lower(), _nk.format_name)
    _nk2 = read_nihon_kohden(_tmp, sfreq=500, n_channels=29,
                             channel_names=[f"C{i}" for i in range(29)],
                             data_start=0x38E3)
    check("explicit layout is not flagged as assumed",
          getattr(_nk2, "layout_assumed", True) is False)
    _os.unlink(_tmp)
    _w = "Recording layout assumed: test warning"
    _txt = _pdf_text(build_doctor_pdf({"recording_warnings": [_w]}, age_years=5))
    check("doctor PDF prints recording warnings", "layout assumed" in _txt)
    from src.reports import build_parent_pdf
    _txt = _pdf_text(build_parent_pdf({"recording_warnings": [_w]}, age_years=5))
    check("parent PDF prints recording warnings", "layout assumed" in _txt)
except Exception as e:  # noqa: BLE001
    check("NK layout assumed", False, repr(e))


# ─── 10. Staging skips dead channels; no central → not possible ───────────
section("10. Staging skips dead channels; no usable central → 'not possible'")

try:
    from src.readers.base import EEGRecording
    from src.analyses.sleep_stages import compute_sleep_stages
    from src.analyses.state_split import compute_state_split

    def _mk_rec(names, dead=(), minutes=6, sf=100.0):
        n = int(minutes * 60 * sf)
        rng = np.random.RandomState(1)
        d = (20.0 * rng.randn(len(names), n)).astype(np.float32)
        for nm in dead:
            d[names.index(nm)] = (0.2 * rng.randn(n)).astype(np.float32)
        r = EEGRecording(path=Path("/tmp/g47.edf"), sfreq=sf, n_channels=len(names),
                         duration_s=n / sf, channel_names=list(names),
                         n_channels_in_file=len(names),
                         eeg_channel_indices=list(range(len(names))),
                         format_name="synthetic")
        r._full_data = d
        return r

    _r1 = _mk_rec(["C4", "C3", "Pz", "O1"], dead=("C4",))
    _s1 = compute_sleep_stages(_r1)
    check("dead C4 is skipped; staging reads C3", _s1.channel_used == "C3",
          f"{_s1.method} / {_s1.channel_used}")
    for _m in ("auto", "fallback"):
        _r2 = _mk_rec(["C4", "C3", "Cz", "Pz", "O1"], dead=("C4", "C3", "Cz", "Pz"))
        _s2 = compute_sleep_stages(_r2, method=_m)
        check(f"[{_m}] no live central channel → staging 'not possible'",
              _s2.method.startswith("not_possible"), _s2.method)
        check(f"[{_m}] ... and the night is NOT labelled all-wake",
              "W" not in set(_s2.epoch_labels), str(set(_s2.epoch_labels)))
        _ss = compute_state_split(_r2, _s2)
        check(f"[{_m}] activation does not read 'none' when staging failed",
              _ss.activation_label != "none" and "staging_not_possible" in _ss.notes,
              f"{_ss.activation_label} {_ss.notes}")
    _r3 = _mk_rec(["Pz", "O1", "O2"])
    _s3 = compute_sleep_stages(_r3)
    check("no central channel at all → 'not possible', not all-W",
          _s3.method.startswith("not_possible") and "W" not in set(_s3.epoch_labels),
          _s3.method)
except Exception as e:  # noqa: BLE001
    check("staging dead channels", False, repr(e))


# Failed staging → activation_factor None must not crash either PDF.
try:
    _st_none = {"state_split": {"activation_factor": None,
                                "activation_label": "indeterminate",
                                "notes": ["staging_not_possible"]}}
    _t1 = _pdf_text(build_doctor_pdf(_st_none, age_years=5))
    _t2 = _pdf_text(build_parent_pdf(_st_none, age_years=5))
    check("PDFs build with activation_factor=None and say 'not computed'",
          "not computed" in _t1 and "not computed" in _t2)
except Exception as e:  # noqa: BLE001
    check("PDFs with activation_factor=None", False, repr(e))


# ─── 11. No rhythm above 1/f → "no PDR detected", not "4 Hz severely slow" ─
section("11. PDR: no rhythm above the 1/f background is not 'severely_slow'")

try:
    from src.analyses.background import compute_background_power, summarize_background

    def _pink_rec(bump_hz=None, minutes=4, sf=200.0):
        n = int(minutes * 60 * sf)
        rng = np.random.RandomState(3)
        names = ["O1", "O2", "P3", "P4", "Pz", "Cz"]
        freqs = np.fft.rfftfreq(n, 1 / sf)
        d = np.empty((len(names), n), dtype=np.float32)
        for i in range(len(names)):
            spec = (rng.randn(freqs.size) + 1j * rng.randn(freqs.size))
            spec[1:] /= freqs[1:] ** 1.0          # 1/f^2 power
            spec[0] = 0
            x = np.fft.irfft(spec, n)
            x = 30.0 * x / x.std()
            if bump_hz:
                x += 8.0 * np.sin(2 * np.pi * bump_hz * np.arange(n) / sf)
            d[i] = x
        r = EEGRecording(path=Path("/tmp/pdr.edf"), sfreq=sf, n_channels=len(names),
                         duration_s=n / sf, channel_names=names,
                         n_channels_in_file=len(names),
                         eeg_channel_indices=list(range(len(names))),
                         format_name="synthetic")
        r._full_data = d
        return r

    _bg = compute_background_power(_pink_rec(), wake_epoch_indices=[0, 1, 2, 3],
                                   age_years=5.0)
    _sb = summarize_background(_bg)
    check("pure 1/f: not labelled severely/mildly slow",
          _sb["interpretation"] not in ("severely_slow", "mildly_slow"),
          f"{_sb['interpretation']} @ {_sb['posterior_dominant_rhythm_hz']} Hz")
    check("pure 1/f: labelled 'no_pdr_detected'",
          _sb["interpretation"] == "no_pdr_detected", _sb["interpretation"])
    check("pure 1/f: no PDR z-score", _sb.get("pdr_z_score") is None)
    _bg9 = compute_background_power(_pink_rec(bump_hz=8.5),
                                    wake_epoch_indices=[0, 1, 2, 3], age_years=5.0)
    check("real 8.5 Hz rhythm is still graded normally",
          summarize_background(_bg9)["interpretation"] == "age_appropriate",
          summarize_background(_bg9)["interpretation"])
    _t = _pdf_text(build_parent_pdf({"background": _sb}, age_years=5))
    check("parent PDF says no posterior rhythm was detected",
          "no posterior dominant rhythm detected" in _t.lower(), _t[:300])
except Exception as e:  # noqa: BLE001
    check("PDR no-rhythm", False, repr(e))


# ─── 12. Parent PDF labels AI text as AI-generated ─────────────────────────
section("12. Parent PDF labels the AI interpretation as AI-generated")

try:
    _t = _pdf_text(build_parent_pdf({}, age_years=5,
                                    interpretation="## What we measured\n- Spindles 1.2/min"))
    check("AI section heading says AI-generated", "AI-generated" in _t, _t[:300])
    check("AI section says it is not clinician-reviewed",
          "not reviewed" in _t.lower())
    _t0 = _pdf_text(build_parent_pdf({}, age_years=5))
    check("no AI label when there is no AI text", "AI-generated" not in _t0)
except Exception as e:  # noqa: BLE001
    check("parent PDF AI label", False, repr(e))


# ─── 13. Synchrony: case-insensitive names, T7/T8/P7/P8 aliases ────────────
section("13. Synchrony: FP1/FP2 and T7/T8/P7/P8 count as homologous pairs")

try:
    from src.analyses.synchrony import compute_synchrony

    def _sync_rec(names, spike_on, minutes=2, sf=200.0):
        n = int(minutes * 60 * sf)
        rng = np.random.RandomState(5)
        d = (5.0 * rng.randn(len(names), n)).astype(np.float32)
        sp = 150.0 * np.exp(-0.5 * (np.arange(-8, 9) / 2.0) ** 2)
        for c in range(int(2 * sf), n - 50, int(3 * sf)):
            for nm in spike_on:
                d[names.index(nm), c - 8:c + 9] += sp.astype(np.float32)
        r = EEGRecording(path=Path("/tmp/syn.edf"), sfreq=sf, n_channels=len(names),
                         duration_s=n / sf, channel_names=list(names),
                         n_channels_in_file=len(names),
                         eeg_channel_indices=list(range(len(names))),
                         format_name="synthetic")
        r._full_data = d
        return r

    _names = ["FP1", "FP2", "T7", "T8", "P7", "P8", "Pz"]
    _sy = compute_synchrony(_sync_rec(_names, _names), 0, 4)
    check("upper-case / modern-name bilateral events are bilateral_synchronous",
          _sy.dominant_pattern == "bilateral_synchronous",
          f"{_sy.dominant_pattern} (sync {_sy.bilateral_sync_pct:.0f}%, "
          f"regional {_sy.regional_pct:.0f}%)")
    _names2 = ["Fp1", "Fp2", "T3", "T4", "T5", "T6", "Pz"]
    _sy2 = compute_synchrony(_sync_rec(_names2, _names2), 0, 4)
    check("classic title-case names unchanged (bilateral_synchronous)",
          _sy2.dominant_pattern == "bilateral_synchronous", _sy2.dominant_pattern)
except Exception as e:  # noqa: BLE001
    check("synchrony aliases", False, repr(e))


# ─── F1. Failed staging is not a night of sleep ─────────────────────────────
section("F1. Staging not possible → no sleep architecture, PDF 'not computed'")

try:
    from src.runner import run_all_analyses
    _fr = _mk_rec(["C4", "C3", "Cz", "Pz", "O1", "O2"],
                  dead=("C4", "C3", "Cz", "Pz"), minutes=6)
    _ff = run_all_analyses(_fr, 0, 12, [0, 1, 2, 3], age_years=5.0)
    _arch = _ff.get("sleep_architecture") or {}
    check("staging not possible → no total sleep time",
          not _arch.get("total_sleep_time_minutes"),
          f"TST={_arch.get('total_sleep_time_minutes')}")
    check("architecture marked unavailable (staging_not_possible)",
          _arch.get("available") is False
          and _arch.get("reason") == "staging_not_possible", str(_arch)[:120])
    _t = _pdf_text(build_doctor_pdf(_ff, age_years=5))
    check("doctor PDF says sleep architecture not computed",
          "Sleep architecture" in _t and "not computed" in _t.split("Sleep architecture", 1)[1][:200],
          _t.split("Sleep architecture", 1)[-1][:200])
except Exception as e:  # noqa: BLE001
    check("failed staging architecture", False, repr(e))


# ─── F2. Doctor PDF: nulled CSWS criterion, no "formal" legacy index ────────
section("F2. Doctor PDF: null CSWS criterion is 'not computed'; legacy not 'formal'")

try:
    _swi_null = {"swi": {"channel": "Pz", "swi_per_stage_pct": {"N3": 12.0},
                         "csws_criterion_met": None, "csws_threshold_pct": 85.0}}
    _t = _pdf_text(build_doctor_pdf(_swi_null, age_years=5))
    _row = _t.split("CSWS criterion", 1)[-1][:60]
    check("null CSWS criterion does not read 'not met'", "not met" not in _row, _row)
    check("null CSWS criterion reads 'not computed'", "not computed" in _row, _row)
    check("legacy index heading is not called 'formal'", "formal" not in _t.lower())
    _swi_met = {"swi": dict(_swi_null["swi"], csws_criterion_met=False)}
    # OLD: an explicit False read "not met". NEW: no verdict while locked; False
    # came from the v1 index, which read 0 % at the highest burden.
    check("an archived explicit False does not read 'not met' either",
          "not met" not in _pdf_text(build_doctor_pdf(_swi_met, age_years=5)))
except Exception as e:  # noqa: BLE001
    check("CSWS null in PDF", False, repr(e))


# ─── F3. Spindle density_basis carried and respected ───────────────────────
section("F3. Spindles: density_basis labels value, band and comparisons")

try:
    from src.analyses.spindles import summarize_spindles
    from src.comparison import compare_findings
    from src.comparison.longitudinal import compare_recordings

    _n2 = summarize_spindles(restrict(_raw, _labels, 30.0, 0, 40, age_years=5.0))
    check("N2 summary: density_basis == 'n2'", _n2.get("density_basis") == "n2")
    check("N2 summary: count and hours are N2 too (12 in 10 min)",
          _n2["n_spindles"] == 12 and abs(_n2["duration_hours"] - 10 / 60) < 0.01,
          f"{_n2['n_spindles']} / {_n2['duration_hours']}")
    _ww = summarize_spindles(restrict(_raw, ["W"] * 40, 30.0, 0, 40, age_years=5.0))
    check("unstaged summary: density_basis == 'whole_window'",
          _ww.get("density_basis") == "whole_window")

    _t = _pdf_text(build_doctor_pdf({"spindles": dict(_n2, channel="Cz")}, age_years=5))
    check("doctor PDF labels the density as per minute of N2", "of N2" in _t, _t[:0])
    _tw = _pdf_text(build_doctor_pdf({"spindles": dict(_ww, channel="Cz")}, age_years=5))
    check("doctor PDF labels a whole-window density as such",
          "whole sleep window" in _tw)

    _mixed = [_e("2026-01-01", 5.0, spindles={"density_per_minute": 1.2,
                                              "density_basis": "n2"}),
              _e("2026-02-01", 5.0, spindles={"density_per_minute": 0.6,
                                              "density_basis": "whole_window"})]
    check("no N2 band when any saved density is not N2-based",
          _trends.age_norm_band(_mixed, "spindle_density_per_min") is None)
    _alln2 = [_e("2026-01-01", 5.0, spindles={"density_per_minute": 1.2,
                                              "density_basis": "n2"})]
    check("N2 band shown when all saved densities are N2-based (control)",
          _trends.age_norm_band(_alln2, "spindle_density_per_min") == (0.8, 1.5))

    _pre = {"spindles": {"density_per_minute": 1.2, "density_basis": "n2"}}
    _post = {"spindles": {"density_per_minute": 0.6, "density_basis": "whole_window"}}
    _keys = [d["key"] for d in compare_findings(_pre, _post)["deltas"]]
    check("pre/post compare skips spindle density across different bases",
          "spindle_density" not in _keys, str(_keys))
    _keys2 = [d["key"] for d in compare_findings(_pre, _pre)["deltas"]]
    check("pre/post compare keeps spindle density for the same basis (control)",
          "spindle_density" in _keys2)
    _long = {"sleep_architecture": {"total_sleep_time_h": 7.0}}
    _ld = compare_recordings(dict(_long, **_pre), dict(_long, **_post))
    check("longitudinal compare: no % change across bases",
          _ld.spindle_delta_pct is None, str(_ld.spindle_delta_pct))
    check("longitudinal compare: basis mismatch listed as a confound",
          any("spindle" in c.lower() for c in _ld.confounds), str(_ld.confounds))
except Exception as e:  # noqa: BLE001
    check("spindle density_basis", False, repr(e))


# ─── F4. No PDR → no Hz value in trend or compare ───────────────────────────
section("F4. No posterior rhythm: PDR is None, raw peak kept separately")

try:
    check("no-PDR summary: posterior_dominant_rhythm_hz is None",
          _sb.get("posterior_dominant_rhythm_hz") is None,
          str(_sb.get("posterior_dominant_rhythm_hz")))
    check("no-PDR summary: raw peak kept as pdr_raw_spectral_max_hz",
          isinstance(_sb.get("pdr_raw_spectral_max_hz"), float))
    check("real rhythm keeps its Hz value (control)",
          summarize_background(_bg9)["posterior_dominant_rhythm_hz"] is not None)
    _pdr_entries = [_e("2026-01-01", 5.0, background=_sb),
                    _e("2026-02-01", 5.0, background={"posterior_dominant_rhythm_hz": 8.4})]
    _d, _v = _trends.get_metric_series(_pdr_entries, "pdr_hz")
    check("trend skips the no-PDR night", _v == [8.4], str(_v))
    _pk = [d["key"] for d in compare_findings({"background": _sb},
                                              {"background": {"posterior_dominant_rhythm_hz": 8.4,
                                                              "delta_alpha_ratio": 1.0}})["deltas"]]
    check("compare skips PDR when one side has none", "pdr_hz" not in _pk, str(_pk))
    _ld = compare_recordings({"background": _sb},
                             {"background": {"posterior_dominant_rhythm_hz": 8.4}})
    check("longitudinal compare: no PDR delta", _ld.pdr_delta_hz is None,
          str(_ld.pdr_delta_hz))
    _t = _pdf_text(build_doctor_pdf({"background": _sb}, age_years=5))
    check("doctor PDF still builds and says not detected", "not detected" in _t)
except Exception as e:  # noqa: BLE001
    check("no-PDR None", False, repr(e))


# ─── F5. "SWI N3" is never the legacy value unlabelled; absent N3 is None ──
section("F5. Legacy SWI labelled as legacy; v2 in trends table; no N3 → None")

try:
    _swi_leg = {"channel": "Pz",
                "swi_per_stage_pct": {"W": 5.0, "N1": 0.0, "N2": 12.0, "N3": 0.0,
                                      "REM": 0.0},
                "swi_n3_only_pct": 0.0, "swi_nrem_combined_pct": 10.0,
                "minutes_per_stage": {"W": 30.0, "N1": 0.0, "N2": 60.0, "N3": 0.0,
                                      "REM": 0.0},
                "csws_criterion_met": None, "csws_threshold_pct": 85.0}
    _tp = _pdf_text(build_parent_pdf({"swi": _swi_leg}, age_years=5))
    check("parent PDF labels the legacy index as legacy", "legacy" in _tp.lower(), _tp[:200])
    check("parent PDF: no '0% of deep sleep' when N3 was not staged",
          "0% of deep sleep" not in _tp)
    _td = _pdf_text(build_doctor_pdf({"swi": _swi_leg}, age_years=5))
    check("doctor PDF has no bare 'SWI N3' row", "SWI N3" not in _td)
    _n3row = _td.split("N3", 1)[-1][:25] if "N3" in _td else ""
    check("doctor PDF: N3 with 0 staged minutes is '—', not 0.0", "0.0" not in _n3row,
          _n3row)
    _tr_entries = [_e("2026-01-01", 5.0, swi=_swi_leg, measurement_v2_summary=_v2)]
    _row = _trends.build_trends_table(_tr_entries)[0]
    check("trends table: legacy column is labelled legacy",
          "swi_n3_pct" not in _row and any("legacy" in k for k in _row), str(list(_row)))
    check("trends table: v2 candidate SWI column present",
          _row.get("candidate_swi_n3_pct") == 55.0, str(_row.get("candidate_swi_n3_pct")))
    check("trends table: legacy N3 with no N3 minutes is None, not 0",
          all(v is None for k, v in _row.items() if "legacy" in k and "n3" in k),
          str({k: v for k, v in _row.items() if "legacy" in k}))
    _d, _v = _trends.get_metric_series(_tr_entries, "swi_n3_pct")
    check("legacy N3 series skips a night without N3", _v == [], str(_v))
    from src.longitudinal.treatment_response import (
        compute_treatment_response, render_treatment_response_md)
    from src.longitudinal.diary import DiaryEntry
    _swi_a = dict(_swi_leg, swi_n3_only_pct=60.0,
                  minutes_per_stage=dict(_swi_leg["minutes_per_stage"], N3=40.0))
    _swi_b = dict(_swi_a, swi_n3_only_pct=20.0)
    _md = render_treatment_response_md(compute_treatment_response(
        [_e("2025-01-01", 5.0, swi=_swi_a), _e("2025-06-01", 5.4, swi=_swi_b)],
        [DiaryEntry(date="2025-03-15", medication_change="change")],
        metrics=["swi_n3_pct"]))       # no longer a default metric
    check("treatment-response table never subtracts legacy values",
          "not comparable" in _md and "-40" not in _md, _md[:300])
    check("treatment-response table names the legacy SWI as legacy",
          "legacy_v1_swi_n3_pct" in _md, _md[:300])
except Exception as e:  # noqa: BLE001
    check("legacy SWI labels", False, repr(e))


# ─── F6. Topography hints behind the lock ───────────────────────────────────
section("F6. Topography hints carry no clinical reading while locked")

try:
    for _shift in ("flattened", "different_hotspots"):
        _h = " ".join(_build_interpretation_hints(0.0, _shift, [], True,
                                                  None, None)).lower()
        _hits = [b for b in ("genuine improvement", "benign interventions")
                 if b in _h]
        check(f"locked '{_shift}' hint has no clinical reading", not _hits, str(_hits))
        check(f"locked '{_shift}' hint still describes the pattern",
              ("homogeneous" in _h) if _shift == "flattened" else ("different channels" in _h),
              _h[:120])
except Exception as e:  # noqa: BLE001
    check("topography hints lock", False, repr(e))


# ─── F7. known_variant only if it looks like a gene/variant; strict metrics ─
section("F7. AI payload: variant pattern-checked; metrics sub-dicts allowlisted")

try:
    for _ok in ("KCNQ3 p.Arg227Gln", "KCNQ2 c.1234A>G", "KCNQ3 c.680G>A (p.Arg227Gln)",
                "KCNQ3", "kcnq2 p.(Arg213Trp)"):
        _p = build_findings_payload({}, 5.0, _ok)
        check(f"variant kept: {_ok!r}", _p["known_variant"] == _ok.strip(),
              str(_p["known_variant"]))
    for _bad in ("Jane Doe KCNQ3", "KCNQ3 born 2019-03-17", "Mia's variant",
                 "KCNQ3 p.Arg227Gln Jane", "call me at 0171 1234567"):
        _p = build_findings_payload({}, 5.0, _bad)
        check(f"variant dropped: {_bad!r}", _p["known_variant"] is None,
              str(_p["known_variant"]))
        _c = build_comparison_payload({}, 5.0, _bad)
        check(f"comparison variant dropped: {_bad!r}", _c["known_variant"] is None)
    _cp = build_copy_paste_prompt({}, 5.0, "Jane Doe KCNQ3")
    check("copy-paste prompt drops a free-text variant", "Jane" not in _cp)

    # Nested metrics: only known stage/metric names and numbers/status enums.
    _sneaky = {
        "measurement_v2_summary": {"metrics": {
            "N3": {"candidate_swi_pct": 42.0, "status": "measured",
                   "note": "JaneDoe", "reviewer": "DrSmith"},
            "JaneDoe": {"candidate_swi_pct": 1.0}}},
        "entropy": {"metrics": {"perm_entropy": 0.9, "patient": "JaneDoe",
                                "JaneDoe": 1.0}},
    }
    _j = json.dumps(build_findings_payload(_sneaky, 5.0, None))
    check("unknown keys/strings inside metrics sub-dicts are dropped",
          "JaneDoe" not in _j and "DrSmith" not in _j, _j)
    check("known metric values survive", "42.0" in _j and "0.9" in _j
          and "measured" in _j, _j)
except Exception as e:  # noqa: BLE001
    check("variant / metrics allowlist", False, repr(e))


print("\n" + "=" * 60)
print(f"  {n_pass} passed, {n_fail} failed")
print("=" * 60)
sys.exit(1 if n_fail else 0)
