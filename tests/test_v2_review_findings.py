"""Regressions from the independent review of the shared event register.

Each check failed on 5f61553; the number is the finding's position there.
"""
from __future__ import annotations

import io
import os
import re
import sys
import warnings
from dataclasses import asdict
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ["MPLBACKEND"] = "Agg"
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from src.measurement_v2 import (
    PROTOCOL_V2, build_event_register, build_second_bins, read_span,
)
from src.readers.base import EEGRecording

n_pass = n_fail = 0
VERSION = PROTOCOL_V2.detector_version
NAMES = ["C3", "C4", "Cz", "Pz", "P3", "P4", "O1", "O2", "F3", "T3"]


def check(name, cond, detail=""):
    global n_pass, n_fail
    n_pass, n_fail = n_pass + bool(cond), n_fail + (not cond)
    print(f"  {'✓' if cond else '✗'} {name}" + ("" if cond else f"  {str(detail)[:300]}"))


def guard(name, fn):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        check(name, False, f"{type(e).__name__}: {e}")


def _rec(d, sf=100.0, names=NAMES, stated=True, lazy=False):
    n = d.shape[1]
    r = EEGRecording(path=Path("/tmp/x.edf"), sfreq=sf, n_channels=len(names),
                     duration_s=n / sf, channel_names=list(names),
                     n_channels_in_file=len(names),
                     eeg_channel_indices=list(range(len(names))), format_name="syn",
                     channel_references=["A1"] * len(names) if stated else [],
                     channel_prefilters=["HP:0.5Hz"] * len(names) if stated else [])
    d = d.astype(np.float32)
    if lazy:
        spe = int(30.0 * sf)
        r._read_epoch_fn = lambda rec, ep, s=30.0: (
            d[:, ep * spe:(ep + 1) * spe] if (ep + 1) * spe <= n else None)
    else:
        r._full_data = d
    return r


def _spikes(n, sf, every=1.0, amp=180.0):
    x = np.zeros(n)
    k = -amp * np.exp(-0.5 * (np.arange(-8, 9) / 1.5) ** 2)
    for t in np.arange(1.0, n / sf - 1, every):
        i = int(t * sf)
        x[i - 8:i + 9] += k
    return x


def _summary(**kw):
    m = {"schema_version": 2, "available": True, "protocol": asdict(PROTOCOL_V2),
         "sfreq": 200.0, "reference": "A1", "acquisition_prefilter": "HP:0.5Hz",
         "window_complete": True,
         "metrics": {s: {"candidate_swi_pct": 50.0, "candidate_rate_per_min": 60.0,
                         "positive_seconds": 500, "valid_seconds": 1000,
                         "excluded_seconds": 0, "status": "measured"}
                     for s in ("N3", "NREM")}}
    m.update(kw)
    return m


def f1():
    """A strong focal field its neighbours share is not a broken contact."""
    sf, n = 100.0, 30000
    rng = np.random.RandomState(0)
    s = _spikes(n, sf)
    d = 3.0 * rng.randn(len(NAMES), n)
    for i, nm in enumerate(NAMES):
        d[i] += s * {"Pz": 1.0, "P3": 0.18, "P4": 0.18}.get(nm, 0.12)
    reg = build_event_register(_rec(d))
    check("1: focal discharges seen by the neighbours keep their electrode",
          reg.channel == "Pz" and len(reg.events) > 280, (reg.channel, len(reg.events)))
    d[NAMES.index("Pz")] = 400.0 * rng.randn(n)
    reg = build_event_register(_rec(d))
    check("1: an equally loud but unrelated signal is still a broken contact",
          "Pz" in reg.unusable_channel_names, reg.unusable_channel_names)


def f2():
    sf = 250.025
    n = int(sf * 300)
    rng = np.random.RandomState(1)
    d = 10.0 * rng.randn(len(NAMES), n)
    d[NAMES.index("Pz")] = 900.0 * rng.randn(n)
    reg = build_event_register(_rec(d, sf, lazy=True))
    check("2: electrode check runs at a fractional sampling rate",
          "Pz" in reg.unusable_channel_names, reg.unusable_channel_names)
    ramp = np.tile(np.arange(n, dtype=float), (len(NAMES), 1))
    seg, off = read_span(_rec(ramp, sf, lazy=True), [0], 7501, 7502)
    check("2: lazy span returns the sample asked for", seg[0, off] == 7501, seg)


def f3():
    from src.analyses.bursts import compute_sustained_bursts
    from src.analyses.synchrony import compute_synchrony
    sf, n = 100.0, 60000                       # 20 epochs
    rng = np.random.RandomState(2)
    d = 5.0 * rng.randn(len(NAMES), n)
    pz = _spikes(n, sf, every=0.5)
    pz[:6000] = 0
    pz[12000:] = 0                              # events only in epochs 2-3
    d[NAMES.index("Pz")] += pz
    d[NAMES.index("P3")] += 0.4 * pz              # a real field reaches both sides
    d[NAMES.index("P4")] += 0.4 * pz
    d[NAMES.index("C3"), 6000:12000] = 900.0 * rng.randn(6000)   # loose for 10 %
    r = _rec(d)
    reg = build_event_register(r)
    check("3: (setup) C3 stays usable overall", "C3" not in reg.unusable_channel_names)
    b = compute_sustained_bursts(r, 0, 20, register=reg)
    check("3: a contact loose during the burst cannot be its peak channel",
          b.longest_bursts and b.longest_bursts[0].peak_channel == "Pz",
          b.longest_bursts[:1])
    s = compute_synchrony(r, 0, 20, register=reg)
    check("3: ... nor count as involved", s.median_channels_per_event == 1,   # neighbours stay below 50 µV
          s.median_channels_per_event)


def f4():
    from src.analyses.synchrony import compute_synchrony
    sf, n = 100.0, 30000
    d = 5.0 * np.random.RandomState(3).randn(len(NAMES), n)
    d[NAMES.index("Pz")] += _spikes(n, sf)
    d[NAMES.index("P3")] += 0.4 * _spikes(n, sf)
    d[NAMES.index("P4")] += 0.4 * _spikes(n, sf)
    d[NAMES.index("O2"), ::50] = np.nan
    try:
        s = compute_synchrony(_rec(d), 0, 10)
        check("4: unreadable spread is not 'no events'",
              s.dominant_pattern != "no_events", s.dominant_pattern)
    except ValueError as e:
        check("4: unreadable spread is not 'no events'", "spread" in str(e), e)


def _text(data):
    from pypdf import PdfReader
    return re.sub(r"\s+", " ", " ".join(
        p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages))


def f5():
    from src.reports.pdf import build_doctor_pdf, build_parent_pdf
    old = {"swi": {"csws_criterion_met": False, "swi_n3_only_pct": 0.0,
                   "swi_per_stage_pct": {"N3": 0.0}, "minutes_per_stage": {"N3": 60}},
           "clinical_impression": "Reassuring background.",
           "negative_findings": ["No CSWS pattern"],
           "pattern_recognition": {"csws_risk_score": 0.1,
                                   "sleep_activation": {"activation_ratio": 0.2}}}
    t = _text(build_doctor_pdf(old, variant="KCNQ3")) + _text(build_parent_pdf(old))
    bad = [w for w in ("NICHT erfüllt", "not met", "Reassuring", "No CSWS pattern",
                       "atypisch günstig") if w in t]
    check("5: archived findings carry no clinical all-clear into a PDF", not bad, bad)


def f6():
    from src.comparison.longitudinal import compare_recordings
    a, b = ({"morphology": {"per_channel": {"Pz": k}, "events_per_minute": 1.0},
             "sleep_architecture": {"total_recording_time_h": 1.0}} for k in (600, 60))
    d = compare_recordings(a, b, "2026-01-01", "2026-02-01")
    check("6: per-channel counts pass the comparison gate too",
          d.mean_spike_rate_delta_pct is None, d.mean_spike_rate_delta_pct)


def f7():
    from src.comparison.compare import compare_findings

    def f(n, h):
        return {"measurement_v2_summary": _summary(), "bursts": {
            "detector_version": VERSION, "n_bursts": n, "n_bursts_10s_or_longer": n,
            "max_duration_s": 12.0, "search_window_hours": h, "valid_seconds": int(h * 3600)}}
    ds = {d["key"]: d for d in compare_findings(f(480, 8.0), f(60, 1.0))["deltas"]}
    check("7: equal bursts per hour are not a decrease",
          all(ds[k]["comparable"] and ds[k]["absolute_change"] == 0
              for k in ("n_bursts", "n_bursts_10s_or_longer")),
          {k: ds[k]["absolute_change"] for k in ds})


def f8():
    from src.longitudinal.biomarker import track_spike_rate
    n = 30000

    def one(ch, every):
        d = 3.0 * np.random.RandomState(4).randn(1, n)
        d[0] += _spikes(n, 100.0, every)
        return _rec(d, names=[ch])
    t = track_spike_rate([(one("Pz", 0.6), "a", 5.0, None), (one("Cz", 6.0), "b", 6.0, None)])
    check("8: no slope or direction across different electrodes",
          t.slope_per_year is None and t.direction not in ("falling", "rising", "stable"),
          (t.slope_per_year, t.direction))


def _entries(k, **kw):
    from src.longitudinal.storage import StoredEntry
    out = []
    for i in range(k):
        m = _summary(**kw)
        m["metrics"]["N3"]["candidate_rate_per_min"] = 100.0 - 10 * i
        out.append(StoredEntry(recording_date=f"2026-{i + 1:02d}-01", label=str(i),
                               findings={"measurement_v2_summary": m}))
    return out


def f9():
    from src.longitudinal.diary import DiaryEntry
    from src.longitudinal.word_correlation import compute_word_correlation
    diary = [DiaryEntry(date=f"2026-{i + 1:02d}-01", word_count=10 + 10 * i) for i in range(8)]
    m = ["candidate_rate_n3_per_min"]
    r = compute_word_correlation(_entries(8, reference=None), diary, m).metric_correlations[0]
    check("9: incomparable nights give no correlation and no significance",
          r.spearman_rho is None and r.p_value is None and not r.statistically_conclusive, r)
    r = compute_word_correlation(_entries(8), diary, m).metric_correlations[0]
    check("9: comparable nights still do", r.spearman_rho == -1.0, r.spearman_rho)


def f10():
    from src.longitudinal.trends import series_comparable
    e = _entries(2)
    e[1].findings["measurement_v2_summary"]["window_complete"] = False
    e[1].findings["measurement_v2_summary"]["metrics"]["N3"]["valid_seconds"] = 240
    check("10: a night the gate rejects is not joined in the chart",
          not series_comparable(e, "candidate_rate_n3_per_min")[0])


def f11():
    x = np.full(1000, np.nan)
    x[300:600] = 5.0 * np.random.RandomState(5).randn(300)
    bins, _ = build_second_bins(x, 100.0, ["N3"], 30.0, 0, 10)
    check("11: seconds the detector never saw are not measured zeros",
          not any(b.valid for b in bins), [b.second_index for b in bins if b.valid])


def f12():
    from src.registry import deid
    from tests.test_registry import _good_consent, _good_findings, _good_input
    f = _good_findings()
    f["morphology"] = {"events_per_minute": 111.0, "pct_complex_spike_wave": 3.0}
    f["swi"] = {"swi_per_stage_pct": {"N3": 0.0}, "csws_criterion_met": False}
    out = deid.build_submission(findings=f, user_input=_good_input(),
                                consent=_good_consent(), tool_version="0.20.0")["findings"]
    bad = [k for k in out if k.startswith(("swi", "csws", "activ", "morph", "ied", "spike"))]
    check("12: unversioned spike fields are not submitted to the cohort", not bad, bad)
    check("12: ... while the other findings still are", len(out) > 0, out)


def f13():
    from src.ai.prompt import sanitize_findings_for_ai
    old = {"morphology": {"events_per_minute": 111.0}, "bursts": {"n_bursts": 3},
           "state_split": {"activation_factor": 0.2},
           "synchrony": {"n_events_analyzed": 5}, "ied_ml": {"rate_per_minute": 1.0},
           "background": {"delta_pct": 50.0}}
    check("13: the AI gets no spike value without the current detector's stamp",
          set(sanitize_findings_for_ai(old)) == {"background"}, sanitize_findings_for_ai(old))
    new = {"morphology": {"events_per_minute": 111.0, "detector_version": VERSION}}
    check("13: current values still reach it", "morphology" in sanitize_findings_for_ai(new))


# ─── second review, of the fixes themselves (failed on 0d02f22) ─────────────
def g1():
    """Two contacts sharing one artefact must not vouch for each other."""
    n = 30000
    rng = np.random.RandomState(0)
    d, a = 5.0 * rng.randn(len(NAMES), n), rng.randn(n)
    d[NAMES.index("Pz")], d[NAMES.index("P3")] = 50 * a, 10 * a
    reg = build_event_register(_rec(d))
    check("g1: artefact shared with one other contact is no proof of a good one",
          "Pz" in reg.unusable_channel_names, reg.unusable_channel_names)
    d = 3.0 * rng.randn(len(NAMES), n)
    for i, nm in enumerate(NAMES):
        d[i] += _spikes(n, 100.0) * {"Pz": 1.0, "P3": 0.18, "P4": 0.18}.get(nm, 0.12)
    reg = build_event_register(_rec(d))
    check("g1: a loud electrode that is kept is marked uncertain",
          reg.channel == "Pz" and reg.uncertain, (reg.channel, reg.uncertain))
    from src.measurement_v2 import explain_reasons, recording_reasons
    r = recording_reasons(_summary(electrode_uncertain=True), _summary())
    check("g1: ... and blocks comparisons with a readable reason",
          r and "electrode" in explain_reasons(r), r)


def g3():
    d = 5.0 * np.random.RandomState(1).randn(len(NAMES), 60000)
    r = _rec(d)
    reg = build_event_register(r)
    c3 = NAMES.index("C3")
    reg.bad_epochs[c3] = np.zeros(20, dtype=bool)
    reg.bad_epochs[c3][3] = True
    check("g3: a loose contact inside the filter margin counts too",
          c3 not in reg.usable_channels(r, 8950, 8960, margin_s=2.0)
          and c3 in reg.usable_channels(r, 7000, 7010, margin_s=2.0))


def g5():
    from src.reports.score_report import build_score_report
    from streamlit.testing.v1 import AppTest
    rep = build_score_report({"swi": {"swi_n3_only_pct": 0.0, "csws_criterion_met": False}})
    check("g5: SCORE text gives no all-clear from an archived verdict",
          "below CSWS" not in str(rep.sections), rep.sections)
    old = {"clinical_impression": "OLDTEXT", "negative_findings": ["OLDNEG"],
           "score_report": {"sections": {"X": ["OLDSCORE"]}, "impression": [], "notes": []}}
    for mode, key in (("quickstart", "qs_findings"), ("single", "single_findings")):
        at = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"),
                               default_timeout=120)
        at.session_state["language"] = "en"
        for k, v in {key: old, "qs_findings_age": 5, "qs_findings_variant": "",
                     "qs_rec_path": ""}.items():
            at.session_state[k] = v
        at.run()
        at.sidebar.radio[0].set_value(mode).run()
        t = " ".join(str(e.value) for k in ("markdown", "info") for e in getattr(at, k))
        check(f"g5: {mode} shows no archived clinical text",
              not at.exception and "OLD" not in t, at.exception or t[:200])


def g6():
    from src.comparison.longitudinal import compare_recordings
    a, b = ({"measurement_v2_summary": _summary(), "morphology": {"per_channel": {"Pz": k}},
             "sleep_architecture": {"total_recording_time_h": 1.0}} for k in (600, 60))
    d = compare_recordings(a, b, "2026-01-01", "2026-02-01")
    check("g6: unstamped per-channel counts are not used at all",
          d.mean_spike_rate_delta_pct != -90.0 and not d.spike_rate_per_channel,
          d.mean_spike_rate_delta_pct)


def g7():
    from src.comparison.compare import compare_findings
    from src.longitudinal.trends import series_comparable
    f = lambda k, sec: {"measurement_v2_summary": _summary(), "bursts": {   # noqa: E731
        "detector_version": VERSION, "n_bursts": k, "n_bursts_10s_or_longer": k,
        "max_duration_s": 5.0, "valid_seconds": sec, "valid_hours": round(sec / 3600, 3)}}
    d = {x["key"]: x for x in compare_findings(f(1, 12), f(2, 24))["deltas"]}["n_bursts"]
    check("g7: equal rates are equal without rounded hours",
          d["comparable"] and d["absolute_change"] == 0, d)
    e = _entries(2)
    for i, x in enumerate(e):
        x.findings.update(f(10, 3600 * (1 + 7 * i)))
    check("g7: raw burst counts are never joined over time",
          not series_comparable(e, "bursts_10s_count")[0])


def g8():
    from src.longitudinal.biomarker import track_spike_rate
    recs = []
    for k in (1.0, 3.0):
        d = 3.0 * np.random.RandomState(4).randn(1, 60000)
        d[0] += _spikes(60000, 100.0, k)
        r = _rec(d, names=["Pz"])
        r.channel_references, r.channel_prefilters = [""], [""]
        recs.append((r, str(k), 5.0 + k, None))
    check("g8: an empty reference is an unknown one",
          track_spike_rate(recs).direction == "not_comparable")


def g9():
    from src.longitudinal.diary import DiaryEntry
    from src.longitudinal.word_correlation import compute_word_correlation
    diary = [DiaryEntry(date=f"2026-{i + 1:02d}-01", word_count=10 + 10 * i) for i in range(8)]
    e = _entries(8)
    extra = _entries(1, reference=None)[0]
    extra.recording_date = "2030-01-01"
    r = compute_word_correlation(e + [extra], diary, ["candidate_rate_n3_per_min"])
    check("g9: a night without a word count does not block the others",
          r.metric_correlations[0].spearman_rho == -1.0,
          r.metric_correlations[0].interpretation)


def g13():
    from src.ai.prompt import sanitize_findings_for_ai
    got = sanitize_findings_for_ai({
        "morphology": {"events_per_minute": 1.0, "detector_version": VERSION},
        "ied_ml": {"rate_per_minute": 9.0}})
    check("g13: IED values need their own stamp", "ied_ml" not in got, got)


# ─── third review (failed on 6dc1492) ───────────────────────────────────────
def h1():
    """Uncertain only in the measured hour of a long recording is still uncertain."""
    from src.analyses.sleep_stages import SleepStageResult
    from src.measurement_v2 import measure, recording_reasons, summarize_measurement
    ep, n = 720, 720 * 3000
    d = (3 * np.random.RandomState(0).randn(len(NAMES), n)).astype(np.float32)
    a, b = 120 * 3000, 240 * 3000
    s = _spikes(b - a, 100.0)
    for i, nm in enumerate(NAMES):
        d[i, a:b] += (s * {"Pz": 1.0, "P3": 0.18, "P4": 0.18}.get(nm, 0.12)).astype(np.float32)
    r = _rec(d)
    reg = build_event_register(r)
    st = SleepStageResult(
        epoch_labels=["W"] * 120 + ["N3"] * 120 + ["W"] * 480, epoch_seconds=30.0,
        confidence="heuristic", stage_minutes={}, sleep_efficiency_pct=0.0,
        n_nrem_cycles_estimated=1, channel_used="C3", method="yasa")
    m = summarize_measurement(measure(r, st, register=reg))
    check("h1: the flag reaches register and summary, with the number of segments",
          reg.uncertain and reg.n_uncertain_epochs == 120 and m["electrode_uncertain"],
          (reg.uncertain, m["electrode_uncertain"]))
    check("h1: ... and blocks the comparison",
          any("uncertain" in x for x in recording_reasons(m, _summary())))
    quiet = build_event_register(_rec(3 * np.random.RandomState(1).randn(len(NAMES), 30000)))
    check("h1: an ordinary recording is not flagged", not quiet.uncertain)


def h2():
    from src.measurement_v2 import withdraw_locked
    from src.reports.pdf import build_doctor_pdf, build_parent_pdf
    check("h2: an empty section stays empty", withdraw_locked({"state_split": {}})["state_split"] == {})
    for ss in ({}, {"channel": "Pz"}):
        t = _text(build_parent_pdf({"state_split": ss})) + _text(build_doctor_pdf({"state_split": ss}))
        check(f"h2: no invented 0.0x for {ss}", "0.0×" not in t, t[:300])


for fn in [globals()[f"f{k}"] for k in range(1, 14)] + [g1, g3, g5, g6, g7, g8, g9, g13, h1, h2]:
    guard(f"{fn.__name__}: ran", fn)

print(f"\n{'=' * 60}\n  PASS: {n_pass}\n  FAIL: {n_fail}\n{'=' * 60}")
if n_fail:
    sys.exit(1)
