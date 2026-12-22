"""One night through EVERY output — the check that was missing in v0.19.

v2 was measured correctly while both PDFs, the comparison and the history still
read the old counter: a child at 4 discharges/s got "0 % of deep sleep affected"
and 111 → 0/min "improved". Unit tests on the measurement module cannot see
that, so this file runs two synthetic nights (2.5/s, then 4/s — a clear
worsening) through the runner and reads what a person would read.
"""
from __future__ import annotations

import io
import os
import re
import sys
import tempfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ["MPLBACKEND"] = "Agg"          # AppTest renders off the main thread
os.environ["KCNQ3_LENS_DATA"] = tempfile.mkdtemp(prefix="kcnq3_e2e_")
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

import src.runner as R
from src.analyses.sleep_stages import SleepStageResult
from src.comparison.compare import compare_findings
from src.comparison.longitudinal import compare_recordings
from src.longitudinal.diary import DiaryEntry
from src.longitudinal.storage import StoredEntry, load_all_entries, save_entry
from src.longitudinal.treatment_response import (
    compute_treatment_response, render_treatment_response_md,
)
from src.longitudinal.trends import build_trends_table, get_metric_series, series_comparable
from src.measurement_v2 import build_event_register
from src.readers.base import EEGRecording
from src.reports.pdf import build_doctor_pdf, build_parent_pdf

n_pass = n_fail = 0


def check(name, cond, detail=""):
    global n_pass, n_fail
    n_pass, n_fail = n_pass + bool(cond), n_fail + (not cond)
    print(f"  {'✓' if cond else '✗'} {name}" + ("" if cond else f"  {str(detail)[:400]}"))


SF, SECS = 100.0, 4200
NAMES = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "Cz", "Pz", "P3", "P4", "O1", "O2", "Fz"]
N_EP = SECS // 30


def _stages(rec, **_k):
    """Fixed hypnogram: staging is not what is tested here."""
    return SleepStageResult(
        epoch_labels=["W"] * 10 + ["N3"] * (N_EP - 10), epoch_seconds=30.0,
        confidence="heuristic",
        stage_minutes={"W": 5.0, "N1": 0.0, "N2": 0.0, "N3": (N_EP - 10) / 2,
                       "REM": 0.0, "UNK": 0.0},
        sleep_efficiency_pct=90.0, n_nrem_cycles_estimated=1, channel_used="Cz",
        method="yasa")


def _night(rate, broken=(), stated=True, seed=7):
    n = int(SF * SECS)
    rng = np.random.RandomState(seed)
    t = np.arange(n) / SF
    d = 10.0 * rng.randn(len(NAMES), n) + 30.0 * np.sin(2 * np.pi * 1.5 * t)
    kern = -180.0 * np.exp(-0.5 * (np.arange(-8, 9) / 1.5) ** 2)
    for c in np.arange(300, SECS - 1, 1.0 / rate):
        i = int(c * SF)
        d[:, i - 8:i + 9] += kern
    for nm in broken:
        d[NAMES.index(nm)] = 1500.0 * rng.randn(n)
    rec = EEGRecording(
        path=Path("/tmp/Jane_Doe.edf"), sfreq=SF, n_channels=len(NAMES),
        duration_s=float(SECS), channel_names=list(NAMES),
        n_channels_in_file=len(NAMES), eeg_channel_indices=list(range(len(NAMES))),
        format_name="synthetic",
        channel_references=["A1"] * len(NAMES) if stated else [],
        channel_prefilters=["HP:0.5Hz"] * len(NAMES) if stated else [])
    rec._full_data = d.astype(np.float32)
    return rec


def _run(rec):
    return R.run_all_analyses(rec, sleep_start_epoch=10, sleep_end_epoch=N_EP,
                              wake_epoch_indices=list(range(10)), age_years=6.0)


def _pdf_text(data):
    from pypdf import PdfReader
    raw = " ".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages)
    return re.sub(r"\s+", " ", raw)


R.compute_sleep_stages = _stages
print("\n── two nights, 2.5/s then 4/s ──")
lo, hi = _run(_night(2.5)), _run(_night(4.0))

# ── 1. every module reports the same, rising burden ─────────────────────────
GET = {
    "v2 rate N3": lambda f: f["measurement_v2_summary"]["metrics"]["N3"]["candidate_rate_per_min"],
    "morphology rate": lambda f: f["morphology"]["events_per_minute"],
    "NREM rate (state split)": lambda f: f["state_split"]["nrem_rate_per_min"],
    "time-of-night peak": lambda f: f["time_of_night"]["peak_count_per_min"],
}
for name, get in GET.items():
    a, b = get(lo), get(hi)
    check(f"{name}: 150 → 240/min", abs(a - 150) < 5 and abs(b - 240) < 8, f"{a} → {b}")
check("continuous activity is one long burst, not zero bursts",
      hi["bursts"]["max_duration_s"] > 3000, hi["bursts"])
check("spread analysis has events at 4/s", hi["synchrony"]["n_events_analyzed"] > 0,
      hi["synchrony"])
check("the withdrawn v1 index is not computed any more",
      "swi" not in hi and "swi_legacy" not in hi)
check("the self-normalising sharp-spike rate is withdrawn",
      hi["sharp_spikes"].get("available") is False)
check("no analysis failed", not hi["errors"], hi["errors"])

# ── 2. what the PDFs say ────────────────────────────────────────────────────
doc = _pdf_text(build_doctor_pdf(hi, age_years=6, variant="KCNQ3 p.Arg227Gln"))
par = _pdf_text(build_parent_pdf(hi, age_years=6, variant="KCNQ3 p.Arg227Gln"))
check("doctor PDF: N3 with numerator, denominator and rate",
      re.search(r"100\.0 % \(\d+ of \d+ s\), 2[34]\d\.\d/min", doc), doc[:600])
check("doctor PDF: no CSWS all-clear",
      "NICHT erfüllt" not in doc and "not met" not in doc and "günstig ✓" not in doc)
check("doctor PDF: describes the method that was really used",
      "6×MAD" not in doc and "at least 50 µV" in doc)
check("parent PDF: 100% of seconds, 240 per minute",
      "100% of seconds" in par and re.search(r"2[34]\d per minute", par), par[:900])
check("parent PDF: never '0% of deep sleep' for a child at 4/s",
      "0% of deep sleep affected" not in par and "legacy" not in par.lower())

# ── 3. comparison ───────────────────────────────────────────────────────────
cmp_ = compare_findings(lo, hi)
by = {d["key"]: d for d in cmp_["deltas"]}
check("pre/post: rate increased by 90/min",
      abs((by["candidate_rate_n3"]["absolute_change"] or 0) - 90) < 8
      and by["candidate_rate_n3"]["numeric_direction"] == "increased",
      by.get("candidate_rate_n3"))
check("pre/post: nothing is called improved or worsened",
      {d["direction"] for d in cmp_["deltas"]} == {"not_evaluable"})
check("pre/post: kurtosis, which falls with burden, is not compared",
      not any("kurtosis" in d["name"].lower() for d in cmp_["deltas"]))
pair = compare_recordings(lo, hi, "2026-01-01", "2026-06-01")
check("pairwise: about +60 %, not 'essentially unchanged'",
      pair.mean_spike_rate_delta_pct is not None
      and 50 < pair.mean_spike_rate_delta_pct < 70, pair.mean_spike_rate_delta_pct)

# ── 4. history, through the real database ───────────────────────────────────
for f, d in ((lo, "2026-01-01"), (hi, "2026-06-01")):
    save_entry(StoredEntry(recording_date=d, label=d, findings=f,
                           metadata={"age_years": 6.0}))
entries = load_all_entries()
_, vals = get_metric_series(entries, "candidate_rate_n3_per_min")
check("history: the active series rises", len(vals) == 2 and vals[1] > vals[0] + 80, vals)
check("history: equal, stated conditions may be joined",
      series_comparable(entries, "candidate_rate_n3_per_min") == (True, ""),
      series_comparable(entries, "candidate_rate_n3_per_min"))
diary = [DiaryEntry(date="2026-03-01", medication_change="change")]
md = render_treatment_response_md(compute_treatment_response(entries, diary))
row = next(l for l in md.splitlines() if "candidate_rate_n3" in l)
check("treatment view: +90/min, direction withheld",
      "+9" in row or "+8" in row and "withheld" in row, row)

# ── 5. an archived v1 night next to a new one ───────────────────────────────
old = StoredEntry(recording_date="2025-01-01", label="old", findings={
    "morphology": {"events_per_minute": 111.0}, "swi": {"swi_n3_only_pct": 90.5},
    "bursts": {"n_bursts_10s_or_longer": 3}})
mixed = [old] + entries
check("history: v1 values never enter the active series",
      get_metric_series(mixed, "spike_rate_per_min")[1][0] != 111.0
      and get_metric_series(mixed, "spike_rate_per_min", legacy=True)[1] == [111.0])
table = build_trends_table(mixed)
check("trends table: v1 sits in its own legacy column",
      table[0]["spike_rate_per_min"] is None
      and table[0]["legacy_v1_spike_rate_per_min"] == 111.0, table[0])
old_cmp = compare_findings(old.findings, hi)
check("pre/post: v1 night against v2 night gives no spike row",
      not any(d["key"] in ("events_per_minute", "candidate_rate_n3")
              for d in old_cmp["deltas"]), old_cmp["deltas"])

# ── 6. unknown recording conditions ─────────────────────────────────────────
print("\n── reference not stated in the file ──")
import copy
ulo, uhi = copy.deepcopy(lo), copy.deepcopy(hi)
for f in (ulo, uhi):
    f["measurement_v2_summary"]["reference"] = None
u = {d["key"]: d for d in compare_findings(ulo, uhi)["deltas"]}["candidate_rate_n3"]
check("both values are shown, the difference is withheld with a reason",
      u["pre_value"] and u["post_value"] and u["absolute_change"] is None
      and "reference" in u["blocked"], u)
upair = compare_recordings(ulo, uhi, "2026-01-01", "2026-06-01")
check("pairwise: no percentage, and no 'essentially unchanged'",
      upair.mean_spike_rate_delta_pct is None
      and not any("essentially unchanged" in h for h in upair.interpretation_hints),
      upair.interpretation_hints)

# ── 7. a detached electrode must not become a status epilepticus ────────────
print("\n── broken midline electrodes ──")
bad = _run(_night(0.2, broken=("Pz", "Cz", "Fz")))
m2 = bad["measurement_v2_summary"]
check("Pz is replaced and the replacement is named",
      m2["protocol"]["channel"] == "P3" and m2["channel_substituted_for"] == "Pz", m2)
check("the rate is the real 12/min, not the electrode's noise",
      abs(m2["metrics"]["N3"]["candidate_rate_per_min"] - 12) < 2, m2["metrics"]["N3"])
check("the broken electrodes are named in both PDFs",
      all("Pz" in t and "implausible" in t for t in (
          _pdf_text(build_doctor_pdf(bad)), _pdf_text(build_parent_pdf(bad)))))
check("a broken electrode is not listed as strongest location",
      not {"Pz", "Cz", "Fz"} & {c["name"] for c in bad["topography"]["top_channels"]})
check("another electrode blocks the subtraction",
      "electrodes" in {d["key"]: d for d in compare_findings(lo, bad)["deltas"]}[
          "candidate_rate_n3"]["blocked"])
reg = build_event_register(_night(4.0))
check("dense real activity on all channels is NOT mistaken for a broken contact",
      not reg.unusable_channels and reg.channel == "Pz", reg.unusable_channel_names)

# ── 7b. misstaged afternoon before the night ────────────────────────────────
from src.measurement_v2 import measure
_st = _stages(None)
_st.epoch_labels = ["W"] * 2 + ["N3"] * 3 + ["W"] * 15 + ["N2"] * 120
_m = measure(_night(1.0), _st, register=reg, sleep_start_epoch=18)
check("the measured hour starts inside the sleep window, not at a stray N3 before it",
      _m["requested_interval_s"][0] == 600.0, _m["requested_interval_s"])

# ── 8. what the app renders ─────────────────────────────────────────────────
print("\n── rendered app ──")
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parent.parent / "app.py")


def _page(at):
    out = []
    for kind in ("markdown", "caption", "warning", "info", "success", "metric", "error"):
        for el in getattr(at, kind, []):
            out += [str(getattr(el, a)) for a in ("label", "value") if getattr(el, a, None)]
    for df in at.dataframe:
        out.append(df.value.to_string())
    return " ".join(out)


def _app(mode, **state):
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["language"] = "en"
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    at.sidebar.radio[0].set_value(mode).run()
    return at


qs = _app("quickstart", qs_findings=bad, qs_findings_age=6, qs_findings_variant="KCNQ3",
          qs_rec_path="/tmp/none.edf")
pg = _page(qs)
check("Quick Start renders without exception", not qs.exception, qs.exception)
check("Quick Start shows the spike count and the electrode warning",
      "Possible spikes during sleep" in pg and "implausible" in pg, pg[:500])
sg = _app("single", single_findings=hi)
check("single view renders without exception", not sg.exception, sg.exception)
cp = _app("compare", compare_pre=lo, compare_post=hi, compare_result=cmp_)
pg = _page(cp)
check("compare view renders without exception", not cp.exception, cp.exception)
check("compare view shows the rate and no better/worse verdict",
      "Candidate rate, N3" in pg and "Improved" not in pg and "improved" not in pg, pg[:600])
lg = _app("longitudinal")
check("history view renders without exception", not lg.exception, lg.exception)
lc = _app("longitudinal_compare", longcmp_delta=upair)
pg = _page(lc)
check("pairwise view renders without exception", not lc.exception, lc.exception)
check("pairwise view explains the missing difference", "Change not calculated" in pg, pg[:500])

print(f"\n{'=' * 60}\n  PASS: {n_pass}\n  FAIL: {n_fail}\n{'=' * 60}")
if n_fail:
    sys.exit(1)
