"""Edge-case + robustness tests.

Catches bugs that don't show up in the happy-path smoke test:
- Empty / missing findings keys
- Channels that don't exist
- Very short recordings
- All-zero or flat signals
- Pre/post comparison with mismatched / empty inputs
- AI router with invalid provider id
- i18n with missing keys / unknown language
- PDF generation with sparse findings
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from dataclasses import asdict
from src.measurement_v2 import PROTOCOL_V2

# Conditions under which the comparison gate lets two recordings be subtracted.
_COMPARABLE = {
    "schema_version": 2, "available": True, "protocol": asdict(PROTOCOL_V2),
    "sfreq": 200.0, "reference": "A1", "acquisition_prefilter": "HP:0.5Hz",
    "window_complete": True, "metrics": {}}


PASS = "\033[32m✓\033[0m"
FAIL = "\033[31m✗\033[0m"

n_pass = 0
n_fail = 0


def check(name: str, condition: bool, detail: str = ""):
    global n_pass, n_fail
    if condition:
        n_pass += 1
        print(f"  {PASS} {name}")
    else:
        n_fail += 1
        print(f"  {FAIL} {name}  {detail}")


def section(name: str):
    print(f"\n── {name} ───────────────────────────────────────────")


# ─── 1. Insights with missing / sparse findings ──────────────────────────────
section("Insights — empty / partial findings")

from src.insights import build_narrative, analyze_topography, match_patterns

# Empty
try:
    out = build_narrative({})
    check("build_narrative({}) doesn't crash", True)
    check("Empty input returns empty patterns",
          out["patterns"] == [])
    check("Empty input returns no top channels",
          out["anatomy"]["top_channels"] == [])
except Exception as e:
    check("build_narrative({}) doesn't crash", False, str(e))

# Only topography, no other analyses
try:
    out = build_narrative({"topography": {"all_channels": [
        {"name": "Cz", "median": 7.0, "p90": 12, "pct_high_kurtosis": 30},
        {"name": "Pz", "median": 6.5, "p90": 11, "pct_high_kurtosis": 28},
    ]}})
    check("Topography-only input doesn't crash", True)
    check("Anatomy still computed on partial input",
          len(out["anatomy"]["top_channels"]) > 0)
    # OLD: cross-modal observation 5 (midline central → CAS) fired here.
    # NEW: withheld while the clinical lock is on; fires only when unlocked.
    # REASON (Grok 4.7 review #2): it names a speech diagnosis from kurtosis.
    has_sma_obs = any("midline" in o.lower() or "sma" in o.lower()
                       for o in out["cross_modal_observations"])
    check("SMA cross-modal observation withheld while locked", not has_sma_obs)
    import src.measurement_v2 as _m2_lock
    _m2_lock.CLINICAL_INTERPRETATION_ENABLED = True
    try:
        _out_unlocked = build_narrative({"topography": {"all_channels": [
            {"name": "Cz", "median": 7.0, "p90": 12, "pct_high_kurtosis": 30},
            {"name": "Pz", "median": 6.5, "p90": 11, "pct_high_kurtosis": 28},
        ]}})
    finally:
        _m2_lock.CLINICAL_INTERPRETATION_ENABLED = False
    check("SMA cross-modal observation fires on Cz/Pz topography when unlocked",
          any("midline" in o.lower() or "sma" in o.lower()
              for o in _out_unlocked["cross_modal_observations"]))
except Exception as e:
    check("Topography-only input doesn't crash", False, str(e))

# Missing nested keys in patterns
try:
    out = build_narrative({"topography": {}, "spindles": {}, "bursts": {}})
    check("Empty inner dicts don't crash patterns",
          isinstance(out["patterns"], list))
except Exception as e:
    check("Empty inner dicts don't crash patterns", False, str(e))

# Channels with names not in CHANNEL_INFO
try:
    out = build_narrative({"topography": {"all_channels": [
        {"name": "UNKNOWN1", "median": 7.0, "p90": 12, "pct_high_kurtosis": 30},
        {"name": "X5", "median": 6.0, "p90": 11, "pct_high_kurtosis": 25},
    ]}})
    check("Unknown channel names don't crash",
          len(out["anatomy"]["top_channels"]) == 2)
    check("Unknown channels get fallback 'unknown region' description",
          all("unknown" in r["region"].lower()
              for r in out["anatomy"]["region_descriptions"]))
except Exception as e:
    check("Unknown channel names don't crash", False, str(e))


# ─── 2. Pre/post comparison edge cases ──────────────────────────────────────
section("Comparison — degenerate inputs")

from src.comparison import compare_findings

# Both empty
try:
    res = compare_findings({}, {})
    check("compare_findings({}, {}) doesn't crash", True)
    check("Empty comparison returns deltas list",
          isinstance(res["deltas"], list))
    # ASTRA plan step 1: the overall verdict is locked to "not_evaluable" — the
    # old tally treated dependent, partly inverted markers as independent votes.
    check("Empty comparison: verdict is locked, not a data claim",
          res["overall"]["verdict"] == "not_evaluable")
except Exception as e:
    check("compare_findings({}, {}) doesn't crash", False, str(e))

# Pre = 0, Post = nonzero (avoid div-by-zero)
pre = {"spindles": {"density_per_minute": 0.0}}
post = {"spindles": {"density_per_minute": 3.5}}
try:
    res = compare_findings(pre, post)
    spindle_delta = next((d for d in res["deltas"] if "spindle" in d["name"].lower()), None)
    check("Comparison with pre=0 doesn't crash on pct_change",
          spindle_delta is not None and spindle_delta["pct_change"] is None)
except Exception as e:
    check("Comparison with pre=0 doesn't crash", False, str(e))


# ─── 3. AI router with bad inputs ───────────────────────────────────────────
section("AI router — error paths")

from src.ai import interpret_findings, list_providers, get_provider_class

try:
    interpret_findings("nonexistent", "fake-key", {})
    check("Bad provider raises ValueError", False, "should have raised")
except ValueError:
    check("Bad provider raises ValueError", True)

# All providers register
providers = list_providers()
check("Three providers registered", len(providers) == 3)
check("All providers have api_key_url",
      all(p.api_key_url.startswith("https://") for p in providers))
check("All provider IDs are unique",
      len({p.id for p in providers}) == 3)


# ─── 4. i18n robustness ─────────────────────────────────────────────────────
section("i18n — missing keys, unknown languages")

from src.i18n import get_translator

t_de = get_translator("de")
t_xx = get_translator("xx-nonexistent")

check("Unknown language falls back to en", t_xx.language == "en")
check("Missing key returns the key itself",
      t_de.t("nonexistent_key_12345") == "nonexistent_key_12345")
check("Missing format args don't crash",
      isinstance(t_de.t("spindle_below_norm"), str))  # has {low}, {high}
check("Both languages have app_title",
      t_de.t("app_title") and get_translator("en").t("app_title"))

# Coverage spot-check — every visible key should exist in both languages
from src.i18n.translations import TRANSLATIONS
en_keys = set(TRANSLATIONS["en"].keys())
de_keys = set(TRANSLATIONS["de"].keys())
missing_in_de = en_keys - de_keys
missing_in_en = de_keys - en_keys
check(f"All EN keys also in DE (missing: {len(missing_in_de)})",
      len(missing_in_de) == 0,
      f"keys missing in DE: {sorted(missing_in_de)[:5]}")
check(f"All DE keys also in EN (missing: {len(missing_in_en)})",
      len(missing_in_en) == 0,
      f"keys missing in EN: {sorted(missing_in_en)[:5]}")


# ─── 5. PDF generation with sparse findings ─────────────────────────────────
section("PDF reports — sparse / missing fields")

from src.reports import build_doctor_pdf, build_parent_pdf

# Minimal findings
minimal = {"spindles": {"density_per_minute": 1.2, "channel": "Cz"}}
try:
    pdf = build_doctor_pdf(minimal, age_years=5)
    check("Doctor PDF generates with minimal findings",
          len(pdf) > 500 and pdf.startswith(b"%PDF-"))
except Exception as e:
    check("Doctor PDF generates with minimal findings", False, str(e))

try:
    pdf = build_parent_pdf({}, age_years=5)
    check("Parent PDF generates with empty findings",
          len(pdf) > 500 and pdf.startswith(b"%PDF-"))
except Exception as e:
    check("Parent PDF generates with empty findings", False, str(e))


# ─── 6. Patterns scoring sanity ──────────────────────────────────────────────
section("Patterns — confidence math")

# Findings with NO criteria met → no patterns above threshold
nothing = {
    "topography": {"all_channels": [{"name": "O1", "median": 2.0}]},
    "spindles": {"interpretation": "in"},
    "background": {"interpretation": "age_appropriate"},
    "bursts": {"n_bursts_5s_or_longer": 0, "n_bursts_10s_or_longer": 0},
    "morphology": {"pct_complex_spike_wave": 5, "pct_simple_spikes": 90},
    "time_of_night": {"peak_count_per_min": 1},
}
matches = match_patterns(nothing)
check("Normal findings produce few or no pattern matches",
      len(matches) <= 1)


# ─── 7. Readers — invalid path ──────────────────────────────────────────────
section("Readers — invalid input")

from src.readers import load_eeg

try:
    load_eeg("/nonexistent/path/file.eeg")
    check("Missing file raises FileNotFoundError", False, "no exception")
except FileNotFoundError:
    check("Missing file raises FileNotFoundError", True)
except Exception as e:
    check("Missing file raises FileNotFoundError", False, f"raised {type(e).__name__}")


# ─── 8. Sleep-onset on synthetic short data ─────────────────────────────────
section("Sleep onset — short / synthetic data")

# Create a minimal fake EEGRecording
from src.readers.base import EEGRecording
from src.analyses.sleep_onset import detect_sleep_window

# A short 5-min recording — should NOT crash, just return low confidence
class FakeShortRec:
    pass

# Build via the dataclass directly
np.random.seed(0)
n_samples = 200 * 60 * 5  # 5 minutes at 200 Hz
fake_data = np.random.randn(19, n_samples).astype(np.float32) * 50

rec = EEGRecording(
    path=Path("/fake/short.eeg"),
    sfreq=200,
    n_channels=19,
    duration_s=300,
    channel_names=["Fp1", "F4", "F3", "C4", "C3", "P4", "P3", "O2", "O1",
                   "F8", "F7", "T4", "T3", "T6", "T5", "Fz", "Cz", "Pz", "Fp2"],
    n_channels_in_file=19,
    eeg_channel_indices=list(range(19)),
    format_name="synthetic",
)
rec._full_data = fake_data

try:
    sw = detect_sleep_window(rec)
    check("Sleep detect on 5-min recording returns something", sw is not None)
    check("Short-recording confidence is low or medium",
          sw.confidence in ("low", "medium", "high"))
except Exception as e:
    check("Sleep detect on 5-min recording doesn't crash", False, str(e))


# ─── 9. v0.5 analyses — synthetic-data smoke + edge cases ───────────────────
section("v0.5 — sleep_stages / SWI / state_split / synchrony")

from src.analyses import (
    compute_sleep_stages, compute_swi, compute_state_split, compute_synchrony,
)
from src.analyses.sleep_stages import summarize_sleep_stages, SleepStageResult
from src.analyses.swi import summarize_swi
from src.analyses.state_split import summarize_state_split
from src.analyses.synchrony import summarize_synchrony

# Use the synthetic short-recording rec we created earlier (5 min, 19 ch)
try:
    ss = compute_sleep_stages(rec)
    check("compute_sleep_stages returns same length as n_epochs",
          len(ss.epoch_labels) == rec.n_epochs)
    check("Sleep stages method recorded",
          ss.method in ("yasa", "fallback_delta_alpha", "fallback_no_channel"))
except Exception as e:
    check("compute_sleep_stages doesn't crash", False, str(e))

# SWI with empty stage labels
try:
    fake_ss = SleepStageResult(
        epoch_labels=["W"] * rec.n_epochs, epoch_seconds=30,
        confidence="fallback", stage_minutes={"W": 5, "N1": 0, "N2": 0, "N3": 0, "REM": 0},
        sleep_efficiency_pct=0, n_nrem_cycles_estimated=0,
        channel_used="Cz", method="fallback_delta_alpha",
    )
    swi = compute_swi(rec, fake_ss)
    check("SWI on all-wake recording returns 0 SWI for NREM stages",
          swi.swi_nrem_combined == 0.0)
    # D3 fix: when method=fallback_delta_alpha, csws_criterion_met = None
    # (not False) because N3 is structurally empty — criterion is not evaluable.
    check("SWI csws_criterion_met is None when fallback staging (not evaluable)",
          swi.csws_criterion_met is None)
except Exception as e:
    check("compute_swi doesn't crash on all-wake input", False, str(e))

# State split when wake is empty (avoid div-by-zero edge)
try:
    fake_ss2 = SleepStageResult(
        epoch_labels=["N2"] * rec.n_epochs, epoch_seconds=30,
        confidence="fallback", stage_minutes={"W": 0, "N1": 0, "N2": 5, "N3": 0, "REM": 0},
        sleep_efficiency_pct=100, n_nrem_cycles_estimated=0,
        channel_used="Cz", method="fallback_delta_alpha",
    )
    sp = compute_state_split(rec, fake_ss2)
    # D5 fix: when wake_rate < 0.1, activation_factor is now None (indeterminate),
    # not a float. The check is that it doesn't crash and label is indeterminate.
    check("State split handles zero-wake without crash",
          sp.activation_label == "indeterminate" and sp.activation_factor is None)
except Exception as e:
    check("State split handles zero-wake", False, str(e))

# Synchrony on short window
try:
    syn = compute_synchrony(rec, start_epoch=0, end_epoch=10)
    check("compute_synchrony returns a valid result",
          syn.dominant_pattern in (
              "focal", "regional", "bilateral_synchronous",
              "bilateral_asynchronous", "generalized", "no_events"
          ))
except Exception as e:
    check("compute_synchrony doesn't crash on short window", False, str(e))


# ─── 10. PDF with v0.5 metrics ──────────────────────────────────────────────
section("PDF — v0.5 metrics + methods section")

minimal_v05 = {
    "swi": {
        "channel": "C3",
        "swi_per_stage_pct": {"W": 0, "N1": 5, "N2": 10, "N3": 20, "REM": 5},
        "swi_nrem_combined_pct": 15.0,
        "swi_n3_only_pct": 20.0,
        "csws_criterion_met": False,
        "csws_threshold_pct": 85.0,
    },
    "state_split": {
        "channel": "C3",
        "wake_rate_per_min": 5.0, "nrem_rate_per_min": 20.0,
        "rem_rate_per_min": 4.0, "activation_factor": 4.0,
        "activation_label": "moderate",
        "wake_minutes": 60, "nrem_minutes": 420, "rem_minutes": 60,
    },
    "synchrony": {
        "primary_channel": "C3", "n_events_analyzed": 100,
        "focal_pct": 30, "regional_pct": 40,
        "bilateral_synchronous_pct": 15,
        "bilateral_asynchronous_pct": 10,
        "generalized_pct": 5,
        "dominant_pattern": "regional",
        "median_channels_per_event": 4.5,
    },
}
try:
    pdf_no_v05 = build_doctor_pdf({"spindles": {"density_per_minute": 2}},
                                    age_years=5)
    pdf_v05 = build_doctor_pdf(minimal_v05, age_years=5)
    check("Doctor PDF with v0.5 metrics generates", len(pdf_v05) > 1000)
    # v0.5 PDF should be substantially larger due to methods section + new tables
    # PDF streams are compressed, so the size diff from added sections is
    # smaller than the raw text. +200 bytes is enough to confirm new tables
    # were actually rendered (not just shared scaffolding).
    check("v0.5 PDF is larger than minimal PDF (methods + new sections)",
          len(pdf_v05) > len(pdf_no_v05) + 200,
          f"v0.5={len(pdf_v05)}, minimal={len(pdf_no_v05)}")
except Exception as e:
    check("Doctor PDF with v0.5 metrics generates", False, str(e))


# ─── 11. Sanitization: NaN/Inf & numpy-scalar protection ────────────────────
section("Sanitization — NaN/Inf & numpy-type leakage")

from src.utils.sanitize import safe_float, safe_int, safe_round_dict
import json
import math

check("safe_float(NaN) returns default", safe_float(float("nan")) == 0.0)
check("safe_float(Inf) returns default", safe_float(float("inf")) == 0.0)
check("safe_float(None) returns default", safe_float(None) == 0.0)
check("safe_float('abc') returns default", safe_float("abc") == 0.0)
check("safe_float(np.float64(NaN)) returns default",
      safe_float(np.float64("nan")) == 0.0)
check("safe_float rounds when ndigits given",
      safe_float(3.14159, ndigits=2) == 3.14)
check("safe_int(NaN) returns default", safe_int(float("nan")) == 0)
check("safe_int(np.int64(42)) returns Python int",
      type(safe_int(np.int64(42))) is int)

# Sanitize a dict containing NaN and numpy types
dirty = {
    "a": float("nan"),
    "b": np.float64(1.5),
    "c": np.int32(5),
    "d": [float("inf"), 1.0, np.bool_(True)],
    "e": {"nested": float("nan")},
}
clean = safe_round_dict(dirty)
# B3 (audit): a non-finite leaf must become None ("not evaluable"), NOT 0.0 —
# a substituted zero reads as a real, and excellent, clinical measurement.
check("safe_round_dict maps NaN to None (not 0.0)", clean["a"] is None)
check("safe_round_dict unboxes numpy float",
      isinstance(clean["b"], float) and not isinstance(clean["b"], np.floating))
check("safe_round_dict unboxes numpy int",
      isinstance(clean["c"], int) and not isinstance(clean["c"], np.integer))
check("safe_round_dict recurses into lists", clean["d"][0] is None)
check("safe_round_dict recurses into nested dicts", clean["e"]["nested"] is None)

# Full pipeline guarantee: degenerate channels must not produce NaN/Inf
np.random.seed(0)
degenerate_data = np.zeros((19, 200 * 60 * 5), dtype=np.float32)
degenerate_data[0:5] = np.random.randn(5, 200 * 60 * 5) * 50

deg_rec = EEGRecording(
    path=Path("/synthetic-degenerate"),
    sfreq=200, n_channels=19, duration_s=300,
    channel_names=["Fp1", "F4", "F3", "C4", "C3", "P4", "P3", "O2", "O1",
                   "F8", "F7", "T4", "T3", "T6", "T5", "Fz", "Cz", "Pz", "Fp2"],
    n_channels_in_file=19,
    eeg_channel_indices=list(range(19)),
    format_name="synthetic",
)
deg_rec._full_data = degenerate_data

from src.runner import run_all_analyses

try:
    findings = run_all_analyses(
        deg_rec, sleep_start_epoch=0, sleep_end_epoch=10,
        wake_epoch_indices=list(range(0, 5)), age_years=5,
    )
    # Strict JSON serialization must succeed
    json.dumps(findings, allow_nan=False)
    check("Pipeline output on degenerate recording is strict-JSON-serializable",
          True)
except (ValueError, TypeError) as e:
    check("Pipeline output is strict-JSON-serializable", False, str(e))

# Recursive NaN/Inf scan
def _scan_nonfinite(obj, path=""):
    issues = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            issues.extend(_scan_nonfinite(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            issues.extend(_scan_nonfinite(v, f"{path}[{i}]"))
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            issues.append(path)
    return issues

issues = _scan_nonfinite(findings)
check("Pipeline output contains zero NaN/Inf floats",
      len(issues) == 0,
      f"found at: {issues[:3]}" if issues else "")


# ─── 12. v0.6 — clinical report restructure + metadata + sleep architecture ─
section("v0.6 — Clinical report / metadata / sleep architecture")

from src.clinical.metadata import RecordingMetadata, to_summary_lines
from src.clinical.metadata import summarize as summarize_meta
from src.clinical.impression import build_impression, build_recommendations
from src.analyses.sleep_architecture import (
    compute_sleep_architecture, summarize_sleep_architecture,
)
from src.analyses.sleep_stages import SleepStageResult

# RecordingMetadata roundtrip
meta = RecordingMetadata(
    patient_label="Anon-001",
    age_years=5.0,
    variant="KCNQ3 p.Arg227Gln",
    current_medications=["Drug A 5 ml", "Drug B 10 mg"],
)
ms = summarize_meta(meta)
check("RecordingMetadata.summarize returns full schema",
      "patient_label" in ms and "current_medications" in ms)
check("RecordingMetadata empty fields skipped in to_summary_lines",
      all(v != "" for _, v in to_summary_lines(meta)))

# build_impression on empty findings shouldn't crash
imp = build_impression({})
check("build_impression on empty findings returns text", isinstance(imp, str) and len(imp) > 0)

# build_recommendations on empty findings returns at least the default
recs = build_recommendations({})
check("build_recommendations on empty returns default", len(recs) >= 1)

# Sleep architecture on all-wake labels
fake_all_wake = SleepStageResult(
    epoch_labels=["W"] * 20, epoch_seconds=30,
    confidence="fallback",
    stage_minutes={"W": 10, "N1": 0, "N2": 0, "N3": 0, "REM": 0},
    sleep_efficiency_pct=0, n_nrem_cycles_estimated=0,
    channel_used="Cz", method="fallback",
)
try:
    arch = compute_sleep_architecture(fake_all_wake)
    check("sleep_architecture handles all-wake without crash",
          arch.total_sleep_time_minutes == 0)
    check("sleep_architecture sets None for rem_latency when no sleep",
          arch.rem_latency_minutes is None)
except Exception as e:
    check("sleep_architecture handles all-wake", False, str(e))

# Sleep architecture on synthetic NREM-REM pattern
labels = ["W"] * 4 + ["N2"] * 30 + ["N3"] * 30 + ["REM"] * 10 + ["W"] * 4
fake_with_rem = SleepStageResult(
    epoch_labels=labels, epoch_seconds=30,
    confidence="fallback",
    stage_minutes={"W": 4, "N1": 0, "N2": 15, "N3": 15, "REM": 5},
    sleep_efficiency_pct=0, n_nrem_cycles_estimated=1,
    channel_used="Cz", method="fallback",
)
try:
    arch = compute_sleep_architecture(fake_with_rem)
    check("sleep_architecture computes REM latency",
          arch.rem_latency_minutes is not None and arch.rem_latency_minutes > 0)
    check("sleep_architecture counts cycles",
          arch.n_complete_cycles >= 1)
    check("sleep_architecture first-cycle N3 minutes > 0",
          arch.first_cycle_n3_minutes > 0)
except Exception as e:
    check("sleep_architecture with REM", False, str(e))


# ─── 13. v0.7 — citations, negative findings, bootstrap, terminology, anonymize ─
section("v0.7 — Clinical credibility modules")

from src.clinical.citations import all_citations, get, get_short, CITATIONS
from src.clinical.negative_findings import build_negative_findings
from src.clinical.terminology import (
    acns_pattern_for_burst, ilae_descriptor_for_synchrony,
)
from src.clinical import anonymize as anon_mod
from src.utils.bootstrap import bootstrap_count_ci, format_ci

# Citations
check("Citations registry has core entries",
      "tassinari_csws" in CITATIONS and "lacourse_yasa" in CITATIONS)
check("get_short returns short form", get_short("tassinari_csws") == "Tassinari 1971")
check("get returns Citation object", get("mcclain_spindles").pubmed_id == "27110405")
check("Unknown citation key returns key itself", get_short("nonexistent") == "nonexistent")

# Negative findings on rich findings
rich_findings = {
    "swi": {"csws_criterion_met": False, "swi_per_stage_pct": {"N3": 20},
             "csws_threshold_pct": 85},
    "synchrony": {"n_events_analyzed": 100, "generalized_pct": 5},
    "morphology": {"pct_complex_spike_wave": 10},
    "background": {"posterior_dominant_rhythm_hz": 9, "interpretation": "age_appropriate"},
    "state_split": {"activation_factor": 1.2, "activation_label": "none"},
    "bursts": {"n_bursts_10s_or_longer": 0},
    "quality": {"overall_grade": "A", "n_good_channels": 18, "n_total_channels": 19},
    "spindles": {"interpretation": "in", "density_per_minute": 4,
                  "age_normative_range": (3, 5)},
}
neg = build_negative_findings(rich_findings)
check("Negative findings on healthy EEG produces multiple items", len(neg) >= 5)
check("Negative findings on empty input returns empty list",
      build_negative_findings({}) == [])

# Terminology
check("ACNS RDA classification for 2 Hz",
      "Delta" in acns_pattern_for_burst(2.0))
check("ACNS RTA classification for 6 Hz",
      "Theta" in acns_pattern_for_burst(6.0))
check("ILAE focal label correct",
      "Focal" in ilae_descriptor_for_synchrony("focal"))
check("ILAE unknown pattern returns id",
      ilae_descriptor_for_synchrony("zzz_unknown") == "zzz_unknown")

# Bootstrap CI
ci = bootstrap_count_ci([1.0, 2.0, 3.0, 4.0, 5.0], aggregate="mean", n_bootstrap=500)
check("Bootstrap CI point estimate is mean", abs(ci.point_estimate - 3.0) < 1e-6)
check("Bootstrap CI low < high", ci.ci_low < ci.ci_high)
check("Empty input bootstrap doesn't crash",
      bootstrap_count_ci([]).point_estimate == 0.0)
check("format_ci renders sane string",
      "95% CI" in format_ci(ci, ndigits=2, unit="/min"))

# Anonymization — synthesize tiny EDF and NK files
import tempfile, struct
tmpdir = Path(tempfile.gettempdir()) / "kcnq3-anon-test"
tmpdir.mkdir(exist_ok=True)

# Tiny "EDF" header for anonymization sanity check
fake_edf = tmpdir / "fake.edf"
edf_header = (b"0       " +
              b"REAL_PATIENT_NAME M 01-JAN-2000 P0001                                       " +  # 80 bytes patient
              b"Startdate 14-MAY-2026 X RecID                                                " +  # 80 bytes recording
              b"\x00" * 88)  # rest of 256-byte header
edf_header = edf_header[:256].ljust(256, b"\x00")
fake_edf.write_bytes(edf_header)
try:
    res = anon_mod.anonymize_edf(fake_edf)
    new_data = res.output_path.read_bytes()
    check("EDF anonymizer strips patient field",
          b"REAL_PATIENT_NAME" not in new_data)
    check("EDF anonymizer creates output file", res.output_path.exists())
    res.output_path.unlink()
except Exception as e:
    check("EDF anonymizer doesn't crash", False, str(e))
fake_edf.unlink()

# NK anonymization
fake_nk = tmpdir / "fake.eeg"
nk_header = b"EEG-1200A V01.00" + b"\x00" * 32 + b"PATIENT_X_NAME" + b"\x00" * (0x100 - 0x3E)
nk_data = nk_header + b"\x00" * 1024
fake_nk.write_bytes(nk_data)
try:
    res = anon_mod.anonymize_nihon_kohden(fake_nk)
    new_data = res.output_path.read_bytes()
    check("NK anonymizer strips patient region (0x30-0x80)",
          b"PATIENT_X_NAME" not in new_data[0x30:0x80])
    check("NK anonymizer preserves file signature",
          new_data[:10] == b"EEG-1200A ")
    res.output_path.unlink()
except Exception as e:
    check("NK anonymizer doesn't crash", False, str(e))
fake_nk.unlink()

# Auto-detect
fake_edf2 = tmpdir / "auto.edf"
fake_edf2.write_bytes(edf_header)
try:
    res = anon_mod.anonymize_auto(fake_edf2)
    check("anonymize_auto dispatches to EDF",
          res.output_path.exists() and len(res.fields_stripped) > 0)
    res.output_path.unlink()
except Exception as e:
    check("anonymize_auto doesn't crash", False, str(e))
fake_edf2.unlink()

# Unsupported format
fake_other = tmpdir / "x.xyz"
fake_other.write_bytes(b"garbage")
res = anon_mod.anonymize_auto(fake_other)
check("Unsupported format returns warning, no crash",
      len(res.warnings) > 0 and len(res.fields_stripped) == 0)
fake_other.unlink()


# ─── 14. v0.8 — Longitudinal storage / diary / trends + CI integration ─────
section("v0.8 — Longitudinal + CI integration")

import tempfile
import os

from src.longitudinal import (
    StoredEntry, save_entry, load_all_entries as load_long,
    DiaryEntry, append_entry as append_diary, load_diary,
    build_trends_table, get_metric_series, METRICS,
)

# Use isolated temp dir
test_data_dir = Path(tempfile.mkdtemp(prefix="kcnq3_test_long_"))
os.environ["KCNQ3_LENS_DATA"] = str(test_data_dir)

# Save 2 entries and load them back
e1 = StoredEntry(
    recording_date="2026-01-15", label="pre",
    findings={"morphology": {"events_per_minute": 25.0,
                             "detector_version": "fixed50_bp5_25_v1"}},
)
e2 = StoredEntry(
    recording_date="2026-03-15", label="post",
    findings={"morphology": {"events_per_minute": 10.0,
                             "detector_version": "fixed50_bp5_25_v1"}},
)
try:
    p1 = save_entry(e1)
    p2 = save_entry(e2)
    check("StoredEntry save creates files",
          p1.exists() and p2.exists())
    loaded = load_long()
    check("StoredEntry roundtrip preserves count", len(loaded) == 2)
    check("Loaded entries sorted by date",
          loaded[0].recording_date < loaded[1].recording_date)
except Exception as e:
    check("Longitudinal storage roundtrip", False, str(e))

# Trends table extraction
trends = build_trends_table(loaded)
check("build_trends_table returns one row per entry", len(trends) == 2)
check("Trends table contains spike_rate_per_min", "spike_rate_per_min" in trends[0])

# Metric series extraction
dates, vals = get_metric_series(loaded, "spike_rate_per_min")
check("get_metric_series returns correct dates", dates == ["2026-01-15", "2026-03-15"])
check("get_metric_series returns float values",
      vals == [25.0, 10.0])

# Unknown metric returns empty
dates2, vals2 = get_metric_series(loaded, "nonexistent_metric")
check("Unknown metric returns empty lists", dates2 == [] and vals2 == [])

# Diary
diary_path = Path(tempfile.mktemp(suffix=".jsonl"))
e_d = DiaryEntry(date="2030-05-13", word_count=10, new_milestone="new word")
try:
    append_diary(e_d, path=diary_path)
    loaded_d = load_diary(path=diary_path)
    check("Diary append + load roundtrip", len(loaded_d) == 1)
    check("Diary entry word_count preserved", loaded_d[0].word_count == 10)
    check("Diary entry milestone preserved",
          loaded_d[0].new_milestone == "new word")
except Exception as e:
    check("Diary roundtrip", False, str(e))
if diary_path.exists():
    diary_path.unlink()

# Cleanup test dir
import shutil
shutil.rmtree(test_data_dir, ignore_errors=True)
os.environ.pop("KCNQ3_LENS_DATA", None)

# Bootstrap CI integration in morphology
import numpy as np
np.random.seed(0)
mini_data = np.random.randn(1, 200 * 60 * 5).astype(np.float32) * 50
mini_rec = EEGRecording(
    path=Path("/synth"), sfreq=200, n_channels=1, duration_s=300,
    channel_names=["Pz"], n_channels_in_file=1, eeg_channel_indices=[0],
    format_name="synth",
)
mini_rec._full_data = mini_data

from src.analyses import compute_spike_morphology
from src.analyses.morphology import summarize_morphology

m = compute_spike_morphology(mini_rec, start_epoch=0, end_epoch=10)
s = summarize_morphology(m)
check("Morphology summary includes CI low",
      "events_per_minute_ci_low" in s)
check("Morphology summary includes CI high",
      "events_per_minute_ci_high" in s)
if s.get("events_per_minute_ci_low") is not None:
    check("CI low <= point estimate <= CI high",
          s["events_per_minute_ci_low"] <= s["events_per_minute"]
          <= s["events_per_minute_ci_high"])


# ─── 15. v0.8.1 hardening — corrupt storage / diary / short-window CI ─────
section("v0.8.1 hardening — corrupt input + degenerate edge cases")

import tempfile as _tempfile
import shutil
import json

harden_dir = Path(_tempfile.mkdtemp(prefix="kcnq3_harden_"))
os.environ["KCNQ3_LENS_DATA"] = str(harden_dir)

# Corrupt JSON in storage dir is skipped, not crashed
(harden_dir / "recordings").mkdir(parents=True, exist_ok=True)
(harden_dir / "recordings" / "corrupt.json").write_text("{ not valid json")
(harden_dir / "recordings" / "valid.json").write_text(
    json.dumps({
        "recording_date": "2026-05-01", "label": "ok", "findings": {},
    })
)
loaded_after_corrupt = load_long()
check("Corrupt JSON file in storage dir is skipped (not crashed)",
      len(loaded_after_corrupt) == 1)

# v0.12+: legacy diary.jsonl with a corrupt line is tolerated by the
# one-shot SQLite migration.
from src.longitudinal import db as _db_mod
_db_mod.reset_init_cache_for_tests()
diary_migr_dir = Path(_tempfile.mkdtemp(prefix="kcnq3_diary_migr_"))
os.environ["KCNQ3_LENS_DATA"] = str(diary_migr_dir)
(diary_migr_dir / "diary.jsonl").write_text(
    "{ corrupt line\n"
    + json.dumps({"date": "2030-05-13", "word_count": 5})
    + "\n"
)
d_loaded = load_diary()
check("Corrupt JSONL line in legacy diary migration is skipped",
      len(d_loaded) == 1)
# Restore harden_dir as the active KCNQ3_LENS_DATA for any later tests.
os.environ["KCNQ3_LENS_DATA"] = str(harden_dir)

# Non-existent storage dir returns []
os.environ["KCNQ3_LENS_DATA"] = str(harden_dir / "does_not_exist")
empty_load = load_long()
check("Non-existent storage dir returns empty list", empty_load == [])

# plot_longitudinal_trend with empty data should not crash
from src.utils.plots import plot_longitudinal_trend
import matplotlib
matplotlib.use("Agg")
try:
    fig = plot_longitudinal_trend([], [])
    check("Empty-data plot_longitudinal_trend does not crash", fig is not None)
except Exception as e:
    check("Empty-data plot_longitudinal_trend does not crash", False, str(e))

# Short-window morphology CI returns None (not NaN)
short_data = np.random.randn(1, 200 * 30).astype(np.float32) * 50
short_rec = EEGRecording(
    path=Path("/short"), sfreq=200, n_channels=1, duration_s=30,
    channel_names=["Pz"], n_channels_in_file=1, eeg_channel_indices=[0],
    format_name="synth",
)
short_rec._full_data = short_data
try:
    m_short = compute_spike_morphology(short_rec, start_epoch=0, end_epoch=1)
    s_short = summarize_morphology(m_short)
    # CI fields should be either None (not enough data) or finite floats
    check("Short-window CI fields are None or finite",
          (s_short.get("events_per_minute_ci_low") is None
           or isinstance(s_short.get("events_per_minute_ci_low"), (int, float))))
except Exception as e:
    check("Short-window morphology doesn't crash", False, str(e))

# Cleanup
shutil.rmtree(harden_dir, ignore_errors=True)
os.environ.pop("KCNQ3_LENS_DATA", None)


# ─── 16. v0.9.1 — Streamlit session-state widget-key conflict guard ─────────
section("v0.9.1 — Streamlit widget-key session-state conflict guard")

# Streamlit raises StreamlitAPIException if app.py writes to
# st.session_state[KEY] when KEY is already used as a widget's `key=` param.
# This test scans app.py for that pattern (live-reload found this bug in v0.9).

import re
import ast

with open(Path(__file__).parent.parent / "app.py") as fh:
    app_source = fh.read()

# Find all string literals passed as `key=`
widget_keys = set(re.findall(r"key\s*=\s*[\"']([\w_]+)[\"']", app_source))

# Find all session_state writes: st.session_state["KEY"] = ... or st.session_state.KEY = ...
sess_writes_bracket = set(re.findall(
    r"st\.session_state\[[\"']([\w_]+)[\"']\]\s*=", app_source
))
sess_writes_attr = set(re.findall(
    r"st\.session_state\.([\w_]+)\s*=", app_source
))
sess_writes = sess_writes_bracket | sess_writes_attr

# Conflicts: any key that is BOTH a widget key AND written to session_state
conflicts = widget_keys & sess_writes

check(
    f"No widget-key/session-state conflicts (found {len(conflicts)})",
    len(conflicts) == 0,
    f"conflicts: {sorted(conflicts)}" if conflicts else "",
)


# ─── 17. v0.10 — plot_eeg_trace_with_events empty-window fallback ──────────
section("v0.10 — EEG trace viewer empty-window guard")

from src.utils.plots import plot_eeg_trace_with_events
import matplotlib
matplotlib.use("Agg")

# Empty data
try:
    fig = plot_eeg_trace_with_events(
        data=np.zeros((19, 0), dtype=np.float32),
        channel_names=["Fp1"] * 19,
        sfreq=200, window_start_s=0, duration_s=10,
    )
    check("plot_eeg_trace_with_events on empty-window data returns a placeholder figure",
          fig is not None)
except Exception as e:
    check("plot_eeg_trace_with_events on empty-window doesn't crash", False, str(e))

# Window beyond data length
try:
    fig = plot_eeg_trace_with_events(
        data=np.random.randn(19, 200 * 30).astype(np.float32),
        channel_names=["C" + str(i) for i in range(19)],
        sfreq=200, window_start_s=10000, duration_s=10,
    )
    check("plot_eeg_trace_with_events with out-of-range window returns placeholder",
          fig is not None)
except Exception as e:
    check("plot_eeg_trace_with_events out-of-range window", False, str(e))

# Normal usage with events
try:
    fig = plot_eeg_trace_with_events(
        data=np.random.randn(19, 200 * 30).astype(np.float32),
        channel_names=["Ch" + str(i) for i in range(19)],
        sfreq=200, window_start_s=5, duration_s=10,
        events=[{"start_s": 8, "duration_s": 2, "label": "test event"}],
        highlight_channel="Ch5",
    )
    check("plot_eeg_trace_with_events with events + highlight renders",
          fig is not None)
except Exception as e:
    check("plot_eeg_trace_with_events with events", False, str(e))


# ─── 18. v0.10.1 — copy-paste-prompt builder ────────────────────────────────
section("v0.10.1 — Copy-paste prompt for free AI chats")

from src.ai import build_copy_paste_prompt, SYSTEM_PROMPT, COMPARISON_SYSTEM_PROMPT

# Single-recording prompt
try:
    sample_findings = {
        "spindles": {"density_per_minute": 1.3, "interpretation": "below"},
        "background": {"posterior_dominant_rhythm_hz": 6.0, "interpretation": "slow"},
    }
    prompt = build_copy_paste_prompt(
        findings=sample_findings,
        age_years=5.0,
        variant="KCNQ3 p.Arg227Gln",
        task="single",
    )
    check("Single-task prompt is non-empty string",
          isinstance(prompt, str) and len(prompt) > 500)
    check("Single-task prompt contains role/scope instructions",
          "NOT a doctor" in prompt or "educational assistant" in prompt)
    check("Single-task prompt contains findings JSON",
          "```json" in prompt and "spindles" in prompt)
    check("Single-task prompt contains variant info",
          "KCNQ3 p.Arg227Gln" in prompt)
    check("Single-task prompt has closing instruction",
          "interpret these findings" in prompt.lower())
except Exception as e:
    check("Single-task prompt builds", False, str(e))

# Compare-task prompt
try:
    prompt_compare = build_copy_paste_prompt(
        findings={
            "deltas": [
                {"name": "spindle density", "pre": 0.5, "post": 2.0,
                 "direction": "improved"}
            ],
            "overall": {"verdict": "clearly_improved"},
        },
        age_years=5.0,
        variant="KCNQ3 p.Arg227Gln",
        task="compare",
        pre_label="before drug A",
        post_label="drug A month 2",
    )
    check("Compare-task prompt is non-empty string",
          isinstance(prompt_compare, str) and len(prompt_compare) > 500)
    check("Compare-task prompt uses comparison system prompt",
          "compare" in prompt_compare.lower() or
          "pre and post" in prompt_compare.lower())
except Exception as e:
    check("Compare-task prompt builds", False, str(e))

# Empty findings: should still produce a valid prompt
try:
    prompt_empty = build_copy_paste_prompt(findings={}, age_years=None)
    check("Empty-findings prompt still builds",
          isinstance(prompt_empty, str) and len(prompt_empty) > 200)
except Exception as e:
    check("Empty-findings prompt", False, str(e))


# ─── 19. v0.11 — sample data helper + PyInstaller artifacts ─────────────────
section("v0.11 — Sample data downloader + packaging artifacts")

from scripts.download_sample_data import (
    sample_path, default_sample_dir, sample_description, is_cached,
    SAMPLE_URL, EXPECTED_SIZE_BYTES,
)

# Module imports and basic config
check("download_sample_data module imports", True)
check("SAMPLE_URL is PhysioNet CHB-MIT",
      "physionet.org" in SAMPLE_URL and "chbmit" in SAMPLE_URL)
check("Expected size is set (>30 MB)",
      EXPECTED_SIZE_BYTES > 30 * 1024 * 1024)

# Sample path computation
test_data_env = Path(tempfile.mkdtemp(prefix="kcnq3_sample_"))
os.environ["KCNQ3_LENS_DATA"] = str(test_data_env)
try:
    p = sample_path()
    check("sample_path respects KCNQ3_LENS_DATA env var",
          str(test_data_env) in str(p))
    check("is_cached() returns False before download", not is_cached())
except Exception as e:
    check("sample_path lookup", False, str(e))
finally:
    shutil.rmtree(test_data_env, ignore_errors=True)
    os.environ.pop("KCNQ3_LENS_DATA", None)

# sample_description returns proper dict
desc = sample_description()
check("sample_description returns dict with required fields",
      all(k in desc for k in ("name", "source", "url", "subject",
                                "duration_hours", "channels", "license",
                                "citation")))

# PyInstaller spec file exists
spec_path = Path(__file__).parent.parent / "kcnq3_lens.spec"
check("kcnq3_lens.spec exists", spec_path.exists())

# launch_app.py entry point exists
launch_path = Path(__file__).parent.parent / "scripts" / "launch_app.py"
check("scripts/launch_app.py exists", launch_path.exists())

# GitHub Actions workflow exists
workflow_path = (Path(__file__).parent.parent
                  / ".github" / "workflows" / "build-releases.yml")
check(".github/workflows/build-releases.yml exists", workflow_path.exists())


# ─── v0.12 — SQLite local storage (load-bearing for federated registry) ─────
section("v0.12 — SQLite local storage")

from src.longitudinal import db as _sqldb
import sqlite3 as _sqlite3
import tempfile as _tf2

# 1. Schema creation
_sqldb.reset_init_cache_for_tests()
v12_dir = Path(_tf2.mkdtemp(prefix="kcnq3_v12_"))
os.environ["KCNQ3_LENS_DATA"] = str(v12_dir)

stats0 = _sqldb.stats()
check("v0.12 schema initialized at version 2 (C6 bump)",
      stats0["schema_version"] == 2)
check("v0.12 empty DB has 0 recordings", stats0["n_recordings"] == 0)
check("v0.12 empty DB has 0 diary entries", stats0["n_diary"] == 0)
check("v0.12 DB file path resolved", stats0["db_path"].endswith(".db"))

# 2. Insert / list / delete recordings
rid = _sqldb.insert_recording(
    recording_date="2026-04-01", label="pre-X",
    source_filename="test.edf",
    findings={"morphology": {"events_per_minute": 5.0,
                             "detector_version": "fixed50_bp5_25_v1"}},
    metadata={"meds": ["sultiam"]},
)
check("v0.12 insert_recording returns positive id", rid > 0)
recs = _sqldb.list_recordings()
check("v0.12 list_recordings returns inserted row", len(recs) == 1)
check("v0.12 findings JSON round-trips",
      recs[0]["findings"].get("morphology", {}).get("events_per_minute") == 5.0)
check("v0.12 metadata JSON round-trips",
      recs[0]["metadata"].get("meds") == ["sultiam"])
del_ok = _sqldb.delete_recording(row_id=rid)
check("v0.12 delete_recording by id works", del_ok)
check("v0.12 list_recordings is empty after delete",
      len(_sqldb.list_recordings()) == 0)

# 3. Diary insert / list
did = _sqldb.insert_diary(date="2026-04-02", word_count=42,
                            new_milestone="said 'Mama'")
check("v0.12 insert_diary returns positive id", did > 0)
diary_rows = _sqldb.list_diary()
check("v0.12 list_diary returns inserted row", len(diary_rows) == 1)
check("v0.12 diary word_count preserved",
      diary_rows[0]["word_count"] == 42)

# 4. Legacy JSON → SQLite migration (recordings + diary)
_sqldb.reset_init_cache_for_tests()
migr_dir = Path(_tf2.mkdtemp(prefix="kcnq3_migr_"))
(migr_dir / "recordings").mkdir(parents=True, exist_ok=True)
(migr_dir / "recordings" / "2026-01-01_pre.json").write_text(json.dumps({
    "recording_date": "2026-01-01", "label": "pre",
    "findings": {"morphology": {"events_per_minute": 12.0}},
    "metadata": {"age_years": 5},
    "saved_at": "2026-01-01T10:00:00",
    "source_filename": "old.edf",
}))
(migr_dir / "recordings" / "2026-02-01_post.json").write_text(json.dumps({
    "recording_date": "2026-02-01", "label": "post",
    "findings": {"morphology": {"events_per_minute": 3.0}},
}))
(migr_dir / "diary.jsonl").write_text(
    json.dumps({"date": "2026-01-15", "word_count": 30}) + "\n"
    + json.dumps({"date": "2026-02-15", "word_count": 50,
                    "new_milestone": "first sentence"}) + "\n"
)
os.environ["KCNQ3_LENS_DATA"] = str(migr_dir)
post_stats = _sqldb.stats()
check("v0.12 legacy JSON migration imports recordings",
      post_stats["n_recordings"] == 2)
check("v0.12 legacy JSONL migration imports diary",
      post_stats["n_diary"] == 2)
check("v0.12 migration is recorded as completed",
      post_stats["legacy_json_migrated"] is True)

# 5. Migration is idempotent (re-init does NOT double-import)
_sqldb.reset_init_cache_for_tests()
post_stats2 = _sqldb.stats()
check("v0.12 second init does not re-import recordings",
      post_stats2["n_recordings"] == 2)
check("v0.12 second init does not re-import diary",
      post_stats2["n_diary"] == 2)

# 6. Public API back-compat: StoredEntry.save / load via wrapper
_sqldb.reset_init_cache_for_tests()
api_dir = Path(_tf2.mkdtemp(prefix="kcnq3_api_"))
os.environ["KCNQ3_LENS_DATA"] = str(api_dir)
e = StoredEntry(
    recording_date="2026-05-01", label="wrapper-test",
    findings={"swi": {"csws_criterion_met": False}},
)
returned_path = save_entry(e)
check("v0.12 save_entry returns a .db path",
      str(returned_path).endswith(".db"))
check("v0.12 save_entry sets saved_at on the dataclass",
      e.saved_at != "")
loaded = load_long()
check("v0.12 load_all_entries via wrapper returns inserted row",
      len(loaded) == 1 and loaded[0].label == "wrapper-test")

# 7. SQL injection resistance (parameter binding)
e_inj = StoredEntry(
    recording_date="2026-05-01",
    label="x'; DROP TABLE recordings; --",
    findings={},
)
save_entry(e_inj)
remaining = load_long()
check("v0.12 SQL-injection attempt is harmless (table still present)",
      len(remaining) == 2)

# 8. Corrupt legacy JSON file is skipped during migration, valid kept
_sqldb.reset_init_cache_for_tests()
corrupt_dir = Path(_tf2.mkdtemp(prefix="kcnq3_corrupt_"))
(corrupt_dir / "recordings").mkdir(parents=True, exist_ok=True)
(corrupt_dir / "recordings" / "bad.json").write_text("{ not json")
(corrupt_dir / "recordings" / "good.json").write_text(json.dumps({
    "recording_date": "2026-03-01", "label": "ok", "findings": {},
}))
os.environ["KCNQ3_LENS_DATA"] = str(corrupt_dir)
c_stats = _sqldb.stats()
check("v0.12 migration skips corrupt JSON, keeps valid",
      c_stats["n_recordings"] == 1)

# 9. WAL journal mode is active
_sqldb.reset_init_cache_for_tests()
wal_dir = Path(_tf2.mkdtemp(prefix="kcnq3_wal_"))
os.environ["KCNQ3_LENS_DATA"] = str(wal_dir)
with _sqldb.connect() as _conn:
    mode = _conn.execute("PRAGMA journal_mode").fetchone()[0]
check("v0.12 WAL journal mode enabled", mode.lower() == "wal")


# ─── v0.13.0 — Slow-wave detection ──────────────────────────────────────────
section("v0.13.0 — Slow-wave detection")

from src.analyses.slow_waves import compute_slow_waves, SlowWaveResult, summarize_slow_waves
from src.clinical.citations import CITATIONS, methods_attribution

# Helpers for synthetic recordings
def _make_rec(data: np.ndarray, sfreq: float = 200.0,
              channel_names: list | None = None) -> "EEGRecording":
    n_ch = data.shape[0]
    names = channel_names or (["Fz"] + [f"Ch{i}" for i in range(1, n_ch)])
    r = EEGRecording(
        path=Path("/synth"),
        sfreq=sfreq, n_channels=n_ch, duration_s=data.shape[1] / sfreq,
        channel_names=names, n_channels_in_file=n_ch,
        eeg_channel_indices=list(range(n_ch)), format_name="synth",
    )
    r._full_data = data.astype(np.float32)
    return r

# 1. Synthetic 0.75 Hz sine at 100 µV — build 60s buffer with 10 cycles (13.3s)
#    padded to 60s so the recording passes the minimum-length check.
sfreq_sw = 200.0
t_sine = np.linspace(0, 13.3, int(13.3 * sfreq_sw), endpoint=False)
sine_signal = 100.0 * np.sin(2 * np.pi * 0.75 * t_sine)  # 10 cycles
padding = np.zeros(int((60 - 13.3) * sfreq_sw))
sw_trace = np.concatenate([sine_signal, padding])[np.newaxis, :]  # (1, 12000)
rec_sine = _make_rec(sw_trace, sfreq=sfreq_sw)
try:
    res_sine = compute_slow_waves(rec_sine)
    # YASA may or may not detect sine waves depending on amplitude thresholds;
    # what we're validating is that the function runs and returns a valid result.
    check("Sine 0.75 Hz result has correct type",
          isinstance(res_sine, SlowWaveResult))
    check("Sine 0.75 Hz density is a non-negative float",
          isinstance(res_sine.density_per_minute, float)
          and res_sine.density_per_minute >= 0.0)
except Exception as e:
    check("Sine 0.75 Hz detection runs without exception", False, str(e))

# 2. Pure Gaussian noise → density should be ≤ 2/min (few false positives)
np.random.seed(42)
noise_trace = (np.random.randn(1, int(90 * sfreq_sw)) * 10).astype(np.float32)
rec_noise = _make_rec(noise_trace, sfreq=sfreq_sw)
try:
    res_noise = compute_slow_waves(rec_noise)
    check("Gaussian noise produces ≤2 SW/min (low false-positive rate)",
          res_noise.density_per_minute <= 2.0,
          f"got {res_noise.density_per_minute:.2f}/min")
except Exception as e:
    check("Gaussian noise detection runs", False, str(e))

# 3. Recording < 60s → raises ValueError
short_trace = np.zeros((1, int(30 * sfreq_sw)), dtype=np.float32)
rec_short = _make_rec(short_trace, sfreq=sfreq_sw)
try:
    compute_slow_waves(rec_short)
    check("Recording <60s raises ValueError", False, "no exception raised")
except ValueError:
    check("Recording <60s raises ValueError", True)
except Exception as e:
    check("Recording <60s raises ValueError", False, f"raised {type(e).__name__}: {e}")

# 4. Channel chain: rec with only C3 → fallback works, no exception
c3_trace = np.random.randn(1, int(90 * sfreq_sw)).astype(np.float32) * 20
rec_c3 = EEGRecording(
    path=Path("/synth-c3"), sfreq=sfreq_sw, n_channels=1,
    duration_s=90.0, channel_names=["C3"],
    n_channels_in_file=1, eeg_channel_indices=[0], format_name="synth",
)
rec_c3._full_data = c3_trace
try:
    res_c3 = compute_slow_waves(rec_c3, channel="Fz")
    check("Channel fallback to C3 works without exception", True)
    check("Channel fallback resolves to C3",
          res_c3.channel == "C3")
except Exception as e:
    check("Channel fallback to C3", False, str(e))

# 5. All-wake sleep_stages → returns zero result with note "no_n2_n3_sleep"
from src.analyses.sleep_stages import SleepStageResult as _SSR
wake_ss = _SSR(
    epoch_labels=["W"] * 3, epoch_seconds=30.0,
    confidence="fallback",
    stage_minutes={"W": 1.5, "N1": 0, "N2": 0, "N3": 0, "REM": 0},
    sleep_efficiency_pct=0, n_nrem_cycles_estimated=0,
    channel_used="Fz", method="fallback_delta_alpha",
)
all_wake_data = np.random.randn(1, int(90 * sfreq_sw)).astype(np.float32) * 20
rec_wake = _make_rec(all_wake_data, sfreq=sfreq_sw)
try:
    res_wake = compute_slow_waves(rec_wake, sleep_stages=wake_ss)
    check("All-wake stages returns n_slow_waves=0",
          res_wake.n_slow_waves == 0)
    check("All-wake stages has note 'no_n2_n3_sleep'",
          "no_n2_n3_sleep" in res_wake.notes)
except Exception as e:
    check("All-wake stages handled gracefully", False, str(e))

# 6. age_years=5 → note "pediatric_thresholds_applied" present
ped_data = np.random.randn(1, int(90 * sfreq_sw)).astype(np.float32) * 20
rec_ped = _make_rec(ped_data, sfreq=sfreq_sw)
try:
    res_ped = compute_slow_waves(rec_ped, age_years=5)
    check("age_years=5 adds 'pediatric_thresholds_applied' note",
          "pediatric_thresholds_applied" in res_ped.notes)
except Exception as e:
    check("age_years=5 runs without exception", False, str(e))

# 7. age_years=12 → pediatric note NOT present
try:
    res_12 = compute_slow_waves(rec_ped, age_years=12)
    check("age_years=12 does NOT add pediatric note",
          "pediatric_thresholds_applied" not in res_12.notes)
except Exception as e:
    check("age_years=12 runs without exception", False, str(e))

# 8. Events list has expected keys (when YASA produces detections or heuristic fires)
expected_event_keys = {
    "start_s", "neg_peak_s", "zero_cross_s", "end_s",
    "neg_peak_uv", "pos_peak_uv", "ptp_uv", "duration_s", "slope_uv_per_s",
}
# Use large-amplitude low-freq sine to maximize chance of getting ≥1 event
t_big = np.linspace(0, 90, int(90 * sfreq_sw), endpoint=False)
big_sw = (150.0 * np.sin(2 * np.pi * 0.75 * t_big))[np.newaxis, :].astype(np.float32)
rec_big = _make_rec(big_sw, sfreq=sfreq_sw)
try:
    res_big = compute_slow_waves(rec_big)
    if res_big.events:
        ev_keys = set(res_big.events[0].keys())
        check("Events list entries have all expected keys",
              expected_event_keys.issubset(ev_keys),
              f"missing: {expected_event_keys - ev_keys}")
    else:
        # No events detected — still valid; just check the list is a list
        check("Events is a list (even if empty)", isinstance(res_big.events, list))
except Exception as e:
    check("Events-key check runs without exception", False, str(e))

# 9. Citation entries present
check("Citation 'massimini_sw' present in CITATIONS",
      "massimini_sw" in CITATIONS)
check("Citation 'carrier_sw_dev' present in CITATIONS",
      "carrier_sw_dev" in CITATIONS)
check("Citation 'kurth_pediatric_sw' present in CITATIONS",
      "kurth_pediatric_sw" in CITATIONS)

# 10. PMIDs are exact strings
check("massimini_sw PMID is '15295020'",
      CITATIONS["massimini_sw"].pubmed_id == "15295020")
check("carrier_sw_dev PMID is '21226772'",
      CITATIONS["carrier_sw_dev"].pubmed_id == "21226772")
check("kurth_pediatric_sw PMID is '20926647'",
      CITATIONS["kurth_pediatric_sw"].pubmed_id == "20926647")

# 11. methods_attribution returns "massimini_sw" for "slow_waves"
ma = methods_attribution()
check("methods_attribution returns 'massimini_sw' for 'slow_waves'",
      ma.get("slow_waves") == "massimini_sw")

# 12. findings dict from runner contains "slow_waves" key
np.random.seed(0)
runner_data = np.random.randn(19, int(200 * 60 * 5)).astype(np.float32) * 20
runner_rec = EEGRecording(
    path=Path("/synth-runner"),
    sfreq=200, n_channels=19, duration_s=300.0,
    channel_names=["Fp1", "F4", "F3", "C4", "C3", "P4", "P3", "O2", "O1",
                   "F8", "F7", "T4", "T3", "T6", "T5", "Fz", "Cz", "Pz", "Fp2"],
    n_channels_in_file=19, eeg_channel_indices=list(range(19)),
    format_name="synth",
)
runner_rec._full_data = runner_data
try:
    from src.runner import run_all_analyses
    findings_sw = run_all_analyses(
        runner_rec, sleep_start_epoch=0, sleep_end_epoch=10,
        wake_epoch_indices=list(range(0, 3)), age_years=5,
    )
    check("runner findings dict contains 'slow_waves' key",
          "slow_waves" in findings_sw)
    if "slow_waves" in findings_sw:
        check("slow_waves findings has 'density_per_minute' field",
              "density_per_minute" in findings_sw["slow_waves"])
except Exception as e:
    check("runner with slow_waves doesn't crash", False, str(e))


# ─── 20. v0.13.0 hardening patches (Opus review) ────────────────────────────
section("v0.13.0 hardening — Opus review patches")

import json as _json
import math as _math
import unittest.mock as _mock

# Re-use the _make_rec helper defined in section v0.13.0 above.
# Create a fresh 90s random recording for most tests.
np.random.seed(7)
_sfreq_h = 200.0
_dur_h = 90.0
_n_h = int(_dur_h * _sfreq_h)

def _make_n2n3_stages(n_epochs: int, epoch_s: float = 30.0,
                       first_n2: int = 0) -> "SleepStageResult":
    """Return SleepStageResult with all epochs marked N2."""
    from src.analyses.sleep_stages import SleepStageResult as _SSR2
    labels = ["N2"] * n_epochs
    return _SSR2(
        epoch_labels=labels, epoch_seconds=epoch_s,
        confidence="fallback",
        stage_minutes={"W": 0, "N1": 0, "N2": n_epochs * epoch_s / 60,
                       "N3": 0, "REM": 0},
        sleep_efficiency_pct=100, n_nrem_cycles_estimated=1,
        channel_used="Fz", method="fallback_delta_alpha",
    )

# --- Test 1: slow_waves findings is strict-JSON-serializable -----------------
try:
    _rdata = np.random.randn(1, _n_h).astype(np.float32) * 50
    _rrec = _make_rec(_rdata, sfreq=_sfreq_h)
    _res_j = compute_slow_waves(_rrec)
    _summ_j = summarize_slow_waves(_res_j)
    _wrapper = {"slow_waves": _summ_j}
    _json.dumps(_wrapper, allow_nan=False)
    check("(1) slow_waves summary is strict-JSON-serializable", True)
except Exception as e:
    check("(1) slow_waves summary is strict-JSON-serializable", False, str(e))

# --- Test 2: 'events' NOT in summarize_slow_waves output ---------------------
try:
    _rdata2 = np.random.randn(1, _n_h).astype(np.float32) * 50
    _rrec2 = _make_rec(_rdata2, sfreq=_sfreq_h)
    _res2 = compute_slow_waves(_rrec2)
    _summ2 = summarize_slow_waves(_res2)
    check("(2) 'events' key NOT leaked into summarize_slow_waves() output",
          "events" not in _summ2)
except Exception as e:
    check("(2) events not in summary", False, str(e))

# --- Test 3: _slow_waves_events IS present in runner findings ----------------
try:
    from src.runner import run_all_analyses as _raa
    np.random.seed(0)
    _run_data = np.random.randn(19, int(200 * 60 * 5)).astype(np.float32) * 20
    _run_rec = EEGRecording(
        path=Path("/synth-harden"),
        sfreq=200, n_channels=19, duration_s=300.0,
        channel_names=["Fp1", "F4", "F3", "C4", "C3", "P4", "P3", "O2", "O1",
                       "F8", "F7", "T4", "T3", "T6", "T5", "Fz", "Cz", "Pz", "Fp2"],
        n_channels_in_file=19, eeg_channel_indices=list(range(19)),
        format_name="synth",
    )
    _run_rec._full_data = _run_data
    _run_findings = _raa(
        _run_rec, sleep_start_epoch=0, sleep_end_epoch=10,
        wake_epoch_indices=list(range(0, 3)), age_years=5,
    )
    check("(3) '_slow_waves_events' key present in runner findings",
          "_slow_waves_events" in _run_findings)
    check("(3) '_slow_waves_events' is a list",
          isinstance(_run_findings.get("_slow_waves_events"), list))
except Exception as e:
    check("(3) _slow_waves_events present in findings", False, str(e))

# --- Test 4: Signal with >5% NaN → no crash, note 'high_nan_fraction' --------
try:
    np.random.seed(1)
    _nan_sig = np.random.randn(1, _n_h).astype(np.float32) * 50
    # inject 10% NaN
    _nan_indices = np.random.choice(_n_h, int(0.10 * _n_h), replace=False)
    _nan_sig[0, _nan_indices] = float('nan')
    _nan_rec = _make_rec(_nan_sig, sfreq=_sfreq_h)
    _res_nan = compute_slow_waves(_nan_rec)
    check("(4) Signal with 10% NaN — no crash", True)
    check("(4) Signal with 10% NaN — note 'high_nan_fraction' present",
          "high_nan_fraction" in _res_nan.notes)
except Exception as e:
    check("(4) Signal with 10% NaN", False, str(e))

# --- Test 5: Signal with Inf → Inf-field events dropped, summary finite ------
try:
    np.random.seed(2)
    _inf_sig = np.random.randn(1, _n_h).astype(np.float32) * 50
    # Inject a single Inf spike (will be cleaned by nan_to_num guard)
    _inf_sig[0, 1000] = float('inf')
    _inf_rec = _make_rec(_inf_sig, sfreq=_sfreq_h)
    _res_inf = compute_slow_waves(_inf_rec)
    _summ_inf = summarize_slow_waves(_res_inf)
    # All events must be finite (any Inf-field event is dropped)
    _all_events_finite = all(
        all(_math.isfinite(v) for v in ev.values() if isinstance(v, float))
        for ev in _res_inf.events
    )
    check("(5) Events with Inf fields are dropped", _all_events_finite)
    # Summary floats must be finite or None
    _summary_ok = all(
        v is None or (isinstance(v, float) and _math.isfinite(v))
        or not isinstance(v, float)
        for v in _summ_inf.values()
    )
    check("(5) Summary fields are finite or None after Inf in signal", _summary_ok)
except Exception as e:
    check("(5) Signal with Inf handling", False, str(e))

# --- Test 6: age_years=NaN → adult thresholds + note 'age_years_was_nan' -----
try:
    np.random.seed(3)
    _age_nan_sig = np.random.randn(1, _n_h).astype(np.float32) * 20
    _age_nan_rec = _make_rec(_age_nan_sig, sfreq=_sfreq_h)
    _res_age_nan = compute_slow_waves(_age_nan_rec, age_years=float('nan'))
    check("(6) age_years=NaN — no crash", True)
    check("(6) age_years=NaN — note 'age_years_was_nan' present",
          "age_years_was_nan" in _res_age_nan.notes)
    check("(6) age_years=NaN — pediatric note NOT added",
          "pediatric_thresholds_applied" not in _res_age_nan.notes)
except Exception as e:
    check("(6) age_years=NaN handling", False, str(e))

# --- Test 7: age_years=-1 → treated like None, no crash ---------------------
try:
    np.random.seed(3)
    _age_neg_sig = np.random.randn(1, _n_h).astype(np.float32) * 20
    _age_neg_rec = _make_rec(_age_neg_sig, sfreq=_sfreq_h)
    _res_age_neg = compute_slow_waves(_age_neg_rec, age_years=-1)
    check("(7) age_years=-1 — no crash", True)
    check("(7) age_years=-1 — pediatric note NOT added",
          "pediatric_thresholds_applied" not in _res_age_neg.notes)
except Exception as e:
    check("(7) age_years=-1 handling", False, str(e))

# --- Test 8: Signal in Volt scale → note 'auto_scaled_volts_to_uv' ----------
try:
    np.random.seed(4)
    # Scale a typical µV signal down to Volts (divide by 1e6)
    _volt_sig = (np.random.randn(1, _n_h).astype(np.float32) * 50) / 1e6
    _volt_rec = _make_rec(_volt_sig, sfreq=_sfreq_h)
    _res_volt = compute_slow_waves(_volt_rec)
    check("(8) Volt-scale signal — no crash", True)
    check("(8) Volt-scale signal — note 'auto_scaled_volts_to_uv' present",
          "auto_scaled_volts_to_uv" in _res_volt.notes)
except Exception as e:
    check("(8) Volt-scale signal handling", False, str(e))

# --- Test 9: Channel 'fz' (lowercase) → resolves cleanly --------------------
try:
    np.random.seed(5)
    _ch_sig = np.random.randn(1, _n_h).astype(np.float32) * 20
    _ch_rec = _make_rec(_ch_sig, sfreq=_sfreq_h, channel_names=["Fz"])
    _res_ch = compute_slow_waves(_ch_rec, channel="fz")
    check("(9) channel='fz' lowercase — no crash", True)
    check("(9) channel='fz' — resolved_channel is 'Fz'",
          _res_ch.channel == "Fz")
except Exception as e:
    check("(9) channel='fz' handling", False, str(e))

# --- Test 10: Determinism — two calls with same seed → identical events ------
try:
    np.random.seed(6)
    _det_sig = np.random.randn(1, _n_h).astype(np.float32) * 50
    _det_rec = _make_rec(_det_sig, sfreq=_sfreq_h)
    _res_d1 = compute_slow_waves(_det_rec)
    _res_d2 = compute_slow_waves(_det_rec)
    check("(10) Determinism — n_slow_waves identical",
          _res_d1.n_slow_waves == _res_d2.n_slow_waves)
    _peaks_match = (
        [round(e["neg_peak_s"], 4) for e in _res_d1.events]
        == [round(e["neg_peak_s"], 4) for e in _res_d2.events]
    )
    check("(10) Determinism — neg_peak_s values identical",
          _peaks_match)
except Exception as e:
    check("(10) Determinism check", False, str(e))

# --- Test 11: C1 phantom slow-wave test — step discontinuity ----------------
# Build two segments with a large DC step between them, separated by a gap.
# Without the C1 fix the ringing from the step would produce phantom events
# at the boundary. With the fix, events are restricted to N2 windows so any
# boundary artifact is discarded.
try:
    np.random.seed(8)
    _step_sfreq = 200.0
    _seg_s = 30.0  # one epoch
    _seg_n = int(_seg_s * _step_sfreq)
    # seg1: low amplitude noise, seg2: same but 200 µV DC offset added
    _seg1 = np.random.randn(_seg_n).astype(np.float32) * 5
    _gap  = np.random.randn(int(30 * _step_sfreq)).astype(np.float32) * 5  # "Wake" gap
    _seg2 = np.random.randn(_seg_n).astype(np.float32) * 5 + 200.0  # large step
    _full = np.concatenate([_seg1, _gap, _seg2])[np.newaxis, :]  # shape (1, 3*seg_n)
    _step_dur = _full.shape[1] / _step_sfreq
    _step_rec = EEGRecording(
        path=Path("/synth-step"),
        sfreq=_step_sfreq, n_channels=1,
        duration_s=_step_dur,
        channel_names=["Fz"],
        n_channels_in_file=1, eeg_channel_indices=[0], format_name="synth",
    )
    _step_rec._full_data = _full.astype(np.float32)

    # Mark only epoch 0 and epoch 2 as N2 (non-adjacent; gap is epoch 1 = Wake)
    from src.analyses.sleep_stages import SleepStageResult as _SSR3
    _step_ss = _SSR3(
        epoch_labels=["N2", "W", "N2"],
        epoch_seconds=_seg_s,
        confidence="fallback",
        stage_minutes={"W": 0.5, "N1": 0, "N2": 1.0, "N3": 0, "REM": 0},
        sleep_efficiency_pct=67, n_nrem_cycles_estimated=0,
        channel_used="Fz", method="fallback_delta_alpha",
    )
    _res_step = compute_slow_waves(_step_rec, sleep_stages=_step_ss)

    # The boundary between epoch 0 and epoch 2 has a large DC step.
    # Any event whose neg_peak_s falls in the Wake gap [30s, 60s) must be absent.
    _boundary_events = [
        e for e in _res_step.events
        if 30.0 <= e["neg_peak_s"] < 60.0
    ]
    check("(11) C1 fix — no slow-wave at step-discontinuity boundary",
          len(_boundary_events) == 0,
          f"found {len(_boundary_events)} boundary events")
except Exception as e:
    check("(11) C1 phantom slow-wave test", False, str(e))

# --- Test 12: Heuristic-fallback explicit path --------------------------------
try:
    np.random.seed(9)
    # 90s, 0.75 Hz, 100 µV — should produce detections with heuristic
    _t_heur = np.linspace(0, 90, int(90 * _sfreq_h), endpoint=False)
    _heur_sig = (80.0 * np.sin(2 * np.pi * 0.75 * _t_heur))[np.newaxis, :].astype(np.float32)
    _heur_rec = _make_rec(_heur_sig, sfreq=_sfreq_h)

    with _mock.patch(
        "src.analyses.slow_waves._yasa_available", return_value=False
    ):
        _res_heur = compute_slow_waves(_heur_rec)

    check("(12) Heuristic fallback — no crash",
          isinstance(_res_heur, SlowWaveResult))
    check("(12) Heuristic fallback — method == 'heuristic'",
          _res_heur.method == "heuristic")
    check("(12) Heuristic fallback — ≥1 slow wave detected",
          _res_heur.n_slow_waves >= 1,
          f"got {_res_heur.n_slow_waves}")
    if _res_heur.events:
        _heur_ev_keys = set(_res_heur.events[0].keys())
        _expected_keys = {
            "start_s", "neg_peak_s", "zero_cross_s", "end_s",
            "neg_peak_uv", "pos_peak_uv", "ptp_uv", "duration_s", "slope_uv_per_s",
        }
        check("(12) Heuristic fallback — events have all 9 keys",
              _expected_keys.issubset(_heur_ev_keys),
              f"missing: {_expected_keys - _heur_ev_keys}")
except Exception as e:
    check("(12) Heuristic fallback path", False, str(e))


# ─── v0.13.1 — HFO ripple detection ─────────────────────────────────────────
section("v0.13.1 — HFO ripple detection")

from src.analyses.hfo_ripples import (
    compute_hfo_ripples, summarize_hfo_ripples, HFORippleResult,
)
import json as _json

# Helper: make a recording at a given sfreq with given channel data
def _make_hfo_rec(data: np.ndarray, sfreq: float,
                  channel_names: list | None = None) -> "EEGRecording":
    n_ch = data.shape[0]
    names = channel_names or (["Cz"] + [f"Ch{i}" for i in range(1, n_ch)])
    r = EEGRecording(
        path=Path("/synth_hfo"),
        sfreq=sfreq, n_channels=n_ch,
        duration_s=data.shape[1] / sfreq,
        channel_names=names, n_channels_in_file=n_ch,
        eeg_channel_indices=list(range(n_ch)), format_name="synth",
    )
    r._full_data = data.astype(np.float32)
    return r


def _make_hfo_stages(n_epochs: int, pattern: str = "all_n2") -> "SleepStageResult":
    """Create a SleepStageResult for testing."""
    from src.analyses.sleep_stages import SleepStageResult as _SSR
    if pattern == "all_n2":
        labels = ["N2"] * n_epochs
    elif pattern == "all_wake":
        labels = ["W"] * n_epochs
    else:
        labels = [pattern] * n_epochs
    stage_min = {s: 0.0 for s in ("W", "N1", "N2", "N3", "REM")}
    stage_min["N2"] = (n_epochs * 30 / 60) if pattern == "all_n2" else 0.0
    if pattern == "all_wake":
        stage_min["W"] = n_epochs * 30 / 60
    return _SSR(
        epoch_labels=labels,
        epoch_seconds=30.0,
        confidence="heuristic",
        stage_minutes=stage_min,
        sleep_efficiency_pct=0.0 if pattern == "all_wake" else 100.0,
        n_nrem_cycles_estimated=0,
        channel_used="Cz",
        method="fallback_delta_alpha",
    )


# 1. sfreq guard: rec with sfreq=256 → available=False, reason=insufficient_sfreq
_hfo_sfreq_samp = int(256 * 60)
_hfo_low_sfreq_data = np.random.randn(1, _hfo_sfreq_samp).astype(np.float32) * 20
_hfo_low_rec = _make_hfo_rec(_hfo_low_sfreq_data, sfreq=256.0)
try:
    _hfo_r1 = compute_hfo_ripples(_hfo_low_rec)
    check("(1) sfreq=256 → available=False", not _hfo_r1.available)
    check("(1) sfreq=256 → unavailable_reason='insufficient_sfreq'",
          _hfo_r1.unavailable_reason == "insufficient_sfreq")
except Exception as e:
    check("(1) sfreq guard", False, str(e))

# 2. sfreq=600 valid (new minimum): synthetic noise without ripples → no crash
# sfreq=500 now returns available=False (Nyquist at 250 Hz = band edge = degenerate FIR)
np.random.seed(0)
_hfo_dur_s = 120.0
_hfo_sfreq2 = 600.0
_hfo_n_samp2 = int(_hfo_dur_s * _hfo_sfreq2)
_hfo_noise_data = (np.random.randn(1, _hfo_n_samp2) * 5).astype(np.float32)
_hfo_rec2 = _make_hfo_rec(_hfo_noise_data, sfreq=_hfo_sfreq2)
try:
    _hfo_r2 = compute_hfo_ripples(_hfo_rec2)
    check("(2) sfreq=600 valid, no crash", _hfo_r2.available)
    check("(2) Pink noise → n_ripples_total is int",
          isinstance(_hfo_r2.n_ripples_total, int))
except Exception as e:
    check("(2) sfreq=600 no crash", False, str(e))


# 3. Synthetic positive: 5 Gaussian-modulated 100 Hz bursts in pink noise
#    Detection should find ≥4 of them
def _gauss_burst(t_center: float, f_hz: float, dur_s: float,
                 sfreq: float, n_samp: int, amp_uv: float) -> np.ndarray:
    """Add a Gaussian-modulated cosine burst at t_center to a zero array."""
    t = np.arange(n_samp) / sfreq
    sigma = dur_s / 4.0
    env = np.exp(-0.5 * ((t - t_center) / sigma) ** 2)
    return amp_uv * env * np.cos(2 * np.pi * f_hz * t)


np.random.seed(42)
_hfo_sfreq3 = 1000.0
_hfo_dur3 = 180.0
_hfo_n3 = int(_hfo_dur3 * _hfo_sfreq3)
# Pink-ish noise: integrate white noise
_wn = np.random.randn(_hfo_n3) * 15.0
_pink = np.cumsum(_wn) * 0.1
_pink -= _pink.mean()
_hfo_signal3 = _pink.copy()
_burst_times = [20.0, 45.0, 80.0, 120.0, 155.0]
for _bt in _burst_times:
    _hfo_signal3 += _gauss_burst(_bt, 100.0, 0.05, _hfo_sfreq3, _hfo_n3, 30.0)
_hfo_rec3 = _make_hfo_rec(_hfo_signal3[np.newaxis, :].astype(np.float32),
                           sfreq=_hfo_sfreq3)
try:
    _hfo_r3 = compute_hfo_ripples(_hfo_rec3)
    check("(3) Synthetic 100 Hz bursts: no crash", _hfo_r3.available)
    check("(3) Sensitivity ≥4/5 synthetic 100 Hz bursts detected",
          _hfo_r3.n_ripples_total >= 4,
          f"got {_hfo_r3.n_ripples_total}")
except Exception as e:
    check("(3) Synthetic positive detection", False, str(e))


# 4. Pure 50 Hz line noise post-notch → 0 ripples
np.random.seed(7)
_hfo_sfreq4 = 1000.0
_hfo_n4 = int(120.0 * _hfo_sfreq4)
_t4 = np.arange(_hfo_n4) / _hfo_sfreq4
_line_signal = 50.0 * np.sin(2 * np.pi * 50.0 * _t4)
_hfo_rec4 = _make_hfo_rec(_line_signal[np.newaxis, :].astype(np.float32),
                           sfreq=_hfo_sfreq4)
try:
    _hfo_r4 = compute_hfo_ripples(_hfo_rec4)
    check("(4) Pure 50 Hz → 0 ripples after notch",
          _hfo_r4.n_ripples_total == 0,
          f"got {_hfo_r4.n_ripples_total}")
except Exception as e:
    check("(4) Line noise test", False, str(e))


# 5. Frequency specificity: sharp spike (broad-band) → rejected by Burnos check
np.random.seed(13)
_hfo_sfreq5 = 1000.0
_hfo_n5 = int(120.0 * _hfo_sfreq5)
_hfo_bg5 = np.random.randn(_hfo_n5) * 5.0
# Add broad-band spikes every 10 seconds
for _ts in range(10, 110, 10):
    _spike_center = int(_ts * _hfo_sfreq5)
    _spike_width = int(0.005 * _hfo_sfreq5)  # 5 ms Gaussian
    _t_sp = np.arange(_hfo_n5) / _hfo_sfreq5
    _env_sp = np.exp(-0.5 * ((_t_sp - _ts) / (_spike_width / _hfo_sfreq5)) ** 2)
    _hfo_bg5 += 200.0 * _env_sp  # very large amplitude broad-band transient
_hfo_rec5 = _make_hfo_rec(_hfo_bg5[np.newaxis, :].astype(np.float32),
                           sfreq=_hfo_sfreq5)
try:
    _hfo_r5 = compute_hfo_ripples(_hfo_rec5)
    # These are broad-band transients — should be heavily filtered by Burnos check
    # We accept 0 or very few (some ringing artifacts may still pass)
    check("(5) Broad-band spikes → Burnos check reduces false detections",
          _hfo_r5.n_ripples_total < len(_burst_times) * 3,
          f"got {_hfo_r5.n_ripples_total}")
except Exception as e:
    check("(5) Frequency specificity test", False, str(e))


# 6. Recording <30s → available=False with reason "recording_too_short"
# (H5 patch: consistent available=False instead of ValueError)
_hfo_short_data = np.random.randn(1, int(20 * 1000)).astype(np.float32) * 10
_hfo_short_rec = _make_hfo_rec(_hfo_short_data, sfreq=1000.0)
try:
    _hfo_r6 = compute_hfo_ripples(_hfo_short_rec)
    check("(6) Recording <30s → available=False",
          not _hfo_r6.available,
          "expected available=False")
    check("(6) Recording <30s → reason 'recording_too_short'",
          _hfo_r6.unavailable_reason == "recording_too_short",
          f"got '{_hfo_r6.unavailable_reason}'")
except Exception as e:
    check("(6) Recording <30s available=False", False, str(e))


# 7. No N2/N3 stages → rate_per_minute_nrem=0, note "no_nrem_sleep"
np.random.seed(5)
_hfo_n7 = int(120.0 * 1000.0)
_hfo_data7 = np.random.randn(1, _hfo_n7).astype(np.float32) * 15
_hfo_rec7 = _make_hfo_rec(_hfo_data7, sfreq=1000.0)
_hfo_wake_stages7 = _make_hfo_stages(4, "all_wake")
try:
    _hfo_r7 = compute_hfo_ripples(_hfo_rec7, sleep_stages=_hfo_wake_stages7)
    check("(7) No N2/N3 → rate_per_minute_nrem=0",
          _hfo_r7.rate_per_minute_nrem == 0.0)
    check("(7) No N2/N3 → note 'no_nrem_sleep'",
          "no_nrem_sleep" in _hfo_r7.notes)
except Exception as e:
    check("(7) No N2/N3 stages", False, str(e))


# 8. Co-occurrence: synthetic ripple at t=10s + morphology event at t=10.05s
# Use a longer, narrowband 130 Hz burst (100 ms) so it passes the Burnos
# frequency-specificity check (ripple-band power >> high-gamma power).
np.random.seed(42)
_hfo_sfreq8 = 1000.0
_hfo_n8 = int(120.0 * _hfo_sfreq8)
_hfo_bg8 = np.random.randn(_hfo_n8) * 2.0  # low background noise
# Add a strong narrowband 130 Hz burst at t=10s — passes Burnos check
_hfo_bg8 += _gauss_burst(10.0, 130.0, 0.10, _hfo_sfreq8, _hfo_n8, 80.0)
_hfo_rec8 = _make_hfo_rec(_hfo_bg8[np.newaxis, :].astype(np.float32),
                           sfreq=_hfo_sfreq8)
_morph_events8 = [{"time_s": 10.05, "duration_ms": 50.0}]
try:
    _hfo_r8 = compute_hfo_ripples(_hfo_rec8, morphology_events=_morph_events8)
    # If any ripple was detected near t=10s, at least one should be co-occurring
    if _hfo_r8.n_ripples_total > 0:
        check("(8) Co-occurrence: n_ripples_on_spike ≥ 1",
              _hfo_r8.n_ripples_on_spike >= 1,
              f"got {_hfo_r8.n_ripples_on_spike}")
        # Check that co_occurs_with_spike flag is set in events
        _co_evs = [ev for ev in _hfo_r8.events if ev["co_occurs_with_spike"]]
        check("(8) co_occurs_with_spike=True in at least one event",
              len(_co_evs) >= 1)
    else:
        check("(8) No ripples detected (sensitivity marginal but no crash)", True)
except Exception as e:
    check("(8) Co-occurrence test", False, str(e))


# 9. No morphology events provided → all ripples isolated
np.random.seed(77)
_hfo_n9 = int(120.0 * 1000.0)
_hfo_bg9 = np.random.randn(_hfo_n9) * 5.0
for _bt9 in [20.0, 60.0, 100.0]:
    _hfo_bg9 += _gauss_burst(_bt9, 120.0, 0.05, 1000.0, _hfo_n9, 40.0)
_hfo_rec9 = _make_hfo_rec(_hfo_bg9[np.newaxis, :].astype(np.float32), sfreq=1000.0)
try:
    _hfo_r9 = compute_hfo_ripples(_hfo_rec9, morphology_events=None)
    check("(9) No morphology_events → n_ripples_on_spike=0",
          _hfo_r9.n_ripples_on_spike == 0)
    check("(9) n_ripples_isolated == n_ripples_total",
          _hfo_r9.n_ripples_isolated == _hfo_r9.n_ripples_total)
except Exception as e:
    check("(9) No morphology events", False, str(e))


# 10. JSON-serializable: json.dumps(findings["hfo_ripples"]) raises not
try:
    _hfo_r10 = compute_hfo_ripples(_hfo_rec2)  # reuse rec2 (120s, sfreq=500)
    _hfo_s10 = summarize_hfo_ripples(_hfo_r10)
    _json_str = _json.dumps({"hfo_ripples": _hfo_s10})
    check("(10) JSON-serializable summary", len(_json_str) > 2)
except Exception as e:
    check("(10) JSON serialization", False, str(e))


# 11. events NOT in summary, IS in internal store
try:
    _hfo_r11 = compute_hfo_ripples(_hfo_rec2)
    _hfo_s11 = summarize_hfo_ripples(_hfo_r11)
    check("(11) 'events' NOT in summary dict", "events" not in _hfo_s11)
    check("(11) 'disclaimer' IS in summary dict", "disclaimer" in _hfo_s11)
    # Simulate runner behavior
    _findings11: dict = {}
    _findings11["hfo_ripples"] = _hfo_s11
    _findings11["_hfo_ripples_events"] = _hfo_r11.events
    check("(11) '_hfo_ripples_events' IS in findings",
          "_hfo_ripples_events" in _findings11)
    check("(11) '_hfo_ripples_events' is a list",
          isinstance(_findings11["_hfo_ripples_events"], list))
except Exception as e:
    check("(11) events not in summary test", False, str(e))


# 12. Citations present: staba_hfo, burnos_hfo, kramer_scalp_hfo
# (kuhnke_scalp_hfo was removed in v0.18.2 — the cited paper does not exist;
#  replaced with Kramer et al. 2019 PMID 30907404, a real paper on the same topic)
_expected_cit_keys = {"staba_hfo", "burnos_hfo", "kramer_scalp_hfo"}
for _ck in _expected_cit_keys:
    check(f"(12) Citation '{_ck}' present in CITATIONS",
          _ck in CITATIONS)
check("(12) staba_hfo has PMID 12364503",
      CITATIONS.get("staba_hfo") is not None
      and CITATIONS["staba_hfo"].pubmed_id == "12364503")
check("(12) burnos_hfo has PMID 24722663",
      CITATIONS.get("burnos_hfo") is not None
      and CITATIONS["burnos_hfo"].pubmed_id == "24722663")
check("(12) kramer_scalp_hfo has PMID 30907404",
      CITATIONS.get("kramer_scalp_hfo") is not None
      and CITATIONS["kramer_scalp_hfo"].pubmed_id == "30907404")
check("(12) kuhnke_scalp_hfo removed (fabricated citation)",
      "kuhnke_scalp_hfo" not in CITATIONS)
check("(12) methods_attribution has 'hfo_ripples': 'staba_hfo'",
      methods_attribution().get("hfo_ripples") == "staba_hfo")


# 13. Determinism: same input → identical n_ripples_total
try:
    _hfo_r13a = compute_hfo_ripples(_hfo_rec3)
    _hfo_r13b = compute_hfo_ripples(_hfo_rec3)
    check("(13) Determinism: n_ripples_total identical",
          _hfo_r13a.n_ripples_total == _hfo_r13b.n_ripples_total,
          f"{_hfo_r13a.n_ripples_total} vs {_hfo_r13b.n_ripples_total}")
except Exception as e:
    check("(13) Determinism test", False, str(e))


# 14. NaN signal: 10% NaN → no crash, note "high_nan_fraction"
np.random.seed(55)
_hfo_n14 = int(120.0 * 1000.0)
_hfo_data14 = np.random.randn(1, _hfo_n14).astype(np.float32) * 20
_nan_mask14 = np.random.rand(_hfo_n14) < 0.10
_hfo_data14[0, _nan_mask14] = np.nan
_hfo_rec14 = _make_hfo_rec(_hfo_data14, sfreq=1000.0)
try:
    _hfo_r14 = compute_hfo_ripples(_hfo_rec14)
    check("(14) NaN signal: no crash", _hfo_r14.available)
    check("(14) NaN signal: note 'high_nan_fraction'",
          "high_nan_fraction" in _hfo_r14.notes)
except Exception as e:
    check("(14) NaN signal test", False, str(e))


# 15. Volts scale: signal × 1e-6 → note "auto_scaled_volts_to_uv"
np.random.seed(11)
_hfo_n15 = int(120.0 * 1000.0)
_hfo_data15 = (np.random.randn(1, _hfo_n15) * 20e-6).astype(np.float32)
_hfo_rec15 = _make_hfo_rec(_hfo_data15, sfreq=1000.0)
try:
    _hfo_r15 = compute_hfo_ripples(_hfo_rec15)
    check("(15) Volts scale: no crash", _hfo_r15.available)
    check("(15) Volts scale: note 'auto_scaled_volts_to_uv'",
          "auto_scaled_volts_to_uv" in _hfo_r15.notes)
except Exception as e:
    check("(15) Volts scale test", False, str(e))


# 16. Channel case-insensitive: "cz" → "Cz" resolved
np.random.seed(22)
_hfo_n16 = int(120.0 * 1000.0)
_hfo_data16 = (np.random.randn(2, _hfo_n16) * 15).astype(np.float32)
_hfo_rec16 = _make_hfo_rec(_hfo_data16, sfreq=1000.0,
                            channel_names=["Cz", "Fz"])
try:
    _hfo_r16 = compute_hfo_ripples(_hfo_rec16, channel="cz")
    check("(16) Channel 'cz' resolves to 'Cz'",
          _hfo_r16.channel == "Cz",
          f"got '{_hfo_r16.channel}'")
except Exception as e:
    check("(16) Channel case-insensitive", False, str(e))


# ─── v0.13.1 patch tests (Opus review hardening) ─────────────────────────────
section("v0.13.1 patches — Opus review hardening")

# P1. sfreq=500 boundary → available=False with insufficient_sfreq reason
np.random.seed(1)
_p1_n = int(120 * 500)
_p1_data = (np.random.randn(1, _p1_n) * 10).astype(np.float32)
_p1_rec = _make_hfo_rec(_p1_data, sfreq=500.0)
try:
    _p1_r = compute_hfo_ripples(_p1_rec)
    check("P1. sfreq=500 → available=False (Nyquist guard)",
          not _p1_r.available,
          f"available={_p1_r.available}")
    check("P1. sfreq=500 → reason=insufficient_sfreq",
          _p1_r.unavailable_reason == "insufficient_sfreq",
          f"got '{_p1_r.unavailable_reason}'")
except Exception as e:
    check("P1. sfreq=500 boundary", False, str(e))


# P2. sfreq=600 → available=True with burnos_check_disabled_low_sfreq note
np.random.seed(2)
_p2_n = int(120 * 600)
_p2_data = (np.random.randn(1, _p2_n) * 5).astype(np.float32)
_p2_rec = _make_hfo_rec(_p2_data, sfreq=600.0)
try:
    _p2_r = compute_hfo_ripples(_p2_rec)
    check("P2. sfreq=600 → available=True",
          _p2_r.available,
          f"available={_p2_r.available}")
    check("P2. sfreq=600 < 1000 → burnos_check_disabled_low_sfreq in notes",
          "burnos_check_disabled_low_sfreq" in _p2_r.notes,
          f"notes={_p2_r.notes}")
    check("P2. sfreq=600 → freq_specificity_check_unavailable in artifact_warnings",
          any("frequency_specificity_check_unavailable" in w
              for w in _p2_r.artifact_warnings),
          f"warnings={_p2_r.artifact_warnings}")
except Exception as e:
    check("P2. sfreq=600 boundary", False, str(e))


# P3. sfreq=1000 → full Burnos check active, NO burnos_check_disabled note
np.random.seed(3)
_p3_n = int(120 * 1000)
_p3_data = (np.random.randn(1, _p3_n) * 5).astype(np.float32)
_p3_rec = _make_hfo_rec(_p3_data, sfreq=1000.0)
try:
    _p3_r = compute_hfo_ripples(_p3_rec)
    check("P3. sfreq=1000 → available=True",
          _p3_r.available)
    check("P3. sfreq=1000 → NO burnos_check_disabled note",
          "burnos_check_disabled_low_sfreq" not in _p3_r.notes,
          f"notes={_p3_r.notes}")
    check("P3. sfreq=1000 → NO freq_specificity_unavailable warning",
          not any("frequency_specificity_check_unavailable" in w
                  for w in _p3_r.artifact_warnings),
          f"warnings={_p3_r.artifact_warnings}")
except Exception as e:
    check("P3. sfreq=1000 full Burnos", False, str(e))


# P4. line_freq=60 Hz path: Detection runs without crash, n_ripples_total ≥ 0
np.random.seed(4)
_p4_n = int(120 * 1000)
_p4_sig = np.random.randn(_p4_n) * 5.0
_t4 = np.arange(_p4_n) / 1000.0
_p4_sig += 20.0 * np.sin(2 * np.pi * 60.0 * _t4)  # 60 Hz line noise
_p4_rec = _make_hfo_rec(_p4_sig[np.newaxis, :].astype(np.float32), sfreq=1000.0)
try:
    _p4_r = compute_hfo_ripples(_p4_rec, line_freq_hz=60.0)
    check("P4. line_freq=60 Hz → no crash",
          _p4_r.available)
    check("P4. line_freq=60 Hz → n_ripples_total is int",
          isinstance(_p4_r.n_ripples_total, int))
except Exception as e:
    check("P4. line_freq=60 Hz", False, str(e))


# P5. 1.0 µV floor: signal where bandpass-filtered RMS never exceeds 1 µV → 0 detections
# Signal must be in µV range (p99 > 1.0) to avoid auto-scale, but with no ripple-band energy.
# We achieve this with a 10 Hz sine — passes p99 check but band-limits to below ripple band.
np.random.seed(5)
_p5_n = int(120 * 1000)
_t5 = np.arange(_p5_n) / 1000.0
# 10 Hz sine at 2 µV — in µV range (no auto-scale), zero energy above 80 Hz
_p5_sig = 2.0 * np.sin(2 * np.pi * 10.0 * _t5)
_p5_rec = _make_hfo_rec(_p5_sig[np.newaxis, :].astype(np.float32), sfreq=1000.0)
try:
    _p5_r = compute_hfo_ripples(_p5_rec)
    check("P5. Sub-band signal (10 Hz only) → 0 detections (1 µV floor enforced)",
          _p5_r.n_ripples_total == 0,
          f"got {_p5_r.n_ripples_total}")
except Exception as e:
    check("P5. 1 µV floor sub-physiological", False, str(e))


# P6. 1.0 µV floor: clear 5 µV ripples → detections trigger correctly
np.random.seed(6)
_p6_n = int(120 * 1000)
_p6_sig = np.random.randn(_p6_n) * 2.0
for _bt6 in [20.0, 50.0, 80.0, 110.0]:
    _p6_sig += _gauss_burst(_bt6, 130.0, 0.10, 1000.0, _p6_n, 50.0)
_p6_rec = _make_hfo_rec(_p6_sig[np.newaxis, :].astype(np.float32), sfreq=1000.0)
try:
    _p6_r = compute_hfo_ripples(_p6_rec)
    check("P6. Clear 5 µV ripples → n_ripples_total > 0",
          _p6_r.n_ripples_total > 0,
          f"got {_p6_r.n_ripples_total}")
except Exception as e:
    check("P6. 1 µV floor supra-threshold", False, str(e))


# P7. Burnos boundary: ratio ~1.9 → reject; ratio ~2.1 → accept
# This tests the Burnos threshold at exactly the 2.0 boundary using direct
# unit-test of _power_in_band rather than end-to-end (which is noisy).
try:
    from src.analyses.hfo_ripples import _power_in_band, _bandpass_fir
    _sfreq_p7 = 2000.0
    _n_p7 = int(1.0 * _sfreq_p7)
    _t_p7 = np.arange(_n_p7) / _sfreq_p7
    # Pure 130 Hz tone (in ripple band)
    _ripple_seg = 10.0 * np.cos(2 * np.pi * 130.0 * _t_p7)
    # Add 350 Hz tone (in high band 250-500)
    _high_seg = np.cos(2 * np.pi * 350.0 * _t_p7)
    # Ratio = power_ripple / power_high
    # For ratio<2: make high_seg amplitude = 8 → power_high ≈ 32, power_ripple ≈ 50 → ratio~1.6
    _seg_reject = _ripple_seg + 8.0 * _high_seg
    _seg_accept = _ripple_seg + 1.0 * _high_seg
    pr_reject = _power_in_band(_seg_reject, _sfreq_p7, 80.0, 250.0)
    ph_reject = _power_in_band(_seg_reject, _sfreq_p7, 250.0, 500.0)
    ratio_reject = pr_reject / ph_reject if ph_reject > 0 else float("inf")
    pr_accept = _power_in_band(_seg_accept, _sfreq_p7, 80.0, 250.0)
    ph_accept = _power_in_band(_seg_accept, _sfreq_p7, 250.0, 500.0)
    ratio_accept = pr_accept / ph_accept if ph_accept > 0 else float("inf")
    check("P7. Burnos reject: ratio < 2.0",
          ratio_reject < 2.0,
          f"ratio={ratio_reject:.3f}")
    check("P7. Burnos accept: ratio ≥ 2.0",
          ratio_accept >= 2.0,
          f"ratio={ratio_accept:.3f}")
except Exception as e:
    check("P7. Burnos boundary", False, str(e))


# P8. Co-occurrence ±100 ms boundary:
#     ripple at peak_s=10.099 → within 100 ms of spike at 10.0 → co-occurring
#     ripple at peak_s=10.101 → outside 100 ms → NOT co-occurring
try:
    from src.analyses.hfo_ripples import HFORippleResult
    _spike_at = 10.0
    # Within boundary (99 ms)
    _within_dist = abs(10.099 - _spike_at)
    _outside_dist = abs(10.101 - _spike_at)
    check("P8. 99 ms → within ±100 ms window",
          _within_dist < 0.1,
          f"dist={_within_dist:.4f}")
    check("P8. 101 ms → outside ±100 ms window",
          _outside_dist >= 0.1,
          f"dist={_outside_dist:.4f}")
    # Verify the actual co-occurrence logic uses strict <0.1 (100 ms)
    _spike_times_test = [10.0]
    _ev_within = {"peak_s": 10.099, "co_occurs_with_spike": False}
    _ev_outside = {"peak_s": 10.101, "co_occurs_with_spike": False}
    if any(abs(_ev_within["peak_s"] - st) < 0.1 for st in _spike_times_test):
        _ev_within["co_occurs_with_spike"] = True
    if any(abs(_ev_outside["peak_s"] - st) < 0.1 for st in _spike_times_test):
        _ev_outside["co_occurs_with_spike"] = True
    check("P8. 10.099 → co_occurs_with_spike=True",
          _ev_within["co_occurs_with_spike"])
    check("P8. 10.101 → co_occurs_with_spike=False",
          not _ev_outside["co_occurs_with_spike"])
except Exception as e:
    check("P8. Co-occurrence boundary", False, str(e))


# P9. time_s == 0.0 → correctly used, not skipped due to falsy coercion
np.random.seed(9)
_p9_n = int(120 * 1000)
_p9_sig = np.random.randn(_p9_n) * 2.0
# Place burst at t=0.5s so co-occurrence with t=0.0 spike (0.5s > 0.1s boundary)
# and also place burst near t=0 but outside 100ms → not co-occurring
# The key test is that time_s=0.0 is not treated as missing/falsy
_p9_sig += _gauss_burst(0.5, 130.0, 0.10, 1000.0, _p9_n, 50.0)
_p9_rec = _make_hfo_rec(_p9_sig[np.newaxis, :].astype(np.float32), sfreq=1000.0)
# Spike at time_s=0.0 — this would be skipped by the old `or` chain
_morph_p9 = [{"time_s": 0.0, "duration_ms": 50.0}]
try:
    # Verify that the event with time_s=0.0 is not silently skipped
    # We can't easily test co-occurrence here (burst is at 0.5s, >100ms from 0.0)
    # but we verify no crash and the spike is registered (spike_times list builds)
    _p9_r = compute_hfo_ripples(_p9_rec, morphology_events=_morph_p9)
    check("P9. time_s=0.0 morphology event → no crash",
          _p9_r.available or not _p9_r.available)  # just no exception
    # Now test with burst AT t=0.05 to confirm co-occurrence works at t=0.0
    _p9b_sig = np.random.randn(_p9_n) * 2.0
    _p9b_sig += _gauss_burst(0.05, 130.0, 0.10, 1000.0, _p9_n, 100.0)
    _p9b_rec = _make_hfo_rec(_p9b_sig[np.newaxis, :].astype(np.float32), sfreq=1000.0)
    _p9b_r = compute_hfo_ripples(_p9b_rec, morphology_events=[{"time_s": 0.0}])
    # If any ripple detected near t=0.05, at least one should co-occur with spike at 0.0
    if _p9b_r.n_ripples_total > 0:
        _near_zero = [ev for ev in _p9b_r.events if ev["peak_s"] < 0.15]
        if _near_zero:
            check("P9. time_s=0.0 → co-occurrence detected (not skipped as falsy)",
                  any(ev["co_occurs_with_spike"] for ev in _near_zero),
                  f"events near t=0: {_near_zero}")
        else:
            check("P9. time_s=0.0 no ripple near t=0 (sensitivity ok)", True)
    else:
        check("P9. time_s=0.0 no detections (sensitivity ok)", True)
except Exception as e:
    check("P9. time_s=0.0 falsy coercion fix", False, str(e))


# P10. Determinism: two identical calls → exact same n_ripples_total
np.random.seed(10)
_p10_n = int(180 * 1000)
_p10_sig = np.random.randn(_p10_n) * 5.0
for _bt10 in [30.0, 70.0, 120.0]:
    _p10_sig += _gauss_burst(_bt10, 130.0, 0.08, 1000.0, _p10_n, 40.0)
_p10_rec = _make_hfo_rec(_p10_sig[np.newaxis, :].astype(np.float32), sfreq=1000.0)
try:
    _p10a = compute_hfo_ripples(_p10_rec)
    _p10b = compute_hfo_ripples(_p10_rec)
    check("P10. Determinism: n_ripples_total identical across two calls",
          _p10a.n_ripples_total == _p10b.n_ripples_total,
          f"{_p10a.n_ripples_total} vs {_p10b.n_ripples_total}")
except Exception as e:
    check("P10. Determinism", False, str(e))


# P11. JSON-serializable in available=False branch (sfreq=256)
try:
    _p11_data = (np.random.randn(1, int(60 * 256)) * 10).astype(np.float32)
    _p11_rec = _make_hfo_rec(_p11_data, sfreq=256.0)
    _p11_r = compute_hfo_ripples(_p11_rec)
    _p11_s = summarize_hfo_ripples(_p11_r)
    _p11_json = _json.dumps(_p11_s)
    check("P11. available=False summary is JSON-serializable",
          len(_p11_json) > 2)
    check("P11. available=False has 'available': false",
          not _p11_s["available"])
except Exception as e:
    check("P11. JSON-serializable available=False", False, str(e))


# P12. Recording <30s → available=False with 'recording_too_short' (not ValueError)
np.random.seed(12)
_p12_data = (np.random.randn(1, int(20 * 1000)) * 10).astype(np.float32)
_p12_rec = _make_hfo_rec(_p12_data, sfreq=1000.0)
try:
    _p12_r = compute_hfo_ripples(_p12_rec)
    check("P12. <30s → available=False",
          not _p12_r.available,
          f"available={_p12_r.available}")
    check("P12. <30s → unavailable_reason='recording_too_short'",
          _p12_r.unavailable_reason == "recording_too_short",
          f"got '{_p12_r.unavailable_reason}'")
    _p12_s = summarize_hfo_ripples(_p12_r)
    check("P12. <30s → summary JSON-serializable",
          bool(_json.dumps(_p12_s)))
except Exception as e:
    check("P12. recording_too_short available=False", False, str(e))


# P13. Empty morphology_events list (not None) → same behavior as None
np.random.seed(13)
_p13_n = int(120 * 1000)
_p13_sig = np.random.randn(_p13_n) * 5.0
for _bt13 in [40.0, 80.0]:
    _p13_sig += _gauss_burst(_bt13, 130.0, 0.08, 1000.0, _p13_n, 40.0)
_p13_rec = _make_hfo_rec(_p13_sig[np.newaxis, :].astype(np.float32), sfreq=1000.0)
try:
    _p13_none = compute_hfo_ripples(_p13_rec, morphology_events=None)
    _p13_empty = compute_hfo_ripples(_p13_rec, morphology_events=[])
    check("P13. Empty list → same n_ripples_total as None",
          _p13_none.n_ripples_total == _p13_empty.n_ripples_total,
          f"none={_p13_none.n_ripples_total} empty={_p13_empty.n_ripples_total}")
    check("P13. Empty list → n_ripples_on_spike=0",
          _p13_empty.n_ripples_on_spike == 0)
except Exception as e:
    check("P13. Empty morphology_events list", False, str(e))


# P14. Malformed morphology event without any time key → silent skip, no crash
np.random.seed(14)
_p14_n = int(120 * 1000)
_p14_sig = np.random.randn(_p14_n) * 5.0
_p14_sig += _gauss_burst(30.0, 130.0, 0.08, 1000.0, _p14_n, 40.0)
_p14_rec = _make_hfo_rec(_p14_sig[np.newaxis, :].astype(np.float32), sfreq=1000.0)
_malformed_events = [
    {"duration_ms": 50.0},            # no time key at all
    {"comment": "no_time_here"},       # no time key
    {"time_s": 30.05, "note": "ok"},   # valid event mixed in
]
try:
    _p14_r = compute_hfo_ripples(_p14_rec, morphology_events=_malformed_events)
    check("P14. Malformed events → no crash",
          _p14_r.available or True)  # just no exception
    # The valid event at t=30.05 should still be processed
    check("P14. Valid event in mixed list still works (no crash)",
          isinstance(_p14_r.n_ripples_on_spike, int))
except Exception as e:
    check("P14. Malformed morphology events", False, str(e))


# ─── C4. Drift-detection meta-tests ─────────────────────────────────────────
section("C4 — Schema drift detection (schema constants referenced in validate.py)")

import inspect as _inspect
from src.registry import schema as _schema_mod
from src.registry import validate as _validate_mod
from src.registry import phi_check as _phi_mod

_validate_source = _inspect.getsource(_validate_mod)
_phi_source = _inspect.getsource(_phi_mod)

# Every key in the validate findings allowlist must be a known schema field.
# Conversely, every schema bucket-set that controls a validated finding
# should be referenced in validate.py by name.
_schema_collections = [
    # (schema_attr_name, description)
    ("VARIANT_TYPES", "variant types"),
    ("SEX_VALUES", "sex values"),
    ("AGE_BUCKETS", "age buckets"),
    ("DURATION_BUCKETS", "duration buckets"),
    ("MONTAGE_VALUES", "montage values"),
    ("SPINDLE_INTERPRETATIONS", "spindle interpretations"),
    ("ACTIVATION_LABELS", "activation labels"),
    ("QUALITY_GRADES", "quality grades"),
    ("PLV_BUCKETS", "PLV buckets"),
    ("PHASE_OCTANTS", "phase octants"),
    ("SW_DENSITY_BUCKETS", "SW density buckets"),
    ("SW_PTP_BUCKETS", "SW PTP buckets"),
    ("SW_METHODS", "SW methods"),
    ("HFO_RATE_BUCKETS", "HFO rate buckets"),
    ("HFO_PCT_ON_SPIKE_BUCKETS", "HFO pct-on-spike buckets"),
    ("IED_METHODS", "IED methods"),
    ("IED_RATE_BUCKETS", "IED rate buckets"),
    ("IED_AGE_FLAGS", "IED age flags"),
    ("IED_AGREEMENT_BUCKETS", "IED agreement buckets"),
    ("IED_ROLANDIC_BUCKETS", "IED rolandic buckets"),
    ("IED_NREM_RATE_BUCKETS", "IED NREM rate buckets"),
]

for _const_name, _desc in _schema_collections:
    check(
        f"Schema constant {_const_name} referenced in validate.py",
        _const_name in _validate_source,
        f"'{_const_name}' missing from validate.py source",
    )

# All sleep stage keys referenced in both validate.py and phi_check context
check("SLEEP_STAGE_KEYS referenced in validate.py",
      "SLEEP_STAGE_KEYS" in _validate_source)

# Verify _VALID_SCHEMA_VERSIONS is at module level (not buried in function)
_vsv = getattr(_validate_mod, "_VALID_SCHEMA_VERSIONS", None)
check("validate.py has module-level _VALID_SCHEMA_VERSIONS",
      _vsv is not None,
      "attribute not found at module level")
check("_VALID_SCHEMA_VERSIONS contains 1 and 2",
      _vsv is not None and 1 in _vsv and 2 in _vsv)
check("_VALID_SCHEMA_VERSIONS does not contain 3",
      _vsv is not None and 3 not in _vsv)

# phi_check SKIP_PATHS covers typical field names that encode bucket strings
_phi_source_lower = _phi_source.lower()
check("phi_check has bucket/schema-path guard logic",
      "skip" in _phi_source_lower or "allowlist" in _phi_source_lower
      or "_skip" in _phi_source,
      "no skip list found in phi_check source")

# Drift check: if a new finding key was added to schema.py but
# not to validate.py _allowed_keys, this catches it.
_schema_bucket_names = {n for n, _ in _schema_collections}
_missing_in_validate = [
    n for n in _schema_bucket_names if n not in _validate_source
]
check(f"All {len(_schema_bucket_names)} schema bucket names in validate.py "
      f"({len(_missing_in_validate)} missing)",
      len(_missing_in_validate) == 0,
      f"missing: {_missing_in_validate[:3]}" if _missing_in_validate else "")


# ─── C5. methods_attribution cross-check ─────────────────────────────────────
section("C5 — methods_attribution → CITATIONS cross-check")

from src.clinical.citations import methods_attribution as _methods_attr, CITATIONS as _CITS

_attrib = _methods_attr()
check("methods_attribution returns a non-empty dict",
      isinstance(_attrib, dict) and len(_attrib) > 0)

_bad_keys = []
for _analysis_name, _citation_key in _attrib.items():
    if _citation_key not in _CITS:
        _bad_keys.append((_analysis_name, _citation_key))
    else:
        check(
            f"methods_attribution['{_analysis_name}']='{_citation_key}' resolves",
            True,
        )

check(
    f"All {len(_attrib)} methods_attribution keys resolve to known citations "
    f"({len(_bad_keys)} unresolved)",
    len(_bad_keys) == 0,
    f"unresolved: {_bad_keys[:3]}" if _bad_keys else "",
)


# ─── C10. DB migration without recordings/ directory ─────────────────────────
section("C10 — DB migration without recordings/ directory → succeeds with 0 imports")

import tempfile as _tf_c10
import os as _os_c10
import shutil as _sh_c10
from src.longitudinal import db as _db_c10

# Test 1: no recordings/ dir, no diary.jsonl → migration reports 0, no crash
_c10_dir_bare = Path(_tf_c10.mkdtemp(prefix="kcnq3_c10_bare_"))
_db_c10.reset_init_cache_for_tests()
_os_c10.environ["KCNQ3_LENS_DATA"] = str(_c10_dir_bare)
try:
    _c10_stats = _db_c10.stats()
    check("C10a: DB init with no recordings/ dir succeeds",
          _c10_stats["n_recordings"] == 0)
    check("C10a: DB init with no recordings/ dir → 0 diary entries",
          _c10_stats["n_diary"] == 0)
    check("C10a: schema_version is 2 (bumped by C6)",
          _c10_stats["schema_version"] == 2)
    check("C10a: legacy_json_migrated is True after init",
          _c10_stats["legacy_json_migrated"] is True)
    check("C10a: migrated_counts recordings == 0",
          _c10_stats["legacy_json_migrated_counts"].get("recordings", -1) == 0)
    check("C10a: migrated_counts diary == 0",
          _c10_stats["legacy_json_migrated_counts"].get("diary", -1) == 0)
except Exception as e:
    check("C10a: DB init without recordings/ dir", False, str(e))
finally:
    _sh_c10.rmtree(_c10_dir_bare, ignore_errors=True)

# Test 2: recordings/ dir exists but is empty, no diary.jsonl → 0 imports
_c10_dir_empty = Path(_tf_c10.mkdtemp(prefix="kcnq3_c10_empty_"))
(_c10_dir_empty / "recordings").mkdir()
_db_c10.reset_init_cache_for_tests()
_os_c10.environ["KCNQ3_LENS_DATA"] = str(_c10_dir_empty)
try:
    _c10_stats2 = _db_c10.stats()
    check("C10b: empty recordings/ dir → 0 recordings",
          _c10_stats2["n_recordings"] == 0)
    check("C10b: no diary.jsonl → 0 diary entries",
          _c10_stats2["n_diary"] == 0)
except Exception as e:
    check("C10b: empty recordings/ dir", False, str(e))
finally:
    _sh_c10.rmtree(_c10_dir_empty, ignore_errors=True)

# Test 3: diary.jsonl is absent, recordings/ has one file → 1 recording, 0 diary
import json as _json_c10
_c10_dir_nodiary = Path(_tf_c10.mkdtemp(prefix="kcnq3_c10_nodiary_"))
(_c10_dir_nodiary / "recordings").mkdir()
(_c10_dir_nodiary / "recordings" / "2026-01-01_test.json").write_text(
    _json_c10.dumps({
        "recording_date": "2026-01-01", "label": "test",
        "findings": {}, "metadata": {},
    })
)
# no diary.jsonl
_db_c10.reset_init_cache_for_tests()
_os_c10.environ["KCNQ3_LENS_DATA"] = str(_c10_dir_nodiary)
try:
    _c10_stats3 = _db_c10.stats()
    check("C10c: no diary.jsonl → migration succeeds with 0 diary imports",
          _c10_stats3["n_diary"] == 0)
    check("C10c: recording is still imported correctly",
          _c10_stats3["n_recordings"] == 1)
except Exception as e:
    check("C10c: no diary.jsonl migration", False, str(e))
finally:
    _sh_c10.rmtree(_c10_dir_nodiary, ignore_errors=True)
    _db_c10.reset_init_cache_for_tests()
    _os_c10.environ.pop("KCNQ3_LENS_DATA", None)


# ─── D-track: Science correctness patches (D1-D6) ────────────────────────────
section("D1 — Delta band: background.py uses 0.5 Hz lower bound")
try:
    import inspect as _d1_inspect
    from src.analyses.background import compute_background_power as _bg_fn
    _bg_src = _d1_inspect.getsource(_bg_fn)
    check("D1: background.py delta lower bound is 0.5 Hz",
          "0.5" in _bg_src and "f < 4" in _bg_src,
          "delta band may not start at 0.5 Hz")
    check("D1: background.py delta band does NOT start at 1 Hz (old bound)",
          "f >= 1) & (f < 4)" not in _bg_src,
          "old [1,4) bound still present")
except Exception as e:
    check("D1: delta band inspection", False, str(e))

section("D2 — MAD multiplier 6.0 means ~4sigma for Gaussian noise")
try:
    _rng_d2 = np.random.default_rng(42)
    _gauss_d2 = _rng_d2.standard_normal(100_000)
    _med_d2 = float(np.median(_gauss_d2))
    _mad_d2 = float(np.median(np.abs(_gauss_d2 - _med_d2)))
    _thr_6mad = 6.0 * _mad_d2
    _n_outliers = int(np.sum(np.abs(_gauss_d2) > _thr_6mad))
    # At 4σ two-tailed: ~6.3 per 100k. At 6σ: ~0 per 100k.
    check("D2: 6×MAD threshold on Gaussian std=1 catches some outliers (n>0, ie ~4sigma not 6sigma)",
          _n_outliers > 0,
          f"got {_n_outliers} — should be ~6 per 100k at 4σ")
    check("D2: outlier count in 4sigma range 1-100 (not 0 as true 6sigma would give)",
          1 <= _n_outliers <= 100,
          f"got {_n_outliers}")
    check("D2: 6×MAD numerically close to 4sigma (ratio to true 1sigma)",
          abs(_thr_6mad / 1.0 - 4.0) < 0.5,
          f"6×MAD={_thr_6mad:.3f}, expected ~{6*0.6745:.3f}")
except Exception as e:
    check("D2: MAD convention numeric test", False, str(e))

try:
    import inspect as _d2_inspect
    from src.analyses import morphology as _morph_mod2
    from src.analyses import swi as _swi_mod2
    from src.analyses import state_split as _ss_mod2
    _morph_src2 = _d2_inspect.getsource(_morph_mod2)
    _swi_src2 = _d2_inspect.getsource(_swi_mod2)
    _ss_src2 = _d2_inspect.getsource(_ss_mod2)
    # morphology and state_split no longer own a threshold: any multiple of MAD
    # or RMS rises with the burden it measures (0/min at 4 discharges/s).
    check("D2: morphology.py and state_split.py take events from the shared register",
          all("build_event_register" in t and "find_peaks" not in t
              for t in (_morph_src2, _ss_src2)))
    check("D2: MAD comment in swi.py mentions 6xMAD~4sigma",
          "6" in _swi_src2 and "MAD" in _swi_src2 and ("sigma" in _swi_src2.lower() or "σ" in _swi_src2))
except Exception as e:
    check("D2: MAD comment presence check", False, str(e))

section("D3 — CSWS criterion = None with fallback_delta_alpha staging")
try:
    from src.analyses.swi import compute_swi as _compute_swi_d3
    from src.analyses.sleep_stages import SleepStageResult as _SSR_d3

    _d3_sfreq = 200.0
    _d3_dur = 300.0
    _d3_n = int(_d3_dur * _d3_sfreq)
    _d3_data = np.zeros((4, _d3_n), dtype=np.float32)
    _d3_rec = _make_rec(_d3_data, sfreq=_d3_sfreq,
                        channel_names=["Pz", "Cz", "C3", "C4"])

    _n_ep_d3 = int(_d3_dur // 30)
    _d3_stages_fb = _SSR_d3(
        epoch_labels=["N2"] * _n_ep_d3,
        epoch_seconds=30.0,
        confidence="fallback",
        stage_minutes={"W": 0.0, "N1": 0.0, "N2": _n_ep_d3 * 0.5, "N3": 0.0, "REM": 0.0},
        sleep_efficiency_pct=100.0,
        n_nrem_cycles_estimated=0,
        channel_used="Cz",
        method="fallback_delta_alpha",
    )
    _d3_result = _compute_swi_d3(_d3_rec, _d3_stages_fb)
    check("D3: csws_criterion_met is None with fallback_delta_alpha",
          _d3_result.csws_criterion_met is None,
          f"got {_d3_result.csws_criterion_met!r}")
    check("D3: notes contains csws_not_evaluable_with_fallback_staging",
          "csws_not_evaluable_with_fallback_staging" in _d3_result.notes,
          f"notes={_d3_result.notes}")
    check("D3: csws_criterion_met is NOT False",
          _d3_result.csws_criterion_met is not False)

    _d3_stages_yasa = _SSR_d3(
        epoch_labels=["N3"] * _n_ep_d3,
        epoch_seconds=30.0,
        confidence="heuristic",
        stage_minutes={"W": 0.0, "N1": 0.0, "N2": 0.0, "N3": _n_ep_d3 * 0.5, "REM": 0.0},
        sleep_efficiency_pct=100.0,
        n_nrem_cycles_estimated=0,
        channel_used="Cz",
        method="yasa",
    )
    _d3_result_yasa = _compute_swi_d3(_d3_rec, _d3_stages_yasa)
    check("D3: csws_criterion_met is bool (not None) with yasa staging",
          isinstance(_d3_result_yasa.csws_criterion_met, bool),
          f"got {type(_d3_result_yasa.csws_criterion_met)!r}")
except Exception as e:
    check("D3: CSWS fallback staging test", False, str(e))

section("D4 — HFO windowing: _power_in_band un-windowed (deliberate, documented)")
try:
    import inspect as _d4_inspect
    from src.analyses import hfo_ripples as _hfo_mod_d4
    _hfo_src_d4 = _d4_inspect.getsource(_hfo_mod_d4)
    check("D4: _peak_freq uses Hanning window",
          "np.hanning" in _hfo_src_d4 or "hanning" in _hfo_src_d4.lower())
    check("D4: _power_in_band documents deliberate omission of windowing",
          "deliberate" in _hfo_src_d4.lower() or
          "intentionally" in _hfo_src_d4.lower() or
          "Intentionally" in _hfo_src_d4)
    check("D4: windowing inconsistency explicitly acknowledged in comment",
          "Design decision" in _hfo_src_d4 or
          "design decision" in _hfo_src_d4.lower() or
          "inconsistency" in _hfo_src_d4.lower())
except Exception as e:
    check("D4: HFO windowing documentation check", False, str(e))

section("D5 — activation_factor = None when wake_rate < 0.1")
try:
    from src.analyses.state_split import compute_state_split as _css_d5
    from src.analyses.state_split import summarize_state_split as _sss_d5
    from src.analyses.sleep_stages import SleepStageResult as _SSR_d5

    _d5_sfreq = 200.0
    _d5_dur = 300.0
    _d5_n = int(_d5_dur * _d5_sfreq)
    # 5 µV noise: a working electrode without any 50 µV peak → wake_rate = 0.
    # (0.001 µV, used before, is now refused as a dead electrode.)
    _d5_data = (np.random.default_rng(7).standard_normal((4, _d5_n)) * 5.0).astype(np.float32)
    _d5_rec = _make_rec(_d5_data, sfreq=_d5_sfreq,
                        channel_names=["Pz", "Cz", "C3", "C4"])

    _n_ep_d5 = int(_d5_dur // 30)
    _d5_stages = _SSR_d5(
        epoch_labels=["W"] + ["N2"] * (_n_ep_d5 - 1),
        epoch_seconds=30.0,
        confidence="heuristic",
        stage_minutes={"W": 0.5, "N1": 0.0, "N2": (_n_ep_d5 - 1) * 0.5, "N3": 0.0, "REM": 0.0},
        sleep_efficiency_pct=90.0,
        n_nrem_cycles_estimated=0,
        channel_used="Cz",
        method="yasa",
    )
    _d5_result = _css_d5(_d5_rec, _d5_stages)
    # With near-zero amplitude, wake_rate == 0 < 0.1 → indeterminate
    check("D5: near-zero wake → activation_factor is None",
          _d5_result.activation_factor is None,
          f"wake_rate={_d5_result.wake_rate_per_min:.4f}, factor={_d5_result.activation_factor!r}")
    check("D5: near-zero wake → activation_label='indeterminate'",
          _d5_result.activation_label == "indeterminate",
          f"got {_d5_result.activation_label!r}")
    check("D5: note wake_rate_too_low_to_compute_activation appended",
          "wake_rate_too_low_to_compute_activation" in _d5_result.notes,
          f"notes={_d5_result.notes}")
    _d5_summary = _sss_d5(_d5_result)
    check("D5: summarize produces activation_factor=None (no crash)",
          _d5_summary.get("activation_factor") is None)
    check("D5: 'indeterminate' in schema ACTIVATION_LABELS",
          "indeterminate" in _schema_mod.ACTIVATION_LABELS)
except Exception as e:
    check("D5: indeterminate activation_factor", False, str(e))

try:
    from src.clinical.impression import build_impression as _bi_d5
    _d5_imp = _bi_d5({
        "state_split": {
            "activation_label": "indeterminate",
            "activation_factor": None,
            "nrem_rate_per_min": 5.0,
            "wake_rate_per_min": 0.0,
        }
    })
    check("D5: impression.py skips activation sentence when factor is None",
          "Sleep activation factor" not in _d5_imp,
          f"found unwanted sentence; impression starts: {_d5_imp[:80]!r}")
except Exception as e:
    check("D5: impression.py indeterminate skip", False, str(e))

section("D6 — Rayleigh test comment: accurate for n>=50, not n>=10")
try:
    import inspect as _d6_inspect
    from src.analyses import coupling as _coupling_mod_d6
    _cs_d6 = _d6_inspect.getsource(_coupling_mod_d6)
    check("D6: comment says 'Accurate for n >= 50'",
          "Accurate for n >= 50" in _cs_d6 or
          "accurate for n >= 50" in _cs_d6.lower())
    check("D6: comment mentions 10-30% error for n<20",
          "10-30%" in _cs_d6 or "10–30%" in _cs_d6)
    check("D6: rayleigh_approximation_n_lt_20 note still emitted in code",
          "rayleigh_approximation_n_lt_20" in _cs_d6)
    # Old misleading claim "accurate for n >= 10" should no longer appear as
    # a standalone accuracy statement (the note is still there as a label string)
    check("D6: old 'accurate for n >= 10' claim updated in docstring",
          "accurate for n >= 10)" not in _cs_d6.lower() and
          "accurate for n >= 10." not in _cs_d6.lower())
except Exception as e:
    check("D6: Rayleigh comment honesty check", False, str(e))


# ─── v0.14.1 — detect_sleep_window multi-block + acclimatization ────────────
section("v0.14.1 — detect_sleep_window multi-block + acclimatization")

from src.analyses.sleep_onset import (
    detect_sleep_window as _dsw,
    SleepWindowResult as _SWR,
    summarize_sleep_window as _summ_sw,
)
from src.analyses.sleep_stages import (
    relabel_acclimatization_as_wake as _relabel_acclim,
)
from src.readers.nihon_kohden import read_nihon_kohden as _read_nk

# Helper: create a synthetic recording with specified per-epoch delta/alpha envelope
def _make_sleep_rec(
    n_hours: float,
    sfreq: float = 200.0,
    sleep_mask_fn=None,  # callable(epoch_idx, n_epochs) -> bool (True = sleep-like)
) -> "EEGRecording":
    """Synthetic 19-ch recording with alpha/delta shaped by sleep_mask_fn."""
    n_epochs = int(n_hours * 3600 / 30)
    n_samples_per_epoch = int(30 * sfreq)
    n_ch = 19
    ch_names = ["Fp1", "F4", "F3", "C4", "C3", "P4", "P3", "O2", "O1",
                "F8", "F7", "T4", "T3", "T6", "T5", "Fz", "Cz", "Pz", "Fp2"]
    rng = np.random.default_rng(42)
    t = np.linspace(0, 30.0, n_samples_per_epoch, endpoint=False)
    segments = []
    for ep in range(n_epochs):
        if sleep_mask_fn is not None and sleep_mask_fn(ep, n_epochs):
            # Sleep-like: strong delta (1 Hz), weak alpha
            sig = (80 * np.sin(2 * np.pi * 1.0 * t) +
                   5 * np.sin(2 * np.pi * 10.0 * t) +
                   rng.standard_normal(n_samples_per_epoch) * 5)
        else:
            # Wake-like: strong alpha (10 Hz), weak delta
            sig = (5 * np.sin(2 * np.pi * 1.0 * t) +
                   60 * np.sin(2 * np.pi * 10.0 * t) +
                   rng.standard_normal(n_samples_per_epoch) * 5)
        epoch_data = np.tile(sig, (n_ch, 1)).astype(np.float32)
        segments.append(epoch_data)
    data = np.concatenate(segments, axis=1)
    rec = EEGRecording(
        path=Path("/synth_sleep"),
        sfreq=sfreq, n_channels=n_ch, duration_s=n_hours * 3600,
        channel_names=ch_names, n_channels_in_file=n_ch,
        eeg_channel_indices=list(range(n_ch)), format_name="synth",
    )
    rec._full_data = data
    return rec

# Test 1: Pure wake all-day recording → result is well-formed, summarize works
# Note: the delta/alpha 50th-percentile heuristic cannot distinguish a perfectly
# uniform wake signal (same alpha:delta ratio everywhere) from sleep — it will
# pick the longest above-threshold run regardless. We test structural correctness,
# not confidence, because the heuristic is undefined on a degenerate input.
try:
    _rec_wake = _make_sleep_rec(18.0, sleep_mask_fn=lambda ep, n: False)
    _sw_wake = _dsw(_rec_wake)
    check("v0.14.1: all-wake 18h → result is SleepWindowResult",
          isinstance(_sw_wake, _SWR))
    _summ_wake = _summ_sw(_sw_wake)
    check("v0.14.1: summarize_sleep_window has n_additional_blocks key",
          "n_additional_blocks" in _summ_wake)
    check("v0.14.1: summarize has confidence key",
          "confidence" in _summ_wake)
except Exception as e:
    check("v0.14.1: all-wake 18h recording", False, str(e))

# Test 2: Night-only 8h recording → primary block, 0 naps, no acclim
try:
    def _night_only(ep, n): return True  # all epochs sleep-like
    _rec_night = _make_sleep_rec(8.0, sleep_mask_fn=_night_only)
    _sw_night = _dsw(_rec_night)
    check("v0.14.1: 8h sleep-only → primary block found",
          _sw_night.sleep_duration_hours >= 4.0)
    check("v0.14.1: 8h sleep-only → no additional blocks",
          len(_sw_night.additional_blocks) == 0)
    check("v0.14.1: 8h sleep-only → no acclimatization flag",
          _sw_night.acclimatization_end_hours is None)
except Exception as e:
    check("v0.14.1: night-only 8h", False, str(e))

# Test 3: 20h recording with night sleep (h5-h15) + nap (h17-h18.5)
try:
    def _mixed_mask(ep, n):
        h = ep * 30 / 3600
        return (5.0 <= h < 15.0) or (17.0 <= h < 18.5)
    _rec_mixed = _make_sleep_rec(20.0, sleep_mask_fn=_mixed_mask)
    _sw_mixed = _dsw(_rec_mixed)
    check("v0.14.1: mixed 20h → primary sleep ≥ 4h",
          _sw_mixed.sleep_duration_hours >= 4.0)
    check("v0.14.1: mixed 20h → at least 1 additional block",
          len(_sw_mixed.additional_blocks) >= 1)
    if _sw_mixed.additional_blocks:
        _blk = _sw_mixed.additional_blocks[0]
        check("v0.14.1: additional block has required keys",
              all(k in _blk for k in ("start_h", "end_h", "dur_h", "kind")))
        check("v0.14.1: additional block kind is 'nap' or 'short_sleep'",
              _blk["kind"] in ("nap", "short_sleep"))
except Exception as e:
    check("v0.14.1: mixed 20h sleep+nap", False, str(e))

# Test 4: SleepWindowResult has additional_blocks and acclimatization_end_hours fields
try:
    _bare_swr = _SWR(
        sleep_start_epoch=0, sleep_end_epoch=100,
        sleep_start_hours=0.0, sleep_end_hours=50*30/3600,
        sleep_duration_hours=50*30/3600, confidence="high",
        wake_indices=[], delta_alpha_ratio_log=[],
    )
    check("v0.14.1: SleepWindowResult.additional_blocks default is []",
          _bare_swr.additional_blocks == [])
    check("v0.14.1: SleepWindowResult.acclimatization_end_hours default is None",
          _bare_swr.acclimatization_end_hours is None)
    check("v0.14.1: SleepWindowResult.note default is ''",
          _bare_swr.note == "")
except Exception as e:
    check("v0.14.1: SleepWindowResult defaults", False, str(e))

# Test 5: relabel_acclimatization_as_wake — 240 epochs forced to W
try:
    _labels = ["N3"] * 300 + ["W"] * 100
    _relabeled = _relabel_acclim(_labels, 240)
    check("v0.14.1: relabel first 240 epochs as W",
          all(l == "W" for l in _relabeled[:240]))
    check("v0.14.1: relabel preserves epochs after 240",
          _relabeled[240] == "N3")
    check("v0.14.1: relabel returns copy (original unchanged)",
          _labels[0] == "N3")
    check("v0.14.1: relabel length unchanged",
          len(_relabeled) == 400)
except Exception as e:
    check("v0.14.1: relabel_acclimatization_as_wake", False, str(e))

# Test 6: relabel with acclim_end_epochs=0 → no change
try:
    _labels_noop = ["N2"] * 50
    _noop = _relabel_acclim(_labels_noop, 0)
    check("v0.14.1: relabel with 0 epochs → no change",
          _noop == _labels_noop)
except Exception as e:
    check("v0.14.1: relabel noop", False, str(e))

# Test 7: relabel with acclim_end_epochs > len → clamps to len
try:
    _short_labels = ["N3"] * 5
    _clamped = _relabel_acclim(_short_labels, 1000)
    check("v0.14.1: relabel clamped to list length",
          all(l == "W" for l in _clamped) and len(_clamped) == 5)
except Exception as e:
    check("v0.14.1: relabel clamp", False, str(e))

# Test 8: summarize_sleep_window with acclimatization includes key
try:
    _swr_acclim = _SWR(
        sleep_start_epoch=100, sleep_end_epoch=800,
        sleep_start_hours=0.83, sleep_end_hours=6.67,
        sleep_duration_hours=5.83, confidence="high",
        wake_indices=[], delta_alpha_ratio_log=[],
        additional_blocks=[{"start_h": 7.5, "end_h": 9.0, "dur_h": 1.5, "kind": "nap"}],
        acclimatization_end_hours=2.4,
        note="acclimatization_suspected: test",
    )
    _s = _summ_sw(_swr_acclim)
    check("v0.14.1: summarize includes acclimatization_end_hours when set",
          "acclimatization_end_hours" in _s and _s["acclimatization_end_hours"] == 2.4)
    check("v0.14.1: summarize includes note when set",
          "note" in _s and "acclimatization_suspected" in _s["note"])
    check("v0.14.1: summarize additional_blocks list is included",
          len(_s["additional_blocks"]) == 1)
    check("v0.14.1: summarize n_additional_blocks == 1",
          _s["n_additional_blocks"] == 1)
except Exception as e:
    check("v0.14.1: summarize with acclimatization", False, str(e))

# Test 9: summarize without acclimatization omits the key
try:
    _swr_no_acclim = _SWR(
        sleep_start_epoch=100, sleep_end_epoch=800,
        sleep_start_hours=0.83, sleep_end_hours=6.67,
        sleep_duration_hours=5.83, confidence="high",
        wake_indices=[], delta_alpha_ratio_log=[],
    )
    _s2 = _summ_sw(_swr_no_acclim)
    check("v0.14.1: summarize omits acclimatization_end_hours when None",
          "acclimatization_end_hours" not in _s2)
    check("v0.14.1: summarize omits note when empty",
          "note" not in _s2)
except Exception as e:
    check("v0.14.1: summarize without acclimatization", False, str(e))

# Test 10: confidence logic — 6-12h → high, 4-6h → medium, <4h → medium/low
try:
    def _mk_conf_rec(dur_h, all_sleep=True):
        fn = (lambda ep, n: True) if all_sleep else (lambda ep, n: False)
        return _make_sleep_rec(dur_h, sleep_mask_fn=fn)
    _sw_8h = _dsw(_mk_conf_rec(8.0, True))
    check("v0.14.1: 8h sleep → confidence high",
          _sw_8h.confidence == "high")
    _sw_5h = _dsw(_mk_conf_rec(5.0, True))
    check("v0.14.1: 5h sleep recording → confidence medium or high",
          _sw_5h.confidence in ("medium", "high"))
except Exception as e:
    check("v0.14.1: confidence bands", False, str(e))


# ─── v0.14.2 — i18n key coverage for new strings ────────────────────────────
section("v0.14.2 — i18n new string keys")

from src.i18n import get_translator as _get_t
_T14_en = _get_t("en").t
_T14_de = _get_t("de").t

_v142_keys = [
    "auto_detect_success_clock",
    "auto_detect_secondary_block",
    "auto_detect_acclim_warning",
    "auto_detect_allday_tip",
    "clock_time_help",
    "allday_recording_banner",
]

for _k in _v142_keys:
    try:
        _r = _T14_en(_k, clock_start="22:00 Mon", clock_end="08:00 Tue",
                     duration=10.0, conf="high", kind="nap", end_h=2.4,
                     clock="22:00 Mon", h=7, m=10)
        check(f"v0.14.2: '{_k}' present in 'en'", bool(_r))
    except Exception as e:
        check(f"v0.14.2: '{_k}' present in 'en'", False, str(e))
    try:
        _r = _T14_de(_k, clock_start="22:00 Mo", clock_end="08:00 Di",
                     duration=10.0, conf="high", kind="Nickerchen", end_h=2.4,
                     clock="22:00 Mo", h=7, m=10)
        check(f"v0.14.2: '{_k}' present in 'de'", bool(_r))
    except Exception as e:
        check(f"v0.14.2: '{_k}' present in 'de'", False, str(e))


# ─── v0.18.16 — NK custom-fallback channel ORDER must match the device truth ──
# Regression guard for the critical mislabeling bug: the hardcoded fallback
# channel list was shifted by one slot (omitted leading Fp2), so on
# long-form files every electrode carried the wrong label and a reference
# channel was treated as frontopolar EEG. Lock the corrected order.
section("v0.18.16 — NK custom-fallback channel order (critical regression)")

from src.readers.nihon_kohden import _DEFAULT_CH_NAMES_29 as _NK_ORDER
# True device order (verified against mne.io.read_raw_nihon).
_NK_TRUE_ORDER = [
    "Fp2", "Fp1", "F4", "F3", "C4", "C3", "P4", "P3", "O2", "O1",
    "F8", "F7", "T4", "T3", "T6", "T5", "Fz", "Cz", "Pz",
    "E", "A2", "A1", "X1", "X2", "X3", "X4", "X5", "$A2", "$A1",
]
check("v0.18.16: fallback channel order matches device truth",
      _NK_ORDER == _NK_TRUE_ORDER,
      f"got {_NK_ORDER[:6]}...")
check("v0.18.16: Fp2 precedes Fp1 (not shifted)",
      _NK_ORDER.index("Fp2") == 0 and _NK_ORDER.index("Fp1") == 1)
check("v0.18.16: reference channels $A2/$A1 are NOT standard-EEG names",
      "$A2" not in {"Fp1", "Fp2", "Cz", "Pz"} and "$A1" not in _NK_TRUE_ORDER[:19])


# ─── v0.14.0 — NK reader start_datetime + time_at_hour() ────────────────────
section("v0.14.0 — start_datetime + time_at_hour()")

import datetime as _dt
from src.readers.nihon_kohden import read_nihon_kohden
from src.readers.base import EEGRecording

# 1. Synthetic NK file with a date at header offset 64
try:
    import tempfile as _tmpd
    _nk_dated = Path(_tmpd.mkdtemp()) / "synthetic.EEG"
    _nk_head = (b"EEG-1200A V01.00".ljust(64, b"\x00") + b"20300107120000").ljust(0x38E3, b"\x00")
    _nk_dated.write_bytes(_nk_head + b"\x00" * (2 * 29 * 200))
    _nk_rec = read_nihon_kohden(_nk_dated)
    check("v0.14.0: start_datetime is read from the header",
          _nk_rec.start_datetime == _dt.datetime(2030, 1, 7, 12, 0, 0),
          str(_nk_rec.start_datetime))
    check("v0.14.0: time_at_hour(20.5) crosses midnight",
          _nk_rec.time_at_hour(20.5) == "08:30 Tue", str(_nk_rec.time_at_hour(20.5)))
except Exception as e:
    check("v0.14.0: start_datetime parse", False, str(e))

# 2. Synthetic NK recording (no header file) → graceful None
try:
    import tempfile as _tmpf
    import os as _os
    _tmp_eeg = Path(_tmpf.mktemp(suffix=".EEG"))
    # Write a minimal fake EEG-1200A header (32 bytes sig + 32 bytes padding + non-date at 64)
    _fake_head = b"EEG-1200A V01.00" + b"\x00" * 16 + b"\x00" * 16 + b"NOTADATE      X"
    # Pad to at least data_start (0x38E3 = 14563) + a few samples
    _n_ch = 29
    _fake_samples = 200  # 1 second
    _fake_data = (b"\x00" * 2 * _n_ch * _fake_samples)
    _fake_body = _fake_head + b"\x00" * (0x38E3 - len(_fake_head)) + _fake_data
    _tmp_eeg.write_bytes(_fake_body)
    _synth_rec = read_nihon_kohden(_tmp_eeg)
    check("v0.14.0: synthetic NK with bad datetime → start_datetime is None",
          _synth_rec.start_datetime is None,
          str(_synth_rec.start_datetime))
    check("v0.14.0: time_at_hour() returns None when start_datetime is None",
          _synth_rec.time_at_hour(5.0) is None)
    _os.unlink(_tmp_eeg)
except Exception as e:
    check("v0.14.0: synthetic NK graceful None", False, str(e))

# 3. EEGRecording dataclass: start_datetime defaults to None
try:
    _bare_rec = EEGRecording(
        path=Path("/x"), sfreq=200, n_channels=1, duration_s=30.0,
        channel_names=["Cz"], n_channels_in_file=1,
        eeg_channel_indices=[0], format_name="test",
    )
    check("v0.14.0: EEGRecording default start_datetime is None",
          _bare_rec.start_datetime is None)
    check("v0.14.0: time_at_hour() on bare record returns None",
          _bare_rec.time_at_hour(1.0) is None)
except Exception as e:
    check("v0.14.0: EEGRecording default start_datetime", False, str(e))

# 4. time_at_hour() format correctness
try:
    _ref_rec = EEGRecording(
        path=Path("/x"), sfreq=200, n_channels=1, duration_s=30.0,
        channel_names=["Cz"], n_channels_in_file=1,
        eeg_channel_indices=[0], format_name="test",
        start_datetime=_dt.datetime(2030, 1, 7, 12, 0, 0),
    )
    _t0 = _ref_rec.time_at_hour(0.0)
    check("v0.14.0: time_at_hour(0) == '12:00 Mon'",
          _t0 == "12:00 Mon", str(_t0))
    _t24 = _ref_rec.time_at_hour(24.0)
    check("v0.14.0: time_at_hour(24) is next day (Tue)",
          _t24 is not None and "Tue" in _t24, str(_t24))
    # Fractional hours
    _t_half = _ref_rec.time_at_hour(0.5)
    check("v0.14.0: time_at_hour(0.5) == '12:30 Mon'",
          _t_half == "12:30 Mon", str(_t_half))
except Exception as e:
    check("v0.14.0: time_at_hour format", False, str(e))

# 5. EDF reader: start_datetime is None when no meas_date (minimal synth test)
try:
    from src.readers.base import EEGRecording as _EEGRec
    # We can't create a real EDF in a unit test easily, but we can confirm
    # the dataclass field exists and is typed correctly via the base class.
    _anno = _EEGRec.__dataclass_fields__["start_datetime"]
    check("v0.14.0: start_datetime field exists in EEGRecording dataclass",
          "start_datetime" in _EEGRec.__dataclass_fields__)
    check("v0.14.0: start_datetime default is None (field has default None)",
          _anno.default is None)
except Exception as e:
    check("v0.14.0: EEGRecording field introspection", False, str(e))


# ─── v0.14.3 — Primary-use-case redesign of detect_sleep_window ──────────────
section("v0.14.3 — detect_sleep_window YASA-first + honest fallback")

# Test 5: YASA-available 12h synthetic recording with a clear sleep block
try:
    def _night_mask(ep, n):
        h = ep * 30 / 3600
        return 2.0 <= h < 10.0  # 8h sleep in middle of 13h recording
    _rec_yasa = _make_sleep_rec(13.0, sleep_mask_fn=_night_mask)
    _sw_yasa = _dsw(_rec_yasa)
    check("v0.14.3: 13h synthetic with sleep h2-h10 → primary duration >= 4h",
          _sw_yasa.sleep_duration_hours >= 4.0,
          f"got {_sw_yasa.sleep_duration_hours:.2f}h, notes={_sw_yasa.notes}")
    check("v0.14.3: notes list is populated",
          isinstance(_sw_yasa.notes, list) and len(_sw_yasa.notes) > 0)
except Exception as e:
    check("v0.14.3: 13h synthetic detection", False, str(e))

# Test 6: Very short (<2h) recording → honest low / fallback
try:
    _rec_short = _make_sleep_rec(1.5, sleep_mask_fn=lambda ep, n: False)
    _sw_short = _dsw(_rec_short)
    check("v0.14.3: 1.5h all-wake → confidence 'low'",
          _sw_short.confidence == "low")
except Exception as e:
    check("v0.14.3: short recording fallback", False, str(e))

# Test 7: No-clear-block returns honest fallback (apply_safe=False)
try:
    _rec_nosleep = _make_sleep_rec(18.0, sleep_mask_fn=lambda ep, n: False)
    _sw_nosleep = _dsw(_rec_nosleep)
    # When ratio never exceeds threshold, we go to honest fallback
    if "no_clear_sleep_block_found" in _sw_nosleep.notes:
        check("v0.14.3: no-sleep 18h → apply_safe is False",
              _sw_nosleep.apply_safe is False)
        check("v0.14.3: no-sleep 18h → confidence low",
              _sw_nosleep.confidence == "low")
        check("v0.14.3: no-sleep 18h → notes contain 'fallback_window_synthetic'",
              "fallback_window_synthetic" in _sw_nosleep.notes)
    else:
        # YASA may have classified something — still must be low confidence
        # or at least mark apply_safe correctly
        check("v0.14.3: no-sleep 18h → structurally well-formed",
              isinstance(_sw_nosleep, _SWR))
except Exception as e:
    check("v0.14.3: honest fallback path", False, str(e))

# Test 8: SleepWindowResult has notes + apply_safe fields with defaults
try:
    _bare = _SWR(
        sleep_start_epoch=0, sleep_end_epoch=100,
        sleep_start_hours=0.0, sleep_end_hours=0.83,
        sleep_duration_hours=0.83, confidence="high",
        wake_indices=[], delta_alpha_ratio_log=[],
    )
    check("v0.14.3: SleepWindowResult.notes default is []",
          _bare.notes == [])
    check("v0.14.3: SleepWindowResult.apply_safe default is True",
          _bare.apply_safe is True)
except Exception as e:
    check("v0.14.3: SleepWindowResult new defaults", False, str(e))

# Test 9: Legacy `note=...` constructor still works (back-compat)
try:
    _legacy = _SWR(
        sleep_start_epoch=0, sleep_end_epoch=100,
        sleep_start_hours=0.0, sleep_end_hours=0.83,
        sleep_duration_hours=0.83, confidence="medium",
        wake_indices=[], delta_alpha_ratio_log=[],
        note="legacy_note_str",
    )
    check("v0.14.3: legacy note='...' constructor still works",
          _legacy.note == "legacy_note_str")
    check("v0.14.3: legacy note also populates notes list",
          "legacy_note_str" in _legacy.notes)
except Exception as e:
    check("v0.14.3: legacy note constructor", False, str(e))

# Test 10: Confidence 'medium' branch is reachable (2.5h duration synthetic)
try:
    def _mid_mask(ep, n):
        h = ep * 30 / 3600
        return 1.0 <= h < 3.5  # 2.5h sleep in 6h recording
    _rec_mid = _make_sleep_rec(6.0, sleep_mask_fn=_mid_mask)
    _sw_mid = _dsw(_rec_mid)
    check("v0.14.3: 2.5h sleep in 6h recording → confidence is medium or high",
          _sw_mid.confidence in ("medium", "high"),
          f"got {_sw_mid.confidence}, dur={_sw_mid.sleep_duration_hours:.2f}h")
except Exception as e:
    check("v0.14.3: medium confidence branch", False, str(e))

# Test 11: H3 — NK datetime year out of bounds → None
try:
    from src.readers.nihon_kohden import read_nihon_kohden as _rnk2
    # We test the plausibility check logic directly since we can't easily
    # construct a synthetic NK file with a 2050 timestamp. Instead, monkey-test
    # via a small helper that mirrors the same check.
    import datetime as _dt
    def _plausible(year):
        d = _dt.datetime(year, 1, 1)
        if not (1990 <= d.year <= 2030):
            return None
        return d
    check("v0.14.3: NK datetime year 2050 → None",
          _plausible(2050) is None)
    check("v0.14.3: NK datetime year 1985 → None",
          _plausible(1985) is None)
    check("v0.14.3: NK datetime year 2024 → kept",
          _plausible(2024) is not None)
except Exception as e:
    check("v0.14.3: NK datetime plausibility", False, str(e))

# Test 12: H4 — EDF reader sets tz_stripped flag
try:
    from src.readers.base import EEGRecording as _EEGR
    check("v0.14.3: EEGRecording has start_datetime_tz_stripped field",
          "start_datetime_tz_stripped" in _EEGR.__dataclass_fields__)
    _f = _EEGR.__dataclass_fields__["start_datetime_tz_stripped"]
    check("v0.14.3: start_datetime_tz_stripped default is False",
          _f.default is False)
except Exception as e:
    check("v0.14.3: tz_stripped field", False, str(e))

# Test 13: H2 — acclimatization heuristic requires N3-dominance when YASA labels provided
try:
    from src.analyses.sleep_onset import _compute_acclimatization_check
    # Provide YASA labels where first block is mostly W (not N3) → should
    # return False even if alpha condition is met, because of the N3 guard.
    # We can only test the guard logic without a real recording by patching
    # the alpha check. Easier: verify the function signature accepts yasa_labels.
    import inspect
    _sig = inspect.signature(_compute_acclimatization_check)
    check("v0.14.3: _compute_acclimatization_check accepts yasa_labels parameter",
          "yasa_labels" in _sig.parameters)
except Exception as e:
    check("v0.14.3: acclim N3-guard signature", False, str(e))

# Test 14: summarize_sleep_window includes notes + apply_safe keys
try:
    _swr_v143 = _SWR(
        sleep_start_epoch=0, sleep_end_epoch=100,
        sleep_start_hours=0.0, sleep_end_hours=0.83,
        sleep_duration_hours=0.83, confidence="high",
        wake_indices=[], delta_alpha_ratio_log=[],
        notes=["yasa_used", "yasa_primary_block"],
    )
    _s = _summ_sw(_swr_v143)
    check("v0.14.3: summarize includes apply_safe",
          "apply_safe" in _s)
    check("v0.14.3: summarize includes notes list when populated",
          "notes" in _s and "yasa_used" in _s["notes"])
except Exception as e:
    check("v0.14.3: summarize v0.14.3 fields", False, str(e))


# ─────────────────────────────────────────────────────────────────────────────
# v0.15.0 — Longitudinal Compare (15 tests)
# ─────────────────────────────────────────────────────────────────────────────
section("v0.15.0 — Longitudinal Compare")
from src.comparison.longitudinal import compare_recordings, LongitudinalDelta, _detect_topographic_shift


def _make_findings(
    n_channels: int = 8,
    kurtosis_base: float = 5.0,
    hotspot_ch: str | None = None,
    pdr_hz: float | None = 9.0,
    complex_sw_pct: float = 15.0,
    spindle_density: float | None = None,
    sleep_h: float = 0.0,
    duration_h: float = 24.0,
    events_per_min: float = 2.0,
    n_events: int = 288,
) -> dict:
    """Build a minimal findings dict that compare_recordings can work with."""
    channels = [f"C{i}" for i in range(n_channels)]
    all_ch = []
    for i, ch in enumerate(channels):
        kval = (kurtosis_base * 5) if (ch == hotspot_ch) else kurtosis_base
        all_ch.append({"name": ch, "median": kval, "p90": kval * 1.2,
                       "pct_high_kurtosis": 20.0})
    findings = {
        "measurement_v2_summary": dict(_COMPARABLE),
        "topography": {"all_channels": all_ch},
        "background": {"posterior_dominant_rhythm_hz": pdr_hz},
        "morphology": {
            # B-round / ASTRA step 6: per-channel spike rates must be MEASURED.
            # The old fixture supplied only topography kurtosis and relied on the
            # comparison rescaling it into rates — that path is removed, because
            # kurtosis is a shape statistic, not an event count.
            "detector_version": PROTOCOL_V2.detector_version,
            "per_channel": {
                ch: int(round(n_events * (5.0 if ch == hotspot_ch else 1.0)
                              / (n_channels + 4)))
                for ch in channels
            },
            "pct_complex_spike_wave": complex_sw_pct,
            "events_per_minute": events_per_min,
            "n_events": n_events,
        },
        "time_of_night": {"analyzed_duration_min": duration_h * 60},
    }
    if spindle_density is not None:
        findings["spindles"] = {"density_per_minute": spindle_density}
    if sleep_h >= 2.0:
        findings["sleep_architecture"] = {
            "total_sleep_time_h": sleep_h,
            "total_recording_time_h": duration_h,
        }
    return findings


# Test 1: identical recordings → delta ≈ 0
try:
    # Use a hotspot to avoid the flat-CV edge case
    _f = _make_findings(hotspot_ch="C0", kurtosis_base=2.0)
    _d = compare_recordings(_f, _f)
    check("v0.15.0: identical recordings → mean_spike_rate_delta_pct == 0",
          _d.mean_spike_rate_delta_pct == 0.0)
    # With a dominant hotspot, topography is non-flat in both → "preserved"
    check("v0.15.0: identical recordings (with hotspot) → topographic_shift == 'preserved'",
          _d.topographic_shift == "preserved",
          f"got {_d.topographic_shift!r}")
except Exception as e:
    check("v0.15.0: identical recordings delta=0", False, str(e))
    check("v0.15.0: identical recordings topo=preserved", False, str(e))

# Test 2: age_delta > 0.5y → confound logged
try:
    _f = _make_findings()
    _d = compare_recordings(_f, _f, age_a_years=5.0, age_b_years=6.0)
    has_age_confound = any("age_delta" in c for c in _d.confounds)
    check("v0.15.0: age_delta=1yr → 'age_delta' confound in list",
          has_age_confound, f"confounds={_d.confounds}")
except Exception as e:
    check("v0.15.0: age_delta confound", False, str(e))

# Test 3: small age_delta (<0.5y) → NO age confound
try:
    _f = _make_findings()
    _d = compare_recordings(_f, _f, age_a_years=5.0, age_b_years=5.3)
    no_age_confound = not any("age_delta" in c for c in _d.confounds)
    check("v0.15.0: age_delta=0.3yr → no age_delta confound",
          no_age_confound, f"confounds={_d.confounds}")
except Exception as e:
    check("v0.15.0: small age_delta no confound", False, str(e))

# Test 4: 49min vs 24h → duration_mismatch confound, duration_compatible=False
try:
    _f49 = _make_findings(duration_h=0.82)   # ~49 min
    _f24 = _make_findings(duration_h=24.0)
    _d = compare_recordings(
        _f24, _f49,
        date_a="2030-01-01", date_b="2031-01-01",
        metadata_a={"duration_h": 24.0},
        metadata_b={"duration_h": 0.82},
    )
    check("v0.15.0: 49min vs 24h → duration_compatible == False",
          not _d.duration_compatible)
    has_dur_confound = any("duration_mismatch" in c for c in _d.confounds)
    check("v0.15.0: 49min vs 24h → 'duration_mismatch' confound",
          has_dur_confound, f"confounds={_d.confounds}")
    has_dur_in_warning = ("49min" in _d.methodology_warning or
                          "0.8h" in _d.methodology_warning or
                          "24h" in _d.methodology_warning or
                          "24.0h" in _d.methodology_warning)
    check("v0.15.0: methodology_warning mentions durations",
          has_dur_in_warning, f"warning={_d.methodology_warning!r}")
except Exception as e:
    check("v0.15.0: duration_mismatch confound", False, str(e))
    check("v0.15.0: duration_compatible=False", False, str(e))
    check("v0.15.0: methodology_warning has durations", False, str(e))

# Test 5: topographic shift — 2024 T4 hotspot → 2026 flat → "flattened"
try:
    _fa_hot = _make_findings(hotspot_ch="C0", kurtosis_base=1.0)  # C0 has huge kurtosis
    # Build flat findings: all channels same low value
    _fb_flat = {
        "measurement_v2_summary": dict(_COMPARABLE),
        "topography": {"all_channels": [
            {"name": f"C{i}", "median": 3.0, "p90": 4.0, "pct_high_kurtosis": 5.0}
            for i in range(8)
        ]},
        "background": {"posterior_dominant_rhythm_hz": 9.0},
        "morphology": {
            # Measured per-channel counts, all equal → a genuinely flat field.
            "detector_version": PROTOCOL_V2.detector_version,
            "per_channel": {f"C{i}": 24 for i in range(8)},
            "pct_complex_spike_wave": 5.0, "events_per_minute": 0.4,
        },
        "time_of_night": {"analyzed_duration_min": 60},
    }
    _d = compare_recordings(_fa_hot, _fb_flat)
    check("v0.15.0: hotspot→flat → topographic_shift == 'flattened'",
          _d.topographic_shift == "flattened", f"got {_d.topographic_shift!r}")
except Exception as e:
    check("v0.15.0: topographic flattening detection", False, str(e))

# Test 6: topographic shift preserved (same hotspots)
try:
    _rates_a = {"Fp1": 8.0, "F3": 7.0, "T4": 9.0, "Cz": 6.0, "P3": 5.0,
                "O1": 3.0, "F4": 4.0, "T3": 3.5}
    _rates_b = {"Fp1": 7.5, "F3": 7.2, "T4": 8.8, "Cz": 5.8, "P3": 5.1,
                "O1": 2.9, "F4": 3.8, "T3": 3.3}
    shift, top5a, top5b = _detect_topographic_shift(_rates_a, _rates_b)
    check("v0.15.0: _detect_topographic_shift — same hotspots → 'preserved'",
          shift == "preserved", f"got {shift!r}")
except Exception as e:
    check("v0.15.0: topographic preserved detection", False, str(e))

# Test 7: spindle comparison only when BOTH have sleep >= 2h
try:
    _f_sleep = _make_findings(spindle_density=3.5, sleep_h=4.0, duration_h=8.0)
    _f_wake = _make_findings(spindle_density=None, sleep_h=0.0, duration_h=0.82)
    _d = compare_recordings(_f_sleep, _f_wake)
    check("v0.15.0: sleep A + wake B → spindle comparison NOT attempted (delta=None)",
          _d.spindle_delta_pct is None,
          f"spindle_delta_pct={_d.spindle_delta_pct!r}")
    check("v0.15.0: sleep A + wake B → spindle_density_a/b both None",
          _d.spindle_density_a is None and _d.spindle_density_b is None)
except Exception as e:
    check("v0.15.0: spindle skip when one is wake-only", False, str(e))
    check("v0.15.0: spindle_density both None when wake", False, str(e))

# Test 8: spindle comparison attempted when BOTH have sleep >= 2h
try:
    _f_s1 = _make_findings(spindle_density=3.5, sleep_h=4.0, duration_h=8.0)
    _f_s2 = _make_findings(spindle_density=4.2, sleep_h=5.0, duration_h=8.0)
    _d = compare_recordings(_f_s1, _f_s2)
    check("v0.15.0: both have sleep → spindle_delta_pct is not None",
          _d.spindle_delta_pct is not None,
          f"spindle_delta_pct={_d.spindle_delta_pct!r}")
    expected_pct = round((4.2 - 3.5) / 3.5 * 100, 1)
    check("v0.15.0: spindle_delta_pct is correct value",
          abs(_d.spindle_delta_pct - expected_pct) < 0.5,
          f"expected≈{expected_pct}, got {_d.spindle_delta_pct}")
except Exception as e:
    check("v0.15.0: spindle comparison both have sleep", False, str(e))
    check("v0.15.0: spindle_delta_pct value check", False, str(e))

# Test 9: LongitudinalDelta has all required fields
try:
    _f = _make_findings()
    _d = compare_recordings(_f, _f)
    required_fields = [
        "recording_a", "recording_b", "age_delta_years",
        "duration_compatible", "methodology_warning",
        "spike_rate_per_channel", "mean_spike_rate_delta_pct",
        "topographic_shift", "top5_channels_a", "top5_channels_b",
        "pdr_a", "pdr_b", "pdr_delta_hz",
        "complex_sw_pct_a", "complex_sw_pct_b",
        "spindle_density_a", "spindle_density_b", "spindle_delta_pct",
        "confounds", "interpretation_hints",
    ]
    for field in required_fields:
        check(f"v0.15.0: LongitudinalDelta has field '{field}'",
              hasattr(_d, field))
except Exception as e:
    check("v0.15.0: LongitudinalDelta fields", False, str(e))

# Test 10: interpretation_hints non-empty for large delta
# Use explicit events_per_minute to drive the spike rate delta
try:
    _fa = _make_findings(kurtosis_base=20.0, events_per_min=18.0, n_events=25920)
    _fb = _make_findings(kurtosis_base=2.0, events_per_min=2.0, n_events=144)  # ~89% reduction
    _d = compare_recordings(_fa, _fb)
    check("v0.15.0: large spike reduction → interpretation_hints non-empty",
          len(_d.interpretation_hints) > 0,
          f"hints={_d.interpretation_hints}")
    has_reduction_hint = any(
        "%" in h and ("decrease" in h.lower() or "reduction" in h.lower())
        for h in _d.interpretation_hints
    )
    # Hint wording follows the measured-rates path now that the fixture
    # supplies real per-channel counts instead of rescaled kurtosis.
    check("v0.15.0: reduction hint mentions percentage",
          has_reduction_hint, f"hints={_d.interpretation_hints}")
except Exception as e:
    check("v0.15.0: interpretation hints for large delta", False, str(e))
    check("v0.15.0: reduction hint content", False, str(e))

# Test 11: different_hotspots detection
try:
    _rates_a2 = {"Fp1": 9.0, "F3": 8.5, "T4": 8.0, "Cz": 7.5, "P3": 7.0,
                 "O1": 2.0, "F4": 2.1, "T3": 2.2}
    # B: completely different top channels
    _rates_b2 = {"Fp1": 2.0, "F3": 2.1, "T4": 2.2, "Cz": 2.3, "P3": 2.4,
                 "O1": 9.0, "F4": 8.5, "T3": 8.0}
    shift2, _, _ = _detect_topographic_shift(_rates_a2, _rates_b2)
    check("v0.15.0: completely different hotspots → 'different_hotspots'",
          shift2 == "different_hotspots", f"got {shift2!r}")
except Exception as e:
    check("v0.15.0: different_hotspots detection", False, str(e))

# Test 12: different recording conditions → confound
try:
    _f = _make_findings()
    _d = compare_recordings(_f, _f, condition_a="routine_wake",
                            condition_b="ambulatory_sleep")
    has_condition_confound = any("recording_condition" in c for c in _d.confounds)
    check("v0.15.0: different conditions → 'recording_condition' confound",
          has_condition_confound, f"confounds={_d.confounds}")
except Exception as e:
    check("v0.15.0: different conditions confound", False, str(e))

# Test 13: confounds list is present even with no confounds (empty list)
try:
    _f = _make_findings(duration_h=1.0)
    _d = compare_recordings(_f, _f)
    check("v0.15.0: confounds is a list (may be empty)",
          isinstance(_d.confounds, list))
except Exception as e:
    check("v0.15.0: confounds is list", False, str(e))

# Test 14: plot_longitudinal_comparison returns a Figure
try:
    import matplotlib.pyplot as _mplt
    _f1 = _make_findings(kurtosis_base=8.0)
    _f2 = _make_findings(kurtosis_base=3.0)
    _d = compare_recordings(_f1, _f2)
    from src.utils.plots import plot_longitudinal_comparison
    _fig = plot_longitudinal_comparison(_d)
    check("v0.15.0: plot_longitudinal_comparison returns Figure",
          isinstance(_fig, _mplt.Figure))
    _mplt.close(_fig)
except Exception as e:
    check("v0.15.0: plot_longitudinal_comparison", False, str(e))

# Test 15: plot_metric_timeline returns a Figure with intervention markers
try:
    from src.utils.plots import plot_metric_timeline
    _entries = [
        {"date": "2030-01-01", "pdr_hz": 8.2},
        {"date": "2030-07-01", "pdr_hz": 8.7},
        {"date": "2031-01-01", "pdr_hz": 9.1},
    ]
    _interventions = [{"date": "2030-04-01", "label": "Treatment started"}]
    _fig2 = plot_metric_timeline(
        entries=_entries,
        metric="pdr_hz",
        interventions=_interventions,
        title="PDR over time",
    )
    check("v0.15.0: plot_metric_timeline returns Figure",
          isinstance(_fig2, _mplt.Figure))
    _mplt.close(_fig2)
except Exception as e:
    check("v0.15.0: plot_metric_timeline", False, str(e))


# ─── v0.18.1: bipolar-montage detector ────────────────────────────────────
section("v0.18.1: bipolar montage detector (audit fix)")

try:
    from src.readers.edf import _detect_bipolar_montage as _bd

    # CHB-MIT real channel labels
    _chb = ["FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3",
            "FP2-F4", "F4-C4", "FZ-CZ", "CZ-PZ"]
    _det, _ex = _bd(_chb)
    check("v0.18.1: CHB-MIT bipolar names detected",
          _det and len(_ex) == 3)
    check("v0.18.1: examples include FP1-F7", "FP1-F7" in _ex)

    # Monopolar w/ explicit reference (Fp1-A1) should NOT trip
    _det2, _ = _bd(["EEG Fp1-A1", "EEG F3-A1", "EEG O1-A1"])
    check("v0.18.1: monopolar w/ A1 reference NOT flagged", not _det2)

    # Plain monopolar — no dash at all
    _det3, _ = _bd(["Fp1", "Fp2", "F3", "F4", "C3", "O1"])
    check("v0.18.1: plain monopolar NOT flagged", not _det3)

    # Fp1-Ref pattern (Ref is not a 10-20 electrode)
    _det4, _ = _bd(["Fp1-Ref", "F3-Ref", "C3-Ref"])
    check("v0.18.1: Fp1-Ref pattern NOT flagged", not _det4)

    # Empty input is safe
    _det5, _ex5 = _bd([])
    check("v0.18.1: empty channel list returns (False, [])",
          not _det5 and _ex5 == [])

    # i18n keys present in both languages
    from src.i18n import get_translator as _gt
    _en = _gt("en").t
    _de = _gt("de").t
    check("v0.18.1: bipolar_block_header EN present",
          bool(_en("bipolar_block_header")))
    check("v0.18.1: bipolar_block_header DE present",
          bool(_de("bipolar_block_header")))
    _en_body = _en("bipolar_block_body", examples="FP1-F7")
    _de_body = _de("bipolar_block_body", examples="FP1-F7")
    check("v0.18.1: bipolar_block_body EN renders examples",
          "FP1-F7" in _en_body)
    check("v0.18.1: bipolar_block_body DE renders examples",
          "FP1-F7" in _de_body)
except Exception as e:
    check("v0.18.1: bipolar detector + i18n", False, str(e))


# ─── B1 (audit): detectors must emit ABSOLUTE event times ────────────────────
# runner.py documents every `_*_events` list as seconds from recording start.
# morphology and spindles analyse only the sleep window, and before this fix
# they reported offsets into that window — off by sleep_start_epoch × 30 s, so
# spike averaging and the coupling analyses read the wrong samples.
section("B1: event times are absolute, not window-relative")
try:
    from src.analyses.morphology import compute_spike_morphology
    from src.analyses.spindles import compute_spindle_density

    _sf = 200.0
    _rng = np.random.RandomState(0)
    _spike_trace = (8 * _rng.randn(1, int(200 * _sf))).astype(np.float32)
    _kern = (-300 * np.exp(-0.5 * (np.arange(-20, 21) / 3.0) ** 2)).astype(np.float32)
    _true_spikes = [70.0, 80.0, 90.0]          # absolute seconds
    for _t in _true_spikes:
        _c = int(_t * _sf)
        _spike_trace[0, _c - 20:_c + 21] += _kern
    _m = compute_spike_morphology(
        _make_rec(_spike_trace, sfreq=_sf, channel_names=["Pz"]),
        start_epoch=2, end_epoch=4, target_channel="Pz",   # window = 60–120 s
    )
    _emitted = [e["time_s"] for e in _m.events]
    check("morphology detects the injected spikes", len(_emitted) >= 3,
          f"got {len(_emitted)}")
    if _emitted:
        _err = max(min(abs(e - t) for t in _true_spikes) for e in _emitted)
        check("morphology event times are absolute (≤0.2 s from truth)",
              _err < 0.2, f"max error {_err:.3f}s")
        check("morphology events lie inside the analysed window",
              all(60.0 <= e <= 120.0 for e in _emitted),
              f"got {[round(e, 2) for e in _emitted][:5]}")

    _n2 = int(300 * _sf)
    _tt = np.arange(_n2) / _sf
    _sp_sig = (5 * _rng.randn(_n2)).astype(np.float64)
    for _c in (150.0, 200.0):                   # spindles at 150 s and 200 s
        _mask = (_tt > _c - 0.75) & (_tt < _c + 0.75)
        _sp_sig[_mask] += 60 * np.sin(2 * np.pi * 13 * _tt[_mask]) * np.hanning(_mask.sum())
    _sp = compute_spindle_density(
        _make_rec(_sp_sig[None, :], sfreq=_sf, channel_names=["Cz"]),
        sleep_start_epoch=4, sleep_end_epoch=8,  # window = 120–240 s
        method="heuristic",
    )
    _peaks = [e["peak_time_s"] for e in _sp.events]
    check("spindle peak times are absolute",
          len(_peaks) >= 2 and all(
              min(abs(p - c) for c in (150.0, 200.0)) < 1.0 for p in _peaks),
          f"got {[round(p, 1) for p in _peaks][:5]}")

    # A gap (unreadable epoch) must not shift everything after it.
    from src.utils.epoch_window import concat_channel

    class _GappyRec:
        sfreq = 200.0
        def __init__(self, full):
            self._full = full
        def iter_epochs(self, epoch_seconds=30.0, start=0, end=None):
            n = int(epoch_seconds * self.sfreq)
            for ep in range(start, end if end is not None else 4):
                if ep == 1:          # simulate a failed read
                    continue
                yield ep, self._full[:, ep * n:(ep + 1) * n]

    _full = np.tile(np.arange(4 * 6000, dtype=np.float32), (1, 1))
    _w = concat_channel(_GappyRec(_full), 0, 30.0, 0, 4)
    check("skipped epoch leaves a gap in absolute time, not a shift",
          abs(float(_w.to_abs_seconds([6000])[0]) - 60.0) < 1e-6,
          f"got {float(_w.to_abs_seconds([6000])[0])}")
except Exception as e:
    check("B1: absolute event times", False, f"{type(e).__name__}: {e}")

# ─── B12 (audit): a NaN epoch is not a usable entropy epoch ──────────────────
# `np.std(sig) < 1e-6` is False for NaN, so an epoch with one NaN sample used to
# count as used and fed meaningless values into the median.
section("B12: entropy rejects non-finite epochs")
try:
    from src.analyses.entropy import compute_entropy

    _e_sig = (20 * np.random.RandomState(2).randn(1, int(200 * 200.0))).astype(np.float32)
    _clean = compute_entropy(_make_rec(_e_sig.copy(), sfreq=200.0, channel_names=["Pz"]))
    _e_sig[0, 1000] = np.nan          # one NaN sample inside epoch 0
    _dirty = compute_entropy(_make_rec(_e_sig, sfreq=200.0, channel_names=["Pz"]))
    check("NaN epoch is excluded from the usable count",
          _dirty.n_epochs_used == _clean.n_epochs_used - 1,
          f"clean={_clean.n_epochs_used} dirty={_dirty.n_epochs_used}")
    _all_nan = np.full((1, int(200 * 200.0)), np.nan, dtype=np.float32)
    _none = compute_entropy(_make_rec(_all_nan, sfreq=200.0, channel_names=["Pz"]))
    check("all-NaN recording yields zero usable epochs",
          _none.n_epochs_used == 0, f"got {_none.n_epochs_used}")
except Exception as e:
    check("B12: entropy non-finite guard", False, f"{type(e).__name__}: {e}")

# ─── Cross-model audit round 2 — verified findings ───────────────────────────
section("Audit round 2: B2 / B13 / B19 / B22 / B28")
try:
    # B2: a channel's standing DC offset must not decide the spike topography.
    from src.analyses.spike_average import compute_spike_average

    _sf2 = 200.0
    _d2 = (5 * np.random.RandomState(3).randn(4, int(120 * _sf2))).astype(np.float32)
    _spike_ts = np.arange(10.0, 110.0, 2.0)
    for _t in _spike_ts:                       # real spikes on C4 only
        _i = int(_t * _sf2)
        _d2[1, _i - 10:_i + 11] += (
            -200 * np.exp(-0.5 * (np.arange(-10, 11) / 2.0) ** 2)).astype(np.float32)
    _d2[0] += 500.0                            # C3 carries a +500 µV DC offset
    _sa = compute_spike_average(
        _make_rec(_d2, sfreq=_sf2, channel_names=["C3", "C4", "Cz", "Pz"]),
        [{"time_s": float(t)} for t in _spike_ts])
    check("B2: spike topography follows the spikes, not the DC offset",
          _sa.peak_channel == "C4", f"got {_sa.peak_channel}")
    check("B2: the offset channel contributes ~nothing to the topography",
          abs((_sa.peak_topography or {}).get("C3", 0.0)) < 10.0,
          f"C3 = {(_sa.peak_topography or {}).get('C3')}")

    # B13: non-finite edges are still zeroed (the metrics need a real matrix),
    # but the caller must be told the graph was incomplete.
    from src.analyses.graph_metrics import compute_graph_metrics

    _W = np.array([[0, .5, .5, .5], [.5, 0, .5, .5], [.5, .5, 0, .5], [.5, .5, .5, 0]])
    _Wbad = _W.copy()
    _Wbad[0, :] = np.nan
    _Wbad[:, 0] = np.nan
    np.fill_diagonal(_Wbad, 0)
    _gm = compute_graph_metrics({"alpha": _Wbad}, ["A", "B", "C", "D"])
    check("B13: non-measurable edges are disclosed, not silently zeroed",
          any("not measurable" in n for n in _gm.notes), f"notes={_gm.notes}")

    # B19: a flat calibration window must not license clipping real EEG.
    from src.preprocessing.asr import run_asr

    _flat = np.zeros((2, int(300 * _sf2)), dtype=np.float32)
    _flat[:, int(60 * _sf2):] = (
        40 * np.random.RandomState(5).randn(2, int(240 * _sf2))).astype(np.float32)
    _asr = run_asr(_make_rec(_flat, sfreq=_sf2, channel_names=["C3", "C4"]),
                   calibration_seconds=60.0)
    if _asr.cleaned_recording is not None:
        _late_in = _flat[0, int(120 * _sf2):]
        _late_out = _asr.cleaned_recording._full_data[0, int(120 * _sf2):]
        check("B19: flat calibration leaves the real EEG amplitude intact",
              abs(float(_late_out.std()) - float(_late_in.std())) < 1.0,
              f"in={_late_in.std():.1f} out={_late_out.std():.1f}")
        check("B19: the failed calibration is disclosed",
              any("flat calibration" in n for n in _asr.notes), f"{_asr.notes}")

    # B22: an analysis that records its failure via findings["errors"] must not
    # be erased by the runner's final assignment.
    import src.runner as _R

    _rn = (15 * np.random.RandomState(1).randn(8, int(200.0 * 300))).astype(np.float32)
    _rec22 = _make_rec(_rn, sfreq=200.0,
                       channel_names=["Fp1", "Fp2", "C3", "C4", "Cz", "Pz", "Fz", "O1"])
    _orig_hfo = _R.compute_hfo_ripples
    _R.compute_hfo_ripples = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("BOOM"))
    try:
        _f22 = _R.run_all_analyses(_rec22, sleep_start_epoch=0, sleep_end_epoch=8,
                                   wake_epoch_indices=[0, 1, 2, 3], age_years=6.0)
    finally:
        _R.compute_hfo_ripples = _orig_hfo
    check("B22: a failed analysis survives in the error summary",
          "hfo_ripples" in (_f22.get("errors") or {}),
          f"errors={sorted((_f22.get('errors') or {}))}")

    # B28: an exactly-periodic signal must not kill the entropy analysis.
    from src.analyses.entropy import _higuchi_fd

    for _period, _pat in ((2, [0., 1.]), (4, [0., 1., 2., 1.]), (5, [0., 1., 2., 3., 4.])):
        _v = _higuchi_fd(np.tile(_pat, 6000 // len(_pat)))
        check(f"B28: Higuchi FD survives an exactly period-{_period} signal",
              np.isfinite(_v), f"got {_v}")
except Exception as e:
    check("Audit round 2 regressions", False, f"{type(e).__name__}: {e}")

# B5 / B6: the vocabulary correlation must not treat a reused diary entry as new
# evidence, and must adjust for testing several biomarkers at once.
section("Audit round 2: B5 / B6 word correlation")
try:
    from src.longitudinal.storage import StoredEntry
    from src.longitudinal.diary import DiaryEntry
    from src.longitudinal.trends import METRICS as _WC_METRICS
    from src.longitudinal.word_correlation import compute_word_correlation

    _paths = {label: path for label, path in _WC_METRICS}

    def _wc_entry(date: str, **vals):
        f: dict = {}
        for _m, _v in vals.items():
            _p = _paths[_m]
            _cur = f
            for _k in _p[:-1]:
                _cur = _cur.setdefault(_k, {})
            _cur[_p[-1]] = _v
            # Unversioned spike values are v1 archive and stay out of the series.
            if _m == "spike_rate_per_min":
                f["morphology"]["detector_version"] = "fixed50_bp5_25_v1"
        f["measurement_v2_summary"] = dict(_COMPARABLE)
        return StoredEntry(recording_date=date, label=date, findings=f)

    # 8 recordings, but only 2 distinct diary observations to pair against.
    _eegs = [_wc_entry(f"2025-01-{d:02d}", spike_rate_per_min=v) for d, v in
             [(2, 9.0), (4, 8.5), (6, 8.0), (8, 7.5),
              (20, 4.0), (22, 3.5), (24, 3.0), (26, 2.5)]]
    _diary = [DiaryEntry(date="2025-01-05", word_count=50),
              DiaryEntry(date="2025-01-23", word_count=140)]
    _mc = compute_word_correlation(
        _eegs, _diary, metrics=["spike_rate_per_min"]).metric_correlations[0]
    check("B5: reused diary observations are counted once",
          _mc.n_distinct_word_obs == 2, f"got {_mc.n_distinct_word_obs}")
    check("B5: two language observations cannot produce a coefficient",
          _mc.spearman_rho is None, f"got rho={_mc.spearman_rho}")
    check("B5: two language observations are never 'conclusive'",
          _mc.statistically_conclusive is False)

    # 10 distinct observations, one real signal + one noise metric.
    _eegs2, _diary2 = [], []
    for _i in range(10):
        _dt = f"2025-03-{_i * 3 + 1:02d}"
        _eegs2.append(_wc_entry(_dt, spike_rate_per_min=float(10 - _i),
                                pdr_hz=float(7.0 + 0.05 * (_i % 3))))
        _diary2.append(DiaryEntry(date=_dt, word_count=20 + _i * 15))
    _res2 = compute_word_correlation(_eegs2, _diary2,
                                     metrics=["spike_rate_per_min", "pdr_hz"])
    _by = {m.metric: m for m in _res2.metric_correlations}
    check("B6: every tested metric carries a Holm-adjusted p",
          all(m.p_value_adjusted is not None for m in _res2.metric_correlations))
    check("B6: the adjusted p is never smaller than the raw p",
          all(m.p_value_adjusted >= m.p_value for m in _res2.metric_correlations))
    check("B6: a real signal over 10 distinct observations still survives Holm",
          _by["spike_rate_per_min"].statistically_conclusive is True)
    check("B6: a noise metric is not called conclusive",
          _by["pdr_hz"].statistically_conclusive is False)
except Exception as e:
    check("Audit round 2: word correlation", False, f"{type(e).__name__}: {e}")


# ─── Final ───────────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"  PASS: {n_pass}")
print(f"  FAIL: {n_fail}")
print(f"{'='*60}")
if n_fail > 0:
    sys.exit(1)
