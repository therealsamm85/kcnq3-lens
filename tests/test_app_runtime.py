"""Streamlit runtime tests using AppTest.

Catches widget-API bugs that static analysis misses. v0.9.1 had a
session-state / widget-key conflict that:
- Passed all 99 static + edge-case tests
- Passed app.py syntax compilation
- Passed Streamlit headless boot
- BUT crashed at runtime when a real user clicked "Analyze"

AppTest simulates the Streamlit script lifecycle without launching a
browser. Widget interactions go through the same code path as a real
user click — so anything that would raise live also raises here.

Run with:
    python -m tests.test_app_runtime
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from streamlit.testing.v1 import AppTest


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


APP_PATH = str(Path(__file__).parent.parent / "app.py")


# ─── 1. App loads in each mode without runtime error ────────────────────────
section("App boot — each mode loads without exception")

for mode in ("quickstart", "single", "compare", "longitudinal",
             "longitudinal_compare", "contribute"):
    try:
        at = AppTest.from_file(APP_PATH, default_timeout=120)
        # Set session_state BEFORE first run — this is how AppTest sets
        # widget defaults that we can't drive via .run() alone
        at.session_state["language"] = "en"
        at.run()
        check("Mode radio widget present", len(at.sidebar.radio) > 0)
        # Actually SELECT the mode and re-run so each mode's render path is
        # exercised — previously the loop only labelled checks with the mode
        # name while re-booting the default mode every iteration, so
        # longitudinal_compare (and the others) were never really tested.
        at.sidebar.radio[0].set_value(mode).run()
        check(f"Mode boot ({mode}) — render no exception",
              not at.exception,
              str(at.exception) if at.exception else "")
    except Exception as e:
        check(f"Mode default boot ({mode})", False, str(e))


# ─── 1b. Contribute mode with fresh app (no seeded recordings) ──────────────
section("Contribute mode — no saved recordings (empty state)")

import os as _os_contrib
import tempfile as _tf_contrib
_contrib_env_dir = _tf_contrib.mkdtemp(prefix="kcnq3_contrib_empty_")
_os_contrib.environ["KCNQ3_LENS_DATA"] = _contrib_env_dir

try:
    from src.longitudinal import db as _db_for_contrib
    _db_for_contrib.reset_init_cache_for_tests()

    at_contrib = AppTest.from_file(APP_PATH, default_timeout=120)
    at_contrib.session_state["language"] = "en"
    at_contrib.run()

    radio_contrib = at_contrib.sidebar.radio[0] if at_contrib.sidebar.radio else None
    if radio_contrib is not None:
        # Switch to contribute mode
        try:
            radio_contrib.set_value("contribute").run()
            check("Contribute mode with empty DB boots without exception",
                  not at_contrib.exception,
                  str(at_contrib.exception) if at_contrib.exception else "")
        except Exception:
            # Some AppTest versions cannot set_value by label directly;
            # in that case just check the boot didn't already crash.
            check("Contribute mode boot (set_value skipped — API mismatch)",
                  not at_contrib.exception)
    else:
        check("Contribute mode radio present", False, "no radio widget found")
except Exception as e:
    check("Contribute mode empty-state AppTest", False, f"{type(e).__name__}: {e}")
finally:
    import shutil as _sh_contrib
    _sh_contrib.rmtree(_contrib_env_dir, ignore_errors=True)
    _os_contrib.environ.pop("KCNQ3_LENS_DATA", None)


# ─── 2. Quick Start widgets set + analyze button visible ─────────────────────
section("Quick Start mode — widget lifecycle")

try:
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.session_state["language"] = "en"
    at.run()

    # Find number_input for age in Quick Start
    age_inputs = [w for w in at.number_input if w.key == "qs_age"]
    check("Quick Start has qs_age widget", len(age_inputs) > 0)

    if age_inputs:
        age_inputs[0].set_value(5).run()
        check("qs_age set_value(5) ran without exception",
              not at.exception)

    # Variant text input
    variant_inputs = [w for w in at.text_input if w.key == "qs_variant"]
    check("Quick Start has qs_variant widget", len(variant_inputs) > 0)

    if variant_inputs:
        variant_inputs[0].set_value("KCNQ3 p.Arg227Gln").run()
        check("qs_variant set_value ran without exception",
              not at.exception)

    # Local path text input for file path
    path_inputs = [w for w in at.text_input if w.key == "qs_local_path"]
    check("Quick Start has qs_local_path widget",
          len(path_inputs) > 0)
except Exception as e:
    check("Quick Start widget lifecycle", False, str(e))


# ─── 3. Language switch doesn't crash ───────────────────────────────────────
section("Language switch — EN ⇄ DE")

try:
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.session_state["language"] = "en"
    at.run()
    check("English boots without exception", not at.exception)

    at2 = AppTest.from_file(APP_PATH, default_timeout=120)
    at2.session_state["language"] = "de"
    at2.run()
    check("German boots without exception", not at2.exception)
except Exception as e:
    check("Language switch", False, str(e))


# ─── 4. Save-to-history form in single mode after findings ──────────────────
section("Single mode — sidebar widgets accessible")

try:
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.session_state["language"] = "en"
    at.run()

    # Page text exists ("KCNQ3-Lens" title)
    titles_found = any("KCNQ3-Lens" in t.value for t in at.title)
    check("Main title 'KCNQ3-Lens' renders", titles_found)

    # Mode radio has the five modes (Quick Start / Single / Compare /
    # Longitudinal / Contribute — v0.12.3 added Contribute)
    radio = at.sidebar.radio[0] if at.sidebar.radio else None
    if radio is not None:
        check("Mode radio has 6 options",
              len(radio.options) == 6)
        check("First mode is Quick Start (default)",
              radio.options[0].startswith("🎯") or "Quick" in radio.options[0])
except Exception as e:
    check("Single mode boot", False, str(e))


# ─── 5. Session_state / widget-key conflict regression test ─────────────────
section("v0.9.1 regression — qs_age write must not crash")

try:
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.session_state["language"] = "en"
    at.run()

    # If the v0.9.1 bug were present, the first run with qs_age widget
    # instantiated would raise StreamlitAPIException as soon as the app
    # tried to write to st.session_state["qs_age"]. We test this by
    # checking that no exception fires on a clean run.
    check("No StreamlitAPIException on initial Quick Start render",
          not at.exception,
          str(at.exception) if at.exception else "")
except Exception as e:
    check("v0.9.1 regression test", False, str(e))


# ─── v0.14.2 — All-day banner + new i18n keys ───────────────────────────────
section("v0.14.2 — new i18n keys present in both languages")

try:
    from src.i18n import get_translator
    _T_en = get_translator("en").t
    _T_de = get_translator("de").t

    _new_keys = [
        "auto_detect_success_clock",
        "auto_detect_secondary_block",
        "auto_detect_acclim_warning",
        "auto_detect_allday_tip",
        "clock_time_help",
        "allday_recording_banner",
    ]
    for _key in _new_keys:
        _val_en = _T_en(_key, clock_start="22:00 Mon", clock_end="08:00 Tue",
                         duration=10.0, conf="high", kind="nap",
                         end_h=2.4, clock="22:00 Mon", h=7, m=10,
                         clock_end_val="17:00 Thu")
        check(f"v0.14.2: '{_key}' renders in English (non-empty)",
              bool(_val_en))
        _val_de = _T_de(_key, clock_start="22:00 Mo", clock_end="08:00 Di",
                         duration=10.0, conf="high", kind="Nickerchen",
                         end_h=2.4, clock="22:00 Mo", h=7, m=10,
                         clock_end_val="17:00 Do")
        check(f"v0.14.2: '{_key}' renders in German (non-empty)",
              bool(_val_de))
except Exception as e:
    check("v0.14.2: i18n new keys", False, str(e))

# v0.14.2: allday_recording_banner is not shown for short recordings
# (structural test via AppTest)
try:
    at_short = AppTest.from_file(APP_PATH, default_timeout=120)
    at_short.session_state["language"] = "en"
    at_short.run()
    # No recording loaded → no banner
    _all_warnings = [w.value for w in at_short.warning]
    _banner_text = "long recording"
    check("v0.14.2: No all-day banner when no recording loaded",
          not any(_banner_text in w for w in _all_warnings))
except Exception as e:
    check("v0.14.2: no-banner check", False, str(e))

# v0.14.2: clock_time_help helper returns None when no recording in session
try:
    import streamlit as _st
    # We can't run the helper in isolation (it reads session_state),
    # but we can verify the translations used by it are well-formed.
    _help_en = get_translator("en").t("clock_time_help", clock="12:00 Mon", h=0, m=0)
    check("v0.14.2: clock_time_help template renders",
          "12:00 Mon" in _help_en and "0h" in _help_en)
except Exception as e:
    check("v0.14.2: clock_time_help template", False, str(e))


# ─── v0.18.0 — Advanced tab i18n keys ──────────────────────────────────────
section("v0.18.0 — Advanced analyses tab i18n keys in both languages")

try:
    from src.i18n import get_translator as _get_tr_v018
    _T_en_v018 = _get_tr_v018("en").t
    _T_de_v018 = _get_tr_v018("de").t

    # Simple keys (no template vars)
    _simple_keys_v018 = [
        "tab_advanced",
        "sw_header", "sw_density", "sw_count", "sw_amplitude",
        "sw_duration", "sw_slope", "sw_notes_label", "sw_unavailable",
        "hfo_header", "hfo_unavailable_generic",
        "hfo_rate_nrem", "hfo_total", "hfo_isolated", "hfo_on_spike",
        "hfo_duration", "hfo_freq",
        "coupling_header",
        "coupling_plv", "coupling_phase", "coupling_rayleigh_p",
        "coupling_n_spindles", "coupling_n_so", "coupling_n_coupled",
        "coupling_significant", "coupling_nonsignificant",
        "ied_header",
        "ied_rate", "ied_count", "ied_nrem_rate", "ied_agreement",
        "ied_rolandic", "ied_confidence_header", "ied_per_channel_header",
        "ied_age_flag_drift", "ied_age_flag_untested", "ied_unavailable",
    ]
    for _key in _simple_keys_v018:
        _v_en = _T_en_v018(_key)
        check(f"v0.18.0: '{_key}' EN non-empty", bool(_v_en))
        _v_de = _T_de_v018(_key)
        check(f"v0.18.0: '{_key}' DE non-empty", bool(_v_de))

    # Template keys
    _hfo_unavail_en = _T_en_v018("hfo_unavailable", sfreq=256)
    check("v0.18.0: hfo_unavailable template EN",
          "256" in _hfo_unavail_en)
    _coupling_unavail_en = _T_en_v018("coupling_unavailable", reason="no spindles")
    check("v0.18.0: coupling_unavailable template EN",
          "no spindles" in _coupling_unavail_en)
    _hfo_pct_en = _T_en_v018("hfo_on_spike_pct", pct=42)
    check("v0.18.0: hfo_on_spike_pct template EN",
          "42" in _hfo_pct_en)
    _sw_cap_en = _T_en_v018("sw_caption")
    check("v0.18.0: sw_caption non-empty", bool(_sw_cap_en))
    _hfo_cap_en = _T_en_v018("hfo_caption")
    check("v0.18.0: hfo_caption non-empty", bool(_hfo_cap_en))
    _coupling_cap_en = _T_en_v018("coupling_caption")
    check("v0.18.0: coupling_caption non-empty", bool(_coupling_cap_en))
    _ied_cap_en = _T_en_v018("ied_caption")
    check("v0.18.0: ied_caption non-empty", bool(_ied_cap_en))

except Exception as e:
    check("v0.18.0: Advanced tab i18n", False, str(e))


# ─── Rendered caveats (audit round 2: B10 / B15 / B16 / B17) ────────────────
# These findings all reached the app with the right data and lost their caveat
# on the way to the screen, so asserting on the dataclass proves nothing — the
# render path itself has to run.
section("Audit round 2 — caveats survive to the rendered page")

try:
    _seeded = {
        # measurement v2: N3 measurable, N2 not — the page must show a
        # numerator/denominator for the first and "—" for the second, never 0 %.
        "measurement_v2_summary": {
            "available": True, "schema_version": 2,
            "protocol": {"channel": "Pz", "threshold_uv": 50.0,
                         "low_hz": 5.0, "high_hz": 25.0},
            "actual_interval_s": [1800.0, 5400.0], "window_complete": True,
            "metrics": {
                "N3": {"candidate_swi_pct": 62.5, "positive_seconds": 500,
                       "valid_seconds": 800, "excluded_seconds": 12,
                       "candidate_rate_per_min": 48.0, "status": "measured"},
                "N2": {"candidate_swi_pct": None, "positive_seconds": 0,
                       "valid_seconds": 0, "excluded_seconds": 30,
                       "candidate_rate_per_min": None,
                       "status": "not_evaluable_no_valid_seconds"},
            },
            "excluded_seconds_by_reason": {"filter_edge": 2, "stage_unknown": 10},
            "n_events": 640, "clinical_interpretation_allowed": False,
        },
        "clinical_impression": {"available": False,
                                "reason": "clinical_validation_pending"},
        "score_report": {"available": False,
                         "reason": "clinical_validation_pending"},
        # Screener saw 4 of 29 channels and found nothing.
        "ictal": {"n_candidates": 0, "minutes_screened": 42.0,
                  "channels_screened": ["Fp1", "Fp2", "F3", "F4"],
                  "n_channels_available": 29,
                  "notes": ["25 channel(s) were NOT screened — a seizure confined "
                            "to them would not be flagged."],
                  "caveat": "SCREENING ONLY — sensitivity-first heuristic."},
        # Topography from too few spikes to be stable.
        "spike_average": {"field_spread": "focal", "peak_channel": "C4",
                          "peak_latency_ms": 12.0, "n_spikes_averaged": 3,
                          "notes": ["only 3 spikes averaged — topography is "
                                    "unstable (<10)."]},
        "hfo_ripples": {"available": True, "rate_per_minute_nrem": 0.4},
        "hfo_classify": {"n_real": 5, "n_spike_coupled": 2, "n_artifact": 9,
                         "notes": ["spkHFO is flagged as the actionable subset; "
                                   "'epileptogenic' (eHFO) is NOT claimed."]},
        # One sourced norm, two placeholders.
        "normative": {"any_verified": True, "points": [
            {"metric": "pdr_hz", "value": 7.0, "z": -1.2, "norm_verified": True},
            {"metric": "swi_n3_pct", "value": 40, "z": 2.0, "norm_verified": False},
            {"metric": "delta_alpha_ratio", "value": 3.0, "z": 1.4,
             "norm_verified": False},
        ]},
    }
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.session_state["language"] = "en"
    at.session_state["single_findings"] = _seeded
    at.run()
    at.sidebar.radio[0].set_value("single").run()
    _page_parts = []
    for _attr in ("markdown", "caption", "warning", "info", "success",
                  "text", "metric", "header", "subheader"):
        for _el in getattr(at, _attr, []) or []:
            for _f in ("value", "body", "label"):
                _v = getattr(_el, _f, None)
                if isinstance(_v, str):
                    _page_parts.append(_v)
    _page = " ".join(_page_parts)
    check("seeded findings render without exception", not at.exception,
          str(at.exception[0].value) if at.exception else "")
    # B10: an empty screen is not a negative finding.
    check("B10: zero ictal candidates is not shown as a clean result",
          "not a negative seizure finding" in _page or "of 29 channel" in _page,
          _page[:160])
    check("B10: the unscreened channels are named on the page",
          "NOT screened" in _page or "not screened" in _page.lower())
    # B15: the small-n topography warning reaches the reader.
    check("B15: '<10 spikes — unstable' warning is rendered",
          "unstable" in _page)
    # B16: the scalp-HFO caveat reaches the reader.
    check("B16: the eHFO caveat is rendered next to the HFO counts",
          "eHFO" in _page or "NOT claimed" in _page)
    check("B16: HFO counts are not labelled 'Genuine'",
          "Genuine HFOs" not in _page)
    # B17: one verified norm must not silence the placeholder warning.
    check("B17: unverified norms still warn when another norm is verified",
          "UNVERIFIED" in _page, _page[:160])

    # ── measurement v2 rendering (ASTRA plan, step 7) ──────────────────────
    check("v2: the candidate SWI is labelled as screening",
          "candidate swi" in _page.lower(), _page[:160])
    check("v2: the protocol is stated on the page (channel + threshold)",
          "Pz" in _page and "50.0 µV" in _page, _page[:200])
    check("v2: a measurable stage shows numerator and denominator",
          "500 of 800" in _page, _page[:200])
    check("v2: an unmeasurable stage shows '—', never 0 %",
          "—" in _page)
    check("v2: the candidate rate is shown next to the SWI",
          "48.0/min" in _page)
    check("v2: the page says the staging is not clinically reviewed",
          "not\n" not in _page and "not clinically reviewed" in _page)
    check("v2: no CSWS threshold verdict is rendered",
          "criterion met" not in _page.lower()
          and "csws_criterion" not in _page.lower())
    check("v2: the SCORE report withdrawal is stated, not silent",
          "withdrawn" in _page.lower())
    # (The parent-facing withdrawal notice lives in Quick Start mode, which this
    # single-mode fixture does not render — covered by the boot loop instead.)
except Exception as e:
    check("Audit round 2: rendered caveats", False, f"{type(e).__name__}: {e}")


# ─── Grok 4.7 review: clinical lock reaches the rendered page ───────────────
section("Grok 4.7 — Insights render no clinical wording while locked")


def _page_text(at_) -> str:
    parts = []
    for _attr in ("markdown", "caption", "warning", "info", "success", "error",
                  "text", "metric", "header", "subheader", "expander"):
        for _el in getattr(at_, _attr, []) or []:
            for _f in ("value", "body", "label"):
                _v = getattr(_el, _f, None)
                if isinstance(_v, str):
                    parts.append(_v)
    return " ".join(parts)


_G47_CLINICAL = {
    "topography": {"all_channels": [
        {"name": n, "median": m, "p90": m + 3, "pct_high_kurtosis": 30}
        for n, m in [("Cz", 12.0), ("Pz", 11.0), ("C4", 9.0), ("C3", 8.0),
                     ("T3", 5.0), ("F7", 4.0), ("O1", 7.0), ("Fp1", 6.0)]]},
    "bursts": {"primary_channel": "Cz", "n_bursts": 9,
               "n_bursts_10s_or_longer": 6, "n_bursts_5s_or_longer": 9,
               "max_duration_s": 14.0, "longest_bursts": []},
    "morphology": {"channel": "Cz", "pct_complex_spike_wave": 45,
                   "pct_simple_spikes": 55, "pct_sharp_waves": 0,
                   "n_events": 400, "events_per_minute": 8.0,
                   "polyspike_fraction": 5.0,
                   "classification": "mixed"},
    "time_of_night": {"peak_count_per_min": 30, "peak_bin_hours": 1.5,
                      "total_hours": 8},
    "clinical_impression": {"available": False,
                            "reason": "clinical_validation_pending"},
    "clinical_recommendations": {"available": False,
                                 "reason": "clinical_validation_pending"},
    "negative_findings": {"available": False,
                          "reason": "clinical_validation_pending"},
    "clinical_interpretation_allowed": False,
}
_G47_FORBIDDEN = ("sulthiame", "levetiracetam", "steroid", "ivig",
                  "urgent treatment", "apraxia", "good prognosis",
                  "active treatment", "developmental delay")
try:
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.session_state["language"] = "en"
    at.session_state["single_findings"] = _G47_CLINICAL
    at.run()
    at.sidebar.radio[0].set_value("single").run()
    _pg = _page_text(at).lower()
    check("locked Insights render without exception", not at.exception,
          str(at.exception[0].value) if at.exception else "")
    _hits = [w for w in _G47_FORBIDDEN if w in _pg]
    check("locked Insights: no syndrome/drug/therapy wording on the page",
          not _hits, str(_hits))
    check("locked Insights: the withholding is stated, not silent",
          "withheld" in _pg)
except Exception as e:
    check("Grok 4.7: locked Insights render", False, f"{type(e).__name__}: {e}")


section("Grok 4.7 — Quick Start renders under the lock")
try:
    _qs = dict(_G47_CLINICAL)
    _qs.update({
        "spindles": {"channel": "Cz", "interpretation": "below",
                     "density_per_minute": 0.5,
                     "age_normative_range": [0.8, 1.5]},
        "background": {"interpretation": "mildly_slow",
                       "posterior_dominant_rhythm_hz": 6.5,
                       "age_normative_pdr": [8.0, 9.0]},
        "state_split": {"activation_factor": 2.0, "activation_label": "mild"},
    })
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.session_state["language"] = "en"
    at.session_state["qs_findings"] = _qs
    at.run()
    check("Quick Start with blocked containers renders without exception",
          not at.exception,
          str(at.exception[0].value) if at.exception else "")
    _pg = _page_text(at)
    _helps = " ".join(str(getattr(m, "help", "") or "") for m in at.metric)
    check("Quick Start reaches the copy-paste AI section (no early crash)",
          "No API key?" in _pg)
    check("Quick Start prints no dict keys as bullets",
          "- available" not in _pg and "- reason" not in _pg)
    check("Quick Start help text no longer mentions developmental delay",
          "developmental delay" not in (_pg + _helps).lower())
except Exception as e:
    check("Grok 4.7: Quick Start under lock", False, f"{type(e).__name__}: {e}")


section("Grok 4.7 — NK 'layout assumed' warning reaches the page")
try:
    import tempfile as _tf_nk
    _nk_path = Path(_tf_nk.mkdtemp()) / "fallback.EEG"
    _hd = b"EEG-1200A V01.00" + b"\x00" * 48
    _nk_path.write_bytes(_hd + b"\x00" * (0x38E3 - len(_hd))
                         + b"\x00" * 2 * 29 * 200 * 60)
    for _mode, _key in (("single", "path_single"), ("quickstart", "qs_local_path")):
        at = AppTest.from_file(APP_PATH, default_timeout=120)
        at.session_state["language"] = "en"
        at.run()
        at.sidebar.radio[0].set_value(_mode).run()
        _ti = [w for w in at.text_input if w.key == _key]
        _ti[0].set_value(str(_nk_path)).run()
        _warn = " ".join(str(w.value) for w in at.warning)
        check(f"{_mode}: 'layout assumed' warning shown for an NK fallback read",
              "layout assumed" in _warn.lower(),
              str(at.exception[0].value) if at.exception else _warn[:160])
except Exception as e:
    check("Grok 4.7: NK layout warning", False, f"{type(e).__name__}: {e}")


section("Grok 4.7 — 'staging not possible' renders, no crash on None activation")
try:
    _ns = dict(_G47_CLINICAL)
    _ns.update({
        "state_split": {"wake_rate_per_min": 0.0, "nrem_rate_per_min": 0.0,
                        "rem_rate_per_min": 0.0, "activation_factor": None,
                        "activation_label": "indeterminate",
                        "notes": ["staging_not_possible"]},
        "sleep_stages": {"method": "not_possible_no_live_central_channel",
                         "confidence": "not_possible", "channel_used": "?",
                         "stage_minutes": {"W": 0, "N1": 0, "N2": 0, "N3": 0,
                                           "REM": 0, "UNK": 300.0},
                         "sleep_efficiency_pct": 0.0,
                         "n_nrem_cycles_estimated": 0, "n_epochs": 600},
    })
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.session_state["language"] = "en"
    at.session_state["single_findings"] = _ns
    at.run()
    at.sidebar.radio[0].set_value("single").run()
    check("single mode renders with activation_factor=None", not at.exception,
          str(at.exception[0].value) if at.exception else "")
    check("'staging not possible' is stated on the page",
          "staging was not possible" in _page_text(at).lower())
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.session_state["language"] = "en"
    at.session_state["qs_findings"] = _ns
    at.run()
    check("Quick Start renders with activation_factor=None", not at.exception,
          str(at.exception[0].value) if at.exception else "")
except Exception as e:
    check("Grok 4.7: staging not possible render", False, f"{type(e).__name__}: {e}")


section("Grok 4.7 — free-text variant is flagged as not sent to the AI")
try:
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.session_state["language"] = "en"
    at.run()
    _vin = [w for w in at.sidebar.text_input if "variant" in str(w.label).lower()]
    _vin[0].set_value("Jane Doe, born 2019-03-17").run()
    _cap = " ".join(str(c.value) for c in at.sidebar.caption)
    check("sidebar notes that a free-text variant is not sent",
          "will not be sent" in _cap, _cap[:160])
    _vin = [w for w in at.sidebar.text_input if "variant" in str(w.label).lower()]
    _vin[0].set_value("KCNQ3 p.Arg227Gln").run()
    _cap = " ".join(str(c.value) for c in at.sidebar.caption)
    check("no note for a real variant (control)", "will not be sent" not in _cap)
except Exception as e:
    check("Grok 4.7: variant note", False, f"{type(e).__name__}: {e}")


# ─── Final ──────────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"  PASS: {n_pass}")
print(f"  FAIL: {n_fail}")
print(f"{'='*60}")
if n_fail > 0:
    sys.exit(1)
