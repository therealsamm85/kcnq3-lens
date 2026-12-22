"""Run the five core analyses on a single EEGRecording and collect findings.

Used by both the single-recording and pre/post-comparison views in the app.
Pure function — no Streamlit dependency.
"""

# ─── Event time convention ───────────────────────────────────────────────────
# All `_*_events` lists stored in `findings` use ABSOLUTE recording time
# (seconds from recording start, NOT channel-local or epoch-local time).
# This is an implicit contract between:
#   - morphology, spindles, slow_waves, hfo_ripples, coupling, ied_ml
# Changing this convention requires coordinating ALL consumers.
# See also: docs/event-schema.md

from __future__ import annotations

import math
from typing import Any, Callable

from .readers.base import EEGRecording
from .analyses import (
    compute_topography,
    compute_spindle_density,
    compute_background_power,
    compute_sustained_bursts,
    compute_spike_morphology,
    compute_time_of_night,
    assess_quality,
    compute_sleep_stages,
    compute_state_split,
    compute_synchrony,
    compute_sleep_architecture,
    compute_slow_waves,
)
from .analyses.topography import summarize_topography
from .analyses.spindles import summarize_spindles, restrict_to_n2 as restrict_spindles_to_n2
from .analyses.background import summarize_background
from .analyses.bursts import summarize_bursts
from .analyses.morphology import summarize_morphology
from .analyses.time_of_night import summarize_time_of_night
from .analyses.quality import summarize_quality
from .analyses.sleep_stages import summarize_sleep_stages
from .analyses.state_split import summarize_state_split
from .analyses.synchrony import summarize_synchrony
from .analyses.sleep_architecture import summarize_sleep_architecture
from .analyses.slow_waves import summarize_slow_waves
from .analyses.hfo_ripples import compute_hfo_ripples, summarize_hfo_ripples
from .analyses.coupling import compute_so_spindle_coupling, summarize_so_spindle_coupling
from .analyses.ied_ml import compute_ied_ml, summarize_ied_ml
from .analyses.aperiodic import compute_aperiodic_exponent, summarize_aperiodic
from .analyses.microstates import compute_microstates, summarize_microstates
from .analyses.patterns import run_pattern_recognition, summarize_pattern_recognition
from .analyses.connectivity import compute_connectivity, summarize_connectivity
from .analyses.entropy import compute_entropy, summarize_entropy
from .analyses.graph_metrics import compute_graph_metrics, summarize_graph_metrics
from .analyses.spike_average import compute_spike_average, summarize_spike_average
from .analyses.hfo_classify import classify_hfos, summarize_hfo_classify
from .analyses.ictal import screen_ictal, summarize_ictal
from .analyses.normative import compute_normative_z, summarize_normative
from .reports.score_report import build_score_report
from .preprocessing.ocular import detect_ocular_artifact, summarize_ocular
from .clinical.impression import build_impression, build_recommendations
from .clinical.impression_v2 import build_impression_v2, summarize_impression_v2
from .clinical.negative_findings import build_negative_findings
from .utils.sanitize import safe_round_dict
from .measurement_v2 import (
    CLINICAL_BLOCK_REASON, CLINICAL_INTERPRETATION_ENABLED, PROTOCOL_V2,
    build_event_register, file_sha256, measure as measure_v2,
    summarize_measurement,
)

# Events straddling a window edge (a spindle is ≤ 2.5 s, a slow wave ≤ ~2 s) may
# legitimately extend slightly past it, so the boundary check allows this margin.
# Stamped into every measurement record so a stored number can be traced back
# to the code that produced it.
RUNNER_VERSION = "v2.1-shared-register"

_EVENT_WINDOW_TOLERANCE_S = 5.0
_EVENT_TIME_KEYS = ("time_s", "peak_time_s", "start_s", "end_s")


def _raw_checksum(rec) -> str:
    """SHA-256 of the raw file for measurement_v2 identity; "" if unreadable.

    Never the path itself — the record may be saved and shared.
    """
    try:
        return file_sha256(rec.path)
    except Exception:                            # noqa: BLE001 — synthetic/absent file
        return ""


def _check_absolute_events(
    events: list[dict] | None,
    source: str,
    window_s: tuple[float, float],
    errors: dict[str, str],
) -> list[dict]:
    """Enforce the absolute-time contract documented at the top of this module.

    A detector that reports times from the start of its own analysed window
    (instead of from recording start) produces events that fall outside that
    window — the failure is silent downstream, where spike averaging and the
    coupling analyses just read the wrong samples. Drop those events and record
    how many, so a regression surfaces as a note instead of as wrong numbers.
    """
    if not events:
        return events or []
    lo = window_s[0] - _EVENT_WINDOW_TOLERANCE_S
    hi = window_s[1] + _EVENT_WINDOW_TOLERANCE_S
    kept: list[dict] = []
    for ev in events:
        ok = True
        for key in _EVENT_TIME_KEYS:
            t = ev.get(key)
            if t is None:
                continue
            try:
                tf = float(t)
            except (TypeError, ValueError):
                ok = False
                break
            if not math.isfinite(tf) or tf < lo or tf > hi:
                ok = False
                break
        if ok:
            kept.append(ev)
    dropped = len(events) - len(kept)
    if dropped:
        errors[f"{source}_event_times"] = (
            f"{dropped} of {len(events)} events fell outside the analysed window "
            f"[{window_s[0]:.1f}, {window_s[1]:.1f}] s and were dropped — the "
            f"detector may be reporting window-relative instead of absolute time."
        )
    return kept


def run_all_analyses(
    rec: EEGRecording,
    sleep_start_epoch: int,
    sleep_end_epoch: int,
    wake_epoch_indices: list[int],
    age_years: float | None = None,
    progress_callback: Callable[[str, float], None] | None = None,
) -> dict[str, Any]:
    """Run all five analyses and return a structured findings dict.

    Parameters
    ----------
    rec : EEGRecording
    sleep_start_epoch, sleep_end_epoch : int
        Epoch range covering the sleep period.
    wake_epoch_indices : list[int]
        Specific epoch indices considered wake.
    age_years : float, optional
        Used for age-normative comparisons.
    progress_callback : callable, optional
        Called as progress_callback(step_name, fraction_complete) for UI updates.

    Returns
    -------
    dict with keys: topography, spindles, background, bursts, morphology, errors
    """
    findings: dict[str, Any] = {}
    errors: dict[str, str] = {}

    # Windows the detectors below are allowed to emit events in (absolute time).
    _sleep_window_s = (sleep_start_epoch * 30.0, min(sleep_end_epoch * 30.0, rec.duration_s))
    _full_window_s = (0.0, rec.duration_s)

    def _emit(name: str, frac: float):
        if progress_callback:
            progress_callback(name, frac)

    # --- 0a. One detection pass for every spike number (measurement v2) ---
    # Also finds electrodes that are implausible against their neighbours; from
    # here on every analysis that picks a channel skips them.
    register = None
    try:
        register = build_event_register(rec)
        rec.unusable_channels = set(register.unusable_channels)
        if register.unusable_channel_names:
            findings.setdefault("recording_warnings", []).append(
                "Electrode(s) with implausible signal, probably a loose or broken "
                f"contact: {', '.join(register.unusable_channel_names)}. They are "
                "left out of the spike analyses.")
        if register.substituted:
            findings.setdefault("recording_warnings", []).append(
                f"{register.requested_channel} was not usable, so spike counts were "
                f"measured on {register.channel}. They must not be compared with "
                f"counts from another electrode.")
        if register.uncertain:
            findings.setdefault("recording_warnings", []).append(
                f"UNCERTAIN: {register.channel} is unusually loud but resembles its "
                f"neighbours in {register.n_uncertain_epochs} of "
                f"{int(rec.n_epochs)} half-minute segments. This can be strong local activity or a loose contact. "
                f"Please have the trace checked; its counts are not compared.")
        if not register.available:
            findings.setdefault("recording_warnings", []).append(
                f"Spike counts are not available: {register.reason}.")
    except Exception as e:
        errors["spike_detection"] = str(e)

    # --- 0. Quality control ---
    _emit("quality", 0.02)
    try:
        qc = assess_quality(
            rec, start_epoch=sleep_start_epoch, end_epoch=sleep_end_epoch
        )
        findings["quality"] = summarize_quality(qc)
    except Exception as e:
        errors["quality"] = str(e)

    # Reader could not parse the file layout and substituted defaults (NK).
    if getattr(rec, "layout_assumed", False):
        from .readers.nihon_kohden import LAYOUT_ASSUMED_WARNING
        findings.setdefault("recording_warnings", []).insert(0, LAYOUT_ASSUMED_WARNING)

    # --- 1. Topography ---
    _emit("topography", 0.05)
    try:
        topo = compute_topography(
            rec, start_epoch=sleep_start_epoch, end_epoch=sleep_end_epoch
        )
        findings["topography"] = summarize_topography(topo, top_n=10)
        if register is not None and register.unusable_channel_names:
            _bad = set(register.unusable_channel_names)
            for _k in ("top_channels", "all_channels"):
                findings["topography"][_k] = [
                    c for c in findings["topography"].get(_k, []) if c.get("name") not in _bad]
            findings["topography"]["excluded_electrodes"] = sorted(_bad)
    except Exception as e:
        errors["topography"] = str(e)
    _emit("topography", 0.30)

    # --- 2. Spindles ---
    spindle = None
    try:
        spindle = compute_spindle_density(
            rec,
            sleep_start_epoch=sleep_start_epoch,
            sleep_end_epoch=sleep_end_epoch,
            age_years=age_years,
        )
        findings["spindles"] = summarize_spindles(spindle)
        # Export spindle events for SO-spindle coupling (step 11d).
        # Analogous to _slow_waves_events and _morphology_events.
        findings["_spindle_events"] = _check_absolute_events(
            spindle.events, "spindles", _sleep_window_s, errors
        )
    except Exception as e:
        errors["spindles"] = str(e)
    _emit("spindles", 0.50)

    # --- 3. Background ---
    # v0.18.3 guard: when the wake window is too small to produce a
    # meaningful PDR estimate, fall back to compute_background_power's
    # default selection (first 5-15% + last 85-95% of recording). The
    # caller-supplied indices win when the window is adequate.
    _MIN_WAKE_EPOCHS = 4  # 4 × 30s = 2 minutes — minimum for stable PSD
    wake_for_bg = wake_epoch_indices
    if not wake_for_bg or len(wake_for_bg) < _MIN_WAKE_EPOCHS:
        wake_for_bg = None  # let compute_background_power pick its default
    try:
        bg = compute_background_power(
            rec,
            wake_epoch_indices=wake_for_bg,
            age_years=age_years,
        )
        findings["background"] = summarize_background(bg)
        if wake_for_bg is None:
            findings["background"]["wake_window_source"] = (
                "auto_fallback_first_last_10pct"
            )
    except Exception as e:
        errors["background"] = str(e)
    _emit("background", 0.70)

    # --- 4. Bursts ---
    try:
        bursts = compute_sustained_bursts(
            rec, start_epoch=sleep_start_epoch, end_epoch=sleep_end_epoch,
            register=register,
        )
        findings["bursts"] = summarize_bursts(bursts)
    except Exception as e:
        errors["bursts"] = str(e)
    _emit("bursts", 0.90)

    # --- 5. Morphology ---
    try:
        morph = compute_spike_morphology(
            rec, start_epoch=sleep_start_epoch, end_epoch=sleep_end_epoch,
            register=register,
        )
        findings["morphology"] = summarize_morphology(morph)
        # C4 (v0.13.1): export spike event times for HFO co-occurrence coupling.
        # morph.events is a list of {"time_s": float} dicts built from detected
        # peak sample indices.  Analogous to _slow_waves_events convention.
        findings["_morphology_events"] = _check_absolute_events(
            morph.events, "morphology", _sleep_window_s, errors
        )
    except Exception as e:
        errors["morphology"] = str(e)
    _emit("morphology", 0.95)

    # --- 6. Time-of-night burden ---
    try:
        tn = compute_time_of_night(
            rec,
            start_epoch=sleep_start_epoch,
            end_epoch=sleep_end_epoch,
            bin_minutes=30.0,
            register=register,
        )
        findings["time_of_night"] = summarize_time_of_night(tn)
    except Exception as e:
        errors["time_of_night"] = str(e)
    _emit("time_of_night", 0.92)

    # --- 7. Sleep stages (v0.5) ---
    sleep_stage_result = None
    try:
        sleep_stage_result = compute_sleep_stages(rec, age_years=age_years)
        findings["sleep_stages"] = summarize_sleep_stages(sleep_stage_result)
    except Exception as e:
        errors["sleep_stages"] = str(e)
    _emit("sleep_stages", 0.95)

    # --- 7a. Spindle density per minute of N2 (norms are NREM2 norms) ---
    # Only a model staging has real N2; the delta/alpha fallback labels every
    # NREM-like epoch "N2" as a guess, so there the density stays ungraded.
    if spindle is not None and sleep_stage_result is not None \
            and sleep_stage_result.method == "yasa":
        try:
            spindle = restrict_spindles_to_n2(
                spindle, sleep_stage_result.epoch_labels,
                sleep_stage_result.epoch_seconds,
                sleep_start_epoch, sleep_end_epoch, age_years=age_years,
            )
            findings["spindles"] = summarize_spindles(spindle)
        except Exception as e:
            errors["spindles_n2"] = str(e)

    # --- 7b. Measurement v2 (ASTRA plan, steps 2-5) ---
    # The one-second candidate SWI on a fixed 50 µV threshold. Runs before the
    # legacy SWI so its record is present even when the old path fails, and is
    # the only SWI the longitudinal view is allowed to read.
    if sleep_stage_result is not None:
        try:
            _m2 = measure_v2(rec, sleep_stage_result, PROTOCOL_V2,
                             raw_sha256=_raw_checksum(rec),
                             software_version=RUNNER_VERSION,
                             register=register,
                             sleep_start_epoch=sleep_start_epoch)
            findings["measurement_v2"] = _m2
            findings["measurement_v2_summary"] = summarize_measurement(_m2)
        except Exception as e:
            findings["measurement_v2"] = {"schema_version": 2, "available": False,
                                          "reason": f"error:{type(e).__name__}"}
            errors["measurement_v2"] = str(e)
    _emit("measurement_v2", 0.96)

    # The v1 spike-wave index is no longer computed: its threshold rose with the
    # burden and it read 0 % at 4 discharges/s. Saved v1 values stay readable in
    # the history under their legacy name.

    # --- 9. State split — wake vs sleep spike rate (v0.5) ---
    if sleep_stage_result is not None:
        try:
            ss = compute_state_split(rec, sleep_stage_result, register=register)
            findings["state_split"] = summarize_state_split(ss)
        except Exception as e:
            errors["state_split"] = str(e)
    _emit("state_split", 0.98)

    # --- 10. Synchrony / spread (v0.5) ---
    try:
        syn = compute_synchrony(
            rec, start_epoch=sleep_start_epoch, end_epoch=sleep_end_epoch,
            register=register,
        )
        findings["synchrony"] = summarize_synchrony(syn)
    except Exception as e:
        errors["synchrony"] = str(e)
    _emit("synchrony", 0.99)

    # --- 11. Sleep architecture (v0.6) — depends on sleep_stages ---
    # All-UNK labels from failed staging are not a night of sleep.
    if sleep_stage_result is not None \
            and getattr(sleep_stage_result, "confidence", "") == "not_possible":
        findings["sleep_architecture"] = {"available": False,
                                          "reason": "staging_not_possible"}
    elif sleep_stage_result is not None:
        try:
            arch = compute_sleep_architecture(sleep_stage_result)
            findings["sleep_architecture"] = summarize_sleep_architecture(arch)
        except Exception as e:
            errors["sleep_architecture"] = str(e)

    # --- 11b. Slow-wave detection (v0.13.0) — Tier 2 ---
    try:
        _age = getattr(rec, 'age_years', None) or age_years
        sw = compute_slow_waves(
            rec,
            sleep_stages=sleep_stage_result,
            channel="Fz",
            age_years=_age,
        )
        findings["slow_waves"] = summarize_slow_waves(sw)
        # C2: preserve raw events under a private key for v0.13.2 coupling.
        # Keys prefixed with "_" are internal; the registry submission builder
        # uses an explicit allowlist and will not export this field.
        findings["_slow_waves_events"] = _check_absolute_events(
            sw.events, "slow_waves", _full_window_s, errors
        )
    except Exception as e:
        errors["slow_waves"] = str(e)

    # --- 11c. HFO ripples (v0.13.1) — Tier 2 ---
    try:
        hfo = compute_hfo_ripples(
            rec,
            sleep_stages=sleep_stage_result,
            channel="Cz",
            line_freq_hz=50.0,
            morphology_events=findings.get("_morphology_events"),
        )
        findings["hfo_ripples"] = summarize_hfo_ripples(hfo)
        # Preserve raw events under private key (analogous to _slow_waves_events)
        findings["_hfo_ripples_events"] = _check_absolute_events(
            hfo.events, "hfo_ripples", _full_window_s, errors
        )
    except Exception as e:
        findings["hfo_ripples"] = {"available": False, "error": str(e)}
        findings.setdefault("errors", {})["hfo_ripples"] = str(e)

    # --- 11d. SO-spindle coupling / PLV (v0.13.2) — requires slow_waves + spindles ---
    try:
        coupling = compute_so_spindle_coupling(
            rec,
            sleep_stages=sleep_stage_result,
            spindle_events=findings.get("_spindle_events"),
            slow_wave_events=findings.get("_slow_waves_events"),
            channel="Fz",
        )
        findings["coupling"] = summarize_so_spindle_coupling(coupling)
    except Exception as e:
        findings["coupling"] = {"available": False, "error": str(e)}
        findings.setdefault("errors", {})["coupling"] = str(e)

    # --- 11e. Automated IED detection (v0.13.3) — Tier 2 ---
    try:
        ied = compute_ied_ml(
            rec,
            sleep_stages=sleep_stage_result,
            morphology_events=findings.get("_morphology_events"),
            weights_path=None,
            method="auto",
            age_years=age_years,
            window_s=_sleep_window_s,   # events come from the sleep window
        )
        # H8: surface stub-fallback to user so it is visible in live runs.
        if ied.method == "ensemble_heuristic" and any(
            "spikenet_stub" in w for w in (ied.warnings or [])
        ):
            print(
                f"WARN: external_spikenet path stubbed; "
                f"using ensemble_heuristic with model_version={ied.model_version!r}"
            )
        findings["ied_ml"] = summarize_ied_ml(ied)
        findings["ied_ml"]["detector_version"] = (findings.get("morphology") or {}).get(
            "detector_version")
        findings["_ied_events"] = _check_absolute_events(
            ied.events, "ied_ml", _full_window_s, errors
        )
    except Exception as e:
        findings["ied_ml"] = {"available": False, "error": str(e)}
        findings.setdefault("errors", {})["ied_ml"] = str(e)

    # --- 11f. Aperiodic exponent (v0.16.0) — Tier 3 ---
    try:
        aperiodic = compute_aperiodic_exponent(
            rec,
            sleep_stages=sleep_stage_result,
        )
        findings["aperiodic"] = summarize_aperiodic(aperiodic)
    except Exception as e:
        findings["aperiodic"] = {"available": False, "error": str(e)}
        findings.setdefault("errors", {})["aperiodic"] = str(e)

    # --- 11g. EEG microstates (v0.16.0) — Tier 3 ---
    try:
        microstates = compute_microstates(
            rec,
            sleep_stages=sleep_stage_result,
            target_state="wake",
        )
        findings["microstates"] = summarize_microstates(microstates)
    except Exception as e:
        findings["microstates"] = {"available": False, "error": str(e)}
        findings.setdefault("errors", {})["microstates"] = str(e)

    # --- 11i. Ocular / eye-blink artifact (v0.18.8) ---
    # Quantifies frontal blink contamination; downstream/UI can use the blink
    # rate to caveat frontal topography. Run on the full recording.
    try:
        ocular = detect_ocular_artifact(rec)
        findings["ocular"] = summarize_ocular(ocular)
    except Exception as e:
        findings["ocular"] = {"available": False, "error": str(e)}
        findings.setdefault("errors", {})["ocular"] = str(e)

    # --- 11j. Functional connectivity / wPLI (v0.18.12) ---
    # Descriptive band-wise wPLI; characterises thalamocortical coordination.
    conn = None
    try:
        conn = compute_connectivity(rec)
        findings["connectivity"] = summarize_connectivity(conn)
    except Exception as e:
        findings["connectivity"] = {"available": False, "error": str(e)}
        findings.setdefault("errors", {})["connectivity"] = str(e)

    # --- 11j2. Graph-theory network metrics (v0.19.0) — from the wPLI matrices ---
    if conn is not None:
        try:
            gm = compute_graph_metrics(conn.matrices_by_band, conn.channels)
            findings["graph_metrics"] = summarize_graph_metrics(gm)
        except Exception as e:
            findings["graph_metrics"] = {"available": False, "error": str(e)}
            findings.setdefault("errors", {})["graph_metrics"] = str(e)

    # --- 11k. Broadband sharpness-gated spikes: withdrawn ---
    # Both of its gates are multiples of the epoch's own deviation, so its rate
    # falls as the burden rises (0.8/min at 4 discharges/s). A second spike
    # number that contradicts the first in the worst case helps nobody.
    findings["sharp_spikes"] = {"available": False,
                                "reason": "self_normalising_threshold"}

    # --- 11l. Entropy / complexity (v0.19.0) ---
    # Background-disorganization markers; feed the longitudinal trackers.
    try:
        ent = compute_entropy(rec, target_channel="Pz")
        findings["entropy"] = summarize_entropy(ent)
    except Exception as e:
        findings["entropy"] = {"available": False, "error": str(e)}
        findings.setdefault("errors", {})["entropy"] = str(e)

    # --- 11m. Spike-triggered averaging → peak topography (v0.19.0) ---
    # Reuses the morphology spike event times; focal-vs-bilateral field readout.
    try:
        spk_avg = compute_spike_average(rec, findings.get("_morphology_events"))
        findings["spike_average"] = summarize_spike_average(spk_avg)
    except Exception as e:
        findings["spike_average"] = {"available": False, "error": str(e)}
        findings.setdefault("errors", {})["spike_average"] = str(e)

    # --- 11n. Two-stage HFO classification (v0.19.0) — artifact / spkHFO ---
    try:
        hfo_cls = classify_hfos(
            findings.get("_hfo_ripples_events"),
            spike_events=findings.get("_morphology_events"),
        )
        findings["hfo_classify"] = summarize_hfo_classify(hfo_cls)
    except Exception as e:
        findings["hfo_classify"] = {"available": False, "error": str(e)}
        findings.setdefault("errors", {})["hfo_classify"] = str(e)

    # --- 11o. Ictal screener (v0.19.0) — sensitivity-first, flag-for-review ---
    try:
        ictal = screen_ictal(rec)
        findings["ictal"] = summarize_ictal(ictal)
    except Exception as e:
        findings["ictal"] = {"available": False, "error": str(e)}
        findings.setdefault("errors", {})["ictal"] = str(e)

    # --- 11p. Age-normative qEEG z-scores (v0.19.0) — needs age ---
    # Ships UNVERIFIED placeholder norms (loud banner); skipped without an age.
    if age_years is not None:
        try:
            norm = compute_normative_z(findings, age_years)
            findings["normative"] = summarize_normative(norm)
        except Exception as e:
            findings["normative"] = {"available": False, "error": str(e)}
            findings.setdefault("errors", {})["normative"] = str(e)

    # --- 12. Clinical impression + recommendations (v0.6 + v0.17.0) ---
    # ASTRA plan, step 1: every automatic clinical statement is switched off.
    # They were derived from v1 metrics that were verified to invert (a
    # worsening rendered as remission), and the v2 numbers are not clinically
    # calibrated yet. A blocked container is honest; a wrong verdict is not.
    if not CLINICAL_INTERPRETATION_ENABLED:
        for _key in ("clinical_impression", "clinical_recommendations",
                     "clinical_impression_v2", "negative_findings",
                     "score_report", "pattern_recognition"):
            findings[_key] = {"available": False, "reason": CLINICAL_BLOCK_REASON}
        _emit("clinical", 1.0)
        findings["clinical_interpretation_allowed"] = False
    else:
        _build_clinical_sections(findings, age_years, errors, _emit)

    _existing = findings.get("errors")
    if isinstance(_existing, dict):
        merged = dict(_existing)
        merged.update(errors)
        findings["errors"] = merged
    else:
        findings["errors"] = errors
    return _finalize(findings)


def _build_clinical_sections(findings, age_years, errors, _emit):
    """The pre-v2 clinical narrative path. Unreachable while the lock is on."""
    # --- 11h. Pattern recognition (v0.17.0) ---
    try:
        pr = run_pattern_recognition(findings, age_years=age_years)
        findings["pattern_recognition"] = summarize_pattern_recognition(pr)
    except Exception as e:
        findings["pattern_recognition"] = {"available": False, "error": str(e)}
        errors["pattern_recognition"] = str(e)

    try:
        from .insights import build_narrative
        narrative = build_narrative(findings)
        patterns = narrative.get("patterns", [])
        findings["clinical_impression"] = build_impression(findings, patterns)
        findings["clinical_recommendations"] = build_recommendations(
            findings, patterns
        )
    except Exception as e:
        errors["clinical_impression"] = str(e)

    # v0.17.0: structured impression v2 (includes pattern recognition)
    try:
        imp_v2 = build_impression_v2(
            findings,
            pattern_recognition=findings.get("pattern_recognition"),
        )
        findings["clinical_impression_v2"] = summarize_impression_v2(imp_v2)
    except Exception as e:
        findings["clinical_impression_v2"] = {"available": False, "error": str(e)}
        errors["clinical_impression_v2"] = str(e)

    # --- 13. Negative findings (v0.7) ---
    # What was checked and not found — clinically informative.
    try:
        findings["negative_findings"] = build_negative_findings(findings)
    except Exception as e:
        errors["negative_findings"] = str(e)

    # --- 14. SCORE/IFCN-structured report (v0.19.0) — built from all findings ---
    try:
        score = build_score_report(findings)
        findings["score_report"] = {
            "sections": score.sections,
            "impression": score.impression,
            "notes": score.notes,
        }
    except Exception as e:
        findings["score_report"] = {"available": False, "error": str(e)}
        errors["score_report"] = str(e)

    _emit("clinical", 1.0)

    # B22 (audit): merge, never replace. The analyses wired in v0.19.0 record
    # their failures with findings.setdefault("errors", {})[...] while the older
    # ones use the local `errors` dict — a plain assignment here deleted the
    # former, so a crashed HFO/coupling/ictal/normative step left an empty error
    # summary and looked like a clean run.
    _existing = findings.get("errors")
    if isinstance(_existing, dict):
        merged = dict(_existing)
        merged.update(errors)
        findings["errors"] = merged
    else:
        findings["errors"] = errors

    return _finalize(findings)


def _finalize(findings: dict) -> dict:
    # ── Final sanitization pass ──────────────────────────────────────────
    # Every numeric leaf is guaranteed finite (no NaN/Inf) and a Python type
    # (no numpy scalars). Prevents JSON-serialization failures, garbled PDFs,
    # and LLM confusion when degenerate inputs produce non-finite values.
    #
    # Pop private internal stores (keys starting with "_") so we don't round
    # their float precision — event time_s values must stay full-precision for
    # cross-module consumers (coupling, hfo_ripples, ied_ml).  The "_*" keys
    # are restored after sanitization so callers can still access them.
    internal = {k: findings.pop(k)
                for k in list(findings.keys()) if k.startswith("_")}
    # The v2 measurement record is evidence, not a display number: its integer
    # sample indices and its second bins must reach storage unrounded.
    _m2 = findings.pop("measurement_v2", None)
    # default=None: a non-finite result is "not evaluable", never a real 0.0.
    findings = safe_round_dict(findings, ndigits=3)
    findings.update(internal)
    if _m2 is not None:
        findings["measurement_v2"] = _m2
    return findings
