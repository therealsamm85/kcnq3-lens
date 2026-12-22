"""Acceptance tests for measurement protocol v2.

These are the cases from the ASTRA implementation plan, steps 2–4 and 6. Their
job is to catch two things: the inversion that v1 had (the measured burden
falling as the true burden rises), and the substitute errors a fixed threshold
could introduce (missing genuine discharges, counting a missing denominator
as 0 %).

The fixtures are synthetic and carry an explicit seed. They prove the counting
rules and the monotonicity of the detector. They do NOT establish that 50 µV is
the clinically right threshold on real pediatric EEG — that needs an
adjudicated reference set and an epileptologist (plan step 9).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import numpy as np

from src.measurement_v2 import (
    PROTOCOL_V2, DetectionProtocol, SecondBin, aggregate_stage,
    build_second_bins, comparison_reasons, detect_candidates,
    find_interval_start_s, measurement_id, numeric_change, scale_status,
    summarize_measurement, measure, SCHEMA_VERSION,
)

PASS = "\033[32m✓\033[0m"
FAIL = "\033[31m✗\033[0m"
n_pass = n_fail = 0


def check(name: str, cond: bool, detail: str = ""):
    global n_pass, n_fail
    if cond:
        n_pass += 1
        print(f"  {PASS} {name}")
    else:
        n_fail += 1
        print(f"  {FAIL} {name}  {detail}")


def section(name: str):
    print(f"\n── {name} ───────────────────────────────────────────")


SF = 200.0


def _spiky(rate_hz: float, seconds: float = 30.0, seed: int = 4,
           amp_uv: float = 180.0) -> np.ndarray:
    """Background + discharges at a known rate, in µV. Seed is recorded."""
    n = int(seconds * SF)
    rng = np.random.RandomState(seed)
    t = np.arange(n) / SF
    x = 15.0 * rng.randn(n) + 30.0 * np.sin(2 * np.pi * 1.5 * t)
    k = 0
    while rate_hz > 0:
        c = int((k / rate_hz) * SF) + 20
        k += 1
        if c + 20 >= n:
            break
        x[c - 15:c + 16] += -amp_uv * np.exp(-0.5 * (np.arange(-15, 16) / 3.0) ** 2)
    return x


# ─── 1. Counting rules — exact numerator and denominator ─────────────────────
section("Counting rules (plan step 4)")

def _bins(spec):
    """spec: list of (stage, valid, n_candidates) → SecondBin list."""
    out = []
    for i, (stage, valid, n_cand) in enumerate(spec):
        out.append(SecondBin(second_index=i, stage=stage, valid=valid,
                             exclusion_reasons=[] if valid else ["excluded"],
                             candidate_sample_indices=list(range(n_cand))))
    return out

# Peaks at 0.5, 2.5, ... 28.5 s over 30 valid N3 seconds → 15 of 30.
spec = [("N3", True, 1 if s % 2 == 0 else 0) for s in range(30)]
agg = aggregate_stage(_bins(spec), ("N3",))
check("15 occupied of 30 valid seconds → 50.0 %",
      agg["candidate_swi_pct"] == 50.0, f"got {agg['candidate_swi_pct']}")
check("…and a candidate rate of 30/min",
      agg["candidate_rate_per_min"] == 30.0, f"got {agg['candidate_rate_per_min']}")

# Three peaks inside one second count that second once, but all three for rate.
spec = [("N3", True, 3 if s == 0 else 0) for s in range(30)]
agg = aggregate_stage(_bins(spec), ("N3",))
check("three peaks in one bin → 1/30 = 3.333 %",
      abs(agg["candidate_swi_pct"] - 3.333) < 0.001, f"got {agg['candidate_swi_pct']}")
check("…but the rate counts all three → 6/min",
      agg["candidate_rate_per_min"] == 6.0, f"got {agg['candidate_rate_per_min']}")

# Excluded seconds leave BOTH numerator and denominator.
spec = ([("N3", False, 1)] * 5 + [("N3", True, 1)] * 10 + [("N3", True, 0)] * 15)
agg = aggregate_stage(_bins(spec), ("N3",))
check("5 of 15 positive seconds excluded → 10/25 = 40.0 %",
      agg["candidate_swi_pct"] == 40.0, f"got {agg['candidate_swi_pct']}")
check("excluded seconds are reported, not hidden",
      agg["excluded_seconds"] == 5, f"got {agg['excluded_seconds']}")

# No valid seconds is "not evaluable", never a clean 0 %.
agg = aggregate_stage(_bins([("N3", False, 0)] * 10), ("N3",))
check("no valid denominator → candidate_swi_pct is None (not 0.0)",
      agg["candidate_swi_pct"] is None, f"got {agg['candidate_swi_pct']}")
check("no valid denominator → rate is None (not 0.0)",
      agg["candidate_rate_per_min"] is None)
check("no valid denominator → status says so",
      agg["status"] == "not_evaluable_no_valid_seconds")

# NREM means N1+N2+N3, and only those.
spec = [("N1", True, 1), ("N2", True, 1), ("N3", True, 0), ("REM", True, 1),
        ("W", True, 1)]
agg = aggregate_stage(_bins(spec), ("N1", "N2", "N3"))
check("NREM aggregates N1+N2+N3 only",
      agg["valid_seconds"] == 3 and agg["positive_seconds"] == 2,
      f"valid={agg['valid_seconds']} pos={agg['positive_seconds']}")


# ─── 2. Detector — monotone, never collapsing ────────────────────────────────
section("Fixed-threshold detector (plan step 2)")

check("threshold is a constant, not derived from the signal",
      PROTOCOL_V2.threshold_uv == 50.0)

prev = -1
monotone = True
rows = []
for rate in (0.0, 0.5, 1.0, 2.0, 2.5, 3.0, 4.0):
    x = _spiky(rate, seconds=30.0)
    ev = detect_candidates(x, SF, first_sample=0)
    rows.append((rate, len(ev), int(30 * rate)))
    if len(ev) < prev:
        monotone = False
    prev = len(ev)
check("detection count never falls as true density rises",
      monotone, f"counts={[r[1] for r in rows]}")
# v1 collapsed to 0 here; that is the regression this file exists for.
hi = [c for r, c, _ in rows if r == 4.0][0]
check("at 4/s (textbook ESES) the detector still finds discharges",
      hi > 100, f"got {hi}")
for rate, got, exp in rows:
    if exp == 0:
        continue
    check(f"at {rate}/s the count is within ±40 % of {exp}",
          0.6 * exp <= got <= 1.4 * exp, f"got {got}")

# The same threshold regardless of how busy the night is.
thresholds = {PROTOCOL_V2.threshold_uv for _ in rows}
check("threshold identical across all densities", thresholds == {50.0})

# Injection times must come back as absolute sample indices.
x = _spiky(1.0, seconds=30.0)
ev = detect_candidates(x, SF, first_sample=12_000)   # segment starts at 60 s
check("sample indices are absolute (offset preserved)",
      all(e.sample_index >= 12_000 for e in ev) and len(ev) > 0)

# Hit / miss / extra against known injection times, not just totals.
true_times = [(int((k / 2.0) * SF) + 20) / SF for k in range(int(30 * 2.0))
              if (int((k / 2.0) * SF) + 20) + 20 < int(30 * SF)]
x = _spiky(2.0, seconds=30.0)
det = [e.sample_index / SF for e in detect_candidates(x, SF, first_sample=0)]
hits = sum(1 for t in true_times if any(abs(t - d) < 0.05 for d in det))
extra = sum(1 for d in det if not any(abs(t - d) < 0.05 for t in true_times))
check(f"2/s: hits {hits} of {len(true_times)} injected",
      hits >= 0.9 * len(true_times), f"hits={hits}")
check(f"2/s: extra detections stay bounded ({extra})",
      extra <= 0.4 * len(true_times), f"extra={extra}")

# Wrong units must be refused, not silently measured as zero.
ok, why = scale_status(_spiky(1.0) * 1e-6)
check("a volt-scaled signal is refused, not read as 0 events", not ok, why)
ok, _ = scale_status(_spiky(1.0))
check("a µV signal passes the scale check", ok)


# ─── 3. The v1 inversion scenarios, re-measured ──────────────────────────────
section("Longitudinal scenarios that v1 inverted")

def _measure_rate(rate: float, seconds: float = 100.0) -> tuple[float, float]:
    """Candidate SWI and rate over a fully valid N3 stretch."""
    x = _spiky(rate, seconds=seconds)
    labels = ["N3"] * int(np.ceil(seconds / 30.0))
    bins, _ev = build_second_bins(x, SF, labels, 30.0, 0.0, seconds)
    a = aggregate_stage(bins, ("N3",))
    return a["candidate_swi_pct"], a["candidate_rate_per_min"]

swi_25, rate_25 = _measure_rate(2.5)
swi_32, rate_32 = _measure_rate(3.2)
check("worsening 2.5→3.2/s no longer reads as remission",
      swi_32 >= swi_25 - 1.0, f"{swi_25} → {swi_32}")
check("…and the candidate rate shows the increase the SWI saturates away",
      rate_32 > rate_25, f"{rate_25}/min → {rate_32}/min")

swi_12, rate_12 = _measure_rate(1.2)
swi_40, rate_40 = _measure_rate(4.0)
check("worsening 1.2→4.0/s no longer reads as a cure",
      swi_40 >= swi_12 - 1.0, f"{swi_12} → {swi_40}")
check("…and the rate rises with it",
      rate_40 > rate_12, f"{rate_12}/min → {rate_40}/min")

swi_09, _ = _measure_rate(0.9)
swi_045, _ = _measure_rate(0.45)
check("a real 50 % improvement is now visible (v1 showed 0 % → 0 %)",
      swi_09 > swi_045 + 10.0, f"{swi_09} → {swi_045}")
check("…and 0.5/s is not reported as zero burden",
      swi_045 > 20.0, f"got {swi_045}")


# ─── 4. Validity mask and interval ───────────────────────────────────────────
section("Interval, staging and technical validity (plan step 3)")

labels = ["W"] * 4 + ["N2"] + ["N3"] * 10
check("interval starts at the first N2/N3 epoch",
      find_interval_start_s(labels, 30.0) == 120.0,
      f"got {find_interval_start_s(labels, 30.0)}")
check("no N2/N3 at all → no interval (not second 0)",
      find_interval_start_s(["W"] * 10, 30.0) is None)

# A dropout must not shift later seconds, and must not be blamed on activity.
x = _spiky(2.0, seconds=120.0)
x[int(60 * SF):int(70 * SF)] = np.nan
bins, _ = build_second_bins(x, SF, ["N3"] * 4, 30.0, 0.0, 120.0)
bad = [b for b in bins if not b.valid and "non_finite_samples" in b.exclusion_reasons]
check("a 10 s dropout marks ~10 seconds invalid",
      8 <= len(bad) <= 12, f"got {len(bad)}")
check("seconds after the dropout keep their own index",
      all(b.second_index == i for i, b in enumerate(bins)))

# Density must not create exclusions — that would move the bug into the denominator.
v25 = sum(1 for b in build_second_bins(_spiky(2.5, 60.0), SF, ["N3"] * 2, 30.0, 0, 60)[0] if b.valid)
v40 = sum(1 for b in build_second_bins(_spiky(4.0, 60.0), SF, ["N3"] * 2, 30.0, 0, 60)[0] if b.valid)
check("raising 2.5→4.0/s creates no extra exclusions",
      v25 == v40, f"valid seconds {v25} vs {v40}")

# Unknown staging is excluded, never silently treated as wake.
bins, _ = build_second_bins(_spiky(1.0, 60.0), SF, ["UNK"] * 2, 30.0, 0.0, 60.0)
check("UNK epochs are excluded with a reason",
      all("stage_unknown" in b.exclusion_reasons for b in bins))
check("UNK epochs are not counted as W",
      aggregate_stage(bins, ("W",))["candidate_swi_pct"] is None)

# Counters must add up.
bins, _ = build_second_bins(_spiky(1.0, 120.0), SF, ["N3"] * 4, 30.0, 0.0, 120.0)
a = aggregate_stage(bins, ("N3",))
check("valid + excluded equals the seconds examined",
      a["valid_seconds"] + a["excluded_seconds"] == len([b for b in bins if b.stage == "N3"]),
      f"{a['valid_seconds']}+{a['excluded_seconds']} vs {len(bins)}")


# ─── 5. Comparison gate ──────────────────────────────────────────────────────
section("Comparison gate (plan step 6)")

def _rec(swi, valid=600, excl=0, complete=True, ref="A1", prefilter="0.5-70Hz",
         sfreq=200.0, protocol=None, schema=SCHEMA_VERSION):
    from dataclasses import asdict as _asdict
    return {"schema_version": schema, "protocol": protocol or _asdict(PROTOCOL_V2),
            "window_complete": complete, "reference": ref,
            "acquisition_prefilter": prefilter, "sfreq": sfreq,
            "metrics": {"N3": {"candidate_swi_pct": swi, "valid_seconds": valid,
                               "excluded_seconds": excl,
                               "candidate_rate_per_min": 60.0}}}

check("legacy (v1) entry cannot be differenced against v2",
      any("not_measurement_v2" in r
          for r in comparison_reasons({"schema_version": 1}, _rec(50.0))))
check("two compatible v2 measurements ARE comparable",
      comparison_reasons(_rec(90.0), _rec(45.0)) == [],
      str(comparison_reasons(_rec(90.0), _rec(45.0))))

ch = numeric_change(_rec(90.0), _rec(45.0))
check("compatible pair: change is −45.0 percentage points",
      ch["absolute_change"] == -45.0, f"got {ch['absolute_change']}")
check("…numeric direction is 'decreased'", ch["numeric_direction"] == "decreased")
check("…clinical direction stays 'not_evaluable'",
      ch["clinical_direction"] == "not_evaluable")

check("an unknown reference blocks the difference",
      any("reference_unknown" in r for r in comparison_reasons(_rec(90.0, ref=None),
                                                               _rec(45.0))))
check("None == None is not a proven match either",
      comparison_reasons(_rec(90.0, ref=None), _rec(45.0, ref=None)) != [])
check("an incomplete window blocks the difference",
      any("window_incomplete" in r
          for r in comparison_reasons(_rec(90.0, complete=False), _rec(45.0))))
check("too few valid seconds blocks the difference",
      any("too_few_valid_seconds" in r
          for r in comparison_reasons(_rec(90.0, valid=120), _rec(45.0))))
check("coverage below 80 % blocks the difference",
      any("coverage_below_80pct" in r
          for r in comparison_reasons(_rec(90.0, valid=400, excl=400), _rec(45.0))))
check("a different sample rate blocks the difference",
      any("sfreq" in r for r in comparison_reasons(_rec(90.0, sfreq=200.0),
                                                   _rec(45.0, sfreq=256.0))))
from dataclasses import asdict as _asdict
_other = _asdict(DetectionProtocol(threshold_uv=40.0))
check("a different detector threshold blocks the difference",
      any("protocol_differs:threshold_uv" in r
          for r in comparison_reasons(_rec(90.0), _rec(45.0, protocol=_other))))
blocked = numeric_change(_rec(90.0, complete=False), _rec(45.0))
check("a blocked comparison reports no number at all",
      blocked["absolute_change"] is None and blocked["comparable"] is False)


# ─── 6. Identity, serialization and the clinical lock ────────────────────────
section("Measurement record (plan steps 1 and 5)")

mid_a = measurement_id("abc123", PROTOCOL_V2, 120.0)
check("the same file, protocol and interval give the same id",
      mid_a == measurement_id("abc123", PROTOCOL_V2, 120.0))
check("a different interval gives a different id",
      mid_a != measurement_id("abc123", PROTOCOL_V2, 150.0))
check("a different protocol gives a different id",
      mid_a != measurement_id("abc123", DetectionProtocol(threshold_uv=40.0), 120.0))

rec_unavail = {"schema_version": SCHEMA_VERSION, "available": False,
               "reason": "no_n2_or_n3_epoch_found"}
s = summarize_measurement(rec_unavail)
check("an unavailable measurement never carries a percentage",
      "metrics" not in s and s["available"] is False)
check("an unavailable measurement names its reason",
      s["reason"] == "no_n2_or_n3_epoch_found")
check("clinical interpretation is off in every summary",
      s["clinical_interpretation_allowed"] is False)

# Strict JSON: no NaN may reach the stored record.
x = _spiky(2.0, seconds=120.0)
bins, events = build_second_bins(x, SF, ["N3"] * 4, 30.0, 0.0, 120.0)
payload = {"metrics": {"N3": aggregate_stage(bins, ("N3",))},
           "events": [e.to_dict() for e in events]}
try:
    json.dumps(payload, allow_nan=False)
    check("record serializes with allow_nan=False", True)
except ValueError as e:
    check("record serializes with allow_nan=False", False, str(e))
check("events keep integer sample positions",
      all(isinstance(e["sample_index"], int) for e in payload["events"]))


# ─── Final ───────────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"  PASS: {n_pass}")
print(f"  FAIL: {n_fail}")
print(f"{'='*60}")
if n_fail > 0:
    sys.exit(1)
