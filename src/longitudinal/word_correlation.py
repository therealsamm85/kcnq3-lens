"""Word-tracker correlation — does vocabulary growth track the EEG biomarkers?

Why this exists
---------------
Families ask whether language grows as the EEG gets quieter. The development diary records a vocabulary count over
time; the stored recordings record the spike burden and maturation markers. This
module pairs them in time and asks whether vocabulary moves *with* (or against)
each biomarker, in the clinically-expected direction (more spikes → fewer words,
faster PDR → more words).

The honesty problem, stated up front
------------------------------------
A family will have a handful of EEGs, not hundreds. A correlation on 5 points is
a *picture*, never a proof. The nominal p-value is not the reason: a perfect rank
correlation reaches exact two-sided p = 0.083 at n = 4 but p = 0.017 at n = 5, so
n = 5 clears α = 0.05 while carrying almost no evidence. (An earlier version of
this docstring quoted the n = 4 figure as if it applied to n = 5 — it does not.)
The real problems at that size are power, the fact that only a perfect or
near-perfect ordering can ever reach significance, several biomarkers tested at
once, and repeated diary observations that are not independent. So this module:

* refuses to report a coefficient below MIN_PAIRS_FOR_RHO paired points,
* omits the p-value entirely below MIN_PAIRS_FOR_SIGNIFICANCE points (where it
  would be a misleadingly tiny number, not evidence),
* only ever calls a relationship "statistically conclusive" at or above that
  point count with an EXACT permutation p < 0.05 (never scipy's asymptotic
  approximation, which is anti-conservative at small n and would over-call it),
* states the expected direction so a matching sign is read as "consistent with
  the hypothesis", not "demonstrated".

It is a hypothesis-generating lens for the family and clinician — explicitly not
a significance test that a tiny n cannot support.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from itertools import permutations

import numpy as np
from scipy.stats import spearmanr, rankdata

from .storage import StoredEntry
from .diary import DiaryEntry
from .trends import get_metric_series, _LEGACY_SWI, series_comparable
from .time_align import parse_date, nearest_within
from .metric_polarity import polarity_of, CONFOUNDED_BY_MATURATION

# Below this many paired points, report no coefficient at all.
MIN_PAIRS_FOR_RHO = 4
# Below this many, omit the p-value and never call a result conclusive — the
# small-sample p (especially near |rho|=1) is unreliable and reads as false proof.
MIN_PAIRS_FOR_SIGNIFICANCE = 8

# Cognition-relevant biomarkers worth correlating against vocabulary.
WORD_CORRELATION_METRICS: list[str] = [
    "candidate_rate_n3_per_min",
    "candidate_swi_n3_pct",
    "pdr_hz",
    "delta_alpha_ratio",
    "spindle_density_per_min",
]


@dataclass
class PairedPoint:
    metric_date: str
    metric_value: float
    word_date: str
    word_count: int
    gap_days: int


@dataclass
class MetricWordCorr:
    metric: str
    n_pairs: int
    spearman_rho: float | None
    p_value: float | None
    expected_sign: int               # +1 / -1 / 0 (0 = no clinical expectation)
    observed_sign: int | None        # sign(rho) or None
    matches_expected: bool | None
    statistically_conclusive: bool
    maturation_confounded: bool
    interpretation: str
    # B5: how many DISTINCT diary observations back these pairs. Several EEGs
    # can match the same nearest word count, and that repeat is not new evidence.
    n_distinct_word_obs: int = 0
    # B6: Holm-adjusted p across the metrics tested in the same run.
    p_value_adjusted: float | None = None
    pairs: list[PairedPoint] = field(default_factory=list)


@dataclass
class WordCorrelation:
    metric_correlations: list[MetricWordCorr] = field(default_factory=list)
    n_word_observations: int = 0
    n_recordings: int = 0
    notes: list[str] = field(default_factory=list)


def compute_word_correlation(
    entries: list[StoredEntry],
    diary: list[DiaryEntry],
    metrics: list[str] | None = None,
    max_pair_gap_days: int = 45,
) -> WordCorrelation:
    """Correlate diary vocabulary counts against each EEG biomarker over time.

    Each EEG recording is paired with the nearest diary word-count within
    ``max_pair_gap_days``; the Spearman rank correlation is taken over those
    pairs. See the module docstring for the n-gating policy.
    """
    metrics = metrics or WORD_CORRELATION_METRICS
    result = WordCorrelation(n_recordings=len(entries))

    # Build the vocabulary series from the diary.
    word_series: list[tuple] = []  # (date, word_count)
    for e in diary:
        d = parse_date(e.date)
        if d is not None and e.word_count is not None:
            word_series.append((d, int(e.word_count)))
    word_series.sort(key=lambda t: t[0])
    result.n_word_observations = len(word_series)

    if not word_series:
        result.notes.append(
            "No vocabulary counts in the diary — add diary entries with a "
            "word_count to populate the language-correlation view."
        )
        return result

    for metric in metrics:
        dates, vals = get_metric_series(entries, metric)
        metric_series = []
        for ds, v in zip(dates, vals):
            d = parse_date(ds)
            fv = float(v)
            # Drop non-finite findings: an inf survives the rank-based Spearman
            # (it just becomes the extreme rank) and would yield an ordinary-
            # looking correlation built on garbage.
            if d is not None and np.isfinite(fv):
                metric_series.append((d, fv))

        pairs: list[PairedPoint] = []
        for md, mv in metric_series:
            match = nearest_within(word_series, md, max_pair_gap_days)
            if match is None:
                continue
            wd, wc, gap = match
            pairs.append(PairedPoint(
                metric_date=md.isoformat(), metric_value=round(mv, 3),
                word_date=wd.isoformat(), word_count=int(wc),
                gap_days=gap,
            ))

        # Only nights that contribute a pair have to be comparable.
        paired = {p.metric_date for p in pairs}
        ok, why = series_comparable(
            [e for e in entries if (d := parse_date(e.recording_date)) is not None
             and d.isoformat() in paired], metric)
        assessed = _assess_metric(metric, pairs if ok else [])
        if not ok:
            # Ranks across different electrodes or references rank the setup.
            assessed.pairs = pairs
            assessed.n_pairs = len(pairs)
            assessed.interpretation = (
                f"No correlation is calculated: these recordings are not "
                f"comparable ({why}).")
        result.metric_correlations.append(assessed)

    # B6 (audit): five biomarkers are tested against the same word series in one
    # run. Without a correction the chance that at least one crosses p < 0.05 by
    # luck alone is ≈ 23 %, and the module would call that "conclusive". Holm is
    # the step-down Bonferroni: uniformly more powerful, no independence
    # assumption (the biomarkers are correlated with each other).
    _tested = [mc for mc in result.metric_correlations if mc.p_value is not None]
    if _tested:
        m = len(_tested)
        _running = 0.0
        for rank, mc in enumerate(sorted(_tested, key=lambda x: x.p_value)):
            adj = min(1.0, (m - rank) * mc.p_value)
            _running = max(_running, adj)      # Holm is monotone non-decreasing
            mc.p_value_adjusted = round(_running, 4)
            mc.statistically_conclusive = bool(_running < 0.05)
            mc.interpretation += (
                f" Holm-adjusted for {m} biomarkers tested: p = "
                f"{mc.p_value_adjusted}"
                + (" — significant." if mc.statistically_conclusive
                   else " — not significant.")
            )
        result.notes.append(
            f"{m} biomarkers were tested against the same word series; p-values "
            f"are Holm-adjusted for that multiplicity. Only the adjusted p "
            f"decides whether a result is called conclusive."
        )

    result.notes.append(
        f"Each biomarker is paired with the nearest diary word-count within "
        f"±{max_pair_gap_days} days. Correlations here are hypothesis-generating: "
        f"with a handful of recordings they describe a pattern, not a proven "
        f"link, and cannot establish causation. Confirm any signal clinically."
    )
    return result


_EXACT_PERM_MAX_N = 8        # n! ≤ 40320 — full enumeration is sub-second
_MC_PERM_RESAMPLES = 20000


def _spearman_permutation_p(mvals: np.ndarray, wvals: np.ndarray) -> float | None:
    """Exact (n ≤ 8) / Monte-Carlo two-sided permutation p for Spearman rho.

    Spearman rho is Pearson on ranks, so the permutation null is generated by
    permuting one rank vector against the other and counting how often the
    permuted |rho| reaches the observed |rho|. Exact by enumerating all n!
    pairings for small n; sampled above the enumeration cap (with an add-one
    correction and a fixed seed so the result is reproducible). Returns None if
    either rank vector has no spread. Tie-correct because it ranks first.
    """
    n = len(mvals)
    rm = rankdata(mvals).astype(float)
    rw = rankdata(wvals).astype(float)
    rm -= rm.mean()
    rw -= rw.mean()
    denom = float(np.sqrt((rm ** 2).sum() * (rw ** 2).sum()))
    if denom == 0.0:
        return None
    obs = abs(float((rm * rw).sum()) / denom)
    eps = 1e-12
    if n <= _EXACT_PERM_MAX_N:
        count = total = 0
        for perm in permutations(range(n)):
            stat = abs(float((rm * rw[list(perm)]).sum()) / denom)
            total += 1
            if stat >= obs - eps:
                count += 1
        return count / total
    rng = np.random.default_rng(0)
    idx = np.arange(n)
    count = 0
    for _ in range(_MC_PERM_RESAMPLES):
        rng.shuffle(idx)
        stat = abs(float((rm * rw[idx]).sum()) / denom)
        if stat >= obs - eps:
            count += 1
    return (count + 1) / (_MC_PERM_RESAMPLES + 1)


def _assess_metric(metric: str, pairs: list[PairedPoint]) -> MetricWordCorr:
    """Compute the gated Spearman assessment for one metric's paired points."""
    expected = polarity_of(metric)
    confounded = metric in CONFOUNDED_BY_MATURATION
    n = len(pairs)
    # B5 (audit): n is the number of EEGs, not the number of language
    # observations. Eight EEGs paired against the same two diary entries used to
    # report n = 8, ρ = −0.87, p = 0.029, "conclusive" — on two data points.
    n_distinct = len({p.word_date for p in pairs})

    base = dict(
        metric=metric, n_pairs=n, spearman_rho=None, p_value=None,
        expected_sign=expected, observed_sign=None, matches_expected=None,
        statistically_conclusive=False, maturation_confounded=confounded,
        n_distinct_word_obs=n_distinct, p_value_adjusted=None,
        pairs=pairs,
    )

    if n < MIN_PAIRS_FOR_RHO:
        return MetricWordCorr(
            **base,
            interpretation=(
                f"Only {n} paired point(s) — too few to estimate a correlation "
                f"(need ≥ {MIN_PAIRS_FOR_RHO})."
            ),
        )
    if n_distinct < MIN_PAIRS_FOR_RHO:
        return MetricWordCorr(
            **base,
            interpretation=(
                f"{n} EEG(s) were paired, but they share only {n_distinct} "
                f"distinct diary word count(s) — the same observation reused is "
                f"not independent evidence. Need ≥ {MIN_PAIRS_FOR_RHO} separate "
                f"diary entries near separate recordings."
            ),
        )

    mvals = np.array([p.metric_value for p in pairs], dtype=float)
    wvals = np.array([p.word_count for p in pairs], dtype=float)
    if np.unique(mvals).size < 2 or np.unique(wvals).size < 2:
        return MetricWordCorr(
            **base,
            interpretation=(
                "No variance in the biomarker or the word counts across the "
                "paired points — a correlation is undefined."
            ),
        )

    rho_raw = spearmanr(mvals, wvals).statistic
    if not np.isfinite(rho_raw):
        return MetricWordCorr(
            **base,
            interpretation="Correlation could not be computed (non-finite result).",
        )
    rho = round(float(rho_raw), 3)
    obs_sign = 0 if rho == 0 else (1 if rho > 0 else -1)
    matches = None
    if expected != 0 and obs_sign != 0:
        matches = (obs_sign == expected)

    # p-value only when n is large enough for it to mean anything. Use the EXACT
    # two-sided permutation p, NOT scipy's default asymptotic t-approximation,
    # which is anti-conservative at small n: at n=8 the asymptotic p crosses 0.05
    # near |rho|=0.71 while the exact permutation p does not until |rho|≈0.74 — so
    # the asymptotic p would fabricate significance on a real case.
    # B5: the gate counts distinct diary observations, not reused pairings.
    show_p = min(n, n_distinct) >= MIN_PAIRS_FOR_SIGNIFICANCE
    p_raw = _spearman_permutation_p(mvals, wvals) if show_p else None
    p_value = round(float(p_raw), 4) if p_raw is not None else None
    # Conclusiveness is decided in compute_word_correlation(), after the Holm
    # correction across every metric tested in the same run (B6).
    conclusive = False

    base["spearman_rho"] = rho
    base["p_value"] = p_value
    base["observed_sign"] = obs_sign
    base["matches_expected"] = matches
    base["statistically_conclusive"] = conclusive

    # Plain-language interpretation.
    if expected > 0:
        expect_phrase = f"higher {metric} ↔ more words (expected positive correlation)"
    elif expected < 0:
        expect_phrase = f"lower {metric} ↔ more words (expected negative correlation)"
    else:
        expect_phrase = "no clinically-expected direction for this metric"

    strength = (
        "strong" if abs(rho) >= 0.7 else
        "moderate" if abs(rho) >= 0.4 else "weak"
    )
    sign_word = "negative" if rho < 0 else ("positive" if rho > 0 else "flat")
    parts = [f"Spearman ρ = {rho:+.2f} ({strength} {sign_word}) over {n} paired "
             f"timepoints ({n_distinct} distinct diary observation(s))."]
    if expected != 0:
        parts.append(
            f"Clinical expectation: {expect_phrase} — "
            + ("the sign matches." if matches else "the sign does NOT match.")
        )
    else:
        parts.append(f"({expect_phrase}.)")
    if not show_p:
        _limit = min(n, n_distinct)
        parts.append(
            f"{_limit} independent observation(s) is below "
            f"{MIN_PAIRS_FOR_SIGNIFICANCE}; at that size only a near-perfect "
            "ordering could ever reach significance, so the p-value is omitted. "
            "Treat this as a picture, not proof."
        )
    else:
        parts.append(f"raw p = {p_value}; significance is decided on the "
                     "multiplicity-adjusted p across all biomarkers tested.")
    if confounded:
        parts.append("This biomarker also tracks normal maturation, which inflates "
                     "any apparent link with vocabulary growth.")

    return MetricWordCorr(**base, interpretation=" ".join(parts))


def summarize_word_correlation(result: WordCorrelation) -> dict:
    """JSON-serializable summary."""
    return {
        "n_word_observations": result.n_word_observations,
        "n_recordings": result.n_recordings,
        "metric_correlations": [asdict(mc) for mc in result.metric_correlations],
        "notes": result.notes,
    }


def render_word_correlation_md(result: WordCorrelation) -> str:
    """Human-readable Markdown for the family / clinician."""
    lines = ["# Vocabulary ↔ EEG correlation", ""]
    lines.append(
        f"_{result.n_recordings} recording(s), {result.n_word_observations} "
        f"vocabulary observation(s)._"
    )
    lines.append("")
    if not result.metric_correlations:
        for n in result.notes:
            lines.append(f"> {n}")
        return "\n".join(lines)

    lines.append("| Biomarker | ρ | n | Matches expectation | Conclusive |")
    lines.append("|---|---|---|---|---|")
    for mc in result.metric_correlations:
        rho = "—" if mc.spearman_rho is None else f"{mc.spearman_rho:+.2f}"
        match = ("n/a" if mc.matches_expected is None
                 else ("✅ yes" if mc.matches_expected else "❌ no"))
        conc = "yes" if mc.statistically_conclusive else "no"
        label = _LEGACY_SWI.get(mc.metric, mc.metric) + (" *" if mc.maturation_confounded else "")
        lines.append(f"| {label} | {rho} | {mc.n_pairs} | {match} | {conc} |")
    lines.append("")
    for mc in result.metric_correlations:
        lines.append(f"- **{mc.metric}** — {mc.interpretation}")
    lines.append("")
    if any(mc.maturation_confounded for mc in result.metric_correlations):
        lines.append("> \\* also tracks normal maturation — a matching correlation is expected even without a true language link.")
    lines.append("---")
    for n in result.notes:
        lines.append(f"> {n}")
    return "\n".join(lines)
