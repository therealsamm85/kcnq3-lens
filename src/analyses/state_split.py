"""Wake vs sleep spike-rate split + activation factor.

Standard clinical EEG reports separate spike rates by state because the
clinical implications differ entirely:

- High wake spike rate → consider seizure liability, daytime cognitive impact
- High sleep spike rate with normal wake → sleep-activated pattern (CSWS)
- Activation factor = sleep_rate / wake_rate is a single number that
  clinicians use to decide whether sleep activation is present.

A factor of ~1 means no sleep activation. Factor ≥ 3 is significant sleep
activation. Factor ≥ 10 is dramatic sleep activation (typical of CSWS).

NOTE on activation_label cuts (none<1.5, mild<3, moderate<10, strong≥10):
these specific bin edges are this tool's reporting convention, NOT a
published clinical threshold. The CSWS criterion proper is N3 SWI ≥ 85%
(Tassinari 1971). The activation factor is descriptive context, not
diagnostic — treat the labels as a readability aid, not as a
literature-derived classification.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..measurement_v2 import (
    NREM_STAGES, EventRegister, aggregate_stage, build_event_register,
)
from ..readers.base import EEGRecording
from .sleep_stages import SleepStageResult


@dataclass
class StateSplitResult:
    channel: str
    wake_rate_per_min: float | None     # None = no valid time in this state
    nrem_rate_per_min: float | None     # None = no valid time in this state
    rem_rate_per_min: float | None     # None = no valid time in this state
    activation_factor: float | None  # nrem / wake; None when wake_rate < 0.1 (indeterminate)
    wake_minutes: float
    nrem_minutes: float
    rem_minutes: float
    n_wake_spikes: int
    n_nrem_spikes: int
    n_rem_spikes: int
    activation_label: str            # 'none' | 'mild' | 'moderate' | 'strong' | 'indeterminate'
    notes: list = None  # type: ignore[assignment]
    detector_version: str = ""

    def __post_init__(self):
        if self.notes is None:
            self.notes = []


def compute_state_split(
    rec: EEGRecording,
    sleep_stages: SleepStageResult,
    target_channel: str = "Pz",
    epoch_seconds: float = 30.0,
    register: EventRegister | None = None,
) -> StateSplitResult:
    """Compute spike rates per state (wake / NREM / REM) and activation factor.

    Counts come from the shared fixed-threshold register, so every spike rate in
    the report rests on the same detections and none falls as the burden rises.
    """
    if getattr(sleep_stages, "confidence", "") == "not_possible":
        # No usable central channel → no staging. Nothing can be split by state,
        # and that must not read as "no sleep activation".
        return StateSplitResult(
            channel=target_channel, wake_rate_per_min=None, nrem_rate_per_min=None,
            rem_rate_per_min=None, activation_factor=None, wake_minutes=0.0,
            nrem_minutes=0.0, rem_minutes=0.0, n_wake_spikes=0, n_nrem_spikes=0,
            n_rem_spikes=0, activation_label="indeterminate",
            notes=["staging_not_possible"])
    reg = (register or build_event_register(
        rec, target_channel, epoch_seconds=epoch_seconds)).require()
    target_channel = reg.channel
    bins = reg.staged(sleep_stages.epoch_labels)
    wake, nrem, rem = (aggregate_stage(bins, st)
                       for st in (("W",), NREM_STAGES, ("REM",)))
    wake_rate = wake["candidate_rate_per_min"]
    nrem_rate = nrem["candidate_rate_per_min"]
    rem_rate = rem["candidate_rate_per_min"]

    # Activation factor: nrem_rate / wake_rate.
    # When wake_rate < 0.1 /min, the denominator is essentially zero. Using
    # nrem_rate directly as a proxy (old behaviour) mixes units (rate vs ratio)
    # and can produce a spurious "strong" label. Instead, mark as indeterminate.
    state_notes: list[str] = []
    if wake_rate is None or nrem_rate is None:
        activation = None
        label = "indeterminate"
        state_notes.append("no_valid_wake_or_nrem_time")
    elif wake_rate < 0.1:
        activation = None
        label = "indeterminate"
        state_notes.append("wake_rate_too_low_to_compute_activation")
    else:
        activation = nrem_rate / wake_rate
        if activation < 1.5:
            label = "none"
        elif activation < 3.0:
            label = "mild"
        elif activation < 10.0:
            label = "moderate"
        else:
            label = "strong"

    return StateSplitResult(
        channel=target_channel,
        wake_rate_per_min=wake_rate,
        nrem_rate_per_min=nrem_rate,
        rem_rate_per_min=rem_rate,
        activation_factor=activation,
        wake_minutes=wake["valid_seconds"] / 60.0,
        nrem_minutes=nrem["valid_seconds"] / 60.0,
        rem_minutes=rem["valid_seconds"] / 60.0,
        n_wake_spikes=wake["candidate_count"],
        n_nrem_spikes=nrem["candidate_count"],
        n_rem_spikes=rem["candidate_count"],
        activation_label=label,
        notes=state_notes,
        detector_version=reg.detector_version,
    )


def _r1(v: float | None) -> float | None:
    return None if v is None else round(v, 1)


def summarize_state_split(result: StateSplitResult) -> dict:
    af = result.activation_factor
    return {
        "detector_version": result.detector_version,
        "channel": result.channel,
        "wake_rate_per_min": _r1(result.wake_rate_per_min),
        "nrem_rate_per_min": _r1(result.nrem_rate_per_min),
        "rem_rate_per_min": _r1(result.rem_rate_per_min),
        "activation_factor": round(af, 1) if af is not None else None,
        "activation_label": result.activation_label,
        "wake_minutes": round(result.wake_minutes, 1),
        "nrem_minutes": round(result.nrem_minutes, 1),
        "rem_minutes": round(result.rem_minutes, 1),
        "n_wake_spikes": result.n_wake_spikes,
        "n_nrem_spikes": result.n_nrem_spikes,
        "n_rem_spikes": result.n_rem_spikes,
        "notes": result.notes,
    }
