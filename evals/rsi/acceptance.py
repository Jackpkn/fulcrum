"""Statistically grounded retention rule for RSI candidates (replaces raw "SR maintained/improved").

A candidate replaces the incumbent only if it causes zero regressions on the regression suite AND:
  (a) Strict accuracy gain: its held-out Wilson lower confidence bound (explicit confidence level)
      is at least the incumbent's held-out point estimate (`cand_low >= inc_rate`) and its observed
      rate is strictly higher (`cand_rate > inc_rate`); OR
  (b) Non-inferior accuracy with strict cost reduction: `cand_rate >= inc_rate`, its Wilson lower
      bound is at least the incumbent's Wilson lower bound (`cand_low >= inc_low`, blocking noisy
      small-N luck), and `cand.mean_cost_score < inc.mean_cost_score`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping

from evals.common.binomial_stats import BinomialTally


@dataclass(frozen=True)
class CandidateEvaluation:
    """Evidence produced by an RSI evaluator for one harness / skill candidate."""

    heldout: BinomialTally
    regression_outcomes: Mapping[str, bool]
    mean_cost_score: float
    mean_wall_ms: float
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.heldout, BinomialTally):
            raise TypeError(f"heldout must be a BinomialTally, got {type(self.heldout).__name__}")
        if not self.regression_outcomes:
            raise ValueError("regression_outcomes must contain at least one regression-suite case")
        bad = {k: v for k, v in self.regression_outcomes.items() if not isinstance(k, str) or not isinstance(v, bool)}
        if bad:
            raise TypeError(f"regression_outcomes must map case-id str -> bool, got invalid entries {bad}")
        for name in ("mean_cost_score", "mean_wall_ms"):
            if not math.isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} must be finite, got {getattr(self, name)!r}")


@dataclass(frozen=True)
class RetentionDecision:
    retained: bool
    reason: str
    confidence: float
    candidate_success_rate: float
    candidate_wilson_low: float
    incumbent_success_rate: float
    regressions: tuple[str, ...]

    def __bool__(self) -> bool:
        return self.retained

    def to_dict(self) -> dict[str, Any]:
        return {
            "retained": self.retained,
            "reason": self.reason,
            "confidence": self.confidence,
            "candidate_success_rate": self.candidate_success_rate,
            "candidate_wilson_low": self.candidate_wilson_low,
            "incumbent_success_rate": self.incumbent_success_rate,
            "regressions": list(self.regressions),
        }


def find_regressions(incumbent: Mapping[str, bool], candidate: Mapping[str, bool]) -> tuple[str, ...]:
    """Regression-suite cases passed by the incumbent but failed by the candidate."""
    if set(incumbent) != set(candidate):
        missing = sorted(set(incumbent) ^ set(candidate))
        raise ValueError(f"incumbent and candidate were evaluated on different regression suites: {missing}")
    return tuple(sorted(case for case, passed in incumbent.items() if passed and not candidate[case]))


def decide_retention(
    incumbent: CandidateEvaluation,
    candidate: CandidateEvaluation,
    *,
    confidence: float,
) -> RetentionDecision:
    """Apply regression guard, statistical accuracy gain, and non-inferior cost-reduction rules."""
    regressions = find_regressions(incumbent.regression_outcomes, candidate.regression_outcomes)
    cand_low, _ = candidate.heldout.wilson(confidence)
    inc_low, _ = incumbent.heldout.wilson(confidence)
    inc_rate = incumbent.heldout.rate
    cand_rate = candidate.heldout.rate

    def _decision(retained: bool, reason: str) -> RetentionDecision:
        return RetentionDecision(
            retained=retained,
            reason=reason,
            confidence=float(confidence),
            candidate_success_rate=cand_rate,
            candidate_wilson_low=cand_low,
            incumbent_success_rate=inc_rate,
            regressions=regressions,
        )

    if regressions:
        return _decision(False, "rejected_regression")
    if cand_rate > inc_rate and cand_low >= inc_rate:
        return _decision(True, "retained_improved")
    if cand_rate >= inc_rate and cand_low >= inc_low:
        if candidate.mean_cost_score < incumbent.mean_cost_score:
            return _decision(True, "retained_cost_tiebreak")
        if cand_rate == inc_rate:
            return _decision(False, "rejected_no_cost_gain")
    return _decision(False, "rejected_insufficient_evidence")
