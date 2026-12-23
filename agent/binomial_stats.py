"""Binomial success-rate statistics shared by RSI acceptance and benchmark reporting.

All functions are pure and fail fast on invalid inputs (no implicit confidence levels, no
silent handling of empty samples).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import NormalDist


def _validate_confidence(confidence: float) -> float:
    conf = float(confidence)
    if not math.isfinite(conf) or not 0.0 < conf < 1.0:
        raise ValueError(f"confidence must lie strictly inside (0, 1), got {confidence!r}")
    return conf


def _validate_counts(successes: int, trials: int) -> tuple[int, int]:
    if isinstance(successes, bool) or isinstance(trials, bool):
        raise TypeError("successes and trials must be integers, not booleans")
    s, n = int(successes), int(trials)
    if s != successes or n != trials:
        raise TypeError(f"successes and trials must be integral, got {successes!r}/{trials!r}")
    if n <= 0:
        raise ValueError(f"trials must be positive to estimate a success rate, got {n}")
    if not 0 <= s <= n:
        raise ValueError(f"successes must lie in [0, trials={n}], got {s}")
    return s, n


def two_sided_z(confidence: float) -> float:
    """Standard-normal quantile `z` such that `P(|Z| <= z) == confidence`."""
    conf = _validate_confidence(confidence)
    return NormalDist().inv_cdf(0.5 + conf / 2.0)


def wilson_interval(successes: int, trials: int, confidence: float) -> tuple[float, float]:
    """Two-sided Wilson score interval for a binomial proportion."""
    s, n = _validate_counts(successes, trials)
    z = two_sided_z(confidence)
    p_hat = s / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p_hat * (1.0 - p_hat) / n + z2 / (4.0 * n * n))
    return max(0.0, center - half), min(1.0, center + half)


@dataclass(frozen=True)
class BinomialTally:
    """Observed success count over a fixed number of independent trials."""

    successes: int
    trials: int

    def __post_init__(self) -> None:
        _validate_counts(self.successes, self.trials)

    @property
    def rate(self) -> float:
        return self.successes / self.trials

    def wilson(self, confidence: float) -> tuple[float, float]:
        return wilson_interval(self.successes, self.trials, confidence)

    def to_dict(self, confidence: float) -> dict[str, float | int]:
        lo, hi = self.wilson(confidence)
        return {
            "successes": self.successes,
            "trials": self.trials,
            "success_rate": self.rate,
            "wilson_low": lo,
            "wilson_high": hi,
            "confidence": float(confidence),
        }
