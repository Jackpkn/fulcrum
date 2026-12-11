"""Wilson score intervals and the statistical RSI retention rule."""

from __future__ import annotations

import pytest

from agent.binomial_stats import BinomialTally, two_sided_z, wilson_interval
from agent.rsi.acceptance import CandidateEvaluation, decide_retention, find_regressions


@pytest.mark.parametrize(
    ("successes", "trials", "expected"),
    [
        (8, 10, (0.4902, 0.9433)),
        (5, 10, (0.2366, 0.7634)),
        (0, 10, (0.0, 0.2775)),
        (10, 10, (0.7225, 1.0)),
        (1, 1, (0.2065, 1.0)),
    ],
)
def test_wilson_95_matches_reference_values(successes: int, trials: int, expected: tuple[float, float]) -> None:
    lo, hi = wilson_interval(successes, trials, 0.95)
    assert lo == pytest.approx(expected[0], abs=1e-4)
    assert hi == pytest.approx(expected[1], abs=1e-4)


def test_wilson_confidence_is_explicit_and_validated() -> None:
    assert two_sided_z(0.95) == pytest.approx(1.959964, abs=1e-6)
    lo90, hi90 = wilson_interval(8, 10, 0.90)
    lo95, hi95 = wilson_interval(8, 10, 0.95)
    assert lo95 < lo90 < 0.8 < hi90 < hi95
    for bad_conf in (0.0, 1.0, -0.5, float("nan")):
        with pytest.raises(ValueError):
            wilson_interval(8, 10, bad_conf)
    with pytest.raises(ValueError):
        wilson_interval(0, 0, 0.95)
    with pytest.raises(ValueError):
        BinomialTally(11, 10)
    with pytest.raises(TypeError):
        BinomialTally(True, 10)  # type: ignore[arg-type]


def _ev(succ: int, n: int, cost: float, regression: dict[str, bool]) -> CandidateEvaluation:
    return CandidateEvaluation(BinomialTally(succ, n), regression, cost, 100.0, {})


def test_retention_requires_wilson_lcb_at_least_incumbent_point_estimate() -> None:
    suite = {"a": True, "b": True}
    incumbent = _ev(18, 30, 1.0, suite)  # p_hat = 0.60, inc_low ~= 0.423
    # 22/30 = 0.733 at equal/higher cost has 95% LCB (~0.556) < 0.60 -> not enough evidence to win on SR alone.
    weak = decide_retention(incumbent, _ev(22, 30, 1.0, suite), confidence=0.95)
    assert not weak and weak.reason == "rejected_insufficient_evidence"
    assert weak.candidate_wilson_low == pytest.approx(wilson_interval(22, 30, 0.95)[0])
    # Tiny-N 2/2 (100% raw SR, LCB ~= 0.342 < inc_low ~= 0.423) is rejected even at lower cost.
    noisy_small = decide_retention(incumbent, _ev(2, 2, 0.2, suite), confidence=0.95)
    assert not noisy_small and noisy_small.reason == "rejected_insufficient_evidence"
    # 27/30 has LCB ~0.744 >= 0.60 -> retained as a significant gain even at higher cost.
    strong = decide_retention(incumbent, _ev(27, 30, 2.0, suite), confidence=0.95)
    assert strong and strong.reason == "retained_improved"
    # A looser confidence level admits the weaker pure-SR candidate: confidence is an explicit knob.
    loose = decide_retention(incumbent, _ev(22, 30, 1.0, suite), confidence=0.50)
    assert loose.retained


def test_retention_blocks_regressions_and_allows_non_inferior_cost_reduction() -> None:
    incumbent = _ev(10, 100, 1.0, {"a": True, "b": False})
    regressed = decide_retention(incumbent, _ev(95, 100, 0.1, {"a": False, "b": True}), confidence=0.95)
    assert not regressed and regressed.reason == "rejected_regression" and regressed.regressions == ("a",)

    # Fixing a case the incumbent failed is not a regression.
    fixed = decide_retention(incumbent, _ev(95, 100, 0.1, {"a": True, "b": True}), confidence=0.95)
    assert fixed.retained and fixed.regressions == ()

    # Non-inferior accuracy (including a 100% incumbent on equal N) retains strictly lower cost.
    perfect_inc = _ev(20, 20, 1.0, {"a": True})
    assert decide_retention(perfect_inc, _ev(20, 20, 0.6, {"a": True}), confidence=0.95).reason == "retained_cost_tiebreak"
    assert decide_retention(perfect_inc, _ev(20, 20, 1.0, {"a": True}), confidence=0.95).reason == "rejected_no_cost_gain"
    # Smaller N at 100% (lower Wilson LCB) cannot replace a well-tested 100% incumbent even at lower cost.
    assert decide_retention(perfect_inc, _ev(5, 5, 0.2, {"a": True}), confidence=0.95).reason == "rejected_insufficient_evidence"

    with pytest.raises(ValueError, match="different regression suites"):
        find_regressions({"a": True}, {"b": True})
    with pytest.raises(ValueError):
        CandidateEvaluation(BinomialTally(1, 2), {}, 1.0, 1.0, {})
