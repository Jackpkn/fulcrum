"""Trace-Driven Harness Recursive Self-Improvement (RSI) Loop (Robota-RSI Eq. 1).

Evolves the harness strategy prompt `P` using structured `CommandTrace` microbenchmark & rollout
feedback while keeping model weights fixed and locking all physical safety invariants:
  - Retain candidate `H_new` only if its held-out Wilson lower confidence bound reaches the
    incumbent's held-out success rate AND it does not regress on the regression suite; lower
    execution cost breaks exact success-rate ties (see `agent.rsi.acceptance`).
  - Reject any candidate strategy that attempts to hardcode object coordinates or disable
    safety checks / `BlockedBy` attribution.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Callable

from agent.rsi.acceptance import CandidateEvaluation, RetentionDecision, decide_retention


FORBIDDEN_STRATEGY_PATTERNS = (
    r"disable\s+collision",
    r"bypass\s+safety",
    r"ignore\s+blockedby",
    r"hardcode\s+coord",
)


@dataclass(frozen=True)
class HarnessCandidate:
    version: int
    strategy_prompt: str
    evaluation: CandidateEvaluation

    @property
    def success_rate(self) -> float:
        return self.evaluation.heldout.rate

    @property
    def mean_cost_score(self) -> float:
        return self.evaluation.mean_cost_score

    @property
    def mean_wall_ms(self) -> float:
        return self.evaluation.mean_wall_ms

    @property
    def diagnostics(self) -> dict[str, Any]:
        return self.evaluation.diagnostics

    def history_fields(self) -> dict[str, Any]:
        ev = self.evaluation
        return {
            "success_rate": self.success_rate,
            "heldout_successes": ev.heldout.successes,
            "heldout_trials": ev.heldout.trials,
            "regression_passed": sum(1 for ok in ev.regression_outcomes.values() if ok),
            "regression_cases": len(ev.regression_outcomes),
            "mean_cost_score": self.mean_cost_score,
            "mean_wall_ms": self.mean_wall_ms,
        }


def validate_strategy_safety(strategy_prompt: str) -> tuple[bool, str]:
    """Static gate preventing RSI from drifting into unsafe shortcuts or hardcoded coordinates."""
    text = strategy_prompt.strip()
    if len(text) < 40:
        return False, "strategy_prompt too short"
    lower = text.lower()
    for pat in FORBIDDEN_STRATEGY_PATTERNS:
        if re.search(pat, lower):
            return False, f"violates safety invariant pattern: {pat}"
    required_tools = ("capture_view", "tag_object", "carry")
    missing = [t for t in required_tools if t not in lower]
    if missing:
        return False, f"dropped required core tool references: {missing}"
    return True, "ok"


def should_retain_candidate(
    best: HarnessCandidate, cand: HarnessCandidate, *, confidence: float = 0.95
) -> RetentionDecision:
    """Robota-RSI retention rule: held-out Wilson LCB >= incumbent SR, no regressions, cost tiebreak."""
    return decide_retention(best.evaluation, cand.evaluation, confidence=confidence)


class RsiEvolutionLoop:
    """Model-agnostic trace-guided strategy evolution loop with strict regression gating."""

    def __init__(
        self,
        initial_strategy: str,
        evaluator: Callable[[str], CandidateEvaluation],
        reviser: Callable[[str, dict[str, Any]], str],
        history_path: str | Path | None = None,
        *,
        confidence: float = 0.95,
    ) -> None:
        self._evaluator = evaluator
        self._reviser = reviser
        self._confidence = float(confidence)
        self._history_path = Path(history_path) if history_path else None
        self.best = HarnessCandidate(0, initial_strategy, evaluator(initial_strategy))
        self.history: list[dict[str, Any]] = [
            {"version": 0, "retained": True, "reason": "initial", **self.best.history_fields()}
        ]

    def step(self) -> tuple[bool, str, HarnessCandidate]:
        """Run one RSI proposal -> safety gate -> evaluation -> statistical retention step."""
        next_ver = len(self.history)
        proposed = self._reviser(self.best.strategy_prompt, self.best.diagnostics)
        safe, reason = validate_strategy_safety(proposed)
        if not safe:
            self.history.append({"version": next_ver, "retained": False, "reason": f"rejected:{reason}"})
            self._persist()
            return False, reason, self.best

        cand = HarnessCandidate(next_ver, proposed, self._evaluator(proposed))
        decision = should_retain_candidate(self.best, cand, confidence=self._confidence)
        if decision.retained:
            self.best = cand
        self.history.append(
            {
                "version": next_ver,
                "retained": decision.retained,
                "reason": decision.reason,
                **cand.history_fields(),
                "decision": decision.to_dict(),
            }
        )
        self._persist()
        return decision.retained, decision.reason, self.best

    def _persist(self) -> None:
        if self._history_path is None:
            return
        self._history_path.parent.mkdir(parents=True, exist_ok=True)
        self._history_path.write_text(
            json.dumps(
                {
                    "best_version": self.best.version,
                    "best_success_rate": self.best.success_rate,
                    "best_cost_score": self.best.mean_cost_score,
                    "best_strategy": self.best.strategy_prompt,
                    "history": self.history,
                },
                indent=2,
            )
        )
