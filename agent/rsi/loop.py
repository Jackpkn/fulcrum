"""Trace-Driven Harness Recursive Self-Improvement (RSI) Loop (Robota-RSI Eq. 1).

Evolves the harness strategy prompt `P` using structured `CommandTrace` microbenchmark & rollout
feedback while keeping model weights fixed and locking all physical safety invariants:
  - Retain candidate `H_new` strictly if:
      `SR(H_new) > SR(H_best)` OR (`SR(H_new) == SR(H_best)` AND `cost(H_new) < cost(H_best)`).
  - Reject any candidate strategy that attempts to hardcode object coordinates or disable
    safety checks / `BlockedBy` attribution.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Callable


FORBIDDEN_STRATEGY_PATTERNS = (
    r"disable\s+collision",
    r"bypass\s+safety",
    r"ignore\s+blockedby",
    r"hardcode\s+coord",
)


@dataclass
class HarnessCandidate:
    version: int
    strategy_prompt: str
    success_rate: float
    mean_cost_score: float
    mean_wall_ms: float
    diagnostics: dict[str, Any]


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


def should_retain_candidate(best: HarnessCandidate, cand: HarnessCandidate) -> bool:
    """Robota-RSI Eq. (1) selection rule: maintain/improve SR while minimizing execution cost."""
    if cand.success_rate > best.success_rate + 1e-6:
        return True
    if abs(cand.success_rate - best.success_rate) <= 1e-6 and cand.mean_cost_score < best.mean_cost_score * 0.98:
        return True
    return False


class RsiEvolutionLoop:
    """Model-agnostic trace-guided strategy evolution loop with strict regression gating."""

    def __init__(
        self,
        initial_strategy: str,
        evaluator: Callable[[str], tuple[float, float, float, dict[str, Any]]],
        reviser: Callable[[str, dict[str, Any]], str],
        history_path: str | Path | None = None,
    ) -> None:
        self._evaluator = evaluator
        self._reviser = reviser
        self._history_path = Path(history_path) if history_path else None
        sr0, cost0, wall0, diag0 = evaluator(initial_strategy)
        self.best = HarnessCandidate(
            version=0,
            strategy_prompt=initial_strategy,
            success_rate=sr0,
            mean_cost_score=cost0,
            mean_wall_ms=wall0,
            diagnostics=diag0,
        )
        self.history: list[dict[str, Any]] = [
            {
                "version": 0,
                "retained": True,
                "reason": "initial",
                "success_rate": sr0,
                "mean_cost_score": cost0,
                "mean_wall_ms": wall0,
            }
        ]

    def step(self) -> tuple[bool, str, HarnessCandidate]:
        """Run one RSI proposal -> safety gate -> evaluation -> Eq. (1) retention step."""
        next_ver = len(self.history)
        proposed = self._reviser(self.best.strategy_prompt, self.best.diagnostics)
        safe, reason = validate_strategy_safety(proposed)
        if not safe:
            self.history.append({"version": next_ver, "retained": False, "reason": f"rejected:{reason}"})
            self._persist()
            return False, reason, self.best

        sr, cost, wall_ms, diag = self._evaluator(proposed)
        cand = HarnessCandidate(
            version=next_ver,
            strategy_prompt=proposed,
            success_rate=sr,
            mean_cost_score=cost,
            mean_wall_ms=wall_ms,
            diagnostics=diag,
        )
        retained = should_retain_candidate(self.best, cand)
        outcome_reason = "retained_improved" if retained else "rejected_no_gain"
        if retained:
            self.best = cand
        self.history.append(
            {
                "version": next_ver,
                "retained": retained,
                "reason": outcome_reason,
                "success_rate": sr,
                "mean_cost_score": cost,
                "mean_wall_ms": wall_ms,
            }
        )
        self._persist()
        return retained, outcome_reason, self.best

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
