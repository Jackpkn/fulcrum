"""Trace-driven Recursive Self-Improvement (RSI) microbenchmarks and strategy evolution loop."""

from evals.rsi.acceptance import CandidateEvaluation, RetentionDecision, decide_retention
from evals.rsi.loop import HarnessCandidate, RsiEvolutionLoop, should_retain_candidate
from evals.rsi.microbench import MicrobenchReport, MicrobenchTrial, run_skill_microbench

__all__ = [
    "CandidateEvaluation",
    "HarnessCandidate",
    "MicrobenchReport",
    "MicrobenchTrial",
    "RetentionDecision",
    "RsiEvolutionLoop",
    "decide_retention",
    "run_skill_microbench",
    "should_retain_candidate",
]
