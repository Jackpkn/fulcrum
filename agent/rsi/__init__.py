"""Trace-driven Recursive Self-Improvement (RSI) microbenchmarks and strategy evolution loop."""

from agent.rsi.acceptance import CandidateEvaluation, RetentionDecision, decide_retention
from agent.rsi.loop import HarnessCandidate, RsiEvolutionLoop, should_retain_candidate
from agent.rsi.microbench import MicrobenchReport, MicrobenchTrial, run_skill_microbench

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
