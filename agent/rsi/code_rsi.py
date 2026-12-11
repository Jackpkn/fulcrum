"""Executable Composite-Skill Recursive Self-Improvement (Robota-RSI Sec. 2.3 & Eq. 1).

Extends `agent/rsi/loop.py` from text-only prompt evolution to verified executable Python skill
compositions (`k(x) = <(g_1, v_1, rho_1), ..., (g_n, v_n, rho_n)>`):
  1. **AST Sandboxed Skill Validator (`validate_skill_code_ast`)**: statically rejects imports,
     dunder escapes, file/network/OS access, unbounded `while` loops, and any call that bypasses
     the safety-checked `adapter.execute_skill` / `adapter.observe_world` interface.
  2. **CompositeSkillRegistry**: compiles & registers native callable composite tools exposed to
     any frozen VLM alongside core skills.
  3. **CodeRsiEvolutionLoop**: retains a proposed skill revision strictly when microbenchmark +
     rollout success is maintained or improved while lowering execution cost (Eq. 1).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable

from agent.platforms.base import PlatformAdapter
from agent.rsi.loop import HarnessCandidate, should_retain_candidate

ALLOWED_ADAPTER_METHODS = frozenset({"observe_world", "execute_skill", "check_success", "query_pixels_3d"})
ALLOWED_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": range,
    "round": round,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
}


def validate_skill_code_ast(source: str, expected_fn_name: str | None = None) -> tuple[bool, str]:
    """Verify composite skill Python source is pure bounded orchestration over `adapter`."""
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as exc:
        return False, f"syntax_error: {exc}"

    fn_defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if len(fn_defs) != 1 or len(tree.body) != 1:
        return False, "source must contain exactly one top-level `def <skill_name>(adapter, args):`"

    fn = fn_defs[0]
    if expected_fn_name and fn.name != expected_fn_name:
        return False, f"expected function name {expected_fn_name!r}, got {fn.name!r}"
    arg_names = [a.arg for a in fn.args.args]
    if arg_names != ["adapter", "args"]:
        return False, f"signature must be `(adapter, args)`, got {arg_names}"

    called_execute = False
    for node in ast.walk(fn):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef, ast.AsyncFunctionDef)):
            return False, f"forbidden construct: {type(node).__name__}"
        if isinstance(node, ast.While):
            return False, "unbounded `while` loop forbidden; use bounded `for _ in range(R):` retries"
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            return False, f"dunder identifier forbidden: {node.id}"
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                return False, f"private/dunder attribute access forbidden: .{node.attr}"
            if isinstance(node.value, ast.Name) and node.value.id == "adapter":
                if node.attr not in ALLOWED_ADAPTER_METHODS:
                    return False, f"adapter.{node.attr} is not in allowed interface {sorted(ALLOWED_ADAPTER_METHODS)}"
                if node.attr == "execute_skill":
                    called_execute = True

    if not called_execute:
        return False, "composite skill must invoke `adapter.execute_skill(...)` at least once"
    return True, "ok"


@dataclass
class CompiledCompositeSkill:
    name: str
    description: str
    source: str
    schema: dict[str, Any]
    fn: Callable[[PlatformAdapter, dict[str, Any]], dict[str, Any]]


class CompositeSkillRegistry:
    """Holds AST-verified executable composite skills callable via MCP or `PlatformAdapter`."""

    def __init__(self) -> None:
        self._skills: dict[str, CompiledCompositeSkill] = {}

    @property
    def skills(self) -> dict[str, CompiledCompositeSkill]:
        return dict(self._skills)

    def register(
        self,
        name: str,
        source: str,
        *,
        description: str = "",
        schema: dict[str, Any] | None = None,
    ) -> CompiledCompositeSkill:
        ok, reason = validate_skill_code_ast(source, expected_fn_name=name)
        if not ok:
            raise ValueError(f"Rejected unsafe composite skill {name!r}: {reason}")
        ns: dict[str, Any] = {"__builtins__": dict(ALLOWED_BUILTINS)}
        exec(compile(source, filename=f"<composite_skill:{name}>", mode="exec"), ns, ns)  # noqa: S102
        fn = ns[name]
        skill = CompiledCompositeSkill(
            name=name,
            description=description or f"Verified composite skill `{name}`",
            source=source,
            schema=schema or {"type": "object", "properties": {}},
            fn=fn,
        )
        self._skills[name] = skill
        return skill

    def invoke(self, name: str, adapter: PlatformAdapter, args: dict[str, Any]) -> dict[str, Any]:
        if name not in self._skills:
            raise KeyError(f"Unknown composite skill {name!r}")
        res = self._skills[name].fn(adapter, dict(args))
        if not isinstance(res, dict):
            raise TypeError(f"Composite skill {name!r} must return a dict, got {type(res).__name__}")
        return res

    def save(self, path: str | Path) -> None:
        payload = [
            {"name": s.name, "description": s.description, "source": s.source, "schema": s.schema}
            for s in self._skills.values()
        ]
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


class CodeRsiEvolutionLoop:
    """Evolves an executable composite skill `source` using trace feedback under Eq. (1)."""

    def __init__(
        self,
        skill_name: str,
        initial_source: str,
        evaluator: Callable[[CompositeSkillRegistry], tuple[float, float, float, dict[str, Any]]],
        reviser: Callable[[str, dict[str, Any]], str],
    ) -> None:
        self.skill_name = skill_name
        self.registry = CompositeSkillRegistry()
        self.registry.register(skill_name, initial_source)
        self._evaluator = evaluator
        self._reviser = reviser
        sr0, cost0, wall0, diag0 = evaluator(self.registry)
        self.best = HarnessCandidate(0, initial_source, sr0, cost0, wall0, diag0)
        self.history: list[dict[str, Any]] = [
            {"version": 0, "retained": True, "reason": "initial", "success_rate": sr0, "mean_cost_score": cost0}
        ]

    def step(self) -> tuple[bool, str, HarnessCandidate]:
        next_ver = len(self.history)
        candidate_src = self._reviser(self.best.strategy_prompt, self.best.diagnostics)
        ok, reason = validate_skill_code_ast(candidate_src, expected_fn_name=self.skill_name)
        if not ok:
            self.history.append({"version": next_ver, "retained": False, "reason": f"rejected:{reason}"})
            return False, reason, self.best

        trial_reg = CompositeSkillRegistry()
        trial_reg.register(self.skill_name, candidate_src)
        sr, cost, wall_ms, diag = self._evaluator(trial_reg)
        cand = HarnessCandidate(next_ver, candidate_src, sr, cost, wall_ms, diag)
        if should_retain_candidate(self.best, cand):
            self.best = cand
            self.registry.register(self.skill_name, candidate_src)
            self.history.append({"version": next_ver, "retained": True, "reason": "retained_improved", "success_rate": sr, "mean_cost_score": cost})
            return True, "retained_improved", self.best

        self.history.append(
            {"version": next_ver, "retained": False, "reason": "rejected_no_gain", "success_rate": sr, "mean_cost_score": cost, "diagnostics": diag}
        )
        return False, "rejected_no_gain", self.best
