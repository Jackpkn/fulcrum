"""Executable Composite-Skill Recursive Self-Improvement (Robota-RSI Sec. 2.3 & Eq. 1).

Extends `agent/rsi/loop.py` from text-only prompt evolution to verified executable Python skill
compositions (`k(x) = <(g_1, v_1, rho_1), ..., (g_n, v_n, rho_n)>`):
  1. **AST Skill Validator (`validate_skill_code_ast`)**: statically rejects imports, dunder
     escapes, file/network/OS access, unbounded `while` loops, and any call that bypasses the
     safety-checked `adapter.execute_skill` / `adapter.observe_world` interface.
  2. **CompositeSkillRegistry**: compiles & registers verified composite tools exposed to any
     frozen VLM alongside core skills with zero subprocess overhead.
  3. **CodeRsiEvolutionLoop**: retains a proposed skill revision only under the statistical
     acceptance rule of `agent.rsi.acceptance` (held-out Wilson LCB, regression suite, cost).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable

from agent.platforms.base import PlatformAdapter
from agent.rsi.acceptance import CandidateEvaluation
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


def validate_skill_code_ast(
    source: str,
    expected_fn_name: str | None = None,
    allowed_subskills: set[str] | frozenset[str] | None = None,
) -> tuple[bool, str]:
    """Verify composite skill Python source is pure bounded orchestration over `adapter` and verified sub-skills."""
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

    subskills = frozenset(allowed_subskills or ())
    called_action = False
    for node in ast.walk(fn):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef, ast.AsyncFunctionDef)):
            return False, f"forbidden construct: {type(node).__name__}"
        if isinstance(node, ast.While):
            return False, "unbounded `while` loop forbidden; use bounded `for _ in range(R):` retries"
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            return False, f"dunder identifier forbidden: {node.id}"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in subskills:
            called_action = True
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                return False, f"private/dunder attribute access forbidden: .{node.attr}"
            if isinstance(node.value, ast.Name) and node.value.id == "adapter":
                if node.attr not in ALLOWED_ADAPTER_METHODS:
                    return False, f"adapter.{node.attr} is not in allowed interface {sorted(ALLOWED_ADAPTER_METHODS)}"
                if node.attr == "execute_skill":
                    called_action = True

    if not called_action:
        return False, "composite skill must invoke `adapter.execute_skill(...)` or a verified sub-skill"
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

    def clone(self) -> CompositeSkillRegistry:
        copy_reg = CompositeSkillRegistry()
        copy_reg._skills = dict(self._skills)
        return copy_reg

    def register(
        self,
        name: str,
        source: str,
        *,
        description: str = "",
        schema: dict[str, Any] | None = None,
    ) -> CompiledCompositeSkill:
        existing_subskills = set(self._skills.keys()) - {name}
        ok, reason = validate_skill_code_ast(
            source, expected_fn_name=name, allowed_subskills=existing_subskills
        )
        if not ok:
            raise ValueError(f"Rejected unsafe composite skill {name!r}: {reason}")
        ns: dict[str, Any] = {"__builtins__": dict(ALLOWED_BUILTINS)}
        for sub_name in existing_subskills:
            ns[sub_name] = self._skills[sub_name].fn
        code = compile(source, filename=f"<composite_skill:{name}>", mode="exec")
        exec(code, ns, ns)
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
            raise TypeError(f"Composite skill {name!r} must return dict, got {type(res).__name__}")
        return res

    def save(self, path: str | Path) -> None:
        payload = [
            {"name": s.name, "description": s.description, "source": s.source, "schema": s.schema}
            for s in self._skills.values()
        ]
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


class CodeRsiEvolutionLoop:
    """Evolves an executable composite skill `source` using trace feedback and statistical retention."""

    def __init__(
        self,
        skill_name: str,
        initial_source: str,
        evaluator: Callable[[CompositeSkillRegistry], CandidateEvaluation],
        reviser: Callable[[str, dict[str, Any]], str],
        *,
        confidence: float = 0.95,
    ) -> None:
        self.skill_name = skill_name
        self._confidence = float(confidence)
        self.registry = CompositeSkillRegistry()
        self.registry.register(skill_name, initial_source)
        self._evaluator = evaluator
        self._reviser = reviser
        self.best = HarnessCandidate(0, initial_source, evaluator(self.registry))
        self.history: list[dict[str, Any]] = [
            {"version": 0, "retained": True, "reason": "initial", **self.best.history_fields()}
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
        cand = HarnessCandidate(next_ver, candidate_src, self._evaluator(trial_reg))
        decision = should_retain_candidate(self.best, cand, confidence=self._confidence)
        entry: dict[str, Any] = {
            "version": next_ver,
            "retained": decision.retained,
            "reason": decision.reason,
            **cand.history_fields(),
            "decision": decision.to_dict(),
        }
        if decision.retained:
            self.best = cand
            self.registry.register(self.skill_name, candidate_src)
        else:
            entry["diagnostics"] = cand.diagnostics
        self.history.append(entry)
        return decision.retained, decision.reason, self.best
