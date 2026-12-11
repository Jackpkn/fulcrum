"""Parent-side RPC gateway between a sandboxed composite skill and the real platform adapter.

The sandboxed child only ever sends `(method, params)` requests. This gateway is the single place
that decides whether such a request may touch the real adapter:
  - the method must be one of `ADAPTER_RPC_PARAM_TYPES` or the `subskill` pseudo-method,
  - params must be a dict with exactly the declared keys and declared JSON types,
  - sub-skill names must belong to the verified sub-skills visible to the calling skill.
Anything else is a protocol violation and aborts the sandboxed run. Adapter return values are
converted to plain JSON types (numpy arrays/scalars included) before being sent back.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Mapping

from agent.platforms.base import PlatformAdapter
from agent.rsi.sandbox_child import RPC_SUBSKILL

logger = logging.getLogger(__name__)

# Adapter methods reachable from composite skills, with their keyword parameters and JSON types.
ADAPTER_RPC_PARAM_TYPES: Mapping[str, Mapping[str, type]] = {
    "observe_world": {},
    "execute_skill": {"name": str, "args": dict},
    "check_success": {},
    "query_pixels_3d": {"points_uv": list},
}
SUBSKILL_PARAM_TYPES: Mapping[str, type] = {"name": str, "args": dict}


class RpcRejected(Exception):
    """The child sent a request outside the allowed interface (protocol violation)."""


class RpcCallFailed(Exception):
    """A validated call failed on the parent side; reported back to the child as an error."""


def to_jsonable(value: Any, path: str = "$") -> Any:
    """Convert adapter output to strict JSON types, raising `TypeError` on anything else."""
    if value is None or isinstance(value, (bool, str, int, float)):
        return value
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path}: non-string mapping key {key!r} ({type(key).__name__})")
            out[key] = to_jsonable(item, f"{path}.{key}")
        return out
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item, f"{path}[{idx}]") for idx, item in enumerate(value)]
    tolist = getattr(value, "tolist", None)
    if callable(tolist) and type(value).__module__ == "numpy":
        return to_jsonable(tolist(), path)
    raise TypeError(f"{path}: value of type {type(value).__name__} is not JSON-serializable")


def _validate_params(method: str, params: Any, spec: Mapping[str, type]) -> dict[str, Any]:
    if not isinstance(params, dict):
        raise RpcRejected(f"{method}: params must be a JSON object, got {type(params).__name__}")
    if set(params) != set(spec):
        raise RpcRejected(f"{method}: params {sorted(params)} do not match required {sorted(spec)}")
    for key, expected in spec.items():
        value = params[key]
        if not isinstance(value, expected) or (isinstance(value, bool) and expected is not bool):
            raise RpcRejected(f"{method}: param {key!r} must be {expected.__name__}, got {type(value).__name__}")
    try:
        to_jsonable(params)
    except TypeError as exc:
        raise RpcRejected(f"{method}: params are not JSON-serializable: {exc}") from exc
    return params


class AdapterRpcGateway:
    """Validates and dispatches sandbox RPC requests on the caller's thread."""

    def __init__(
        self,
        adapter: PlatformAdapter,
        *,
        subskill_names: frozenset[str],
        subskill_invoker: Callable[[str, dict[str, Any]], dict[str, Any]],
    ) -> None:
        self._adapter = adapter
        self._subskill_names = frozenset(subskill_names)
        self._subskill_invoker = subskill_invoker

    @property
    def adapter_methods(self) -> dict[str, list[str]]:
        return {name: list(spec) for name, spec in ADAPTER_RPC_PARAM_TYPES.items()}

    @property
    def subskill_names(self) -> frozenset[str]:
        return self._subskill_names

    def dispatch(self, method: Any, params: Any) -> Any:
        if not isinstance(method, str):
            raise RpcRejected(f"RPC method must be a string, got {type(method).__name__}")
        if method == RPC_SUBSKILL:
            checked = _validate_params(method, params, SUBSKILL_PARAM_TYPES)
            name = checked["name"]
            if name not in self._subskill_names:
                raise RpcRejected(f"sub-skill {name!r} is not a verified sub-skill of this skill")
            return self._subskill_invoker(name, checked["args"])
        spec = ADAPTER_RPC_PARAM_TYPES.get(method)
        if spec is None:
            raise RpcRejected(f"adapter method {method!r} is not in the allowed interface {sorted(ADAPTER_RPC_PARAM_TYPES)}")
        checked = _validate_params(method, params, spec)
        try:
            result = getattr(self._adapter, method)(**checked)
        except Exception as exc:
            logger.warning("sandbox RPC %s failed on the real adapter: %s", method, exc)
            raise RpcCallFailed(f"{method} raised {type(exc).__name__}: {exc}") from exc
        try:
            return to_jsonable(result)
        except TypeError as exc:
            raise RpcCallFailed(f"{method} returned a non-JSON result: {exc}") from exc
