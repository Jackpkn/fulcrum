"""Monotonic, in-process MCP timings. Never exposed to the planner."""

from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter_ns

_active = ContextVar("active_control_call", default=None)


class ControlTrace:
    def __init__(self, clock=perf_counter_ns):
        self.clock = clock
        self.calls = []
        self.capture = None

    @contextmanager
    def tool(self, name, skill=None):
        start = self.clock()
        if name == "libero_load":
            self.calls.clear()
            self.capture = None
        row = dict(tool=name, skill=skill, rust_skill_ns=0, rust_steps=0)
        token = _active.set((self, row, start))
        try:
            yield
            if name == "libero_capture_view":
                self.capture = start
        except Exception:
            row["error"] = True
            raise
        finally:
            _active.reset(token)
            row["tool_ns"] = self.clock() - start
            self.calls.append(row)


def command_sent():
    context = _active.get()
    if context is None:
        return
    trace, row, start = context
    if row["tool"] != "libero_act" or "first_command_ns" in row:
        return
    now = trace.clock()
    row["first_command_ns"] = now - start
    if trace.capture is not None:
        row["latest_capture_to_command_ns"] = now - trace.capture
        trace.capture = None


def skill_next(fn, *args):
    context = _active.get()
    if context is None:
        return fn(*args)
    trace, row, _ = context
    start = trace.clock()
    try:
        return fn(*args)
    finally:
        row["rust_skill_ns"] += trace.clock() - start
        row["rust_steps"] += 1
