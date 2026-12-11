"""Per-process resident memory probes used by the sandbox memory watchdog.

Linux reads `/proc/<pid>/statm`; Darwin queries `proc_pid_rusage` from libproc (physical
footprint, which includes compressed pages). Unsupported platforms raise immediately so the
sandbox never runs without an enforced memory boundary.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
from pathlib import Path
import sys
from typing import Protocol


class ProcessMemoryProbe(Protocol):
    def resident_bytes(self, pid: int) -> int | None:
        """Current memory footprint of `pid` in bytes, or `None` once the process is gone."""


class _LinuxStatmProbe:
    def __init__(self) -> None:
        self._page_size = os.sysconf("SC_PAGE_SIZE")

    def resident_bytes(self, pid: int) -> int | None:
        try:
            fields = Path(f"/proc/{pid}/statm").read_text(encoding="ascii").split()
        except (FileNotFoundError, ProcessLookupError):
            return None
        # statm fields: size resident shared text lib data dt (all in pages).
        return int(fields[1]) * self._page_size


class _RUsageInfoV0(ctypes.Structure):
    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
    ]


_RUSAGE_INFO_V0 = 0


class _DarwinLibprocProbe:
    def __init__(self) -> None:
        lib_path = ctypes.util.find_library("proc")
        if lib_path is None:
            raise RuntimeError("libproc not found; cannot monitor sandbox memory on Darwin")
        self._lib = ctypes.CDLL(lib_path, use_errno=True)
        self._lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(_RUsageInfoV0)]
        self._lib.proc_pid_rusage.restype = ctypes.c_int

    def resident_bytes(self, pid: int) -> int | None:
        info = _RUsageInfoV0()
        if self._lib.proc_pid_rusage(int(pid), _RUSAGE_INFO_V0, ctypes.byref(info)) != 0:
            return None
        return int(max(info.ri_phys_footprint, info.ri_resident_size))


def create_memory_probe() -> ProcessMemoryProbe:
    """Return the memory probe for this platform or raise if none is available."""
    if sys.platform.startswith("linux"):
        return _LinuxStatmProbe()
    if sys.platform == "darwin":
        return _DarwinLibprocProbe()
    raise RuntimeError(f"no sandbox memory probe for platform {sys.platform!r}")
