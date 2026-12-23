"""Platform Adapters (`Omega_kappa` + `RobotProfile kappa`) decoupling Fulcrum's strategy & skills
from any specific simulator or physical robot (Fulcrum 1 kHz MuJoCo SHM, LIBERO-Long, Real Hardware).
"""

from agent.platforms.base import (
    NativeRgbdPerception,
    PlatformAdapter,
    RgbdFrame,
    RobotProfile,
)
from agent.platforms.fulcrum_shm_adapter import FulcrumShmAdapter
from agent.platforms.libero_adapter import LiberoAdapter

__all__ = [
    "FulcrumShmAdapter",
    "LiberoAdapter",
    "NativeRgbdPerception",
    "PlatformAdapter",
    "RgbdFrame",
    "RobotProfile",
]
