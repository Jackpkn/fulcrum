"""Native route proposal boundary."""
import ctypes
import json

from agent.platforms.skill_runner import _lib
from .schema import require


def proposals(request):
    fn = _lib().fulcrum_motion_proposals
    fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
    fn.restype = ctypes.c_int32
    buf = ctypes.create_string_buffer(65536)
    n = fn(json.dumps(request, allow_nan=False).encode(), buf, len(buf))
    require(n > 0, "MotionInputTooLarge")
    data = json.loads(buf.value)
    require("routes" in data, data.get("error", "NoRoute"))
    return data["routes"]
