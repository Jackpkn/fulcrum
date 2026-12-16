"""Public compatibility imports for motion-program clients."""

from agent.motion.profile import screen_profile
from agent.motion.routes import proposals
from agent.motion.schema import FIELDS, GUIDE, validate
from agent.motion.session import MotionSession, MotionStop

__all__ = ["FIELDS", "GUIDE", "MotionSession", "MotionStop", "proposals", "screen_profile", "validate"]
