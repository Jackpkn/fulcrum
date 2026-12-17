from types import SimpleNamespace

import pytest

from agent.motion.schema import confirm_bindings, validate
from agent.motion.session import MotionSession


def test_projection_disagreement_rejects_whole_plan():
    world = {"clusters": [dict(cluster_id=7, pixel_uv=[49, 226]),
                          dict(cluster_id=9, pixel_uv=[298, 283])]}
    tag = dict(label="surface", cluster_id=7, confirm_box=[264, 254, 335, 303])
    reply = validate({"tags": [tag]}, 384)
    with pytest.raises(ValueError, match="BindingConflict"):
        confirm_bindings(reply, world, 384)
    tag["cluster_id"] = 9
    assert confirm_bindings(reply, world, 384) is reply


def test_resume_requires_previous_fault_and_confirmed_payload():
    item = dict(visibility="HeldByGripper")
    target = dict(visibility="Visible")
    adapter = SimpleNamespace(_cam_size=384, _held_label="a", _gripper_cmd=1,
                              _held_initial_jaw_w=.01, _is_mid_transit_slip=lambda: False,
                              _tags={"a": item, "b": target})
    session = MotionSession(adapter)
    try:
        session.reference = None
        session.setup = lambda *args: {"via": []}
        sent = []
        adapter.execute_skill = lambda name, args: sent.append(args) or {"ok": True}
        args = dict(label="a", target_label="b")
        validate(dict(plan=[dict(skill="resume_place", args=args)]), 384)
        assert not session.execute("resume_place", args)["ok"]
        session.resume_label = "a"
        target["visibility"] = "Merged"
        assert not session.execute("resume_place", args)["ok"]
        target["visibility"] = "Visible"
        session.resume_label = "a"
        assert session.execute("resume_place", args)["ok"]
        assert not session.execute("resume_place", args)["ok"]
        assert len(sent) == 1 and sent[0]["_resume"] and sent[0]["max_retries"] == 0
    finally:
        session.close()
