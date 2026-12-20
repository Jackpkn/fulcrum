import cv2
import numpy as np
import pytest
from agent.panda_lab.bottles import panel
from agent.panda_lab.cap_sensing import (
    detect_brace_target,
    detect_cap,
    validate_recentered_cap,
)


def scene(*centers, tilt_deg=0.0):
    depth = np.full((480, 640), 1.25, np.float32)
    yy, xx = np.ogrid[:480, :640]
    for cx, cy in centers:
        cv2.circle(depth, (cx, cy), 21, 1.08, -1)
        cap_mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= 10**2
        slope = np.broadcast_to(
            np.tan(np.radians(tilt_deg)) * ((xx - cx) * (1.025 / 600.0)),
            depth.shape,
        )
        depth[cap_mask] = (1.025 + slope)[cap_mask]
    return depth


def test_camera_projection():
    np.testing.assert_allclose(
        detect_cap(scene((373, 191)), 1.25, 600),
        [53.5 * 1.025 / 600, 48.5 * 1.025 / 600, 0.225],
        atol=1e-6,
    )


def test_detect_tilted_cap():
    pos = detect_cap(scene((320, 240), tilt_deg=7.5), 1.25, 600)
    np.testing.assert_allclose(pos[:2], [0.0, 0.0], atol=0.004)
    np.testing.assert_allclose(pos[2], 0.225, atol=0.005)


@pytest.mark.parametrize("centers", [(), ((140, 150), (340, 190))])
def test_refuse_missing_or_ambiguous_cap(centers):
    with pytest.raises(RuntimeError, match="Expected one cap"):
        detect_cap(scene(*centers), 1.25, 600)


def test_panel():
    cases = list(panel(7))
    assert cases == list(panel(7)) and cases != list(panel(8))
    assert len({(b.kind, b.travel) for b in cases}) == 9


def test_validate_recentered_cap():
    delta = validate_recentered_cap([-0.02, 0.26, 0.235], [-0.006, 0.271, 0.2354])
    assert delta[2] > 0.0
    with pytest.raises(RuntimeError, match="Cap missing"):
        validate_recentered_cap([-0.079, 0.216, 0.205], [-0.089, 0.210, 0.182])


def test_detect_brace_target():
    d = scene((320, 240))
    top = detect_cap(d, 1.25, 600)
    brace = detect_brace_target(d, top, 1.25, 600)
    np.testing.assert_allclose(brace[:2], top[:2], atol=1e-6)
    assert 0.075 <= brace[2] <= min(0.105, top[2] - 0.095)


def test_detect_brace_target_requires_shoulder():
    depth = np.full((480, 640), 1.25, np.float32)
    with pytest.raises(RuntimeError, match="Bottle shoulder"):
        detect_brace_target(depth, [0.0, 0.0, 0.22], 1.25, 600)


def test_right_brace_reachability():
    import json
    import subprocess
    import mujoco as mj
    from agent.panda_lab.bridge import chains, sample
    from agent.panda_lab.oak import build_oak
    from agent.panda_lab.workcell import ROOT, SIDES

    m, d = build_oak(threaded=False)
    obs_pos = np.array([d.site(s + "_ee_tip").xpos for s in SIDES])
    obs_quat = np.zeros((2, 4))
    for i, s in enumerate(SIDES):
        mj.mju_mat2Quat(obs_quat[i], d.site(s + "_ee_tip").xmat)
    q0 = sample(d)["q"]
    # Horizontal approach from +X (1.5 deg N yaw breaks symmetry while clearing 76 mm square flats).
    a = np.radians(1.5)
    ca, sa = np.cos(a), np.sin(a)
    mat = np.array([0.0, sa, -ca, 0.0, -ca, -sa, -1.0, 0.0, 0.0], dtype=float)
    q_r = np.zeros(4)
    mj.mju_mat2Quat(q_r, mat)
    pts = [(-0.115, 0.217), (-0.115, 0.288), (0.04, 0.217), (0.04, 0.288), (-0.04, 0.252)]
    for cx, cy in pts:
        for px, py, pz in [(cx + 0.105 * ca, cy + 0.105 * sa, 0.085), (cx, cy, 0.085)]:
            goal = obs_pos.copy()
            goal[1] = [px, py, pz]
            req = dict(
                chains=chains(m),
                q=q0,
                goals=goal.tolist(),
                quats=[obs_quat[0].tolist(), q_r.tolist()],
                arc=[0.0, 0.0],
                speed=0.28,
            )
            ans = json.loads(
                subprocess.check_output(
                    [ROOT / "target/release/panda_reach"], input=json.dumps(req).encode()
                )
            )
            assert "Ok" in ans and len(ans["Ok"]) > 0, (px, py, pz, ans)


def test_detect_brace_on_oak_render():
    import mujoco as mj
    from agent.panda_lab.bottles import Bottle
    from agent.panda_lab.oak import build_oak

    for kind in ("cola", "round", "square"):
        b = Bottle(kind=kind, x=0.0, y=0.25, resistance=0.15, travel=0.009)
        m, d = build_oak(threaded=True, bottle=b)
        m.cam("overhead").pos[:] = [0, 0, 1.25]
        mj.mj_step(m, d, 100)
        with mj.Renderer(m, height=480, width=640) as r:
            r.update_scene(d, camera="overhead")
            r.enable_depth_rendering()
            depth = r.render().copy()
        top = detect_cap(depth, 1.25, 600)
        brace = detect_brace_target(depth, top, 1.25, 600)
        g_ids = [
            i for i in range(m.ngeom) if m.geom(i).name.startswith("pepsi_") and m.geom(i).name.endswith("_col")
        ]
        dims = {m.geom(i).name: (np.round(d.geom_xpos[i], 3).tolist(), np.round(m.geom_size[i], 4).tolist()) for i in g_ids}
        print("OAK_BRACE_RENDER", kind, "top=", top.round(4).tolist(), "brace=", brace.round(4).tolist(), "geoms=", dims)
