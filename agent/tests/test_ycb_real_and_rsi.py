"""End-to-end verification of Real Scanned YCB (`google_16k`) RGB-D Affordances,
Concentric Thin-Plate Stacking, Curved Banana Medial-Spine Grasping, Rolling Orange
Zero-Drop Containment, and Robota-RSI Executable Composite-Skill Consolidation.
"""

from __future__ import annotations

import mujoco
import numpy as np

from agent.platforms.affordance_grasps import is_rolling_spheroid
from agent.platforms.ycb_assets import ensure_ycb_asset
from agent.rsi.ycb_microbench import run_ycb_code_rsi_consolidation


def test_real_ycb_scanned_assets_preserve_concave_plate_nesting_and_banana_curve() -> None:
    banana = ensure_ycb_asset("011_banana")
    orange = ensure_ycb_asset("017_orange")
    plate = ensure_ycb_asset("029_plate")
    assert len(banana.collision_objs) >= 8
    assert len(plate.collision_objs) >= 20
    assert orange.visual_obj.is_file() and plate.texture_png.is_file()

    # Verify two real scanned YCB plates physically nest inside each other's concave foot-ring well.
    meshes_xml = "\n".join(
        f'<mesh name="col_p_{i}" file="{co}"/>' for i, co in enumerate(plate.collision_objs)
    )
    per_m = plate.spec.mass_kg / len(plate.collision_objs)
    geoms_p1 = "".join(f'<geom type="mesh" mesh="col_p_{i}" mass="{per_m:.6f}"/>' for i in range(len(plate.collision_objs)))
    geoms_p2 = "".join(f'<geom type="mesh" mesh="col_p_{i}" mass="{per_m:.6f}"/>' for i in range(len(plate.collision_objs)))
    xml = f"""
    <mujoco>
      <option timestep="0.002"/>
      <asset>{meshes_xml}</asset>
      <worldbody>
        <geom type="plane" size="1 1 0.01"/>
        <body name="p1" pos="0 0 0.03"><freejoint/>{geoms_p1}</body>
        <body name="p2" pos="0 0 0.07"><freejoint/>{geoms_p2}</body>
      </worldbody>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    for _ in range(450):
        mujoco.mj_step(m, d)
    nest_dz = float(d.body("p2").xpos[2] - d.body("p1").xpos[2])
    full_h = float(plate.aabb_max[2] - plate.aabb_min[2])
    assert 0.005 <= nest_dz <= 0.016 and nest_dz < 0.65 * full_h, f"plates failed to nest: dz={nest_dz:.4f} full_h={full_h:.4f}"
    assert is_rolling_spheroid([0.036, 0.035, 0.035]) is True
    assert is_rolling_spheroid([0.129, 0.128, 0.013]) is False


def test_real_ycb_pure_rgbd_plate_stack_banana_orange_and_code_rsi_consolidation() -> None:
    report = run_ycb_code_rsi_consolidation(
        task_name="stack_plates_and_pack_fruit",
        heldout_seeds=[0, 1],
        regression_seeds=[2],
        confidence=0.95,
    )
    assert report["retained"] is True and report["reason"] == "retained_improved", report
    assert report["v0_success_rate"] < report["v1_success_rate"], report
    assert report["v1_success_rate"] == 1.0, f"expected 100% consolidated YCB pack success across seeds [0, 1], got: {report}"
    for tr in report["v1_diagnostics"]["trials"]:
        g = tr["grade"]
        assert g["plate_stack"]["nested"] is True
        assert g["banana_on_plate"]["ok"] is True
        assert g["orange_on_plate"]["ok"] is True
        assert g["orange_on_plate"]["speed_mm_s"] < 25.0


def test_ycb_scene_task_grades_resting_contact_not_size_thresholds() -> None:
    """A scene goal passes only once the item physically rests on its support (simulator contact)."""
    from agent.platforms.ycb_real_adapter import SCENE_TASKS, YcbRealAdapter

    ad = YcbRealAdapter(task_name="mug_to_plate", seed=1, fuse_wrist_depth=False, wrist_servo=False)
    try:
        assert ad.task_language == "Put the mug onto the plate."
        assert not ad.grade_physics()["success"]

        sim = ad._env.env.sim
        plate_xyz, _, _ = ad._body_state("plate")
        qadr = sim.model.get_joint_qpos_addr(ad._mj_objs["mug"].joints[0])
        mug_lift = ad._assets["025_mug"].aabb_min[2]
        sim.data.qpos[qadr[0] : qadr[0] + 3] = [plate_xyz[0], plate_xyz[1], plate_xyz[2] + 0.03 - mug_lift]
        sim.forward()
        rest = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
        for _ in range(60):
            ad._env.step(rest)

        goal = ad._grade_scene_goals(SCENE_TASKS["mug_to_plate"])["goals"]
        assert goal["mug_on_plate"]["touching"] and goal["mug_on_plate"]["ok"], goal
    finally:
        ad.close()
