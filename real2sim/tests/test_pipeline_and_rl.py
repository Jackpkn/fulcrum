"""Tests for `real2sim` SOLID pipeline, retrieval enrichment, Rust/C++ engine, and Gymnasium RL."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest

from agent.providers import VLMProvider
from real2sim import (
    ChainedAssetRetriever,
    DraftObject,
    GripperProbeSpec,
    Interval,
    LocalCatalogRetriever,
    MissingAssetPriorError,
    OpenFoodFactsRetriever,
    ReachGoalTask,
    Real2SimGymEnv,
    Real2SimPipeline,
    SupportSpec,
    VlmSceneExtractor,
)
from real2sim.native_bridge import NativeLibError


class _StubVlmProvider(VLMProvider):
    """Deterministic VLM provider test double returning realistic extracted scene JSON."""

    def __init__(self, reply: dict[str, Any]) -> None:
        self._reply = reply
        self.last_usage = {"input_tokens": 120, "output_tokens": 85, "total_tokens": 205}

    @property
    def name(self) -> str:
        return "stub:vlm"

    def decide_tool_call(
        self,
        system_prompt: str,
        world_state: dict[str, Any],
        user_goal: str,
        images_b64: list[tuple[str, str]] | None = None,
    ) -> dict[str, Any]:
        assert images_b64, "expected at least one camera image"
        return self._reply


class _StubHttpFetcher:
    def fetch_json(self, url: str) -> dict[str, Any]:
        return {
            "products": [
                {
                    "product_name": "Sparkling Peach Drink",
                    "quantity": "500 ml",
                    "image_front_url": "https://example.org/peach_front.jpg",
                }
            ]
        }


def _sample_vlm_reply() -> dict[str, Any]:
    return {
        "scene_name": "kitchen_island_rl",
        "support": {
            "name": "island_counter",
            "center_xyz": [0.5, 0.0, 0.35],
            "half_extents": [0.45, 0.55, 0.05],
            "friction": {"min": 0.30, "max": 0.85},
        },
        "objects": [
            {
                "id": "drink_can",
                "query": "Sparkling Peach Drink",
                "category": "can",
                "pos_xyz": [0.42, 0.14, 0.465],
                "rgba": [0.90, 0.45, 0.25, 1.0],
                "movable": True,
            },
            {
                "id": "side_drawer",
                "query": "cabinet drawer",
                "category": "furniture",
                "pos_xyz": [0.68, -0.22, 0.48],
                "rgba": [0.48, 0.40, 0.32, 1.0],
                "movable": False,
            },
        ],
        "gripper_probe": {
            "start_xyz": [0.30, 0.0, 0.58],
            "workspace_min": [0.10, -0.45, 0.38],
            "workspace_max": [0.85, 0.45, 0.85],
            "max_force_n": 30.0,
        },
    }


def test_missing_object_prior_fails_fast_without_fake_defaults() -> None:
    extractor = VlmSceneExtractor(
        _StubVlmProvider(
            {
                "scene_name": "bad_scene",
                "support": {
                    "name": "table",
                    "center_xyz": [0.5, 0.0, 0.35],
                    "half_extents": [0.4, 0.4, 0.05],
                    "friction": {"min": 0.3, "max": 0.8},
                },
                "objects": [
                    {
                        "id": "mystery_item",
                        "query": "unknown uncatalogued artifact zzz",
                        "category": "unknown",
                        "pos_xyz": [0.5, 0.0, 0.45],
                        "movable": True,
                    }
                ],
            }
        )
    )
    pipeline = Real2SimPipeline(extractor=extractor, retriever=LocalCatalogRetriever())
    with pytest.raises(MissingAssetPriorError):
        pipeline.build_scene_spec([("front", "ZmFrZQ==")])


def test_local_catalog_binds_ycb_mesh_when_present() -> None:
    ycb_root = Path(__file__).resolve().parents[2] / "third_party" / "ycb_google_16k"
    retriever = LocalCatalogRetriever(ycb_root=ycb_root if ycb_root.is_dir() else None)
    mug = retriever.retrieve(
        DraftObject(
            id="coffee_mug",
            query="red coffee mug",
            category="mug",
            pos_xyz=(0.45, 0.0, 0.46),
            rgba=(0.8, 0.1, 0.1, 1.0),
            movable=True,
        )
    )
    assert mug is not None
    if (ycb_root / "025_mug" / "google_16k" / "textured.obj").is_file():
        assert mug.shape.kind == "mesh"
        assert mug.shape.asset_path and mug.shape.asset_path.endswith("textured.obj")
    else:
        assert mug.shape.kind == "cylinder"


def test_end_to_end_image_to_native_vec_env_and_gymnasium_compliance() -> None:
    extractor = VlmSceneExtractor(_StubVlmProvider(_sample_vlm_reply()))
    retriever = ChainedAssetRetriever(
        [
            LocalCatalogRetriever(),
            OpenFoodFactsRetriever(fetcher=_StubHttpFetcher()),
        ]
    )
    pipeline = Real2SimPipeline(extractor=extractor, retriever=retriever)

    spec = pipeline.build_scene_spec(
        [("overhead", "ZmFrZQ==")],
        hint="Create RL scene for reaching the drink can beside the drawer.",
    )
    assert len(spec.objects) == 2
    assert "openfoodfacts_web" in (spec.objects[0].source_note or "")
    assert spec.objects[1].articulation is not None
    assert spec.objects[1].articulation.joint_name == "side_drawer_drawer_slide"

    task = ReachGoalTask(
        tracked_body="r2s_probe",
        goal_xyz=(0.42, 0.14, 0.48),
        success_radius_m=0.12,
        max_steps=40,
    )

    # 1. Verify official Gymnasium Env contract
    gym_env = Real2SimGymEnv(spec, task, substeps=5)
    try:
        check_env(gym_env, skip_render_check=True)
    finally:
        gym_env.close()

    # 2. Verify multi-env parallel C++/MuJoCo execution with domain randomization
    vec_env = pipeline.build_vec_env(spec, task, num_envs=6, substeps=5)
    try:
        obs0, reset_info = vec_env.reset(base_seed=42)
        assert obs0.shape == (6, vec_env.observation_space.shape[0])
        assert len(reset_info["variants"]) == 6
        # Different seeds produce distinct randomized physics
        masses = [v["variants"][i]["objects"][0]["mass_kg"] for v in [reset_info] for i in range(6)]
        assert max(masses) > min(masses)

        # Drive probe toward target (normalized [0.4, 0.25, -0.15] * 20 N => [8, 5, -3] N)
        act = np.tile(np.array([[0.4, 0.25, -0.15]], dtype=np.float32), (6, 1))
        for _ in range(25):
            obs, rew, term, trunc, step_info = vec_env.step(act)
        assert obs.shape == obs0.shape
        assert rew.shape == (6,)
        assert np.all(np.isfinite(obs))
        assert np.all(step_info["distance_m"] < 0.20)
    finally:
        vec_env.close()


def test_native_compiler_rejects_bad_scene_json() -> None:
    extractor = VlmSceneExtractor(_StubVlmProvider(_sample_vlm_reply()))
    retriever = ChainedAssetRetriever(
        [LocalCatalogRetriever(), OpenFoodFactsRetriever(fetcher=_StubHttpFetcher())]
    )
    spec = Real2SimPipeline(extractor, retriever).build_scene_spec(
        [("cam", "ZmFrZQ==")]
    )
    bad_spec = type(spec)(
        scene_name="bad scene name with spaces",
        support=SupportSpec(
            name="table",
            center_xyz=(0.0, 0.0, 0.0),
            half_extents=(0.5, 0.5, 0.05),
            friction=Interval(0.3, 0.7),
        ),
        objects=spec.objects,
        gripper_probe=GripperProbeSpec((0.0, 0.0, 0.5), (-1.0, -1.0, 0.1), (1.0, 1.0, 1.0), 10.0),
    )
    from real2sim import NativeSceneCompiler

    with pytest.raises(NativeLibError):
        NativeSceneCompiler().compile_xml(bad_spec)


def test_snapshot_renderer_settles_gravity_and_saves_comparison_strip(tmp_path: Path) -> None:
    from real2sim.render import MujocoSnapshotRenderer

    extractor = VlmSceneExtractor(_StubVlmProvider(_sample_vlm_reply()))
    retriever = ChainedAssetRetriever(
        [LocalCatalogRetriever(), OpenFoodFactsRetriever(fetcher=_StubHttpFetcher())]
    )
    spec = Real2SimPipeline(extractor, retriever).build_scene_spec([("cam", "ZmFrZQ==")])

    report = MujocoSnapshotRenderer().render_and_settle(
        spec, tmp_path / "render_out", seed=3, settle_steps=120, width=320, height=240
    )
    assert report.initial_png.is_file() and report.initial_png.stat().st_size > 1000
    assert report.settled_png.is_file() and report.settled_png.stat().st_size > 1000
    assert report.comparison_png.is_file() and report.comparison_png.stat().st_size > 2000
    assert "drink_can" in report.settled_positions
    assert report.total_contacts_after_settle >= 1


def test_hollow_containers_bottle_and_glass_pipeline_and_physics(tmp_path: Path) -> None:
    from real2sim.render import MujocoSnapshotRenderer

    reply = {
        "scene_name": "bottles_and_glass_bench",
        "support": {
            "name": "bench",
            "center_xyz": [0.0, 0.0, 0.35],
            "half_extents": [0.55, 0.55, 0.05],
            "friction": {"min": 0.4, "max": 0.8},
        },
        "objects": [
            {
                "id": "pepsi_bottle",
                "query": "pepsi plastic bottle",
                "category": "bottle",
                "pos_xyz": [-0.22, 0.0, 0.496],
                "rgba": [0.15, 0.45, 0.85, 1.0],
                "movable": True,
            },
            {
                "id": "wire_basket",
                "query": "wire basket",
                "category": "basket",
                "pos_xyz": [0.05, 0.0, 0.445],
                "rgba": [0.55, 0.58, 0.62, 1.0],
                "movable": True,
            },
            {
                "id": "red_can_inside_basket",
                "query": "red soda can",
                "category": "can",
                "pos_xyz": [0.05, 0.0, 0.475],
                "rgba": [0.85, 0.12, 0.14, 1.0],
                "movable": True,
            },
            {
                "id": "glass_jar",
                "query": "glass jar",
                "category": "jar",
                "pos_xyz": [0.28, 0.0, 0.455],
                "rgba": [0.82, 0.94, 0.98, 1.0],
                "movable": True,
            },
        ],
        "gripper_probe": {
            "start_xyz": [0.0, -0.25, 0.55],
            "workspace_min": [-0.5, -0.5, 0.38],
            "workspace_max": [0.5, 0.5, 0.85],
            "max_force_n": 25.0,
        },
    }

    extractor = VlmSceneExtractor(_StubVlmProvider(reply))
    pipeline = Real2SimPipeline(extractor=extractor, retriever=LocalCatalogRetriever())
    spec = pipeline.build_scene_spec([("front", "ZmFrZQ==")])

    by_id = {obj.id: obj for obj in spec.objects}
    assert by_id["pepsi_bottle"].shape.kind == "bottle"
    assert by_id["pepsi_bottle"].material is not None
    assert by_id["pepsi_bottle"].material.kind == "clear_plastic"
    assert by_id["pepsi_bottle"].rgba[3] < 0.7

    assert by_id["wire_basket"].shape.kind == "hollow_box"
    assert by_id["glass_jar"].shape.kind == "hollow_cylinder"
    assert by_id["glass_jar"].material is not None
    assert by_id["glass_jar"].material.kind == "glass"
    assert by_id["glass_jar"].material.max_safe_force_n == 15.0
    assert by_id["glass_jar"].rgba[3] < 0.6

    # Multi-geom apply_variant + RL step verification
    task = ReachGoalTask(
        tracked_body="r2s_probe",
        goal_xyz=(0.05, 0.0, 0.52),
        success_radius_m=0.10,
        max_steps=30,
    )
    vec_env = pipeline.build_vec_env(spec, task, num_envs=4, substeps=4)
    try:
        obs, _ = vec_env.reset(base_seed=11)
        assert np.all(np.isfinite(obs))
        act = np.zeros((4, 3), dtype=np.float32)
        for _ in range(15):
            obs, rew, term, trunc, info = vec_env.step(act)
        assert np.all(np.isfinite(obs))
    finally:
        vec_env.close()

    report = MujocoSnapshotRenderer().render_and_settle(
        spec, tmp_path / "hollow_glass_out", seed=7, settle_steps=200, width=320, height=240
    )
    assert report.settled_png.is_file()
    basket_pos = np.array(report.settled_positions["wire_basket"])
    can_pos = np.array(report.settled_positions["red_can_inside_basket"])
    assert np.linalg.norm(can_pos[:2] - basket_pos[:2]) < 0.04, f"can popped out: {can_pos} vs {basket_pos}"
    assert can_pos[2] > 0.44, f"can fell through floor: {can_pos}"

    # Positional IDs like `red_soda_can_in_basket` must resolve by object query (`red soda can`), not `basket`.
    inside_can = LocalCatalogRetriever().retrieve(
        DraftObject(
            id="red_soda_can_in_basket",
            query="red soda can",
            category="beverage",
            pos_xyz=(0.0, 0.0, 0.5),
            rgba=(0.9, 0.1, 0.1, 1.0),
            movable=True,
        )
    )
    assert inside_can is not None
    assert inside_can.canonical_name == "aluminum_beverage_can"
    assert inside_can.shape.kind == "cylinder"


def test_pepsi_bottle_inside_hollow_glass_jar_and_depenetration(tmp_path: Path) -> None:
    from real2sim.render import MujocoSnapshotRenderer

    reply = {
        "scene_name": "pepsi_and_glass_jar",
        "support": {
            "name": "table",
            "center_xyz": [0.5, 0.0, 0.35],
            "half_extents": [0.45, 0.55, 0.05],
            "friction": {"min": 0.4, "max": 0.8},
        },
        "objects": [
            {
                "id": "glass_jar",
                "query": "wide empty glass jar",
                "category": "jar",
                "pos_xyz": [0.50, 0.12, 0.485],
                "rgba": [0.80, 0.94, 0.98, 1.0],
                "movable": True,
                "inside_of": None,
            },
            {
                "id": "pepsi_in_jar",
                "query": "pepsi plastic bottle",
                "category": "bottle",
                # Intentionally slightly off-center + slightly low Z to verify auto-centering inside empty jar.
                "pos_xyz": [0.52, 0.14, 0.45],
                "rgba": [0.75, 0.90, 0.98, 1.0],
                "movable": True,
                "inside_of": "glass_jar",
            },
            {
                "id": "pepsi_on_table",
                "query": "pepsi plastic bottle",
                "category": "bottle",
                "pos_xyz": [0.48, -0.15, 0.496],
                "rgba": [0.75, 0.90, 0.98, 1.0],
                "movable": True,
                "inside_of": None,
            },
        ],
    }

    spec = Real2SimPipeline(VlmSceneExtractor(_StubVlmProvider(reply)), LocalCatalogRetriever()).build_scene_spec(
        [("front", "ZmFrZQ==")]
    )
    by_id = {o.id: o for o in spec.objects}
    assert by_id["pepsi_in_jar"].inside_of == "glass_jar"
    assert by_id["glass_jar"].shape.kind == "hollow_cylinder"
    assert by_id["glass_jar"].shape.radius > by_id["pepsi_in_jar"].shape.body_radius + 0.01

    report = MujocoSnapshotRenderer().render_and_settle(
        spec, tmp_path / "pepsi_jar_out", seed=0, settle_steps=200, width=640, height=480
    )
    jar_pos = np.array(report.settled_positions["glass_jar"])
    inner_pos = np.array(report.settled_positions["pepsi_in_jar"])
    outer_pos = np.array(report.settled_positions["pepsi_on_table"])
    assert np.linalg.norm(inner_pos[:2] - jar_pos[:2]) < 0.03
    assert inner_pos[2] > jar_pos[2] - 0.02
    assert outer_pos[2] > 0.48
