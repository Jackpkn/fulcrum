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
