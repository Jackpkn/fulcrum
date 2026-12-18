"""SOLID orchestrator composing extraction, catalog/web asset retrieval, compilation, and RL env."""

from __future__ import annotations

from typing import Sequence

from real2sim.interfaces import AssetRetriever, SceneCompiler, SceneExtractor
from real2sim.models import DraftObject, DraftScene, ObjectSpec, SceneSpec
from real2sim.native_bridge import NativeSceneCompiler
from real2sim.rl.gym_env import ReachGoalTask, Real2SimVecEnv


class MissingAssetPriorError(ValueError):
    """Raised explicitly when an extracted object lacks both retrieval hits and geometry/physics priors."""


class Real2SimPipeline:
    """Dependency-injected pipeline transforming visual views into verified physics RL environments."""

    def __init__(
        self,
        extractor: SceneExtractor,
        retriever: AssetRetriever,
        compiler: SceneCompiler | None = None,
    ) -> None:
        self._extractor = extractor
        self._retriever = retriever
        self._compiler = compiler or NativeSceneCompiler()

    def build_scene_spec(self, images_b64: Sequence[tuple[str, str]], hint: str = "") -> SceneSpec:
        draft_scene = self._extractor.extract(images_b64=images_b64, hint=hint)
        return self.ground_draft_scene(draft_scene)

    def ground_draft_scene(self, draft: DraftScene) -> SceneSpec:
        grounded: list[ObjectSpec] = []
        for item in draft.objects:
            grounded.append(self._resolve_object(item))
        spec = SceneSpec(
            scene_name=draft.scene_name,
            support=draft.support,
            objects=grounded,
            cameras=list(draft.cameras),
            gripper_probe=draft.gripper_probe,
        )
        # Validate immediately through the Rust/MuJoCo compiler (zero silent failures).
        self._compiler.compile_xml(spec)
        return spec

    def build_vec_env(
        self,
        spec: SceneSpec,
        task: ReachGoalTask,
        *,
        num_envs: int = 8,
        substeps: int = 5,
    ) -> Real2SimVecEnv:
        return Real2SimVecEnv(spec=spec, task=task, num_envs=num_envs, substeps=substeps)

    def _resolve_object(self, draft: DraftObject) -> ObjectSpec:
        retrieved = self._retriever.retrieve(draft)
        if retrieved is not None:
            rgba = draft.rgba
            if retrieved.rgba is not None and rgba[3] >= 0.95:
                # Preserve visual tint from camera while honoring translucent glass/clear-plastic alpha.
                rgba = (rgba[0], rgba[1], rgba[2], retrieved.rgba[3])
            return ObjectSpec(
                id=draft.id,
                category=retrieved.canonical_name,
                pos_xyz=draft.pos_xyz,
                shape=retrieved.shape,
                physics=retrieved.physics,
                movable=retrieved.movable,
                rgba=rgba,
                material=retrieved.material or draft.suggested_material,
                articulation=retrieved.articulation or draft.suggested_articulation,
                source_note=f"{retrieved.source}:{','.join(retrieved.reference_urls)}"
                if retrieved.reference_urls
                else retrieved.source,
            )

        if draft.suggested_shape is None or draft.suggested_physics is None:
            raise MissingAssetPriorError(
                f"Object `{draft.id}` ({draft.query!r}) had no retrieval match and lacked explicit shape/physics priors"
            )
        return ObjectSpec(
            id=draft.id,
            category=draft.category,
            pos_xyz=draft.pos_xyz,
            shape=draft.suggested_shape,
            physics=draft.suggested_physics,
            movable=draft.movable,
            rgba=draft.rgba,
            material=draft.suggested_material,
            articulation=draft.suggested_articulation,
            source_note="vision_extracted",
        )
