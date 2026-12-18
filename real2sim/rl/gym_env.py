"""Gymnasium RL environments backed by native C++/Rust `NativeVecPool`."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from real2sim.models import SceneSpec
from real2sim.native_bridge import NativeSceneCompiler, NativeVecPool


@dataclass(frozen=True)
class ReachGoalTask:
    """Generic body-to-target goal evaluated across randomized MuJoCo worlds."""

    tracked_body: str
    goal_xyz: tuple[float, float, float]
    success_radius_m: float = 0.05
    max_steps: int = 120
    force_penalty_threshold_n: float = 40.0
    force_penalty_scale: float = 0.005


class Real2SimVecEnv:
    """Vectorized RL environment executing N domain-randomized MuJoCo worlds in C++ threads."""

    def __init__(
        self,
        spec: SceneSpec,
        task: ReachGoalTask,
        *,
        num_envs: int = 8,
        substeps: int = 5,
        num_threads: int = 0,
        action_bound: float = 20.0,
    ) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be >= 1")
        if substeps < 1:
            raise ValueError("substeps must be >= 1")
        self._spec = spec
        self._task = task
        self._substeps = int(substeps)
        self._compiler = NativeSceneCompiler()
        xml = self._compiler.compile_xml(spec)
        self._pool = NativeVecPool(xml, num_envs=num_envs, num_threads=num_threads)
        self._tracked_bid = self._pool.body_id(task.tracked_body)
        self._goal = np.asarray(task.goal_xyz, dtype=np.float64)
        self._action_bound = float(action_bound)
        self._step_counts = np.zeros(num_envs, dtype=np.int32)

        obs_dim = self._pool.nq + self._pool.nv + 3 + 3 + 1
        self.observation_space = spaces.Box(low=-1e6, high=1e6, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(max(1, self._pool.nu),),
            dtype=np.float32,
        )

    @property
    def num_envs(self) -> int:
        return self._pool.num_envs

    def reset(self, *, base_seed: int = 0) -> tuple[np.ndarray, dict[str, Any]]:
        self._pool.reset(-1)
        self._step_counts.fill(0)
        variants = []
        for idx in range(self._pool.num_envs):
            v = json.loads(self._compiler.sample_variant_json(self._spec, int(base_seed) + idx))
            self._pool.apply_variant(idx, self._spec.support.name, v)
            variants.append(v)
        state = self._pool.read_state()
        return self._build_obs(state), {"variants": variants}

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        act_arr = np.asarray(actions, dtype=np.float64)
        if self._pool.nu == 0:
            native_act = np.zeros((self._pool.num_envs, 0), dtype=np.float64)
        else:
            native_act = (
                np.clip(act_arr, -1.0, 1.0).reshape(self._pool.num_envs, self._pool.nu)
                * self._action_bound
            )
        state = self._pool.step(native_act, substeps=self._substeps)
        self._step_counts += 1

        obs = self._build_obs(state)
        body_pos = state["body_xpos"][:, self._tracked_bid, :]
        dist = np.linalg.norm(body_pos - self._goal[None, :], axis=-1)
        success = dist <= self._task.success_radius_m
        excess_f = np.maximum(0.0, state["max_contact_force"] - self._task.force_penalty_threshold_n)
        rewards = (-dist + success.astype(np.float64) * 2.0 - self._task.force_penalty_scale * excess_f).astype(
            np.float32
        )
        terminated = success
        truncated = (self._step_counts >= self._task.max_steps) & (~terminated)
        info = {
            "distance_m": dist,
            "max_contact_force": state["max_contact_force"],
            "is_success": success,
        }
        return obs, rewards, terminated, truncated, info

    def _build_obs(self, state: dict[str, np.ndarray]) -> np.ndarray:
        body_pos = state["body_xpos"][:, self._tracked_bid, :]
        goal_rep = np.broadcast_to(self._goal[None, :], (self._pool.num_envs, 3))
        max_f = state["max_contact_force"][:, None]
        cat = np.concatenate([state["qpos"], state["qvel"], body_pos, goal_rep, max_f], axis=-1)
        return cat.astype(np.float32)

    def close(self) -> None:
        self._pool.close()


class Real2SimGymEnv(gym.Env[np.ndarray, np.ndarray]):
    """Standard single-world `gymnasium.Env` backed directly by the native Rust/C++ engine."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        spec: SceneSpec,
        task: ReachGoalTask,
        *,
        substeps: int = 5,
        action_bound: float = 20.0,
    ) -> None:
        super().__init__()
        self._vec = Real2SimVecEnv(
            spec, task, num_envs=1, substeps=substeps, num_threads=1, action_bound=action_bound
        )
        self.observation_space = self._vec.observation_space
        self.action_space = self._vec.action_space
        self._episode_counter = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        use_seed = int(seed) if seed is not None else self._episode_counter
        self._episode_counter += 1
        obs, info = self._vec.reset(base_seed=use_seed)
        return obs[0], {"variant": info["variants"][0]}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, rew, term, trunc, info = self._vec.step(np.asarray(action)[None, :])
        return (
            obs[0],
            float(rew[0]),
            bool(term[0]),
            bool(trunc[0]),
            {
                "distance_m": float(info["distance_m"][0]),
                "max_contact_force": float(info["max_contact_force"][0]),
                "is_success": bool(info["is_success"][0]),
            },
        )

    def close(self) -> None:
        self._vec.close()
