"""CENT-MRS: collective target visitation with distance-progress reward.

Three centrally controlled unicycle robots visit three shared targets.
Any robot can visit any target. Each target counts once.
Robots remain movable after visits.

Reward:
    2 * collective_progress
    + 5 * newly_visited_targets
    + 10 * successful_team_completion
    - 0.1 * elapsed_seconds
    - 20 * failure

Progress uses the targets unvisited at the START of the control step:
    sum(nearest_distance_before - nearest_distance_after)

The same target mask is used for both distances, including targets
newly visited during the step.

Curriculum stages change only initial robot positions. Stage 4 exactly
reproduces random_parallel for the same seed. Reward and dynamics are unchanged.
Old assigned-goal policies and training scripts are incompatible.
"""

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

import itertools
import json
import math
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from pxr import Gf, UsdGeom

from isaacsim.core.api import World
from stable_baselines3.common.env_checker import check_env


class CentralNavigationEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        scenario="parallel",
        observation_mode="collective",
        curriculum_stage=1,
    ):
        super().__init__()

        if observation_mode != "collective":
            raise ValueError(
                "Use observation_mode='collective'. "
                "Old assigned-goal policies are incompatible."
            )

        self.set_curriculum_stage(curriculum_stage)
        self.reset_version = "distance_curriculum_v1"
        self.default_scenario = scenario
        self.observation_mode = observation_mode
        self.task_version = "collective_visitation_v2_progress"

        self.n = 3
        self.num_targets = 3
        self.radius = 0.30
        self.height = 0.25
        self.half_size = 5.0
        self.goal_tolerance = 0.20
        self.max_speed = 0.40
        self.max_turn = 1.20

        self.physics_dt = 1.0 / 60.0
        self.substeps = 6
        self.control_dt = self.physics_dt * self.substeps
        self.max_steps = 400

        self.progress_weight = 2.0
        self.visit_bonus = 5.0
        self.completion_bonus = 10.0
        self.time_cost_per_second = 0.1
        self.failure_penalty = 20.0

        self.action_space = spaces.Box(
            -1.0, 1.0,
            shape=(2 * self.n,),
            dtype=np.float32,
        )

        # 12 robot features: x/5, y/5, cos(theta), sin(theta).
        # 9 target features: x/5, y/5, visited.
        # 1 feature: remaining control-step budget.
        low = (
            [-np.inf, -np.inf, -1, -1] * self.n
            + [-np.inf, -np.inf, 0] * self.num_targets
            + [0]
        )
        high = (
            [np.inf, np.inf, 1, 1] * self.n
            + [np.inf, np.inf, 1] * self.num_targets
            + [1]
        )
        self.observation_space = spaces.Box(
            np.asarray(low, dtype=np.float32),
            np.asarray(high, dtype=np.float32),
        )

        self.world = World(
            stage_units_in_meters=1.0,
            physics_dt=self.physics_dt,
            rendering_dt=self.physics_dt,
        )
        self.world.scene.add_default_ground_plane()

        stage = self.world.stage
        self.robot_handles = []
        self.target_handles = []
        self.target_colors = []

        robot_colors = [
            (0.15, 0.45, 0.95),
            (0.15, 0.75, 0.30),
            (0.95, 0.35, 0.15),
        ]

        for i, color in enumerate(robot_colors):
            root = UsdGeom.Xform.Define(
                stage, f"/World/Robot_{i}"
            )
            self.robot_handles.append(
                (root.AddTranslateOp(), root.AddRotateZOp())
            )

            body = UsdGeom.Cylinder.Define(
                stage, f"/World/Robot_{i}/Body"
            )
            body.CreateRadiusAttr(self.radius)
            body.CreateHeightAttr(self.height)
            body.CreateDisplayColorAttr([Gf.Vec3f(*color)])

            nose = UsdGeom.Cube.Define(
                stage, f"/World/Robot_{i}/Heading"
            )
            nose.CreateSizeAttr(1.0)
            nose.CreateDisplayColorAttr([Gf.Vec3f(1, 1, 1)])
            nose.AddTranslateOp().Set(
                Gf.Vec3d(self.radius, 0, self.height / 2)
            )
            nose.AddScaleOp().Set(
                Gf.Vec3f(0.18, 0.08, 0.06)
            )

        for j in range(self.num_targets):
            target = UsdGeom.Cylinder.Define(
                stage, f"/World/Target_{j}"
            )
            target.CreateRadiusAttr(self.goal_tolerance)
            target.CreateHeightAttr(0.015)
            self.target_colors.append(
                target.CreateDisplayColorAttr(
                    [Gf.Vec3f(0.95, 0.80, 0.15)]
                )
            )
            self.target_handles.append(target.AddTranslateOp())

        self.world.reset()
        self.done = True

    curriculum_ranges = {1: (0.5, 1.0), 2: (1.0, 2.0), 3: (2.0, 4.0)}

    def set_curriculum_stage(self, stage):
        """Affects future curriculum resets, never the current episode."""
        if isinstance(stage, bool) or stage not in (1, 2, 3, 4):
            raise ValueError("curriculum_stage must be 1, 2, 3, or 4.")
        self.curriculum_stage = int(stage)

    @staticmethod
    def wrap(angle):
        return np.arctan2(np.sin(angle), np.cos(angle))

    @staticmethod
    def collective_progress(before, after, open_at_start):
        """Inputs are robot-by-target distance matrices and a target mask."""
        nearest_before = np.min(before, axis=0)
        nearest_after = np.min(after, axis=0)
        return float(np.sum(
            (nearest_before - nearest_after)[open_at_start]
        ))

    def distance_matrix(self):
        return np.linalg.norm(
            self.positions[:, None, :]
            - self.targets[None, :, :],
            axis=2,
        )

    def observation(self):
        robots = np.column_stack([
            self.positions / self.half_size,
            np.cos(self.headings),
            np.sin(self.headings),
        ]).reshape(-1)

        targets = np.column_stack([
            self.targets / self.half_size,
            self.visited.astype(float),
        ]).reshape(-1)

        remaining = max(0.0, 1.0 - self.steps / self.max_steps)
        return np.concatenate([
            robots, targets, [remaining]
        ]).astype(np.float32)

    def sync_scene(self):
        for i, (translate, rotate) in enumerate(self.robot_handles):
            translate.Set(Gf.Vec3d(
                float(self.positions[i, 0]),
                float(self.positions[i, 1]),
                self.height / 2,
            ))
            rotate.Set(float(np.degrees(self.headings[i])))

        for j, translate in enumerate(self.target_handles):
            translate.Set(Gf.Vec3d(
                float(self.targets[j, 0]),
                float(self.targets[j, 1]),
                0.01,
            ))
            color = (
                Gf.Vec3f(0.35, 0.35, 0.35)
                if self.visited[j]
                else Gf.Vec3f(0.95, 0.80, 0.15)
            )
            self.target_colors[j].Set([color])

    def collision(self):
        for i in range(self.n):
            for j in range(i + 1, self.n):
                if np.linalg.norm(
                    self.positions[i] - self.positions[j]
                ) <= 2 * self.radius:
                    return [i, j]
        return None

    def update_visits(self):
        reached = self.distance_matrix() <= self.goal_tolerance
        new_targets = np.flatnonzero(
            (~self.visited) & reached.any(axis=0)
        )

        for j in new_targets:
            robot = int(np.flatnonzero(reached[:, j])[0])
            self.visited[j] = True
            self.first_visitor[j] = robot
            self.visit_times[j] = self.elapsed

        return new_targets.tolist()

    def info(self):
        success = bool(
            self.visited.all()
            and self.collision_pair is None
            and not self.boundary
        )
        return {
            "task_version": self.task_version,
            "reset_version": self.reset_version,
            "scenario": self.current_scenario,
            "curriculum_stage": self.episode_curriculum_stage,
            "team_success": success,
            "targets_visited": int(self.visited.sum()),
            "target_count": self.num_targets,
            "coverage": float(self.visited.mean()),
            "visited_targets": self.visited.tolist(),
            "first_visitor": [
                None if i < 0 else int(i)
                for i in self.first_visitor
            ],
            "target_visit_times_seconds": [
                None if np.isnan(t) else float(t)
                for t in self.visit_times
            ],
            "new_target_ids": list(self.new_target_ids),
            "new_targets_count": len(self.new_target_ids),
            "collision_pair": self.collision_pair,
            "boundary_violation": self.boundary,
            "timeout": self.timeout,
            "control_steps": self.steps,
            "simulation_seconds": self.elapsed,
            "completion_time_seconds": (
                float(self.visit_times.max()) if success else None
            ),
            "nearest_robot_distances_m": (
                self.distance_matrix().min(axis=0).tolist()
            ),
            "path_lengths_m": self.path_lengths.tolist(),
            "total_team_distance_m": float(self.path_lengths.sum()),
            "progress_m": self.progress_m,
            "progress_target_ids": list(self.progress_target_ids),
            "reward_terms": dict(self.reward_terms),
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        scenario = (options or {}).get(
            "scenario", self.default_scenario
        )

        self.current_scenario = scenario
        self.episode_curriculum_stage = None
        if scenario == "curriculum_parallel":
            stage = (options or {}).get("curriculum_stage", self.curriculum_stage)
            if isinstance(stage, bool) or stage not in (1, 2, 3, 4):
                raise ValueError("curriculum_stage must be 1, 2, 3, or 4.")
            self.episode_curriculum_stage = int(stage)

        if scenario == "parallel":
            self.positions = np.array([
                [-3.0, -2.0], [-3.0, 0.0], [-3.0, 2.0]
            ])
            self.targets = np.array([
                [3.0, -2.0], [3.0, 0.0], [3.0, 2.0]
            ])
            self.headings = np.array([0.0, 0.6, -0.6])

        elif scenario in ("random_parallel", "random_heading", "curriculum_parallel"):
            lanes = np.array([-2.0, 0.0, 2.0])
            self.positions = np.column_stack([
                self.np_random.uniform(-3.5, -2.5, self.n),
                lanes + self.np_random.uniform(-0.25, 0.25, self.n),
            ])
            self.targets = np.column_stack([
                self.np_random.uniform(2.5, 3.5, self.num_targets),
                lanes + self.np_random.uniform(
                    -0.25, 0.25, self.num_targets
                ),
            ])
            limit = math.pi if scenario == "random_heading" else 0.6
            self.headings = self.np_random.uniform(
                -limit, limit, self.n
            )
            if scenario == "curriculum_parallel" and stage < 4:
                # Generate the original layout first, preserving targets and
                # headings for a given seed. Move starts along their original
                # start-to-target lines. These pairings define geometry only:
                # they do not enforce which robot may visit which target.
                vectors = self.positions - self.targets
                unit_vectors = vectors / np.linalg.norm(
                    vectors, axis=1, keepdims=True
                )
                low, high = self.curriculum_ranges[stage]
                distances = self.np_random.uniform(low, high, self.n)
                self.positions = self.targets + unit_vectors * distances[:, None]

        else:
            raise ValueError(f"Unknown scenario: {scenario}")

        self.visited = np.zeros(self.num_targets, dtype=bool)
        self.first_visitor = np.full(self.num_targets, -1, dtype=int)
        self.visit_times = np.full(self.num_targets, np.nan)
        self.path_lengths = np.zeros(self.n)

        self.steps = 0
        self.elapsed = 0.0
        self.collision_pair = None
        self.boundary = False
        self.timeout = False
        self.done = False
        self.new_target_ids = []
        self.progress_m = 0.0
        self.progress_target_ids = []
        self.reward_terms = {
            "progress": 0.0,
            "visits": 0.0,
            "completion": 0.0,
            "time": 0.0,
            "failure": 0.0,
        }

        if np.any(self.distance_matrix() <= self.goal_tolerance):
            raise ValueError("Initial robot positions overlap targets.")

        if self.collision() is not None:
            raise ValueError("Initial robots overlap.")
        if np.any(np.abs(self.positions) + self.radius > self.half_size):
            raise ValueError("Initial robot lies outside the warehouse.")

        self.world.reset()
        self.sync_scene()
        return self.observation(), self.info()

    def step(self, action):
        if self.done:
            raise RuntimeError("Episode finished: call reset() first.")

        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.action_space.shape:
            raise ValueError(f"Expected shape {self.action_space.shape}")
        if not np.isfinite(action).all():
            raise ValueError("Actions must be finite.")

        commands = np.clip(action, -1, 1).reshape(self.n, 2)
        speeds = (commands[:, 0] + 1) * 0.5 * self.max_speed
        turns = commands[:, 1] * self.max_turn

        # Freeze the target set BEFORE movement and visitation updates.
        open_at_start = (~self.visited).copy()
        distances_before = self.distance_matrix()
        self.progress_target_ids = np.flatnonzero(
            open_at_start
        ).tolist()

        old_time = self.elapsed
        self.new_target_ids = []

        for _ in range(self.substeps):
            previous = self.positions.copy()

            self.positions[:, 0] += (
                speeds * np.cos(self.headings) * self.physics_dt
            )
            self.positions[:, 1] += (
                speeds * np.sin(self.headings) * self.physics_dt
            )
            self.headings = self.wrap(
                self.headings + turns * self.physics_dt
            )

            self.path_lengths += np.linalg.norm(
                self.positions - previous, axis=1
            )
            self.elapsed += self.physics_dt

            self.new_target_ids.extend(self.update_visits())
            self.collision_pair = self.collision()
            self.boundary = bool(np.any(
                np.abs(self.positions) + self.radius > self.half_size
            ))

            self.sync_scene()
            self.world.step(render=False)

            if (
                self.collision_pair is not None
                or self.boundary
                or self.visited.all()
            ):
                break

        self.steps += 1

        # Newly visited targets remain in open_at_start for this step.
        self.progress_m = self.collective_progress(
            distances_before,
            self.distance_matrix(),
            open_at_start,
        )

        failure = self.collision_pair is not None or self.boundary
        success = bool(self.visited.all() and not failure)

        self.reward_terms = {
            "progress": self.progress_weight * self.progress_m,
            "visits": self.visit_bonus * len(self.new_target_ids),
            "completion": self.completion_bonus if success else 0.0,
            "time": -self.time_cost_per_second * (
                self.elapsed - old_time
            ),
            "failure": -self.failure_penalty if failure else 0.0,
        }
        reward = float(sum(self.reward_terms.values()))

        terminated = bool(failure or success)
        truncated = bool(
            self.steps >= self.max_steps and not terminated
        )
        self.timeout = truncated
        self.done = terminated or truncated

        return (
            self.observation(),
            reward,
            terminated,
            truncated,
            self.info(),
        )

    def baseline_action(self):
        """Assign distinct robots to open targets by minimum total distance.

        This is a baseline controller, not enforced target ownership.
        It does not include a collision-avoidance planner.
        """
        commands = np.tile(
            [-1.0, 0.0], (self.n, 1)
        ).astype(np.float32)
        open_targets = np.flatnonzero(~self.visited)

        if len(open_targets) == 0:
            return commands.reshape(-1)

        distances = self.distance_matrix()
        assignments = itertools.permutations(
            range(self.n), len(open_targets)
        )
        chosen = min(
            assignments,
            key=lambda robots: sum(
                distances[i, j]
                for i, j in zip(robots, open_targets)
            ),
        )

        for i, j in zip(chosen, open_targets):
            delta = self.targets[j] - self.positions[i]
            distance = float(np.linalg.norm(delta))
            error = float(self.wrap(
                math.atan2(delta[1], delta[0]) - self.headings[i]
            ))
            speed = (
                min(self.max_speed, distance)
                * max(0.0, math.cos(error))
            )
            turn = np.clip(2 * error, -self.max_turn, self.max_turn)
            commands[i] = [
                2 * speed / self.max_speed - 1,
                turn / self.max_turn,
            ]

        return commands.reshape(-1)


def rollout(env, scenario, seed, model=None, *, curriculum_stage=None):
    options = {"scenario": scenario}
    if curriculum_stage is not None:
        options["curriculum_stage"] = curriculum_stage
    observation, _ = env.reset(seed=seed, options=options)
    initial = {
        "starts": env.positions.tolist(),
        "targets": env.targets.tolist(),
        "headings": env.headings.tolist(),
    }
    total_reward = 0.0
    term_totals = {key: 0.0 for key in env.reward_terms}

    while True:
        if model is None:
            action = env.baseline_action()
        else:
            action, _ = model.predict(
                observation, deterministic=True
            )

        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        for key, value in info["reward_terms"].items():
            term_totals[key] += value

        if terminated or truncated:
            assert np.isclose(total_reward, sum(term_totals.values()))
            return {
                "seed": seed,
                "initial_state": initial,
                **info,
                "episode_reward": float(total_reward),
                "episode_reward_terms": term_totals,
            }


def summarize(rows):
    successful = [r for r in rows if r["team_success"]]
    return {
        "episodes": len(rows),
        "team_success_count": len(successful),
        "mean_targets_visited": float(np.mean([
            r["targets_visited"] for r in rows
        ])),
        "collision_count": sum(
            r["collision_pair"] is not None for r in rows
        ),
        "boundary_count": sum(r["boundary_violation"] for r in rows),
        "timeout_count": sum(r["timeout"] for r in rows),
        "mean_completion_time_success_s": (
            float(np.mean([
                r["completion_time_seconds"] for r in successful
            ]))
            if successful else None
        ),
        "mean_total_team_distance_m": float(np.mean([
            r["total_team_distance_m"] for r in rows
        ])),
        "mean_episode_reward": float(np.mean([
            r["episode_reward"] for r in rows
        ])),
    }


def run_semantic_checks(env):
    stop = np.tile([-1.0, 0.0], env.n).astype(np.float32)

    # Controlled placements verify rules, not navigation trajectories.
    env.reset(seed=42, options={"scenario": "parallel"})
    env.positions[1] = env.targets[0].copy()
    env.sync_scene()

    _, _, terminated, truncated, info = env.step(stop)
    assert info["visited_targets"] == [True, False, False]
    assert info["first_visitor"] == [1, None, None]
    assert info["new_targets_count"] == 1
    assert info["reward_terms"]["visits"] == 5.0
    assert not terminated and not truncated
    print("PASS: R1 can visit target A", flush=True)

    env.headings[1] = 0.0
    before = env.positions[1].copy()
    command = stop.reshape(env.n, 2).copy()
    command[1] = [1.0, 0.0]
    env.step(command.reshape(-1))
    assert np.linalg.norm(env.positions[1] - before) > 0
    assert env.visited[0]
    print("PASS: robots remain movable after visits", flush=True)

    env.positions[1] = [-3.0, 0.0]
    env.positions[0] = env.targets[0].copy()
    env.sync_scene()
    _, _, terminated, _, info = env.step(stop)
    assert not terminated
    assert info["targets_visited"] == 1
    assert info["new_targets_count"] == 0
    assert info["reward_terms"]["visits"] == 0.0
    assert info["first_visitor"][0] == 1
    print("PASS: repeat visits earn no target bonus", flush=True)

    stationary_r0 = env.positions[0].copy()
    env.positions[1] = env.targets[1].copy()
    env.sync_scene()
    _, _, terminated, _, info = env.step(stop)
    assert info["targets_visited"] == 2
    assert not terminated

    env.positions[2] = env.targets[2].copy()
    env.sync_scene()
    obs, _, terminated, truncated, info = env.step(stop)
    assert info["team_success"] and terminated and not truncated
    assert info["targets_visited"] == 3
    assert info["first_visitor"] == [1, 1, 2]
    assert info["reward_terms"]["completion"] == 10.0
    assert np.array_equal(env.positions[0], stationary_r0)
    assert np.allclose(
        obs[4 * env.n:-1].reshape(env.num_targets, 3)[:, 2],
        [1, 1, 1],
    )
    print("PASS: collective completion with R0 stationary", flush=True)

    env.reset(seed=42)
    assert not env.visited.any()
    assert np.all(env.first_visitor == -1)
    assert np.isnan(env.visit_times).all()
    assert env.progress_m == 0.0
    print("PASS: reset clears visitation and reward state", flush=True)

    # Collision and final visit on the same substep: failure wins.
    env.reset(seed=42, options={"scenario": "parallel"})
    env.positions[0] = env.targets[0].copy()
    env.positions[1] = env.targets[1].copy()
    env.step(stop)
    env.positions[1] = env.targets[2].copy()
    env.positions[2] = env.targets[2].copy()
    env.sync_scene()
    _, _, terminated, truncated, info = env.step(stop)
    assert info["targets_visited"] == 3
    assert info["collision_pair"] == [1, 2]
    assert not info["team_success"]
    assert info["reward_terms"]["completion"] == 0.0
    assert info["reward_terms"]["failure"] == -20.0
    assert terminated and not truncated
    print("PASS: collision overrides completion bonus", flush=True)

    env.reset(seed=42)
    env.positions[0] = [4.8, -2.0]
    env.sync_scene()
    _, _, terminated, truncated, info = env.step(stop)
    assert info["boundary_violation"]
    assert terminated and not truncated
    assert not info["team_success"]
    print("PASS: boundary violation terminates as failure", flush=True)

    env.reset(seed=42)
    for _ in range(env.max_steps):
        _, _, terminated, truncated, info = env.step(stop)
        if terminated or truncated:
            break
    assert truncated and not terminated
    assert info["timeout"] and info["targets_visited"] == 0
    print("PASS: stationary team reaches time limit", flush=True)

    first, _ = env.reset(seed=123)
    repeated, _ = env.reset(seed=123)
    different, _ = env.reset(seed=124)
    assert np.array_equal(first, repeated)
    assert not np.array_equal(first, different)
    print("PASS: randomized resets are reproducible", flush=True)


def run_reward_checks(env):
    stop = np.tile([-1.0, 0.0], env.n).astype(np.float32)
    forward = np.tile([1.0, 0.0], env.n).astype(np.float32)

    # Each robot moves 0.04 m directly toward a distinct nearest target.
    env.reset(seed=42, options={"scenario": "parallel"})
    env.headings[:] = 0.0
    _, reward, terminated, truncated, info = env.step(forward)
    assert not terminated and not truncated
    assert np.isclose(info["progress_m"], 0.12, atol=1e-6)
    assert np.isclose(info["reward_terms"]["progress"], 0.24, atol=1e-6)
    assert np.isclose(reward, 0.23, atol=1e-6)
    print("PASS: approaching targets gives positive progress", flush=True)

    env.reset(seed=42, options={"scenario": "parallel"})
    env.headings[:] = math.pi
    _, reward, _, _, info = env.step(forward)
    assert np.isclose(info["progress_m"], -0.12, atol=1e-6)
    assert np.isclose(reward, -0.25, atol=1e-6)
    print("PASS: retreating gives negative progress", flush=True)

    env.reset(seed=42, options={"scenario": "parallel"})
    _, reward, _, _, info = env.step(stop)
    assert np.isclose(info["progress_m"], 0.0)
    assert np.isclose(reward, -0.01)
    print("PASS: stationary team gets only the time cost", flush=True)

    # A robot moves from 0.23 m to 0.19 m from A.
    # Its first visit must not erase A from this step's progress calculation.
    env.reset(seed=42, options={"scenario": "parallel"})
    env.positions[0] = env.targets[0] - np.array([0.23, 0.0])
    env.headings[0] = 0.0
    env.sync_scene()
    before = env.distance_matrix().min(axis=0)
    command = stop.reshape(env.n, 2).copy()
    command[0] = [1.0, 0.0]

    _, reward, terminated, truncated, info = env.step(command.reshape(-1))
    after = env.distance_matrix().min(axis=0)
    expected = float(np.sum(before - after))

    assert not terminated and not truncated
    assert info["visited_targets"] == [True, False, False]
    assert info["new_targets_count"] == 1
    assert info["progress_target_ids"] == [0, 1, 2]
    assert np.isclose(before[0] - after[0], 0.04, atol=1e-6)
    assert np.isclose(info["progress_m"], expected)
    assert np.isclose(reward, 2 * expected + 5 - 0.01)
    print("PASS: first visit retains actual distance progress", flush=True)

    # On the following step A is excluded. Other open targets may
    # still receive progress from this robot, which is intentional.
    before = env.distance_matrix().min(axis=0)
    _, reward, _, _, info = env.step(command.reshape(-1))
    after = env.distance_matrix().min(axis=0)
    expected = float(np.sum((before - after)[[1, 2]]))

    assert info["progress_target_ids"] == [1, 2]
    assert info["new_targets_count"] == 0
    assert info["reward_terms"]["visits"] == 0.0
    assert np.isclose(info["progress_m"], expected)
    assert np.isclose(reward, 2 * expected - 0.01)
    print("PASS: previously visited targets contribute no progress", flush=True)

    # Numerical checks isolate nearest-robot switching and target counting.
    before = np.array([
        [1.0, 4.0, 8.0],
        [2.0, 3.0, 7.0],
        [5.0, 6.0, 9.0],
    ])
    after = np.array([
        [1.2, 4.0, 8.0],
        [0.8, 2.5, 7.0],
        [5.0, 6.0, 9.0],
    ])
    mask = np.array([True, True, False])
    assert np.isclose(
        env.collective_progress(before, after, mask), 0.7
    )
    assert np.isclose(
        env.collective_progress(after, before, mask), -0.7
    )
    assert env.collective_progress(
        before, after, np.zeros(3, dtype=bool)
    ) == 0.0
    print("PASS: nearest robot can change without double counting", flush=True)

    before = np.array([[1.0], [2.0], [3.0]])
    after = before - 0.1
    assert np.isclose(
        env.collective_progress(
            before, after, np.array([True])
        ),
        0.1,
    )
    print("PASS: three approaching robots count one target once", flush=True)


def run_curriculum_checks(env):
    """Check geometry, reproducibility, state clearing and stage-4 equivalence."""
    for stage in (1, 2, 3, 4):
        for seed in range(30000, 30020):
            original, _ = env.reset(seed=seed, options={"scenario": "random_parallel"})
            targets = env.targets.copy()
            headings = env.headings.copy()
            options = {"scenario": "curriculum_parallel", "curriculum_stage": stage}
            obs, info = env.reset(seed=seed, options=options)
            assert env.observation_space.contains(obs)
            assert not env.visited.any()
            assert np.all(env.first_visitor == -1)
            assert np.isnan(env.visit_times).all()
            assert np.all(env.path_lengths == 0)
            assert env.steps == 0 and env.elapsed == 0
            assert env.progress_m == 0 and not env.done
            assert all(value == 0 for value in env.reward_terms.values())
            assert env.collision() is None
            assert np.all(np.abs(env.positions) + env.radius <= env.half_size)
            assert np.all(env.distance_matrix() > env.goal_tolerance)
            assert np.array_equal(targets, env.targets)
            assert np.array_equal(headings, env.headings)
            assert info["curriculum_stage"] == stage
            if stage < 4:
                low, high = env.curriculum_ranges[stage]
                distances = np.linalg.norm(env.positions - env.targets, axis=1)
                assert np.all(distances >= low - 1e-12)
                assert np.all(distances <= high + 1e-12)
            else:
                assert np.array_equal(obs, original)
            repeated, _ = env.reset(seed=seed, options=options)
            assert np.array_equal(obs, repeated)
        print(f"PASS: curriculum stage {stage}, 20 seeded geometry checks", flush=True)

    # Verify that default-stage selection works, and old evaluation resets
    # remain independent of the chosen training stage.
    previous_scenario = env.default_scenario
    previous_stage = env.curriculum_stage
    try:
        env.default_scenario = "curriculum_parallel"
        env.set_curriculum_stage(2)
        obs, _ = env.reset(seed=123)
        explicit, _ = env.reset(seed=123, options={
            "scenario": "curriculum_parallel", "curriculum_stage": 2
        })
        assert np.array_equal(obs, explicit)
        fixed, _ = env.reset(seed=123, options={"scenario": "parallel"})
        env.set_curriculum_stage(3)
        repeated, _ = env.reset(seed=123, options={"scenario": "parallel"})
        assert np.array_equal(fixed, repeated)
    finally:
        env.default_scenario = previous_scenario
        env.set_curriculum_stage(previous_stage)
    print("PASS: training stage does not alter original evaluation scenarios", flush=True)


def main():
    env = CentralNavigationEnv(scenario="random_heading")
    check_env(env, warn=True)
    print("PASS: Gymnasium/SB3 interface, 22 observations", flush=True)

    run_semantic_checks(env)
    run_reward_checks(env)
    run_curriculum_checks(env)

    results = {}
    for scenario, seeds in (
        ("parallel", [42]),
        ("random_parallel", range(10000, 10020)),
        ("random_heading", range(20000, 20020)),
    ):
        rows = [rollout(env, scenario, seed) for seed in seeds]
        results[scenario] = {
            "summary": summarize(rows),
            "episodes": rows,
        }
        print(
            f"BASELINE | {scenario} | "
            f"{json.dumps(results[scenario]['summary'])}",
            flush=True,
        )

    for stage in (1, 2, 3, 4):
        rows = [
            rollout(env, "curriculum_parallel", seed, curriculum_stage=stage)
            for seed in range(30000, 30020)
        ]
        name = f"curriculum_stage_{stage}"
        results[name] = {"summary": summarize(rows), "episodes": rows}
        print(f"BASELINE | {name} | {json.dumps(results[name]['summary'])}", flush=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output = (
        Path(__file__).resolve().parent
        / "outputs/collective_curriculum_check"
        / stamp
    )
    output.mkdir(parents=True, exist_ok=False)

    report = {
        "task_version": env.task_version,
        "reset_version": env.reset_version,
        "curriculum_checks_passed": True,
        "curriculum_ranges_m": env.curriculum_ranges,
        "semantic_checks_passed": True,
        "reward_checks_passed": True,
        "reward_coefficients": {
            "progress": env.progress_weight,
            "visit": env.visit_bonus,
            "completion": env.completion_bonus,
            "time_per_second": env.time_cost_per_second,
            "failure": env.failure_penalty,
        },
        "baseline_results": results,
    }
    (output / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )

    # Changing reward should not change this deterministic baseline's actions.
    for scenario, data in results.items():
        summary = data["summary"]
        assert summary["team_success_count"] == summary["episodes"], (
            f"Baseline regression in {scenario}: {summary}"
        )

    env.close()
    print("\nALL COLLECTIVE CURRICULUM CHECKS PASSED", flush=True)
    print(f"Results: {output / 'results.json'}", flush=True)


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except BaseException:
        exit_code = 1
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        try:
            simulation_app.close()
        finally:
            os._exit(exit_code)