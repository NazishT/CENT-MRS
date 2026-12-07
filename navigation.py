"""CENT-MRS: collective target visitation in an open warehouse.

Three centrally controlled unicycle robots visit three shared targets.
Any robot may visit any target. Each target counts once.
Robots remain movable after visits.

This stage verifies task semantics before PPO training.
Reward: first visits + completion - elapsed time - failures.
Distance-progress shaping is not enabled yet.

Old assigned-goal checkpoints and training/evaluation scripts are
not compatible with this task interface.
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
    ):
        super().__init__()

        if observation_mode != "collective":
            raise ValueError(
                "This environment uses collective target visitation. "
                "Use observation_mode='collective'; old policies are "
                "not compatible."
            )

        self.default_scenario = scenario
        self.observation_mode = observation_mode
        self.task_version = "collective_visitation_v1"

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

        self.visit_bonus = 5.0
        self.completion_bonus = 10.0
        self.time_cost_per_second = 0.1
        self.failure_penalty = 20.0

        self.action_space = spaces.Box(
            -1.0, 1.0,
            shape=(2 * self.n,),
            dtype=np.float32,
        )

        # Robot block: x/5, y/5, cos(theta), sin(theta), for each robot.
        # Target block: x/5, y/5, visited, for each target.
        # Final scalar: remaining control-step budget.
        # Total: 3*4 + 3*3 + 1 = 22.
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

        # Shared targets use the same color; colors imply no ownership.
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

    @staticmethod
    def wrap(angle):
        return np.arctan2(np.sin(angle), np.cos(angle))

    def distance_matrix(self):
        # Rows: robots. Columns: targets.
        return np.linalg.norm(
            self.positions[:, None, :]
            - self.targets[None, :, :],
            axis=2,
        )

    def observation(self):
        robot_state = np.column_stack([
            self.positions / self.half_size,
            np.cos(self.headings),
            np.sin(self.headings),
        ]).reshape(-1)

        target_state = np.column_stack([
            self.targets / self.half_size,
            self.visited.astype(float),
        ]).reshape(-1)

        remaining = max(0.0, 1.0 - self.steps / self.max_steps)

        return np.concatenate([
            robot_state,
            target_state,
            [remaining],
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
            # Deterministic bookkeeping if several robots reach together.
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
            # Visited targets can be far away after a robot leaves.
            # These distances are not a coverage measure.
            "nearest_robot_distances_m": (
                self.distance_matrix().min(axis=0).tolist()
            ),
            "path_lengths_m": self.path_lengths.tolist(),
            "total_team_distance_m": float(self.path_lengths.sum()),
            "reward_terms": dict(self.reward_terms),
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        scenario = (options or {}).get(
            "scenario", self.default_scenario
        )

        if scenario == "parallel":
            self.positions = np.array([
                [-3.0, -2.0], [-3.0, 0.0], [-3.0, 2.0]
            ])
            self.targets = np.array([
                [3.0, -2.0], [3.0, 0.0], [3.0, 2.0]
            ])
            self.headings = np.array([0.0, 0.6, -0.6])

        elif scenario in ("random_parallel", "random_heading"):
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
        self.reward_terms = {
            "visits": 0.0,
            "completion": 0.0,
            "time": 0.0,
            "failure": 0.0,
        }

        # Current layouts intentionally start outside all target regions.
        if np.any(self.distance_matrix() <= self.goal_tolerance):
            raise ValueError("Initial robot positions overlap targets.")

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

        old_time = self.elapsed
        self.new_target_ids = []

        for _ in range(self.substeps):
            previous = self.positions.copy()

            # Every robot remains movable, including previous visitors.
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

        failure = self.collision_pair is not None or self.boundary
        success = bool(self.visited.all() and not failure)

        # Verification-stage reward. No distance-progress term yet.
        self.reward_terms = {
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
        """Simple centralized assignment controller for smoke checks.

        Assign distinct robots to open targets by minimum total straight-line
        distance. This is a baseline policy, not a task ownership constraint
        and not a collision-avoidance planner.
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


def rollout(env, scenario, seed, model=None):
    observation, _ = env.reset(
        seed=seed, options={"scenario": scenario}
    )
    initial = {
        "starts": env.positions.tolist(),
        "targets": env.targets.tolist(),
        "headings": env.headings.tolist(),
    }
    total_reward = 0.0

    while True:
        if model is None:
            action = env.baseline_action()
        else:
            action, _ = model.predict(
                observation, deterministic=True
            )

        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        if terminated or truncated:
            return {
                "seed": seed,
                "initial_state": initial,
                **info,
                "episode_reward": float(total_reward),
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
    }


def run_semantic_checks(env):
    stop = np.tile([-1.0, 0.0], env.n).astype(np.float32)

    # These controlled placements test task rules, not physical routes.
    env.reset(seed=42, options={"scenario": "parallel"})

    # R1 visits A, which was formerly R0's assigned goal.
    env.positions[1] = env.targets[0].copy()
    env.sync_scene()
    _, _, terminated, truncated, info = env.step(stop)
    assert info["visited_targets"] == [True, False, False]
    assert info["first_visitor"] == [1, None, None]
    assert info["new_targets_count"] == 1
    assert info["reward_terms"]["visits"] == 5.0
    assert not terminated and not truncated
    print("PASS: R1 can visit target A", flush=True)

    # R1 is still free to move.
    env.headings[1] = 0.0
    before = env.positions[1].copy()
    command = stop.reshape(env.n, 2).copy()
    command[1] = [1.0, 0.0]
    env.step(command.reshape(-1))
    assert np.linalg.norm(env.positions[1] - before) > 0
    assert env.visited[0]
    print("PASS: robots remain movable after visits", flush=True)

    # Move R1 away before placing R0 at A to avoid a collision.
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

    # Keep R0 stationary at A while R1 visits B and R2 visits C.
    stationary_r0 = env.positions[0].copy()
    env.positions[1] = env.targets[1].copy()
    env.sync_scene()
    _, _, terminated, _, info = env.step(stop)
    assert info["targets_visited"] == 2
    assert not terminated

    env.positions[2] = env.targets[2].copy()
    env.sync_scene()
    obs, _, terminated, truncated, info = env.step(stop)
    assert info["team_success"]
    assert terminated and not truncated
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
    print("PASS: reset clears visitation history", flush=True)

    # Final visit and collision on the same substep: failure wins.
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
    assert terminated and not truncated
    print("PASS: collision overrides final-target success", flush=True)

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


def main():
    env = CentralNavigationEnv(scenario="random_heading")

    check_env(env, warn=True)
    print("PASS: Gymnasium/SB3 interface, 22 observations", flush=True)

    run_semantic_checks(env)

    # Smoke-check the simple controller in the existing layouts.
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

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output = (
        Path(__file__).resolve().parent
        / "outputs/collective_visitation_check"
        / stamp
    )
    output.mkdir(parents=True, exist_ok=False)

    report = {
        "task_version": env.task_version,
        "semantic_checks_passed": True,
        "reward_stage": "visit bonuses only; progress shaping deferred",
        "baseline_results": results,
    }
    (output / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )

    env.close()
    print("\nALL COLLECTIVE SEMANTIC CHECKS PASSED", flush=True)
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
            # Preserve the intended status if close raises SystemExit.
            os._exit(exit_code)