"""CENT-MRS centralized three-robot navigation.

Scenarios:
    parallel: fixed starts, goals, and headings
    random_parallel: randomized parallel positions and limited headings
    random_heading: randomized parallel positions and full-range headings
    head_on: deliberate collision-detection scenario

Observation modes:
    legacy: original 21-value observation, compatible with existing models
    goal_relative: 27 values with scaled geometry and body-frame goal offsets

Motion is kinematic. Collision detection is geometric.
"""

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

import json
import math
import sys
import traceback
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
        observation_mode="legacy",
    ):
        super().__init__()

        self.default_scenario = scenario
        self.n = 3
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

        self.action_space = spaces.Box(
            -1.0,
            1.0,
            shape=(2 * self.n,),
            dtype=np.float32,
        )
        self.set_observation_mode(observation_mode)

        self.world = World(
            stage_units_in_meters=1.0,
            physics_dt=self.physics_dt,
            rendering_dt=self.physics_dt,
        )
        self.world.scene.add_default_ground_plane()

        stage = self.world.stage
        self.robot_handles = []
        self.goal_handles = []

        colors = [
            (0.15, 0.45, 0.95),
            (0.15, 0.75, 0.30),
            (0.95, 0.35, 0.15),
        ]

        for i, color in enumerate(colors):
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

            goal = UsdGeom.Cylinder.Define(
                stage, f"/World/Goal_{i}"
            )
            goal.CreateRadiusAttr(self.goal_tolerance)
            goal.CreateHeightAttr(0.015)
            goal.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            self.goal_handles.append(goal.AddTranslateOp())

        self.world.reset()
        self.done = True

    def set_observation_mode(self, mode):
        """Select observation layout.

        Used during initialization and standalone checks.
        Do not switch modes while a model is attached.
        """
        if mode not in ("legacy", "goal_relative"):
            raise ValueError(f"Unknown observation mode: {mode}")

        self.observation_mode = mode

        low_per_robot = [
            -np.inf, -np.inf,
            -1, -1,
            -np.inf, -np.inf,
            0,
        ]
        high_per_robot = [
            np.inf, np.inf,
            1, 1,
            np.inf, np.inf,
            1,
        ]

        if mode == "goal_relative":
            low_per_robot += [-np.inf, -np.inf]
            high_per_robot += [np.inf, np.inf]

        self.observation_space = spaces.Box(
            low=np.tile(
                low_per_robot, self.n
            ).astype(np.float32),
            high=np.tile(
                high_per_robot, self.n
            ).astype(np.float32),
        )

    @staticmethod
    def wrap(angle):
        return np.arctan2(np.sin(angle), np.cos(angle))

    def sync_scene(self):
        for i, (translate, rotate) in enumerate(
            self.robot_handles
        ):
            translate.Set(
                Gf.Vec3d(
                    float(self.positions[i, 0]),
                    float(self.positions[i, 1]),
                    self.height / 2,
                )
            )
            rotate.Set(
                float(np.degrees(self.headings[i]))
            )
            self.goal_handles[i].Set(
                Gf.Vec3d(
                    float(self.goals[i, 0]),
                    float(self.goals[i, 1]),
                    0.01,
                )
            )

    def observation(self):
        delta = self.goals - self.positions
        cosine = np.cos(self.headings)
        sine = np.sin(self.headings)

        if self.observation_mode == "legacy":
            # Original layout and scaling are preserved.
            return np.column_stack([
                self.positions,
                cosine,
                sine,
                delta,
                self.arrived.astype(float),
            ]).reshape(-1).astype(np.float32)

        # Rotate goal displacement into each robot's heading frame.
        forward = (
            cosine * delta[:, 0]
            + sine * delta[:, 1]
        )
        lateral = (
            -sine * delta[:, 0]
            + cosine * delta[:, 1]
        )

        distance_scale = 2.0 * self.half_size

        # Nine values per robot:
        # x/5, y/5, cos(theta), sin(theta), dx/10, dy/10,
        # arrived, forward/10, lateral/10.
        return np.column_stack([
            self.positions / self.half_size,
            cosine,
            sine,
            delta / distance_scale,
            self.arrived.astype(float),
            forward / distance_scale,
            lateral / distance_scale,
        ]).reshape(-1).astype(np.float32)

    def collision(self):
        for i in range(self.n):
            for j in range(i + 1, self.n):
                separation = np.linalg.norm(
                    self.positions[i] - self.positions[j]
                )
                if separation <= 2 * self.radius:
                    return [i, j]
        return None

    def info(self):
        return {
            "team_success": bool(
                self.arrived.all()
                and self.collision_pair is None
                and not self.boundary
            ),
            "robots_reached": int(self.arrived.sum()),
            "collision_pair": self.collision_pair,
            "boundary_violation": self.boundary,
            "timeout": self.timeout,
            "control_steps": self.steps,
            "simulation_seconds": self.elapsed,
            "final_goal_distances_m": np.linalg.norm(
                self.goals - self.positions, axis=1
            ).tolist(),
            "path_lengths_m": self.path_lengths.tolist(),
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        scenario = (options or {}).get(
            "scenario", self.default_scenario
        )

        if scenario == "parallel":
            self.positions = np.array([
                [-3.0, -2.0],
                [-3.0, 0.0],
                [-3.0, 2.0],
            ])
            self.goals = np.array([
                [3.0, -2.0],
                [3.0, 0.0],
                [3.0, 2.0],
            ])
            self.headings = np.array([0.0, 0.6, -0.6])

        elif scenario in (
            "random_parallel",
            "random_heading",
        ):
            lanes = np.array([-2.0, 0.0, 2.0])

            self.positions = np.column_stack([
                self.np_random.uniform(-3.5, -2.5, self.n),
                lanes + self.np_random.uniform(
                    -0.25, 0.25, self.n
                ),
            ])
            self.goals = np.column_stack([
                self.np_random.uniform(2.5, 3.5, self.n),
                lanes + self.np_random.uniform(
                    -0.25, 0.25, self.n
                ),
            ])

            heading_limit = (
                math.pi
                if scenario == "random_heading"
                else 0.6
            )
            self.headings = self.np_random.uniform(
                -heading_limit, heading_limit, self.n
            )

        elif scenario == "head_on":
            self.positions = np.array([
                [-2.0, 0.0],
                [2.0, 0.0],
                [-3.0, 3.0],
            ])
            self.goals = np.array([
                [2.0, 0.0],
                [-2.0, 0.0],
                [3.0, 3.0],
            ])
            self.headings = np.array([
                0.0, math.pi, 0.0
            ])

        else:
            raise ValueError(f"Unknown scenario: {scenario}")

        self.arrived = np.zeros(self.n, dtype=bool)
        self.path_lengths = np.zeros(self.n)
        self.steps = 0
        self.elapsed = 0.0
        self.collision_pair = None
        self.boundary = False
        self.timeout = False
        self.done = False

        self.world.reset()
        self.sync_scene()

        return self.observation(), self.info()

    def step(self, action):
        if self.done:
            raise RuntimeError(
                "Episode finished: call reset() first."
            )

        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.action_space.shape:
            raise ValueError(
                f"Expected shape {self.action_space.shape}"
            )
        if not np.isfinite(action).all():
            raise ValueError("Actions must be finite.")

        commands = np.clip(action, -1, 1).reshape(self.n, 2)
        speeds = (
            (commands[:, 0] + 1) * 0.5 * self.max_speed
        )
        turns = commands[:, 1] * self.max_turn

        old_distances = np.linalg.norm(
            self.goals - self.positions, axis=1
        )
        old_arrivals = self.arrived.copy()
        old_time = self.elapsed

        for _ in range(self.substeps):
            active = ~self.arrived
            old_positions = self.positions.copy()

            self.positions[active, 0] += (
                speeds[active]
                * np.cos(self.headings[active])
                * self.physics_dt
            )
            self.positions[active, 1] += (
                speeds[active]
                * np.sin(self.headings[active])
                * self.physics_dt
            )
            self.headings[active] = self.wrap(
                self.headings[active]
                + turns[active] * self.physics_dt
            )

            self.path_lengths += np.linalg.norm(
                self.positions - old_positions, axis=1
            )
            self.elapsed += self.physics_dt

            self.arrived |= (
                np.linalg.norm(
                    self.goals - self.positions, axis=1
                ) <= self.goal_tolerance
            )

            self.collision_pair = self.collision()
            self.boundary = bool(np.any(
                np.abs(self.positions) + self.radius
                > self.half_size
            ))

            self.sync_scene()
            self.world.step(render=False)

            if (
                self.collision_pair is not None
                or self.boundary
                or self.arrived.all()
            ):
                break

        self.steps += 1

        distances = np.linalg.norm(
            self.goals - self.positions, axis=1
        )
        progress = float(np.sum(old_distances - distances))
        new_arrivals = int(
            np.sum(self.arrived & ~old_arrivals)
        )

        reward = (
            2.0 * progress
            + 5.0 * new_arrivals
            - 0.1 * (self.elapsed - old_time)
        )

        failure = (
            self.collision_pair is not None or self.boundary
        )
        success = bool(self.arrived.all() and not failure)

        if failure:
            reward -= 20.0
        elif success:
            reward += 10.0

        terminated = bool(failure or success)
        truncated = bool(
            self.steps >= self.max_steps and not terminated
        )

        self.timeout = truncated
        self.done = terminated or truncated

        return (
            self.observation(),
            float(reward),
            terminated,
            truncated,
            self.info(),
        )

    def baseline_action(self):
        commands = np.zeros(
            (self.n, 2), dtype=np.float32
        )

        for i in range(self.n):
            if self.arrived[i]:
                commands[i, 0] = -1.0
                continue

            delta = self.goals[i] - self.positions[i]
            distance = float(np.linalg.norm(delta))
            error = float(self.wrap(
                math.atan2(delta[1], delta[0])
                - self.headings[i]
            ))

            speed = (
                min(self.max_speed, distance)
                * max(0.0, math.cos(error))
            )
            turn = np.clip(
                2 * error, -self.max_turn, self.max_turn
            )

            commands[i, 0] = (
                2 * speed / self.max_speed - 1
            )
            commands[i, 1] = turn / self.max_turn

        return commands.reshape(-1)


def rollout(env, scenario, seed, model=None):
    observation, _ = env.reset(
        seed=seed,
        options={"scenario": scenario},
    )

    initial_state = {
        "starts": env.positions.tolist(),
        "goals": env.goals.tolist(),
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

        observation, reward, terminated, truncated, info = (
            env.step(action)
        )
        total_reward += reward

        if terminated or truncated:
            return {
                "seed": seed,
                "initial_state": initial_state,
                **info,
                "episode_reward": float(total_reward),
            }


def summarize(rows):
    return {
        "episodes": len(rows),
        "team_success_count": sum(
            r["team_success"] for r in rows
        ),
        "mean_robots_reached": float(np.mean([
            r["robots_reached"] for r in rows
        ])),
        "collision_count": sum(
            r["collision_pair"] is not None for r in rows
        ),
        "boundary_count": sum(
            r["boundary_violation"] for r in rows
        ),
        "timeout_count": sum(
            r["timeout"] for r in rows
        ),
        "mean_final_goal_distances_m": np.mean([
            r["final_goal_distances_m"] for r in rows
        ], axis=0).tolist(),
    }


def main():
    """Check both interfaces using one Isaac Sim world."""
    project = Path(__file__).resolve().parent
    env = CentralNavigationEnv(
        scenario="random_heading",
        observation_mode="legacy",
    )

    # Original observation interface.
    check_env(env, warn=True)

    obs, _ = env.reset(
        seed=42, options={"scenario": "parallel"}
    )
    expected = np.column_stack([
        env.positions,
        np.cos(env.headings),
        np.sin(env.headings),
        env.goals - env.positions,
        env.arrived.astype(float),
    ]).reshape(-1).astype(np.float32)

    assert obs.shape == (21,)
    assert np.array_equal(obs, expected)
    assert env.observation_space.contains(obs)
    print("PASS: legacy 21-value interface preserved", flush=True)

    fixed = rollout(env, "parallel", 42)
    assert fixed["team_success"], fixed

    collision = rollout(env, "head_on", 42)
    assert collision["collision_pair"] == [0, 1], collision
    print("PASS: fixed goal-reaching and collision detection", flush=True)

    # No model is attached, so changing modes here is safe.
    env.set_observation_mode("goal_relative")
    check_env(env, warn=True)

    obs, _ = env.reset(seed=20000)
    assert obs.shape == (27,)
    assert env.observation_space.contains(obs)
    print("PASS: goal-relative 27-value interface", flush=True)

    # Check body-frame geometry with a goal one meter east.
    env.goals = env.positions + np.array([1.0, 0.0])
    distance_scale = 2.0 * env.half_size

    for heading, expected_offset in (
        (0.0, [1.0, 0.0]),
        (math.pi / 2, [0.0, -1.0]),
        (math.pi, [-1.0, 0.0]),
    ):
        env.headings[:] = heading
        features = env.observation().reshape(env.n, 9)
        actual = features[:, 7:9] * distance_scale

        assert np.allclose(
            actual,
            np.tile(expected_offset, (env.n, 1)),
            atol=1e-6,
        ), (heading, actual)

    print("PASS: ahead/right/behind coordinate transforms", flush=True)

    obs, _ = env.reset(seed=20000)
    delta = env.goals - env.positions
    body_offsets = (
        obs.reshape(env.n, 9)[:, 7:9] * distance_scale
    )
    assert np.allclose(
        np.linalg.norm(body_offsets, axis=1),
        np.linalg.norm(delta, axis=1),
        atol=1e-6,
    )
    print("PASS: coordinate rotation preserves distance", flush=True)

    first, _ = env.reset(seed=123)
    repeated, _ = env.reset(seed=123)
    different, _ = env.reset(seed=124)

    assert np.array_equal(first, repeated)
    assert not np.array_equal(first, different)
    print("PASS: seeded randomized resets", flush=True)

    # Check that arrival masking freezes only the arrived robot.
    env.reset(seed=42, options={"scenario": "parallel"})
    env.positions[0] = env.goals[0].copy()
    env.arrived[0] = True
    before_positions = env.positions.copy()
    before_heading = float(env.headings[0])
    env.sync_scene()

    command = np.tile(
        [1.0, 0.5], env.n
    ).astype(np.float32)
    env.step(command)

    assert np.array_equal(
        env.positions[0], before_positions[0]
    )
    assert env.headings[0] == before_heading
    assert np.all(
        np.linalg.norm(
            env.positions[1:] - before_positions[1:],
            axis=1,
        ) > 0
    )
    print("PASS: arrival masking is per robot", flush=True)

    # The observation change must not alter baseline dynamics.
    legacy_reference = fixed
    relative_fixed = rollout(env, "parallel", 42)
    assert relative_fixed == legacy_reference
    print("PASS: baseline rollout unchanged between observation modes", flush=True)

    results = {}
    for scenario, seeds in (
        ("random_parallel", range(10000, 10020)),
        ("random_heading", range(20000, 20020)),
    ):
        rows = [
            rollout(env, scenario, seed)
            for seed in seeds
        ]
        summary = summarize(rows)
        results[scenario] = {
            "summary": summary,
            "episodes": rows,
        }

        print(
            f"BASELINE | {scenario} | "
            f"success={summary['team_success_count']}/20 | "
            f"collision={summary['collision_count']} | "
            f"boundary={summary['boundary_count']} | "
            f"timeout={summary['timeout_count']}",
            flush=True,
        )

    output = project / "outputs/goal_relative_check"
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )

    for scenario, result in results.items():
        assert (
            result["summary"]["team_success_count"] == 20
        ), f"Baseline check failed for {scenario}"

    env.close()
    print("\nALL GOAL-RELATIVE CHECKS PASSED", flush=True)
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
        simulation_app.close()

    sys.exit(exit_code)