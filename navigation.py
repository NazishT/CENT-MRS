"""CENT-MRS centralized navigation environment.

Modes:
    parallel: original fixed task
    random_parallel: randomized starts, goals, and headings
    random_heading: randomized parallel positions with full-range headings
    head_on: deliberate collision-detection scenario

Running this file checks the environment and evaluates the saved fixed-task
policy against the simple controller on 20 randomized validation scenarios.

Motion remains kinematic; collision detection is geometric.
"""

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

import json
import math
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from pxr import Gf, UsdGeom
from isaacsim.core.api import World
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env


class CentralNavigationEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, scenario="parallel"):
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
            -1.0, 1.0, shape=(2 * self.n,), dtype=np.float32
        )
        low = np.tile(
            [-np.inf, -np.inf, -1, -1, -np.inf, -np.inf, 0],
            self.n,
        ).astype(np.float32)
        high = np.tile(
            [np.inf, np.inf, 1, 1, np.inf, np.inf, 1],
            self.n,
        ).astype(np.float32)
        self.observation_space = spaces.Box(low=low, high=high)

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
            root = UsdGeom.Xform.Define(stage, f"/World/Robot_{i}")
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
            nose.AddScaleOp().Set(Gf.Vec3f(0.18, 0.08, 0.06))

            goal = UsdGeom.Cylinder.Define(stage, f"/World/Goal_{i}")
            goal.CreateRadiusAttr(self.goal_tolerance)
            goal.CreateHeightAttr(0.015)
            goal.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            self.goal_handles.append(goal.AddTranslateOp())

        self.world.reset()
        self.done = True

    @staticmethod
    def wrap(angle):
        return np.arctan2(np.sin(angle), np.cos(angle))

    def sync_scene(self):
        for i, (translate, rotate) in enumerate(self.robot_handles):
            translate.Set(Gf.Vec3d(
                float(self.positions[i, 0]),
                float(self.positions[i, 1]),
                self.height / 2,
            ))
            rotate.Set(float(np.degrees(self.headings[i])))
            self.goal_handles[i].Set(Gf.Vec3d(
                float(self.goals[i, 0]),
                float(self.goals[i, 1]),
                0.01,
            ))

    def observation(self):
        return np.column_stack([
            self.positions,
            np.cos(self.headings),
            np.sin(self.headings),
            self.goals - self.positions,
            self.arrived.astype(float),
        ]).reshape(-1).astype(np.float32)

    def collision(self):
        for i in range(self.n):
            for j in range(i + 1, self.n):
                if np.linalg.norm(
                    self.positions[i] - self.positions[j]
                ) <= 2 * self.radius:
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
                [-3.0, -2.0], [-3.0, 0.0], [-3.0, 2.0]
            ])
            self.goals = np.array([
                [3.0, -2.0], [3.0, 0.0], [3.0, 2.0]
            ])
            self.headings = np.array([0.0, 0.6, -0.6])

        elif scenario in ("random_parallel", "random_heading"):
            lanes = np.array([-2.0, 0.0, 2.0])
            self.positions = np.column_stack([
                self.np_random.uniform(-3.5, -2.5, self.n),
                lanes + self.np_random.uniform(-0.25, 0.25, self.n),
            ])
            self.goals = np.column_stack([
                self.np_random.uniform(2.5, 3.5, self.n),
                lanes + self.np_random.uniform(-0.25, 0.25, self.n),
            ])
            heading_limit = (
                math.pi if scenario == "random_heading" else 0.6
            )
            self.headings = self.np_random.uniform(
                -heading_limit, heading_limit, self.n
            )

        elif scenario == "head_on":
            self.positions = np.array([
                [-2.0, 0.0], [2.0, 0.0], [-3.0, 3.0]
            ])
            self.goals = np.array([
                [2.0, 0.0], [-2.0, 0.0], [3.0, 3.0]
            ])
            self.headings = np.array([0.0, math.pi, 0.0])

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
            raise RuntimeError("Episode finished: call reset() first.")

        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.action_space.shape:
            raise ValueError(f"Expected shape {self.action_space.shape}")
        if not np.isfinite(action).all():
            raise ValueError("Actions must be finite.")

        commands = np.clip(action, -1, 1).reshape(self.n, 2)
        speeds = (commands[:, 0] + 1) * 0.5 * self.max_speed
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
                speeds[active] * np.cos(self.headings[active])
                * self.physics_dt
            )
            self.positions[active, 1] += (
                speeds[active] * np.sin(self.headings[active])
                * self.physics_dt
            )
            self.headings[active] = self.wrap(
                self.headings[active] + turns[active] * self.physics_dt
            )
            self.path_lengths += np.linalg.norm(
                self.positions - old_positions, axis=1
            )
            self.elapsed += self.physics_dt
            self.arrived |= np.linalg.norm(
                self.goals - self.positions, axis=1
            ) <= self.goal_tolerance

            self.collision_pair = self.collision()
            self.boundary = bool(np.any(
                np.abs(self.positions) + self.radius > self.half_size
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
        distances = np.linalg.norm(self.goals - self.positions, axis=1)
        progress = float(np.sum(old_distances - distances))
        new_arrivals = int(np.sum(self.arrived & ~old_arrivals))
        reward = (
            2.0 * progress
            + 5.0 * new_arrivals
            - 0.1 * (self.elapsed - old_time)
        )

        failure = self.collision_pair is not None or self.boundary
        success = bool(self.arrived.all() and not failure)
        if failure:
            reward -= 20.0
        elif success:
            reward += 10.0

        terminated = bool(failure or success)
        truncated = bool(self.steps >= self.max_steps and not terminated)
        self.timeout = truncated
        self.done = terminated or truncated
        return (
            self.observation(), float(reward),
            terminated, truncated, self.info(),
        )

    def baseline_action(self):
        commands = np.zeros((self.n, 2), dtype=np.float32)
        for i in range(self.n):
            if self.arrived[i]:
                commands[i, 0] = -1.0
                continue
            delta = self.goals[i] - self.positions[i]
            distance = float(np.linalg.norm(delta))
            error = float(self.wrap(
                math.atan2(delta[1], delta[0]) - self.headings[i]
            ))
            speed = (
                min(self.max_speed, distance)
                * max(0.0, math.cos(error))
            )
            turn = np.clip(2 * error, -self.max_turn, self.max_turn)
            commands[i, 0] = 2 * speed / self.max_speed - 1
            commands[i, 1] = turn / self.max_turn
        return commands.reshape(-1)


def rollout(env, scenario, seed, model=None):
    observation, _ = env.reset(
        seed=seed, options={"scenario": scenario}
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
            action, _ = model.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, info = env.step(action)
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
        "team_success_count": sum(r["team_success"] for r in rows),
        "mean_robots_reached": float(np.mean([
            r["robots_reached"] for r in rows
        ])),
        "collision_count": sum(
            r["collision_pair"] is not None for r in rows
        ),
        "boundary_count": sum(r["boundary_violation"] for r in rows),
        "timeout_count": sum(r["timeout"] for r in rows),
        "mean_final_goal_distances_m": np.mean([
            r["final_goal_distances_m"] for r in rows
        ], axis=0).tolist(),
    }


def main():
    project = Path(__file__).resolve().parent
    checkpoint = project / "outputs/ppo_parallel_300k/model.zip"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    env = CentralNavigationEnv()
    check_env(env, warn=True)
    print("PASS: environment interface", flush=True)

    fixed = rollout(env, "parallel", 42)
    assert fixed["team_success"], fixed

    collision = rollout(env, "head_on", 42)
    assert collision["collision_pair"] == [0, 1], collision

    first, _ = env.reset(
        seed=123, options={"scenario": "random_parallel"}
    )
    repeated, _ = env.reset(
        seed=123, options={"scenario": "random_parallel"}
    )
    different, _ = env.reset(
        seed=124, options={"scenario": "random_parallel"}
    )
    assert np.array_equal(first, repeated)
    assert not np.array_equal(first, different)
    assert env.observation_space.contains(different)
    print("PASS: original scenarios and randomized resets", flush=True)

    # Validate the new scenario before using it for PPO training.
    recovery_rows = []
    for seed in range(20000, 20020):
        recovery = rollout(env, "random_heading", seed)
        recovery_rows.append(recovery)
        print(
            f"Heading baseline | seed={seed} | "
            f"arrivals={recovery['robots_reached']}/3 | "
            f"success={recovery['team_success']} | "
            f"collision={recovery['collision_pair']} | "
            f"boundary={recovery['boundary_violation']} | "
            f"time={recovery['simulation_seconds']:.2f}s",
            flush=True,
        )

    recovery_summary = summarize(recovery_rows)
    recovery_output = project / "outputs/random_heading_check"
    recovery_output.mkdir(parents=True, exist_ok=True)
    (recovery_output / "results.json").write_text(
        json.dumps({
            "scenario": "random_heading",
            "controller": "baseline",
            "validation_seeds": list(range(20000, 20020)),
            "summary": recovery_summary,
            "episodes": recovery_rows,
        }, indent=2) + "\n"
    )

    print("\nHEADING BASELINE SUMMARY", flush=True)
    print(json.dumps(recovery_summary, indent=2), flush=True)

    assert recovery_summary["team_success_count"] == 20, (
        "Heading baseline did not pass all 20 scenarios. "
        "Inspect outputs/random_heading_check/results.json before training."
    )
    print("PASS: full-range heading baseline, 20/20", flush=True)

    # These seeds are a development/validation set, not a final paper test set.
    seeds = list(range(10000, 10020))
    baseline_rows = []
    policy_rows = []
    model = PPO.load(str(checkpoint), device="cpu")

    for index, seed in enumerate(seeds):
        baseline = rollout(env, "random_parallel", seed)
        policy = rollout(env, "random_parallel", seed, model)
        assert baseline["initial_state"] == policy["initial_state"]

        baseline_rows.append(baseline)
        policy_rows.append(policy)
        print(
            f"Validation {index + 1:02d}/20 | "
            f"baseline={baseline['robots_reached']}/3 | "
            f"PPO={policy['robots_reached']}/3",
            flush=True,
        )

    results = {
        "checkpoint": str(checkpoint),
        "scenario": "random_parallel",
        "validation_seeds": seeds,
        "baseline": summarize(baseline_rows),
        "fixed_trained_ppo": summarize(policy_rows),
        "baseline_episodes": baseline_rows,
        "ppo_episodes": policy_rows,
    }
    output = project / "outputs/random_parallel_before_training"
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )

    print("\nRANDOMIZED VALIDATION SUMMARY", flush=True)
    print(json.dumps({
        "baseline": results["baseline"],
        "fixed_trained_ppo": results["fixed_trained_ppo"],
    }, indent=2), flush=True)
    print(f"\nFull results: {output / 'results.json'}", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()