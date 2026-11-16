"""CENT-MRS: centralized three-robot navigation environment and sanity tests.

Run using Isaac Sim's python.sh.

Robot motion is kinematic unicycle motion. Robot-robot collisions are
detected geometrically; the robot bodies do not have physical dynamics.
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
from stable_baselines3.common.env_checker import check_env


class CentralNavigationEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()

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
            low=-1.0, high=1.0, shape=(2 * self.n,), dtype=np.float32
        )

        # Positions and relative goals remain in meters.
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

        self.robot_handles = []
        self.goal_handles = []
        stage = self.world.stage
        colors = [
            (0.15, 0.45, 0.95),
            (0.15, 0.75, 0.30),
            (0.95, 0.35, 0.15),
        ]

        for i, color in enumerate(colors):
            root = UsdGeom.Xform.Define(stage, f"/World/Robot_{i}")
            translate = root.AddTranslateOp()
            rotate = root.AddRotateZOp()
            self.robot_handles.append((translate, rotate))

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

            goal = UsdGeom.Cylinder.Define(
                stage, f"/World/Goal_{i}"
            )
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
        states = np.column_stack([
            self.positions,
            np.cos(self.headings),
            np.sin(self.headings),
            self.goals - self.positions,
            self.arrived.astype(float),
        ])
        return states.reshape(-1).astype(np.float32)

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
        scenario = (options or {}).get("scenario", "parallel")

        if scenario == "parallel":
            self.positions = np.array([
                [-3.0, -2.0], [-3.0, 0.0], [-3.0, 2.0]
            ])
            self.goals = np.array([
                [3.0, -2.0], [3.0, 0.0], [3.0, 2.0]
            ])
            self.headings = np.array([0.0, 0.6, -0.6])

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
            raise ValueError(f"Expected action shape {self.action_space.shape}")
        if not np.isfinite(action).all():
            raise ValueError("Actions must be finite.")

        commands = np.clip(action, -1, 1).reshape(self.n, 2)
        speeds = (commands[:, 0] + 1) * 0.5 * self.max_speed
        turns = commands[:, 1] * self.max_turn

        previous_distances = np.linalg.norm(
            self.goals - self.positions, axis=1
        )
        previous_arrivals = self.arrived.copy()
        previous_time = self.elapsed

        # Check collisions at physics-step resolution, not only at control steps.
        for _ in range(self.substeps):
            active = ~self.arrived
            previous_positions = self.positions.copy()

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
                self.positions - previous_positions, axis=1
            )
            self.elapsed += self.physics_dt

            distances = np.linalg.norm(
                self.goals - self.positions, axis=1
            )
            self.arrived |= distances <= self.goal_tolerance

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

        distances = np.linalg.norm(
            self.goals - self.positions, axis=1
        )
        progress = float(np.sum(previous_distances - distances))
        new_arrivals = int(np.sum(self.arrived & ~previous_arrivals))

        reward = (
            2.0 * progress
            + 5.0 * new_arrivals
            - 0.1 * (self.elapsed - previous_time)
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
            self.observation(),
            float(reward),
            terminated,
            truncated,
            self.info(),
        )

    def baseline_action(self):
        """Goal-seeking baseline with no inter-robot avoidance."""
        commands = np.zeros((self.n, 2), dtype=np.float32)

        for i in range(self.n):
            if self.arrived[i]:
                commands[i, 0] = -1.0
                continue

            delta = self.goals[i] - self.positions[i]
            distance = float(np.linalg.norm(delta))
            desired = math.atan2(delta[1], delta[0])
            error = float(self.wrap(desired - self.headings[i]))

            speed = (
                min(self.max_speed, distance)
                * max(0.0, math.cos(error))
            )
            turn = np.clip(2.0 * error, -self.max_turn, self.max_turn)

            commands[i, 0] = 2.0 * speed / self.max_speed - 1.0
            commands[i, 1] = turn / self.max_turn

        return commands.reshape(-1)


def run_baseline(env, scenario):
    env.reset(seed=42, options={"scenario": scenario})
    total_reward = 0.0

    while True:
        _, reward, terminated, truncated, info = env.step(
            env.baseline_action()
        )
        total_reward += reward
        if terminated or truncated:
            return {
                **info,
                "terminated": terminated,
                "truncated": truncated,
                "episode_reward": total_reward,
            }


def sanity_tests():
    env = CentralNavigationEnv()

    print("\nChecking Gymnasium/SB3 interface...", flush=True)
    check_env(env, warn=True)
    print("PASS: environment interface", flush=True)

    first, _ = env.reset(seed=42)
    env.step(env.baseline_action())
    second, _ = env.reset(seed=42)
    assert np.array_equal(first, second), "Reset did not restore state."
    assert env.steps == 0 and env.elapsed == 0
    assert not env.arrived.any()
    print("PASS: reset restores state", flush=True)

    parallel = run_baseline(env, "parallel")
    assert parallel["team_success"], parallel
    print("PASS: parallel goals", flush=True)

    repeated = run_baseline(env, "parallel")
    assert parallel == repeated, "Repeated rollout changed."
    print("PASS: repeated rollout is deterministic", flush=True)

    head_on = run_baseline(env, "head_on")
    assert head_on["collision_pair"] == [0, 1], head_on
    assert head_on["terminated"] and not head_on["team_success"]
    print("PASS: deliberate collision detected", flush=True)

    env.reset()
    stop = np.tile([-1.0, 0.0], env.n).astype(np.float32)
    for _ in range(env.max_steps):
        _, _, terminated, truncated, timeout = env.step(stop)
        if terminated or truncated:
            break
    assert truncated and not terminated and timeout["timeout"], timeout
    print("PASS: stopped robots reach time limit", flush=True)

    output_dir = Path(__file__).resolve().parent / "outputs"
    output_dir.mkdir(exist_ok=True)
    results = {
        "parallel": parallel,
        "head_on": head_on,
        "timeout": timeout,
    }
    (output_dir / "sanity_results.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )

    print("\nALL SANITY TESTS PASSED", flush=True)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    try:
        sanity_tests()
    finally:
        simulation_app.close()