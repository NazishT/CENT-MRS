"""
CENT-MRS: initial multi-robot Isaac Sim sanity test.

Three procedural robot bodies follow separate parallel paths.
Motion is kinematic unicycle motion, not wheel-driven physics.

Outputs:
    outputs/scene.usda
    outputs/trajectories.csv
    outputs/summary.json
"""

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

# Isaac Sim / USD imports must follow application creation.
import csv
import json
import math
from pathlib import Path

import numpy as np
from pxr import Gf, UsdGeom
from isaacsim.core.api import World


DT = 1.0 / 60.0
MAX_SECONDS = 40.0
ROBOT_RADIUS = 0.30
ROBOT_HEIGHT = 0.25
GOAL_TOLERANCE = 0.20
MAX_SPEED = 0.40
MAX_TURN_RATE = 1.20
ARENA_HALF_SIZE = 5.0

STARTS = np.array([
    [-3.0, -2.0],
    [-3.0,  0.0],
    [-3.0,  2.0],
], dtype=float)

GOALS = np.array([
    [3.0, -2.0],
    [3.0,  0.0],
    [3.0,  2.0],
], dtype=float)

# Different initial headings exercise turning as well as translation.
INITIAL_HEADINGS = np.array([0.0, 0.6, -0.6])

COLORS = [
    (0.15, 0.45, 0.95),
    (0.15, 0.75, 0.30),
    (0.95, 0.35, 0.15),
]


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def create_robot(stage, index, color):
    """Create a parent transform, cylindrical body, and heading marker."""
    root = UsdGeom.Xform.Define(stage, f"/World/Robot_{index}")
    translation = root.AddTranslateOp()
    rotation = root.AddRotateZOp()

    body = UsdGeom.Cylinder.Define(
        stage, f"/World/Robot_{index}/Body"
    )
    body.CreateRadiusAttr(ROBOT_RADIUS)
    body.CreateHeightAttr(ROBOT_HEIGHT)
    body.CreateDisplayColorAttr([Gf.Vec3f(*color)])

    nose = UsdGeom.Cube.Define(
        stage, f"/World/Robot_{index}/Heading"
    )
    nose.CreateSizeAttr(1.0)
    nose.CreateDisplayColorAttr([Gf.Vec3f(1.0, 1.0, 1.0)])
    nose.AddTranslateOp().Set(
        Gf.Vec3d(ROBOT_RADIUS, 0.0, ROBOT_HEIGHT / 2.0)
    )
    nose.AddScaleOp().Set(Gf.Vec3f(0.18, 0.08, 0.06))

    return translation, rotation


def set_robot_pose(handles, position, heading):
    translation, rotation = handles
    translation.Set(
        Gf.Vec3d(
            float(position[0]),
            float(position[1]),
            ROBOT_HEIGHT / 2.0,
        )
    )
    rotation.Set(math.degrees(float(heading)))


def create_goal(stage, index, position, color):
    marker = UsdGeom.Cylinder.Define(
        stage, f"/World/Goal_{index}"
    )
    marker.CreateRadiusAttr(GOAL_TOLERANCE)
    marker.CreateHeightAttr(0.015)
    marker.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    marker.AddTranslateOp().Set(
        Gf.Vec3d(float(position[0]), float(position[1]), 0.01)
    )


def check_collision(positions):
    """Geometric robot-robot collision check in the horizontal plane."""
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            distance = np.linalg.norm(positions[i] - positions[j])
            if distance <= 2.0 * ROBOT_RADIUS:
                return [i, j]
    return None


def run():
    output_dir = Path(__file__).resolve().parent / "outputs"
    output_dir.mkdir(exist_ok=True)

    world = World(
        stage_units_in_meters=1.0,
        physics_dt=DT,
        rendering_dt=DT,
    )
    world.scene.add_default_ground_plane()
    stage = world.stage

    robot_handles = [
        create_robot(stage, i, COLORS[i])
        for i in range(len(STARTS))
    ]

    for i, goal in enumerate(GOALS):
        create_goal(stage, i, goal, COLORS[i])

    positions = STARTS.copy()
    headings = INITIAL_HEADINGS.copy()

    for i in range(len(positions)):
        set_robot_pose(robot_handles[i], positions[i], headings[i])

    # Save the initial scene, which can later be opened in a GUI session.
    stage.Export(str(output_dir / "scene.usda"))
    world.reset()

    reached = np.zeros(len(positions), dtype=bool)
    arrival_times = [None] * len(positions)
    path_lengths = np.zeros(len(positions))
    rows = []
    collision_pair = None
    boundary_violation = False
    elapsed = 0.0

    def record_state(step):
        distances = np.linalg.norm(GOALS - positions, axis=1)
        for i in range(len(positions)):
            rows.append([
                step,
                elapsed,
                i,
                positions[i, 0],
                positions[i, 1],
                headings[i],
                GOALS[i, 0],
                GOALS[i, 1],
                distances[i],
                int(reached[i]),
            ])

    record_state(0)

    print("\nCENT-MRS: starting three-robot goal test", flush=True)

    for step in range(1, int(MAX_SECONDS / DT) + 1):
        previous_positions = positions.copy()

        # One controller function conceptually receives the whole team state.
        # For this easy test, each robot follows its own collision-free lane.
        for i in range(len(positions)):
            if reached[i]:
                continue

            delta = GOALS[i] - positions[i]
            distance = float(np.linalg.norm(delta))
            desired_heading = math.atan2(delta[1], delta[0])
            heading_error = wrap_angle(desired_heading - headings[i])

            angular_speed = float(np.clip(
                2.0 * heading_error,
                -MAX_TURN_RATE,
                MAX_TURN_RATE,
            ))

            forward_speed = (
                min(MAX_SPEED, distance)
                * max(0.0, math.cos(heading_error))
            )

            positions[i, 0] += (
                forward_speed * math.cos(headings[i]) * DT
            )
            positions[i, 1] += (
                forward_speed * math.sin(headings[i]) * DT
            )
            headings[i] = wrap_angle(
                headings[i] + angular_speed * DT
            )

        elapsed = step * DT
        path_lengths += np.linalg.norm(
            positions - previous_positions, axis=1
        )

        distances = np.linalg.norm(GOALS - positions, axis=1)
        newly_reached = (~reached) & (distances <= GOAL_TOLERANCE)

        for i in np.flatnonzero(newly_reached):
            reached[i] = True
            arrival_times[i] = elapsed
            print(
                f"Robot {i}: reached goal at {elapsed:.2f} s",
                flush=True,
            )

        for i in range(len(positions)):
            set_robot_pose(robot_handles[i], positions[i], headings[i])

        world.step(render=False)
        record_state(step)

        collision_pair = check_collision(positions)
        boundary_violation = bool(np.any(
            np.abs(positions) + ROBOT_RADIUS > ARENA_HALF_SIZE
        ))

        if collision_pair is not None or boundary_violation:
            break

        if step % 300 == 0:
            print(
                f"t={elapsed:.1f}s | distances="
                f"{np.round(distances, 3).tolist()}",
                flush=True,
            )

        if bool(np.all(reached)):
            break

    success = bool(
        np.all(reached)
        and collision_pair is None
        and not boundary_violation
    )

    summary = {
        "team_success": success,
        "robots_reached": int(np.sum(reached)),
        "robot_count": len(positions),
        "collision_pair": collision_pair,
        "boundary_violation": boundary_violation,
        "timeout": bool(
            not success
            and collision_pair is None
            and not boundary_violation
        ),
        "simulation_seconds": elapsed,
        "arrival_times_seconds": arrival_times,
        "path_lengths_meters": path_lengths.tolist(),
        "final_goal_distances_meters": np.linalg.norm(
            GOALS - positions, axis=1
        ).tolist(),
        "motion_model": "kinematic_unicycle",
    }

    with (output_dir / "trajectories.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "step", "time_s", "robot_id", "x", "y", "heading_rad",
            "goal_x", "goal_y", "goal_distance_m", "reached",
        ])
        writer.writerows(rows)

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )

    print("\nEVALUATION SUMMARY", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"\nOutputs saved to: {output_dir}", flush=True)

    return success


if __name__ == "__main__":
    try:
        successful = run()
    finally:
        simulation_app.close()

    raise SystemExit(0 if successful else 1)