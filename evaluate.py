"""Diagnose three PPO checkpoints on shared development scenarios."""

from navigation import CentralNavigationEnv, simulation_app, summarize

import csv
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
CHECKPOINTS = {
    "starting_307200": ROOT / "outputs/ppo_parallel_300k/model.zip",
    "best_384000": ROOT / "outputs/ppo_random_parallel_low_lr/best_model.zip",
    "latest_409600": ROOT / "outputs/ppo_random_parallel_low_lr/latest_model.zip",
}
SEEDS = list(range(10000, 10020))
TAIL_SECONDS = 5.0

# Descriptive diagnostic thresholds, not changes to the environment.
LOW_SPEED = 0.01       # m/s
LOW_TURN = 0.05        # rad/s


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def run_episode(env, model, seed):
    obs, _ = env.reset(seed=seed, options={"scenario": "random_parallel"})
    initial = {
        "starts": env.positions.tolist(),
        "goals": env.goals.tolist(),
        "headings": env.headings.tolist(),
    }

    times = [float(env.elapsed)]
    positions = [env.positions.copy()]
    distances = [np.linalg.norm(env.goals - env.positions, axis=1)]
    actions, active_masks, speeds, turns = [], [], [], []
    arrival_times = [None] * env.n
    total_reward = 0.0

    while True:
        action, _ = model.predict(obs, deterministic=True)
        command = np.clip(
            np.asarray(action, dtype=np.float32), -1, 1
        ).reshape(env.n, 2)
        active = ~env.arrived.copy()

        # Match navigation.py's action conversion.
        speed = (command[:, 0] + 1) * 0.5 * env.max_speed
        turn = command[:, 1] * env.max_turn

        actions.append(command.copy())
        active_masks.append(active)
        speeds.append(np.where(active, speed, 0.0))
        turns.append(np.where(active, turn, 0.0))

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        for i in range(env.n):
            if env.arrived[i] and arrival_times[i] is None:
                arrival_times[i] = float(env.elapsed)

        times.append(float(env.elapsed))
        positions.append(env.positions.copy())
        distances.append(np.linalg.norm(env.goals - env.positions, axis=1))

        if terminated or truncated:
            break

    trace = {
        "time_s": np.asarray(times),
        "positions_m": np.asarray(positions),
        "distances_m": np.asarray(distances),
        "actions": np.asarray(actions),
        "active_at_interval_start": np.asarray(active_masks),
        "requested_speed_m_s": np.asarray(speeds),
        "requested_turn_rad_s": np.asarray(turns),
        "goals_m": env.goals.copy(),
    }

    # Weight the final window by actual simulated interval duration.
    t = trace["time_s"]
    cutoff = max(t[0], t[-1] - TAIL_SECONDS)
    weights = np.maximum(0.0, t[1:] - np.maximum(t[:-1], cutoff))

    robots = []
    for i in range(env.n):
        arrived = bool(env.arrived[i])
        delta = env.goals[i] - env.positions[i]
        heading_error = float(env.wrap(
            np.arctan2(delta[1], delta[0]) - env.headings[i]
        ))

        row = {
            "robot_id": i,
            "arrived": arrived,
            "arrival_time_control_resolution_s": arrival_times[i],
            "final_distance_m": float(trace["distances_m"][-1, i]),
            "minimum_distance_control_resolution_m": float(
                trace["distances_m"][:, i].min()
            ),
            "path_length_m": float(env.path_lengths[i]),
            "final_heading_error_rad": heading_error,
            "tail_active_seconds": 0.0,
            "tail_mean_speed_m_s": None,
            "tail_mean_abs_turn_rad_s": None,
            "tail_low_speed_fraction": None,
            "tail_speed_lower_bound_fraction": None,
            "tail_speed_upper_bound_fraction": None,
            "tail_turn_bound_fraction": None,
            "tail_distance_reduction_m": None,
            "tail_motion": "arrived",
        }

        # Exclude arrived robots: arrival masking makes their zero speed normal.
        if not arrived:
            w = weights * trace["active_at_interval_start"][:, i]
            if w.sum() <= 0:
                raise RuntimeError("No active diagnostic interval.")

            def mean(values):
                return float(np.average(values, weights=w))

            v = trace["requested_speed_m_s"][:, i]
            omega = trace["requested_turn_rad_s"][:, i]
            a = trace["actions"][:, i, :]

            mean_v = mean(v)
            mean_turn = mean(np.abs(omega))
            low_fraction = mean(v < LOW_SPEED)
            distance_at_cutoff = float(np.interp(
                cutoff, t, trace["distances_m"][:, i]
            ))

            if low_fraction >= 0.9:
                motion = (
                    "mostly_stationary"
                    if mean_turn < LOW_TURN
                    else "mostly_turning_in_place"
                )
            else:
                motion = "moving_or_intermittent"

            row.update({
                "tail_active_seconds": float(w.sum()),
                "tail_mean_speed_m_s": mean_v,
                "tail_mean_abs_turn_rad_s": mean_turn,
                "tail_low_speed_fraction": low_fraction,
                "tail_speed_lower_bound_fraction": mean(a[:, 0] <= -0.999),
                "tail_speed_upper_bound_fraction": mean(a[:, 0] >= 0.999),
                "tail_turn_bound_fraction": mean(np.abs(a[:, 1]) >= 0.999),
                "tail_distance_reduction_m": (
                    distance_at_cutoff - row["final_distance_m"]
                ),
                "tail_motion": motion,
            })

        robots.append(row)

    episode = {
        "seed": seed,
        "initial_state": initial,
        **info,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "episode_reward": float(total_reward),
        "robots": robots,
    }
    return episode, trace


def plot_trace(trace, episode, env, destination, label):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    xy, distance_ax, speed_ax, turn_ax = axes.flat
    colors = ["tab:blue", "tab:green", "tab:orange"]
    t = trace["time_s"]

    for i, color in enumerate(colors):
        p = trace["positions_m"][:, i]
        goal = trace["goals_m"][i]
        name = f"Robot {i}"

        xy.plot(p[:, 0], p[:, 1], color=color, label=name)
        xy.scatter(*p[0], color=color, marker="o")
        xy.scatter(*p[-1], color=color, marker="s")
        xy.scatter(*goal, color=color, marker="*", s=160)

        distance_ax.plot(
            t, trace["distances_m"][:, i], color=color, label=name
        )
        # Each value describes the interval [t[k], t[k+1]).
        speed_ax.stairs(
            trace["requested_speed_m_s"][:, i], t, color=color
        )
        turn_ax.stairs(
            trace["requested_turn_rad_s"][:, i], t, color=color
        )

    xy.set(
        title="Trajectories: circle=start, square=end, star=goal",
        xlabel="x (m)", ylabel="y (m)",
        xlim=(-env.half_size, env.half_size),
        ylim=(-env.half_size, env.half_size),
    )
    xy.set_aspect("equal")
    xy.legend()

    distance_ax.axhline(
        env.goal_tolerance, color="black", linestyle="--",
        label="Arrival threshold",
    )
    distance_ax.set(
        title="Distance to assigned goal",
        xlabel="Simulation time (s)", ylabel="Distance (m)",
    )
    distance_ax.legend()
    speed_ax.set(
        title="Requested forward speed, arrival-masked",
        xlabel="Simulation time (s)", ylabel="Speed (m/s)",
    )
    turn_ax.set(
        title="Requested turn rate, arrival-masked",
        xlabel="Simulation time (s)", ylabel="Turn rate (rad/s)",
    )
    for ax in axes.flat:
        ax.grid(alpha=0.25)

    fig.suptitle(
        f"{label} | seed={episode['seed']} | "
        f"arrivals={episode['robots_reached']}/3 | "
        f"boundary={episode['boundary_violation']} | "
        f"timeout={episode['timeout']}"
    )
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def main():
    for path in CHECKPOINTS.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    # Separate output data for each diagnostic run; source files stay unchanged.
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output = ROOT / "outputs/low_lr_diagnostics" / stamp
    output.mkdir(parents=True, exist_ok=False)

    env = CentralNavigationEnv(scenario="random_parallel")
    summaries = {}
    robot_rows = []
    reference_states = {}

    for label, checkpoint in CHECKPOINTS.items():
        model = PPO.load(str(checkpoint), device="cpu")
        folder = output / label
        folder.mkdir()
        episodes = []
        plotted_outcomes = set()

        for seed in SEEDS:
            episode, trace = run_episode(env, model, seed)

            # Check that all policies receive identical initial conditions.
            state = episode["initial_state"]
            if seed in reference_states:
                if state != reference_states[seed]:
                    raise RuntimeError(f"Scenario mismatch for seed {seed}")
            else:
                reference_states[seed] = state

            episodes.append(episode)
            np.savez_compressed(folder / f"seed_{seed}.npz", **trace)

            for robot in episode["robots"]:
                robot_rows.append({
                    "policy": label,
                    "seed": seed,
                    "episode_timeout": episode["timeout"],
                    "episode_boundary": episode["boundary_violation"],
                    "episode_collision": episode["collision_pair"] is not None,
                    **robot,
                })

            if episode["team_success"]:
                outcome = "success"
            elif episode["collision_pair"] is not None:
                outcome = "collision"
            elif episode["boundary_violation"]:
                outcome = "boundary"
            else:
                outcome = "timeout"

            if outcome not in plotted_outcomes:
                plot_trace(
                    trace, episode, env,
                    folder / f"{outcome}_seed_{seed}.png", label,
                )
                plotted_outcomes.add(outcome)

            print(
                f"{label} | seed={seed} | "
                f"arrivals={episode['robots_reached']}/3 | {outcome}",
                flush=True,
            )

        write_json(folder / "episodes.json", episodes)
        summary = summarize(episodes)

        unfinished_timeout_robots = [
            robot
            for episode in episodes if episode["timeout"]
            for robot in episode["robots"] if not robot["arrived"]
        ]
        summary["unfinished_robots_in_timeout_episodes"] = len(
            unfinished_timeout_robots
        )
        summary["timeout_robot_tail_motion_counts"] = {
            category: sum(
                r["tail_motion"] == category
                for r in unfinished_timeout_robots
            )
            for category in (
                "mostly_stationary",
                "mostly_turning_in_place",
                "moving_or_intermittent",
            )
        }
        summary["per_robot_arrival_counts"] = [
            sum(e["robots"][i]["arrived"] for e in episodes)
            for i in range(env.n)
        ]
        summary["checkpoint"] = str(checkpoint)
        summary["checkpoint_steps"] = int(model.num_timesteps)
        summaries[label] = summary

        # Save completed policy results immediately.
        write_json(output / "summary.json", summaries)
        print(f"\nPOLICY SUMMARY: {label}", flush=True)
        print(json.dumps(summary, indent=2), flush=True)

    with (output / "robots.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(robot_rows[0]))
        writer.writeheader()
        writer.writerows(robot_rows)

    write_json(output / "diagnostic_settings.json", {
        "validation_seeds": SEEDS,
        "deterministic": True,
        "tail_seconds": TAIL_SECONDS,
        "low_speed_m_s": LOW_SPEED,
        "low_turn_rad_s": LOW_TURN,
        "mostly_low_speed_fraction": 0.9,
        "notes": [
            "Repeated development scenarios, not a held-out test.",
            "Motion labels describe behavior; they do not establish its cause.",
            "Bound fractions describe clipped commands, not raw network means.",
            "Commands are masked using arrival state at interval start.",
            "A robot arriving within an interval stops during that interval.",
            "Arrival times and minimum distances have control-step resolution.",
            "Final-window distance reduction uses interpolated sample distance.",
        ],
    })

    env.close()
    print("\nDIAGNOSTICS COMPLETE", flush=True)
    print(f"OUTPUT DIRECTORY: {output}", flush=True)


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