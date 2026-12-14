"""Inspect raw PPO actions and compare deterministic/stochastic behavior."""

from pathlib import Path
from datetime import datetime, timezone
import csv
import json
import os
import sys
import traceback

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "outputs/ppo_collective_parallel_continued"
CHECKPOINT = SOURCE / "best_model.zip"

if not CHECKPOINT.is_file():
    raise SystemExit(f"Missing checkpoint: {CHECKPOINT}")

from navigation import CentralNavigationEnv, simulation_app

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.distributions import DiagGaussianDistribution


EXPECTED_STEPS = 153_600
SCENARIO = "random_parallel"
SCENARIO_SEEDS = list(range(10000, 10020))


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def run_episode(env, model, deterministic, scenario_seed, output):
    mode = "deterministic" if deterministic else "stochastic"
    action_seed = 50000 + scenario_seed

    np.random.seed(action_seed)
    torch.manual_seed(action_seed)

    obs, info = env.reset(
        seed=scenario_seed,
        options={"scenario": SCENARIO},
    )

    records = []
    total_reward = 0.0
    step = 0

    while True:
        # Inspect the policy distribution BEFORE action clipping.
        with torch.no_grad():
            obs_tensor, _ = model.policy.obs_to_tensor(obs)
            distribution = model.policy.get_distribution(obs_tensor)

            if not isinstance(distribution, DiagGaussianDistribution):
                raise RuntimeError(
                    "This diagnostic expects an unsquashed diagonal Gaussian."
                )

            normal = distribution.distribution
            means = normal.mean.cpu().numpy()[0]
            stds = normal.stddev.cpu().numpy()[0]

            # Exact Gaussian probability that the raw action is <= -1.
            stop_probabilities = normal.cdf(
                torch.full_like(normal.mean, -1.0)
            ).cpu().numpy()[0]

            # Use the mean for deterministic evaluation;
            # otherwise draw one action from the policy distribution.
            raw_action = distribution.get_actions(
                deterministic=deterministic
            ).cpu().numpy()[0]

        if not np.all(np.isfinite(raw_action)):
            raise RuntimeError("Policy produced a non-finite action.")

        # Same clipping rule used for ordinary unsquashed Box actions.
        applied_action = np.clip(
            raw_action,
            env.action_space.low,
            env.action_space.high,
        )

        for robot in range(3):
            forward = 2 * robot
            turn = forward + 1
            records.append({
                "step": step,
                "simulation_seconds": float(info["simulation_seconds"]),
                "robot": robot,
                "raw_forward_mean": float(means[forward]),
                "raw_forward_std": float(stds[forward]),
                "probability_forward_at_stop": float(
                    stop_probabilities[forward]
                ),
                "raw_forward_action": float(raw_action[forward]),
                "applied_forward_action": float(applied_action[forward]),
                "forward_at_stop": bool(raw_action[forward] <= -1.0),
                "forward_at_max": bool(raw_action[forward] >= 1.0),
                "raw_turn_action": float(raw_action[turn]),
                "applied_turn_action": float(applied_action[turn]),
            })

        obs, reward, terminated, truncated, info = env.step(applied_action)
        total_reward += float(reward)
        step += 1

        if terminated or truncated:
            break

    csv_path = output / f"{mode}_{scenario_seed}_actions.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    robot_summaries = []
    for robot in range(3):
        rows = [row for row in records if row["robot"] == robot]
        robot_summaries.append({
            "robot": robot,
            "path_length_m": float(info["path_lengths_m"][robot]),
            "stationary": bool(info["path_lengths_m"][robot] <= 0.001),
            "path_over_0_10m": bool(info["path_lengths_m"][robot] > 0.10),
            "mean_raw_forward_mean": float(np.mean([
                row["raw_forward_mean"] for row in rows
            ])),
            "min_raw_forward_mean": min(
                row["raw_forward_mean"] for row in rows
            ),
            "max_raw_forward_mean": max(
                row["raw_forward_mean"] for row in rows
            ),
            "mean_raw_forward_std": float(np.mean([
                row["raw_forward_std"] for row in rows
            ])),
            "mean_probability_forward_at_stop": float(np.mean([
                row["probability_forward_at_stop"] for row in rows
            ])),
            "actual_forward_at_stop_fraction": float(np.mean([
                row["forward_at_stop"] for row in rows
            ])),
            "actual_forward_at_max_fraction": float(np.mean([
                row["forward_at_max"] for row in rows
            ])),
        })

    result = {
        "mode": mode,
        "scenario": SCENARIO,
        "scenario_seed": scenario_seed,
        "action_seed": action_seed,
        "control_steps": step,
        "episode_reward": total_reward,
        "evaluation": info,
        "robots": robot_summaries,
    }

    save_json(output / f"{mode}_{scenario_seed}.json", result)

    print(
        f"{mode.upper()} | seed={scenario_seed} | "
        f"visited={info['targets_visited']}/3 | "
        f"A/B/C={info['visited_targets']} | "
        f"R0_path={info['path_lengths_m'][0]:.4f}m | "
        f"success={info['team_success']}",
        flush=True,
    )

    return result


def summarize(episodes):
    evaluations = [episode["evaluation"] for episode in episodes]
    successful_times = [
        row["completion_time_seconds"]
        for row in evaluations
        if row["team_success"]
    ]

    summary = {
        "episodes": len(episodes),
        "team_success_count": sum(
            bool(row["team_success"]) for row in evaluations
        ),
        "mean_targets_visited": float(np.mean([
            row["targets_visited"] for row in evaluations
        ])),
        "per_target_visit_counts_A_B_C": [
            sum(bool(row["visited_targets"][j]) for row in evaluations)
            for j in range(3)
        ],
        "collision_count": sum(
            row["collision_pair"] is not None for row in evaluations
        ),
        "boundary_count": sum(
            bool(row["boundary_violation"]) for row in evaluations
        ),
        "timeout_count": sum(
            bool(row["timeout"]) for row in evaluations
        ),
        "mean_completion_time_success_s": (
            float(np.mean(successful_times)) if successful_times else None
        ),
        "mean_total_team_distance_m": float(np.mean([
            row["total_team_distance_m"] for row in evaluations
        ])),
        "robots": [],
    }

    for robot in range(3):
        rows = [episode["robots"][robot] for episode in episodes]
        summary["robots"].append({
            "robot": robot,
            "stationary_episodes": sum(row["stationary"] for row in rows),
            "episodes_path_over_0_10m": sum(
                row["path_over_0_10m"] for row in rows
            ),
            "mean_path_length_m": float(np.mean([
                row["path_length_m"] for row in rows
            ])),
            "mean_raw_forward_mean": float(np.mean([
                row["mean_raw_forward_mean"] for row in rows
            ])),
            "mean_raw_forward_std": float(np.mean([
                row["mean_raw_forward_std"] for row in rows
            ])),
            "mean_probability_forward_at_stop": float(np.mean([
                row["mean_probability_forward_at_stop"] for row in rows
            ])),
            "actual_forward_at_stop_fraction": float(np.mean([
                row["actual_forward_at_stop_fraction"] for row in rows
            ])),
        })

    return summary


def main():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output = ROOT / "outputs/collective_action_diagnostics" / stamp

    model = PPO.load(str(CHECKPOINT), device="cpu")
    if int(model.num_timesteps) != EXPECTED_STEPS:
        raise RuntimeError(
            f"Expected {EXPECTED_STEPS} steps; "
            f"checkpoint contains {model.num_timesteps}."
        )
    if model.use_sde or model.policy.squash_output:
        raise RuntimeError("Unsupported policy distribution for this check.")

    model.policy.set_training_mode(False)

    env = CentralNavigationEnv(
        scenario=SCENARIO,
        observation_mode="collective",
    )
    try:
        if env.task_version != "collective_visitation_v2_progress":
            raise RuntimeError("Unexpected environment version.")
        if env.observation_space != model.observation_space:
            raise RuntimeError("Observation space differs from checkpoint.")
        if env.action_space != model.action_space:
            raise RuntimeError("Action space differs from checkpoint.")

        output.mkdir(parents=True, exist_ok=False)
        summaries = {}

        for deterministic in (True, False):
            mode = "deterministic" if deterministic else "stochastic"
            episodes = [
                run_episode(env, model, deterministic, seed, output)
                for seed in SCENARIO_SEEDS
            ]
            summaries[mode] = summarize(episodes)
            save_json(output / f"{mode}_episodes.json", episodes)

            print(f"\n{mode.upper()} SUMMARY", flush=True)
            print(json.dumps(summaries[mode], indent=2), flush=True)

        result = {
            "checkpoint": str(CHECKPOINT),
            "checkpoint_steps": int(model.num_timesteps),
            **summaries,
            "scope": (
                "Same 20 development scenarios for both modes. "
                "One action-sampling seed per stochastic episode. "
                "Not independent training seeds or held-out evaluation."
            ),
            "aggregation": (
                "Action statistics are averaged within each episode, "
                "then equally across episodes. The two modes visit "
                "different states after their actions diverge. "
                "Forward standard deviation is policy sampling spread, "
                "not variability of the mean across states."
            ),
        }
        save_json(output / "summary.json", result)
        print(f"\nDIAGNOSTICS COMPLETE\nOutput: {output}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except BaseException:
        traceback.print_exc()
        exit_code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        try:
            simulation_app.close()
        finally:
            os._exit(exit_code)