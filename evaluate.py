"""Compare deterministic and stochastic evaluation of one PPO checkpoint.

All episodes use the same fixed parallel starting scenario.
Stochastic episodes vary only the policy's action-sampling seed.
No training or environment changes occur.
"""

from navigation import CentralNavigationEnv, simulation_app

import csv
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO


def run_episode(env, model, deterministic, seed):
    # Seed action sampling as well as environment randomness.
    np.random.seed(seed)
    torch.manual_seed(seed)

    observation, _ = env.reset(seed=seed)
    total_reward = 0.0

    while True:
        action, _ = model.predict(
            observation,
            deterministic=deterministic,
        )
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        if terminated or truncated:
            break

    row = {
        "mode": "deterministic" if deterministic else "stochastic",
        "seed": seed,
        "team_success": bool(info["team_success"]),
        "robots_reached": int(info["robots_reached"]),
        "collision": info["collision_pair"] is not None,
        "boundary_violation": bool(info["boundary_violation"]),
        "timeout": bool(info["timeout"]),
        "simulation_seconds": float(info["simulation_seconds"]),
        "episode_reward": float(total_reward),
    }

    for i, distance in enumerate(info["final_goal_distances_m"]):
        row[f"robot_{i}_final_distance_m"] = float(distance)

    return row


def summarize(rows):
    return {
        "episodes": len(rows),
        "team_success_count": sum(row["team_success"] for row in rows),
        "team_success_rate": float(np.mean([
            row["team_success"] for row in rows
        ])),
        "mean_robots_reached": float(np.mean([
            row["robots_reached"] for row in rows
        ])),
        "collision_count": sum(row["collision"] for row in rows),
        "boundary_violation_count": sum(
            row["boundary_violation"] for row in rows
        ),
        "timeout_count": sum(row["timeout"] for row in rows),
        "mean_episode_reward": float(np.mean([
            row["episode_reward"] for row in rows
        ])),
        "mean_final_goal_distances_m": [
            float(np.mean([
                row[f"robot_{i}_final_distance_m"] for row in rows
            ]))
            for i in range(3)
        ],
    }


def main():
    project = Path(__file__).resolve().parent
    checkpoint = project / "outputs/ppo_parallel_100k/model.zip"
    output = project / "outputs/ppo_parallel_100k/action_comparison"

    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")

    output.mkdir(parents=True, exist_ok=True)

    env = CentralNavigationEnv()
    model = PPO.load(str(checkpoint), device="cpu")

    # One deterministic rollout is enough for this fixed, deterministic scene.
    print("\nRunning deterministic reference...", flush=True)
    deterministic_rows = [
        run_episode(env, model, deterministic=True, seed=1000)
    ]
    print(json.dumps(deterministic_rows[0], indent=2), flush=True)

    stochastic_rows = []
    for episode in range(20):
        seed = 1000 + episode
        row = run_episode(
            env, model, deterministic=False, seed=seed
        )
        stochastic_rows.append(row)

        print(
            f"Stochastic {episode + 1:02d}/20 | "
            f"arrived={row['robots_reached']}/3 | "
            f"success={row['team_success']} | "
            f"collision={row['collision']} | "
            f"boundary={row['boundary_violation']} | "
            f"timeout={row['timeout']} | "
            f"reward={row['episode_reward']:.2f}",
            flush=True,
        )

    rows = deterministic_rows + stochastic_rows

    with (output / "episodes.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    results = {
        "checkpoint": str(checkpoint),
        "scenario": "fixed_parallel",
        "deterministic": summarize(deterministic_rows),
        "stochastic": summarize(stochastic_rows),
        "note": (
            "Same fixed scenario throughout. Stochastic results measure "
            "variation from policy action sampling, not generalization "
            "across scenarios or independent training seeds. Collision "
            "and boundary flags can occur together."
        ),
    }

    (output / "summary.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )

    print("\nACTION COMPARISON COMPLETE", flush=True)
    print(json.dumps(results, indent=2), flush=True)
    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()