"""Continue randomized training with validation between training blocks.

Uses one Isaac Sim environment sequentially for training and evaluation.
Detach and reattach the training environment after evaluation so PPO resets
its cached observation before collecting another rollout.
"""

from navigation import (
    CentralNavigationEnv,
    simulation_app,
    rollout,
    summarize,
)

import json
import time
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor


def main():
    project = Path(__file__).resolve().parent
    source = project / "outputs/ppo_random_parallel/model.zip"
    output = project / "outputs/ppo_random_parallel_continued"
    seeds = list(range(10000, 10020))
    block_steps = 25600
    blocks = 4

    if not source.is_file():
        raise FileNotFoundError(source)
    if output.exists():
        raise FileExistsError(
            f"{output} already exists. Inspect it before repeating this run."
        )
    output.mkdir(parents=True)

    raw_env = CentralNavigationEnv(scenario="random_parallel")
    env = Monitor(
        raw_env,
        filename=str(output / "training"),
        info_keywords=(
            "team_success", "robots_reached",
            "boundary_violation", "timeout",
        ),
    )
    model = PPO.load(str(source), env=env, device="cpu")
    initial_steps = int(model.num_timesteps)

    history = []
    best_score = None

    def validate(label):
        nonlocal best_score

        rows = [
            rollout(raw_env, "random_parallel", seed, model)
            for seed in seeds
        ]
        summary = summarize(rows)
        fixed = rollout(raw_env, "parallel", 42, model)

        # Prioritize completing the whole team, then individual arrivals.
        # Remaining distance breaks otherwise equal scores.
        mean_distance = sum(
            summary["mean_final_goal_distances_m"]
        ) / raw_env.n
        score = (
            summary["team_success_count"],
            summary["mean_robots_reached"],
            -mean_distance,
        )

        record = {
            "label": label,
            "cumulative_steps": int(model.num_timesteps),
            "randomized_validation": summary,
            "fixed_scenario": fixed,
            "episodes": rows,
        }
        history.append(record)

        if best_score is None or score > best_score:
            best_score = score
            model.save(str(output / "best_model"))
            (output / "best_results.json").write_text(
                json.dumps(record, indent=2) + "\n"
            )
            print("Saved new best validation checkpoint.", flush=True)

        (output / "validation_history.json").write_text(
            json.dumps(history, indent=2) + "\n"
        )

        print(json.dumps({
            "label": label,
            "cumulative_steps": int(model.num_timesteps),
            "randomized_validation": summary,
            "fixed_success": fixed["team_success"],
        }, indent=2), flush=True)

    # Establish the starting checkpoint's score.
    validate("before_continuation")
    started = time.perf_counter()

    for block in range(1, blocks + 1):
        # Evaluation changed the simulator state. Clear PPO's cached
        # observation, reset the Monitor, and seed the next training stream.
        model.set_env(env, force_reset=True)
        model.set_random_seed(200 + block)
        env.reset(seed=200 + block)

        print(f"\nTRAINING BLOCK {block}/{blocks}", flush=True)
        model.learn(
            total_timesteps=block_steps,
            reset_num_timesteps=False,
        )

        model.save(str(output / "latest_model"))
        validate(f"after_block_{block}")

    run_summary = {
        "source_checkpoint": str(source),
        "initial_steps": initial_steps,
        "final_steps": int(model.num_timesteps),
        "additional_steps": int(model.num_timesteps) - initial_steps,
        "training_and_validation_wall_seconds": (
            time.perf_counter() - started
        ),
        "validation_seeds": seeds,
        "best_checkpoint": str(output / "best_model.zip"),
        "latest_checkpoint": str(output / "latest_model.zip"),
        "scope": "Development validation; not final paper testing.",
    }
    (output / "run_summary.json").write_text(
        json.dumps(run_summary, indent=2) + "\n"
    )

    print("\nCONTINUATION COMPLETE", flush=True)
    print(json.dumps(run_summary, indent=2), flush=True)
    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()