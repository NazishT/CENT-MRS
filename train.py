"""Train centralized PPO using goal-relative observations."""

from navigation import (
    CentralNavigationEnv,
    simulation_app,
    rollout,
    summarize,
)

import json
import sys
import time
import traceback
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/ppo_goal_relative"

LEARNING_RATE = 1e-4
BLOCK_STEPS = 51_200
NUMBER_OF_BLOCKS = 6
TRAINING_SEED = 42

VALIDATION_SEEDS = {
    "random_parallel": list(range(10000, 10020)),
    "random_heading": list(range(20000, 20020)),
}


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"Output folder already exists: {OUTPUT}\n"
            "Inspect it before restarting to avoid overwriting results."
        )

    OUTPUT.mkdir(parents=True)

    raw_env = CentralNavigationEnv(
        scenario="random_heading",
        observation_mode="goal_relative",
    )

    assert raw_env.observation_space.shape == (27,)

    env = Monitor(
        raw_env,
        filename=str(OUTPUT / "training.monitor.csv"),
        info_keywords=(
            "team_success",
            "robots_reached",
            "boundary_violation",
            "timeout",
        ),
    )

    # Fresh model: previous checkpoints use a different observation layout.
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=LEARNING_RATE,
        n_steps=512,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        policy_kwargs={"net_arch": [128, 128]},
        seed=TRAINING_SEED,
        device="cpu",
        verbose=1,
    )

    config = {
        "initialization": "fresh",
        "observation_mode": "goal_relative",
        "observation_size": 27,
        "training_scenario": "random_heading",
        "training_seed": TRAINING_SEED,
        "training_block_reset_seeds": [
            1000 + block
            for block in range(1, NUMBER_OF_BLOCKS + 1)
        ],
        "learning_rate": LEARNING_RATE,
        "block_steps": BLOCK_STEPS,
        "number_of_blocks": NUMBER_OF_BLOCKS,
        "planned_training_steps": BLOCK_STEPS * NUMBER_OF_BLOCKS,
        "n_steps": 512,
        "batch_size": 128,
        "n_epochs": 10,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.01,
        "net_arch": [128, 128],
        "validation_seeds": VALIDATION_SEEDS,
        "selection_rule": (
            "Combined team successes; then combined mean arrivals; "
            "then lower mean final distance."
        ),
        "scope": (
            "Single training seed with repeated development validation. "
            "Observation changes include body-frame goal offsets and "
            "fixed metric scaling. Not a held-out evaluation."
        ),
    }
    save_json(OUTPUT / "config.json", config)

    history = []
    best_score = None
    best_steps = None
    training_seconds = 0.0
    experiment_start = time.perf_counter()

    def validate(label):
        nonlocal best_score, best_steps

        record = {
            "label": label,
            "cumulative_steps": int(model.num_timesteps),
            "observation_mode": "goal_relative",
            "validation": {},
            "episodes": {},
        }

        for scenario, seeds in VALIDATION_SEEDS.items():
            rows = [
                rollout(raw_env, scenario, seed, model)
                for seed in seeds
            ]
            summary = summarize(rows)

            record["validation"][scenario] = summary
            record["episodes"][scenario] = rows

            print(
                f"VALIDATION | Steps={model.num_timesteps} | "
                f"scenario={scenario} | "
                f"success={summary['team_success_count']}/{len(seeds)} | "
                f"arrivals={summary['mean_robots_reached']:.2f}/3 | "
                f"collision={summary['collision_count']} | "
                f"boundary={summary['boundary_count']} | "
                f"timeouts={summary['timeout_count']}",
                flush=True,
            )

        fixed = rollout(raw_env, "parallel", 42, model)
        record["fixed_scenario"] = fixed

        print(
            f"FIXED | Steps={model.num_timesteps} | "
            f"success={fixed['team_success']} | "
            f"arrivals={fixed['robots_reached']}/3",
            flush=True,
        )

        summaries = list(record["validation"].values())
        score = (
            sum(s["team_success_count"] for s in summaries),
            sum(s["mean_robots_reached"] for s in summaries),
            -sum(
                sum(s["mean_final_goal_distances_m"]) / raw_env.n
                for s in summaries
            ),
        )

        if best_score is None or score > best_score:
            best_score = score
            best_steps = int(model.num_timesteps)

            model.save(str(OUTPUT / "best_model.zip"))
            save_json(OUTPUT / "best_results.json", record)

            print(
                f"NEW BEST CHECKPOINT | Steps={best_steps} | "
                f"combined_success={score[0]}/40",
                flush=True,
            )

        history.append(record)
        save_json(OUTPUT / "validation_history.json", history)

    print(
        "\nSTARTING GOAL-RELATIVE TRAINING\n"
        "Observation size: 27\n"
        f"Learning rate: {LEARNING_RATE}\n"
        f"Planned training steps: {BLOCK_STEPS * NUMBER_OF_BLOCKS}\n"
        f"Output: {OUTPUT}",
        flush=True,
    )

    validate("before_training")

    for block in range(1, NUMBER_OF_BLOCKS + 1):
        print(
            f"\nTRAINING BLOCK {block}/{NUMBER_OF_BLOCKS}",
            flush=True,
        )

        # Validation changes the shared simulator state.
        # Force fresh observations when returning to training.
        model.set_env(env, force_reset=True)
        model.get_env().seed(1000 + block)

        started = time.perf_counter()
        model.learn(
            total_timesteps=BLOCK_STEPS,
            reset_num_timesteps=False,
        )
        training_seconds += time.perf_counter() - started

        model.save(str(OUTPUT / "latest_model.zip"))
        validate(f"after_block_{block}")

        save_json(OUTPUT / "run_summary.json", {
            "completed": block == NUMBER_OF_BLOCKS,
            "completed_blocks": block,
            "cumulative_training_steps": int(model.num_timesteps),
            "observation_mode": "goal_relative",
            "training_wall_seconds": training_seconds,
            "total_wall_seconds": (
                time.perf_counter() - experiment_start
            ),
            "best_steps": best_steps,
            "best_checkpoint": str(OUTPUT / "best_model.zip"),
            "latest_checkpoint": str(OUTPUT / "latest_model.zip"),
            "scope": config["scope"],
        })

    env.close()
    print("\nGOAL-RELATIVE TRAINING COMPLETE", flush=True)
    print(f"Best checkpoint steps: {best_steps}", flush=True)
    print(f"Files saved in: {OUTPUT}", flush=True)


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