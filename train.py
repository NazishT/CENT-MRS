from pathlib import Path
import json
import sys
import time
import traceback

# Import navigation first: it initializes Isaac Sim.
from navigation import (
    CentralNavigationEnv,
    simulation_app,
    rollout,
    summarize,
)

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor


ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "outputs/ppo_parallel_300k/model.zip"
OUTPUT = ROOT / "outputs/ppo_random_parallel_low_lr"

LEARNING_RATE = 1e-4
BLOCK_STEPS = 25_600
NUMBER_OF_BLOCKS = 4
VALIDATION_SEEDS = list(range(10_000, 10_020))


def save_json(path, data):
    # Replace only after the complete JSON has been written.
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def main():
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Starting checkpoint missing: {SOURCE}")

    # Protect previous experiment results from accidental overwriting.
    if OUTPUT.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT}\n"
            "Inspect its contents before restarting this experiment."
        )

    OUTPUT.mkdir(parents=True)

    raw_env = CentralNavigationEnv(scenario="random_parallel")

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

    model = PPO.load(
        str(SOURCE),
        env=env,
        device="cpu",
        learning_rate=LEARNING_RATE,
        verbose=1,
    )

    # The checkpoint includes optimizer state. Set its current LR too.
    # PPO will subsequently use the overridden learning-rate schedule.
    for group in model.policy.optimizer.param_groups:
        group["lr"] = LEARNING_RATE

    actual_lr = float(model.lr_schedule(1.0))
    if abs(actual_lr - LEARNING_RATE) > 1e-12:
        raise RuntimeError(f"Unexpected learning-rate schedule: {actual_lr}")

    initial_steps = int(model.num_timesteps)

    if initial_steps != 307_200:
        raise RuntimeError(
            f"Expected the 307200-step checkpoint; found {initial_steps}."
        )

    if BLOCK_STEPS % (model.n_steps * model.n_envs) != 0:
        raise ValueError("BLOCK_STEPS must contain complete PPO rollouts.")

    config = {
        "source_checkpoint": str(SOURCE),
        "initial_steps": initial_steps,
        "learning_rate": LEARNING_RATE,
        "block_steps": BLOCK_STEPS,
        "number_of_blocks": NUMBER_OF_BLOCKS,
        "validation_seeds": VALIDATION_SEEDS,
        "training_block_seeds": [
            200 + block for block in range(1, NUMBER_OF_BLOCKS + 1)
        ],
        "training_scenario": "random_parallel",
        "n_steps": model.n_steps,
        "batch_size": model.batch_size,
        "n_epochs": model.n_epochs,
        "gamma": model.gamma,
        "gae_lambda": model.gae_lambda,
        "ent_coef": model.ent_coef,
        "scope": (
            "Development experiment using repeated validation scenarios. "
            "Not a held-out test or a multi-training-seed comparison."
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

        rows = [
            rollout(
                raw_env,
                scenario="random_parallel",
                seed=seed,
                model=model,
            )
            for seed in VALIDATION_SEEDS
        ]

        summary = summarize(rows)

        fixed = rollout(
            raw_env,
            scenario="parallel",
            seed=42,
            model=model,
        )

        record = {
            "label": label,
            "cumulative_steps": int(model.num_timesteps),
            "randomized_validation": summary,
            "fixed_scenario": fixed,
            "episodes": rows,
        }

        # Prioritize team success, then arrivals, then final distance.
        distances = summary["mean_final_goal_distances_m"]
        score = (
            summary["team_success_count"],
            summary["mean_robots_reached"],
            -sum(distances) / len(distances),
        )

        if best_score is None or score > best_score:
            best_score = score
            best_steps = int(model.num_timesteps)
            model.save(str(OUTPUT / "best_model.zip"))
            save_json(OUTPUT / "best_results.json", record)
            print(f"NEW BEST CHECKPOINT: {best_steps}", flush=True)

        history.append(record)
        save_json(OUTPUT / "validation_history.json", history)

        print(
            f"VALIDATION | Steps={model.num_timesteps} | "
            f"success={summary['team_success_count']}/{len(rows)} | "
            f"arrivals={summary['mean_robots_reached']:.2f}/3 | "
            f"boundary={summary['boundary_count']} | "
            f"timeouts={summary['timeout_count']} | "
            f"fixed_success={fixed['team_success']}",
            flush=True,
        )

    print(
        f"STARTING LOW-LR EXPERIMENT\n"
        f"Source: {SOURCE}\n"
        f"Initial steps: {initial_steps}\n"
        f"Learning rate: {actual_lr}\n"
        f"Output: {OUTPUT}",
        flush=True,
    )

    # Include the starting policy in best-checkpoint selection.
    validate("before_training")

    for block in range(1, NUMBER_OF_BLOCKS + 1):
        print(
            f"\nTRAINING BLOCK {block}/{NUMBER_OF_BLOCKS}",
            flush=True,
        )

        # Validation changes the shared simulator state.
        # Force a fresh training reset instead of reusing cached observations.
        model.set_env(env, force_reset=True)
        model.set_random_seed(200 + block)

        started = time.perf_counter()
        model.learn(
            total_timesteps=BLOCK_STEPS,
            reset_num_timesteps=False,
        )
        training_seconds += time.perf_counter() - started

        model.save(str(OUTPUT / "latest_model.zip"))
        validate(f"after_block_{block}")

    run_summary = {
        "source_checkpoint": str(SOURCE),
        "initial_steps": initial_steps,
        "final_steps": int(model.num_timesteps),
        "additional_steps": int(model.num_timesteps) - initial_steps,
        "learning_rate": LEARNING_RATE,
        "training_wall_seconds": training_seconds,
        "total_wall_seconds": time.perf_counter() - experiment_start,
        "best_steps": best_steps,
        "best_checkpoint": str(OUTPUT / "best_model.zip"),
        "latest_checkpoint": str(OUTPUT / "latest_model.zip"),
        "validation_seeds": VALIDATION_SEEDS,
        "scope": config["scope"],
    }

    save_json(OUTPUT / "run_summary.json", run_summary)
    env.close()

    print("\nLOW-LR EXPERIMENT COMPLETE", flush=True)
    print(json.dumps(run_summary, indent=2), flush=True)


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except BaseException:
        exit_code = 1
        traceback.print_exc()
    finally:
        # Flush errors/results before Isaac Sim shuts down.
        sys.stdout.flush()
        sys.stderr.flush()
        simulation_app.close()

    sys.exit(exit_code)