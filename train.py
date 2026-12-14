"""Fresh centralized PPO training on curriculum Stage 1."""

from pathlib import Path
import json
import os
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/ppo_collective_curriculum_stage1"

if OUTPUT.exists():
    raise SystemExit(
        f"Output directory already exists: {OUTPUT}\n"
        "Inspect its results before starting another run."
    )

from navigation import (
    CentralNavigationEnv,
    simulation_app,
    rollout,
    summarize,
)

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure


TRAINING_SEED = 42
LEARNING_RATE = 1e-4
BLOCK_STEPS = 25_600
MAX_BLOCKS = 4
STAGE = 1
REQUIRED_SUCCESSES = 18
REQUIRED_CONSECUTIVE_CHECKS = 2

STAGE_SEEDS = list(range(30000, 30020))
ORIGINAL_SEEDS = {
    "random_parallel": list(range(10000, 10020)),
    "random_heading": list(range(20000, 20020)),
}


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def save_model(model, name):
    temporary = OUTPUT / f"{name}.tmp.zip"
    model.save(str(temporary))
    temporary.replace(OUTPUT / f"{name}.zip")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)
    env = None
    logger = None

    try:
        raw_env = CentralNavigationEnv(
            scenario="curriculum_parallel",
            observation_mode="collective",
            curriculum_stage=STAGE,
        )

        if raw_env.task_version != "collective_visitation_v2_progress":
            raise RuntimeError("Unexpected task version.")
        if raw_env.reset_version != "distance_curriculum_v1":
            raise RuntimeError("Unexpected curriculum reset version.")
        if raw_env.observation_space.shape != (22,):
            raise RuntimeError("Expected 22 observations.")

        env = Monitor(
            raw_env,
            filename=str(OUTPUT / "training.monitor.csv"),
            info_keywords=(
                "team_success",
                "targets_visited",
                "coverage",
                "boundary_violation",
                "timeout",
                "total_team_distance_m",
            ),
        )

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

        logger = configure(
            str(OUTPUT / "ppo_logs"), ["stdout", "csv"]
        )
        model.set_logger(logger)

        config = {
            "initialization": "fresh",
            "task_version": raw_env.task_version,
            "reset_version": raw_env.reset_version,
            "training_scenario": "curriculum_parallel",
            "curriculum_stage": STAGE,
            "initial_distance_range_m": list(
                raw_env.curriculum_ranges[STAGE]
            ),
            "observation_size": 22,
            "training_seed": TRAINING_SEED,
            "training_block_reset_seeds": [
                1000 + block for block in range(1, MAX_BLOCKS + 1)
            ],
            "learning_rate": LEARNING_RATE,
            "block_steps": BLOCK_STEPS,
            "maximum_blocks": MAX_BLOCKS,
            "maximum_training_steps": BLOCK_STEPS * MAX_BLOCKS,
            "n_steps": 512,
            "batch_size": 128,
            "n_epochs": 10,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
            "ent_coef": 0.01,
            "net_arch": [128, 128],
            "reward_coefficients": {
                "progress": raw_env.progress_weight,
                "first_visit": raw_env.visit_bonus,
                "completion": raw_env.completion_bonus,
                "time_per_second": raw_env.time_cost_per_second,
                "failure": raw_env.failure_penalty,
            },
            "stage_validation_seeds": STAGE_SEEDS,
            "original_validation_seeds": ORIGINAL_SEEDS,
            "stage_gate": {
                "required_successes_out_of_20": REQUIRED_SUCCESSES,
                "consecutive_post_training_checks":
                    REQUIRED_CONSECUTIVE_CHECKS,
            },
            "checkpoint_selection": (
                "Stage 1: maximize successes, then mean targets visited, "
                "then minimize failure episodes, then minimize mean "
                "successful completion time."
            ),
            "scope": (
                "Single fresh training seed with repeated development "
                "validation. Stage 1 success does not establish success "
                "on the original scenarios. No automatic stage promotion."
            ),
        }
        save_json(OUTPUT / "config.json", config)

        start_time = time.perf_counter()
        training_seconds = 0.0
        history = []
        best_score = None
        best_steps = None
        consecutive_passes = 0

        # Matching baseline for meaningful Stage 1 time comparisons.
        baseline_rows = [
            rollout(
                raw_env,
                "curriculum_parallel",
                seed,
                curriculum_stage=STAGE,
            )
            for seed in STAGE_SEEDS
        ]
        baseline = summarize(baseline_rows)
        save_json(OUTPUT / "stage_baseline.json", {
            "summary": baseline,
            "episodes": baseline_rows,
        })
        if baseline["team_success_count"] != len(STAGE_SEEDS):
            raise RuntimeError(
                "Stage 1 baseline failed; inspect stage_baseline.json."
            )
        print(
            f"STAGE BASELINE | {json.dumps(baseline)}",
            flush=True,
        )

        def validate(label, count_for_gate):
            nonlocal best_score, best_steps, consecutive_passes

            record = {
                "label": label,
                "cumulative_steps": int(model.num_timesteps),
                "curriculum_stage": STAGE,
                "validation": {},
                "episodes": {},
            }

            cases = [
                (
                    "curriculum_stage_1",
                    "curriculum_parallel",
                    STAGE_SEEDS,
                    STAGE,
                ),
                ("random_parallel", "random_parallel",
                 ORIGINAL_SEEDS["random_parallel"], None),
                ("random_heading", "random_heading",
                 ORIGINAL_SEEDS["random_heading"], None),
            ]

            for name, scenario, seeds, stage in cases:
                rows = [
                    rollout(
                        raw_env, scenario, seed, model,
                        curriculum_stage=stage,
                    )
                    for seed in seeds
                ]
                summary = summarize(rows)
                summary["per_target_visit_counts"] = [
                    sum(bool(row["visited_targets"][j]) for row in rows)
                    for j in range(3)
                ]
                record["episodes"][name] = rows
                record["validation"][name] = summary

                completion = summary["mean_completion_time_success_s"]
                completion_text = (
                    "N/A" if completion is None else f"{completion:.3f}s"
                )
                print(
                    f"VALIDATION | Steps={model.num_timesteps} | "
                    f"scenario={name} | "
                    f"success={summary['team_success_count']}/{len(rows)} | "
                    f"targets={summary['mean_targets_visited']:.2f}/3 | "
                    f"A/B/C={summary['per_target_visit_counts']} | "
                    f"collision={summary['collision_count']} | "
                    f"boundary={summary['boundary_count']} | "
                    f"timeouts={summary['timeout_count']} | "
                    f"successful_completion={completion_text}",
                    flush=True,
                )

            fixed = rollout(raw_env, "parallel", 42, model)
            record["fixed_scenario"] = fixed
            print(
                f"FIXED | Steps={model.num_timesteps} | "
                f"success={fixed['team_success']} | "
                f"targets={fixed['targets_visited']}/3",
                flush=True,
            )

            primary = record["validation"]["curriculum_stage_1"]
            rows = record["episodes"]["curriculum_stage_1"]
            failures = sum(
                row["collision_pair"] is not None
                or row["boundary_violation"]
                for row in rows
            )
            completion = primary["mean_completion_time_success_s"]

            score = (
                primary["team_success_count"],
                primary["mean_targets_visited"],
                -failures,
                -completion if completion is not None else -float("inf"),
            )

            if best_score is None or score > best_score:
                best_score = score
                best_steps = int(model.num_timesteps)
                save_model(model, "best_model")
                save_json(OUTPUT / "best_results.json", record)
                print(
                    f"NEW BEST CHECKPOINT | Steps={best_steps} | "
                    f"stage_success={primary['team_success_count']}/20",
                    flush=True,
                )

            if count_for_gate:
                if primary["team_success_count"] >= REQUIRED_SUCCESSES:
                    consecutive_passes += 1
                else:
                    consecutive_passes = 0

            record["consecutive_stage_passes"] = consecutive_passes
            history.append(record)
            save_json(OUTPUT / "validation_history.json", history)

            print(
                f"STAGE GATE | consecutive_passes="
                f"{consecutive_passes}/{REQUIRED_CONSECUTIVE_CHECKS}",
                flush=True,
            )
            return consecutive_passes >= REQUIRED_CONSECUTIVE_CHECKS

        def write_status(blocks, completed=False, reason=None):
            save_json(OUTPUT / "run_summary.json", {
                "completed": completed,
                "completed_blocks": blocks,
                "cumulative_training_steps": int(model.num_timesteps),
                "curriculum_stage": STAGE,
                "stage_gate_passed": (
                    consecutive_passes >= REQUIRED_CONSECUTIVE_CHECKS
                ),
                "consecutive_stage_passes": consecutive_passes,
                "stop_reason": reason,
                "training_wall_seconds": training_seconds,
                "total_wall_seconds": time.perf_counter() - start_time,
                "best_steps": best_steps,
                "best_checkpoint": str(OUTPUT / "best_model.zip"),
                "latest_checkpoint": str(OUTPUT / "latest_model.zip"),
                "scope": config["scope"],
            })

        print(
            "\nSTARTING FRESH CURRICULUM STAGE 1\n"
            "Initial distance: 0.5–1.0 m\n"
            "Three robots, three shared targets\n"
            f"Learning rate: {LEARNING_RATE}\n"
            f"Maximum steps: {BLOCK_STEPS * MAX_BLOCKS}\n"
            f"Output: {OUTPUT}",
            flush=True,
        )

        save_model(model, "latest_model")
        write_status(0)
        validate("before_training", count_for_gate=False)
        write_status(0)

        for block in range(1, MAX_BLOCKS + 1):
            print(f"\nTRAINING BLOCK {block}/{MAX_BLOCKS}", flush=True)

            # Evaluation changed the shared simulator state.
            # Reset into the default curriculum training scenario.
            raw_env.set_curriculum_stage(STAGE)
            model.set_env(env, force_reset=True)
            model.get_env().seed(1000 + block)

            started = time.perf_counter()
            model.learn(
                total_timesteps=BLOCK_STEPS,
                reset_num_timesteps=False,
                log_interval=1,
            )
            training_seconds += time.perf_counter() - started

            logger.record("time/total_timesteps", model.num_timesteps)
            logger.dump(step=model.num_timesteps)

            save_model(model, "latest_model")
            write_status(block)

            gate_passed = validate(
                f"after_block_{block}", count_for_gate=True
            )
            finished = gate_passed or block == MAX_BLOCKS
            reason = (
                "stage_gate_passed" if gate_passed
                else "stage_training_budget_exhausted" if finished
                else None
            )
            write_status(block, completed=finished, reason=reason)

            if finished:
                break

        print("\nCURRICULUM STAGE 1 COMPLETE", flush=True)
        print(f"Stage gate passed: {gate_passed}", flush=True)
        print(f"Best checkpoint steps: {best_steps}", flush=True)
        print(f"Files saved in: {OUTPUT}", flush=True)

    finally:
        if env is not None:
            env.close()
        if logger is not None:
            logger.close()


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
        try:
            simulation_app.close()
        finally:
            os._exit(exit_code)