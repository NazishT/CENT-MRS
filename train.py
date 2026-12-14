"""CENT-MRS: centralized PPO curriculum Stage 2.

Continue from the successful Stage 1 checkpoint.

Training distance: 1.0–2.0 m.

Evaluate:
    Stage 1 retention
    Stage 2 learning
    Original random parallel
    Original random heading
    Original fixed parallel
"""

from pathlib import Path
import json
import os
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "outputs/ppo_collective_curriculum_stage1"
CHECKPOINT = SOURCE / "best_model.zip"

OUTPUT = ROOT / "outputs/ppo_collective_curriculum_stage2"

if not CHECKPOINT.is_file():
    raise SystemExit(f"Missing checkpoint: {CHECKPOINT}")

if OUTPUT.exists():
    raise SystemExit(
        f"Output directory already exists: {OUTPUT}"
    )

source_config = json.loads(
    (SOURCE / "config.json").read_text()
)

source_summary = json.loads(
    (SOURCE / "run_summary.json").read_text()
)

if not source_summary["stage_gate_passed"]:
    raise SystemExit("Stage 1 has not passed its training gate.")

from navigation import (
    CentralNavigationEnv,
    simulation_app,
    rollout,
    summarize,
)

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure


STAGE = 2
EXPECTED_START_STEPS = 102_400

BLOCK_STEPS = 25_600
MAX_BLOCKS = 4

REQUIRED_SUCCESSES = 18
REQUIRED_CONSECUTIVE_CHECKS = 2

BLOCK_RESET_SEEDS = [1005, 1006, 1007, 1008]

STAGE1_SEEDS = list(range(30000, 30020))
STAGE2_SEEDS = list(range(30000, 30020))

PARALLEL_SEEDS = list(range(10000, 10020))
HEADING_SEEDS = list(range(20000, 20020))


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


def extended_summary(rows):
    summary = summarize(rows)

    count = len(rows)

    summary["per_target_visit_counts"] = [
        sum(
            bool(row["visited_targets"][j])
            for row in rows
        )
        for j in range(3)
    ]

    summary["per_robot_contribution_counts"] = [
        sum(
            robot in row["first_visitor"]
            for row in rows
        )
        for robot in range(3)
    ]

    summary["per_robot_mean_path_m"] = [
        sum(
            row["path_lengths_m"][robot]
            for row in rows
        ) / count
        for robot in range(3)
    ]

    summary["per_robot_stationary_counts"] = [
        sum(
            row["path_lengths_m"][robot] <= 0.001
            for row in rows
        )
        for robot in range(3)
    ]

    summary["all_robots_contributed"] = sum(
        len(set(row["first_visitor"]) - {None}) == 3
        for row in rows
    )

    successful = [
        row for row in rows
        if row["team_success"]
    ]

    summary["mean_successful_team_distance_m"] = (
        sum(
            row["total_team_distance_m"]
            for row in successful
        ) / len(successful)
        if successful else None
    )

    return summary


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

        if raw_env.task_version != source_config["task_version"]:
            raise RuntimeError("Task version mismatch.")

        if raw_env.reset_version != source_config["reset_version"]:
            raise RuntimeError("Curriculum version mismatch.")

        if raw_env.observation_space.shape != (22,):
            raise RuntimeError("Expected 22 observations.")

        if raw_env.action_space.shape != (6,):
            raise RuntimeError("Expected six actions.")

        reward_coefficients = {
            "progress": raw_env.progress_weight,
            "first_visit": raw_env.visit_bonus,
            "completion": raw_env.completion_bonus,
            "time_per_second": raw_env.time_cost_per_second,
            "failure": raw_env.failure_penalty,
        }

        if reward_coefficients != source_config["reward_coefficients"]:
            raise RuntimeError("Reward coefficients have changed.")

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

        # Restore the actor, critic, optimizer and PPO settings.

        model = PPO.load(
            str(CHECKPOINT),
            env=env,
            device="cpu",
            force_reset=True,
        )

        starting_steps = int(model.num_timesteps)

        if starting_steps != EXPECTED_START_STEPS:
            raise RuntimeError(
                f"Expected {EXPECTED_START_STEPS} steps, "
                f"found {starting_steps}."
            )

        logger = configure(
            str(OUTPUT / "ppo_logs"),
            ["stdout", "csv"],
        )

        model.set_logger(logger)

        config = dict(source_config)

        config.update({
            "initialization": "stage1_best_checkpoint",
            "source_checkpoint": str(CHECKPOINT),
            "starting_training_steps": starting_steps,
            "curriculum_stage": STAGE,
            "initial_distance_range_m": list(
                raw_env.curriculum_ranges[STAGE]
            ),
            "training_block_reset_seeds": BLOCK_RESET_SEEDS,
            "maximum_additional_steps": BLOCK_STEPS * MAX_BLOCKS,
            "planned_cumulative_steps": (
                starting_steps + BLOCK_STEPS * MAX_BLOCKS
            ),
            "stage_validation_seeds": STAGE2_SEEDS,
            "retention_validation_seeds": STAGE1_SEEDS,
            "stage_gate": {
                "stage2_required_successes": 18,
                "stage1_required_successes": 18,
                "consecutive_checks": 2,
            },
            "checkpoint_selection": (
                "Maximize the lower success count across Stages 1 "
                "and 2, then Stage 2 successes, Stage 2 coverage, "
                "safety and successful completion efficiency."
            ),
            "scope": (
                "Stage 2 curriculum development experiment. "
                "Continues Stage 1 policy. Repeated validation "
                "scenarios, single training lineage."
            ),
        })

        save_json(OUTPUT / "config.json", config)

        history = []

        best_score = None
        best_steps = None

        consecutive_passes = 0

        training_seconds = 0.0
        experiment_start = time.perf_counter()

        print(
            "\nSTARTING CURRICULUM STAGE 2\n"
            f"Checkpoint: {CHECKPOINT}\n"
            f"Starting steps: {starting_steps}\n"
            "Initial distance: 1.0–2.0 m\n"
            f"Learning rate: {model.lr_schedule(1.0)}\n"
            f"Maximum additional steps: {BLOCK_STEPS * MAX_BLOCKS}\n"
            f"Output: {OUTPUT}",
            flush=True,
        )

        # Establish matching Stage 2 baseline.

        baseline_rows = [
            rollout(
                raw_env,
                "curriculum_parallel",
                seed,
                curriculum_stage=2,
            )
            for seed in STAGE2_SEEDS
        ]

        baseline = extended_summary(baseline_rows)

        save_json(
            OUTPUT / "stage_baseline.json",
            {
                "summary": baseline,
                "episodes": baseline_rows,
            }
        )

        print(
            f"STAGE BASELINE | {json.dumps(baseline)}",
            flush=True,
        )

        if baseline["team_success_count"] != len(STAGE2_SEEDS):
            raise RuntimeError("Stage 2 baseline regression.")

        def validate(label, count_for_gate):

            nonlocal best_score
            nonlocal best_steps
            nonlocal consecutive_passes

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
                    STAGE1_SEEDS,
                    1,
                ),
                (
                    "curriculum_stage_2",
                    "curriculum_parallel",
                    STAGE2_SEEDS,
                    2,
                ),
                (
                    "random_parallel",
                    "random_parallel",
                    PARALLEL_SEEDS,
                    None,
                ),
                (
                    "random_heading",
                    "random_heading",
                    HEADING_SEEDS,
                    None,
                ),
            ]

            for name, scenario, seeds, stage in cases:

                rows = [
                    rollout(
                        raw_env,
                        scenario,
                        seed,
                        model,
                        curriculum_stage=stage,
                    )
                    for seed in seeds
                ]

                summary = extended_summary(rows)

                record["validation"][name] = summary
                record["episodes"][name] = rows

                completion = summary[
                    "mean_completion_time_success_s"
                ]

                completion_text = (
                    "N/A"
                    if completion is None
                    else f"{completion:.3f}s"
                )

                paths = [
                    round(value, 3)
                    for value in summary["per_robot_mean_path_m"]
                ]

                print(
                    f"VALIDATION | Steps={model.num_timesteps} | "
                    f"scenario={name} | "
                    f"success={summary['team_success_count']}/20 | "
                    f"targets={summary['mean_targets_visited']:.2f}/3 | "
                    f"A/B/C={summary['per_target_visit_counts']} | "
                    f"collision={summary['collision_count']} | "
                    f"boundary={summary['boundary_count']} | "
                    f"timeouts={summary['timeout_count']} | "
                    f"completion={completion_text}",
                    flush=True,
                )

                print(
                    f"CONTRIBUTION | {name} | "
                    f"R0/R1/R2="
                    f"{summary['per_robot_contribution_counts']} | "
                    f"stationary="
                    f"{summary['per_robot_stationary_counts']} | "
                    f"paths={paths} | "
                    f"all_contributed="
                    f"{summary['all_robots_contributed']}/20",
                    flush=True,
                )

            fixed = rollout(
                raw_env,
                "parallel",
                42,
                model,
            )

            record["fixed_scenario"] = fixed

            print(
                f"FIXED | Steps={model.num_timesteps} | "
                f"success={fixed['team_success']} | "
                f"targets={fixed['targets_visited']}/3",
                flush=True,
            )

            retention = record["validation"][
                "curriculum_stage_1"
            ]

            primary = record["validation"][
                "curriculum_stage_2"
            ]

            stage1_success = retention["team_success_count"]
            stage2_success = primary["team_success_count"]

            primary_rows = record["episodes"][
                "curriculum_stage_2"
            ]

            failures = sum(
                row["collision_pair"] is not None
                or row["boundary_violation"]
                for row in primary_rows
            )

            completion = primary[
                "mean_completion_time_success_s"
            ]

            distance = primary[
                "mean_successful_team_distance_m"
            ]

            score = (
                min(stage1_success, stage2_success),
                stage2_success,
                primary["mean_targets_visited"],
                -failures,
                -completion if completion is not None
                else -float("inf"),
                -distance if distance is not None
                else -float("inf"),
            )

            if count_for_gate:

                passed = (
                    stage1_success >= REQUIRED_SUCCESSES
                    and stage2_success >= REQUIRED_SUCCESSES
                )

                if passed:
                    consecutive_passes += 1
                else:
                    consecutive_passes = 0

            record["consecutive_stage_passes"] = (
                consecutive_passes
            )

            if best_score is None or score > best_score:

                best_score = score
                best_steps = int(model.num_timesteps)

                save_model(model, "best_model")

                save_json(
                    OUTPUT / "best_results.json",
                    record,
                )

                print(
                    f"NEW BEST CHECKPOINT | Steps={best_steps} | "
                    f"Stage1={stage1_success}/20 | "
                    f"Stage2={stage2_success}/20",
                    flush=True,
                )

            history.append(record)

            save_json(
                OUTPUT / "validation_history.json",
                history,
            )

            print(
                f"STAGE GATE | "
                f"retention={stage1_success}/20 | "
                f"stage2={stage2_success}/20 | "
                f"consecutive_passes="
                f"{consecutive_passes}/"
                f"{REQUIRED_CONSECUTIVE_CHECKS}",
                flush=True,
            )

            return (
                consecutive_passes
                >= REQUIRED_CONSECUTIVE_CHECKS
            )

        def write_status(blocks, completed=False, reason=None):

            save_json(
                OUTPUT / "run_summary.json",
                {
                    "completed": completed,
                    "completed_blocks": blocks,
                    "curriculum_stage": STAGE,
                    "starting_training_steps": starting_steps,
                    "additional_completed_steps": (
                        int(model.num_timesteps) - starting_steps
                    ),
                    "cumulative_training_steps": int(
                        model.num_timesteps
                    ),
                    "stage_gate_passed": (
                        consecutive_passes
                        >= REQUIRED_CONSECUTIVE_CHECKS
                    ),
                    "consecutive_stage_passes":
                        consecutive_passes,
                    "stop_reason": reason,
                    "training_wall_seconds": training_seconds,
                    "total_wall_seconds": (
                        time.perf_counter() - experiment_start
                    ),
                    "best_steps": best_steps,
                    "best_checkpoint": str(
                        OUTPUT / "best_model.zip"
                    ),
                    "latest_checkpoint": str(
                        OUTPUT / "latest_model.zip"
                    ),
                    "scope": config["scope"],
                },
            )

        # Measure transfer to Stage 2 before any additional learning.

        save_model(model, "latest_model")
        write_status(0)

        validate(
            "before_stage2_training",
            count_for_gate=False,
        )

        write_status(0)

        for block, reset_seed in enumerate(
            BLOCK_RESET_SEEDS,
            start=1,
        ):

            print(
                f"\nTRAINING BLOCK {block}/{MAX_BLOCKS}",
                flush=True,
            )

            raw_env.set_curriculum_stage(STAGE)

            model.set_env(
                env,
                force_reset=True,
            )

            model.get_env().seed(reset_seed)

            started = time.perf_counter()

            model.learn(
                total_timesteps=BLOCK_STEPS,
                reset_num_timesteps=False,
                log_interval=1,
            )

            training_seconds += (
                time.perf_counter() - started
            )

            logger.record(
                "time/total_timesteps",
                model.num_timesteps,
            )

            logger.dump(step=model.num_timesteps)

            save_model(model, "latest_model")
            write_status(block)

            gate_passed = validate(
                f"after_block_{block}",
                count_for_gate=True,
            )

            finished = gate_passed or block == MAX_BLOCKS

            if gate_passed:
                reason = "stage_gate_passed"
            elif finished:
                reason = "stage_training_budget_exhausted"
            else:
                reason = None

            write_status(
                block,
                completed=finished,
                reason=reason,
            )

            if finished:
                break

        print(
            "\nCURRICULUM STAGE 2 COMPLETE",
            flush=True,
        )

        print(
            f"Stage gate passed: {gate_passed}",
            flush=True,
        )

        print(
            f"Best checkpoint steps: {best_steps}",
            flush=True,
        )

        print(
            f"Files saved in: {OUTPUT}",
            flush=True,
        )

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