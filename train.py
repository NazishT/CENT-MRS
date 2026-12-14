"""CENT-MRS: Stage 2 low-learning-rate experiment.

Continue training from the successful 204,800-step checkpoint.

Controlled experiment:
    Previous learning rate: 0.0001
    New learning rate:      0.00003

Preserve:
    Actor and critic weights
    Optimizer moments
    Environment
    Reward function
    PPO architecture and hyperparameters
    Training reset seed
    Validation scenarios

Additional training: 25,600 steps.
"""

from pathlib import Path
import json
import os
import sys
import time
import traceback
import hashlib
import zipfile
import io


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "outputs/ppo_collective_curriculum_stage2"

CHECKPOINT = SOURCE / "latest_model.zip"

OUTPUT = ROOT / "outputs/ppo_collective_curriculum_stage2_low_lr"

PREVIOUS_EXPERIMENT = (
    ROOT / "outputs/ppo_collective_curriculum_stage2_confirmation"
)


# ============================================================
# 2. PRE-FLIGHT CHECKS
# ============================================================

if not CHECKPOINT.is_file():
    raise SystemExit(
        f"Missing source checkpoint: {CHECKPOINT}"
    )

if OUTPUT.exists():
    raise SystemExit(
        f"Output directory already exists: {OUTPUT}\n"
        "Inspect existing results before starting another run."
    )

source_summary = json.loads(
    (SOURCE / "run_summary.json").read_text()
)

source_config = json.loads(
    (SOURCE / "config.json").read_text()
)

source_history = json.loads(
    (SOURCE / "validation_history.json").read_text()
)


# ============================================================
# 3. ISAAC SIM AND PPO IMPORTS
# ============================================================

from navigation import (
    CentralNavigationEnv,
    simulation_app,
    rollout,
    summarize,
)

import numpy as np
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure


# ============================================================
# 4. EXPERIMENT PARAMETERS
# ============================================================

EXPECTED_START_STEPS = 204_800

EXPECTED_START_UPDATES = 4_000

ADDITIONAL_STEPS = 25_600

TRAINING_STAGE = 2

RESET_SEED = 1009

OLD_LEARNING_RATE = 0.0001

NEW_LEARNING_RATE = 0.00003

REQUIRED_SUCCESSES = 18

REQUIRED_CONSECUTIVE_PASSES = 2

VALIDATION_SEEDS = list(range(30000, 30020))

FRESH_SEEDS = list(range(40000, 40020))

PARALLEL_SEEDS = list(range(10000, 10020))

HEADING_SEEDS = list(range(20000, 20020))


# ============================================================
# 5. FILE SAVING UTILITIES
# ============================================================

def save_json(path, data):

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False,
        ) + "\n"
    )

    temporary.replace(path)


def save_model(model, name):

    temporary = OUTPUT / f"{name}.tmp.zip"

    model.save(str(temporary))

    temporary.replace(
        OUTPUT / f"{name}.zip"
    )


# ============================================================
# 6. CHECKPOINT VERIFICATION
# ============================================================

def policy_hash(state_dict):
    """Calculate a reproducible hash of policy tensors."""

    digest = hashlib.sha256()

    for name in sorted(state_dict):

        tensor = (
            state_dict[name]
            .detach()
            .cpu()
            .contiguous()
        )

        digest.update(name.encode())

        digest.update(
            str(tensor.dtype).encode()
        )

        digest.update(
            str(tuple(tensor.shape)).encode()
        )

        digest.update(
            tensor.numpy().tobytes()
        )

    return digest.hexdigest()


def verify_checkpoint(model):

    print(
        "\nVERIFYING SOURCE CHECKPOINT",
        flush=True,
    )

    with zipfile.ZipFile(CHECKPOINT, "r") as archive:

        metadata = json.loads(
            archive.read("data")
        )

        saved_policy = torch.load(
            io.BytesIO(
                archive.read("policy.pth")
            ),
            map_location="cpu",
            weights_only=True,
        )

        saved_optimizer = torch.load(
            io.BytesIO(
                archive.read("policy.optimizer.pth")
            ),
            map_location="cpu",
            weights_only=True,
        )

    loaded_policy = model.policy.state_dict()

    loaded_optimizer = (
        model.policy.optimizer.state_dict()
    )

    source_hash = policy_hash(saved_policy)

    loaded_hash = policy_hash(loaded_policy)

    print(
        f"Source checkpoint steps: "
        f"{metadata['num_timesteps']}",
        flush=True,
    )

    print(
        f"Loaded model steps: "
        f"{model.num_timesteps}",
        flush=True,
    )

    print(
        f"Source PPO updates: "
        f"{metadata['_n_updates']}",
        flush=True,
    )

    print(
        f"Loaded PPO updates: "
        f"{model._n_updates}",
        flush=True,
    )

    print(
        f"Source policy hash: {source_hash}",
        flush=True,
    )

    print(
        f"Loaded policy hash: {loaded_hash}",
        flush=True,
    )

    if source_hash != loaded_hash:
        raise RuntimeError(
            "Loaded policy weights differ from source."
        )

    if model.num_timesteps != EXPECTED_START_STEPS:
        raise RuntimeError(
            "Unexpected starting timestep count."
        )

    if model._n_updates != EXPECTED_START_UPDATES:
        raise RuntimeError(
            "Unexpected starting PPO update count."
        )

    if not saved_optimizer["state"]:
        raise RuntimeError(
            "Source optimizer state is empty."
        )

    if (
        saved_optimizer["state"].keys()
        != loaded_optimizer["state"].keys()
    ):
        raise RuntimeError(
            "Optimizer parameter IDs differ."
        )

    # Verify all saved optimizer tensors, including
    # Adam moments and step counters.

    for parameter_id, saved_state in (
        saved_optimizer["state"].items()
    ):

        current_state = loaded_optimizer["state"][
            parameter_id
        ]

        if saved_state.keys() != current_state.keys():
            raise RuntimeError(
                "Optimizer state fields differ."
            )

        for key, saved_value in saved_state.items():

            current_value = current_state[key]

            if torch.is_tensor(saved_value):

                if not torch.equal(
                    saved_value.cpu(),
                    current_value.cpu(),
                ):
                    raise RuntimeError(
                        f"Optimizer mismatch: "
                        f"{parameter_id}, {key}"
                    )

            elif saved_value != current_value:

                raise RuntimeError(
                    f"Optimizer mismatch: "
                    f"{parameter_id}, {key}"
                )

    print(
        "PASS: Actor and critic weights restored",
        flush=True,
    )

    print(
        "PASS: Optimizer state restored",
        flush=True,
    )

    print(
        "PASS: Training timestep counter restored",
        flush=True,
    )

    print(
        "PASS: PPO update counter restored",
        flush=True,
    )

    return {
        "source_policy_hash": source_hash,
        "loaded_policy_hash": loaded_hash,
        "weights_identical": True,
        "optimizer_state_identical": True,
        "starting_steps": int(model.num_timesteps),
        "starting_updates": int(model._n_updates),
    }


# ============================================================
# 7. LEARNING RATE MODIFICATION
# ============================================================

def configure_learning_rate(model):

    original_lr = float(
        model.lr_schedule(1.0)
    )

    print(
        "\nCONFIGURING LEARNING RATE",
        flush=True,
    )

    print(
        f"Original learning rate: {original_lr}",
        flush=True,
    )

    if not np.isclose(
        original_lr,
        OLD_LEARNING_RATE,
    ):
        raise RuntimeError(
            "Unexpected source learning rate."
        )

    # Update the model's learning-rate configuration.

    model.learning_rate = NEW_LEARNING_RATE

    # Rebuild SB3's schedule using the new constant LR.

    model._setup_lr_schedule()

    # Update Adam without resetting optimizer moments.

    for group in model.policy.optimizer.param_groups:

        group["lr"] = NEW_LEARNING_RATE

    # Verify that the schedule remains constant throughout
    # the training block.

    for progress in (1.0, 0.5, 0.0):

        scheduled_lr = float(
            model.lr_schedule(progress)
        )

        if not np.isclose(
            scheduled_lr,
            NEW_LEARNING_RATE,
            rtol=1e-8,
            atol=1e-12,
        ):
            raise RuntimeError(
                "Learning rate schedule update failed."
            )

    for group in model.policy.optimizer.param_groups:

        if not np.isclose(
            group["lr"],
            NEW_LEARNING_RATE,
            rtol=1e-8,
            atol=1e-12,
        ):
            raise RuntimeError(
                "Optimizer learning rate update failed."
            )

    print(
        f"New learning rate: "
        f"{model.lr_schedule(1.0)}",
        flush=True,
    )

    print(
        "PASS: Learning rate schedule updated",
        flush=True,
    )

    print(
        "PASS: Optimizer learning rate updated",
        flush=True,
    )


# ============================================================
# 8. EXTENDED PERFORMANCE METRICS
# ============================================================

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

    summary["success_rate"] = (
        summary["team_success_count"] / count
    )

    summary["mean_coverage"] = (
        summary["mean_targets_visited"] / 3
    )

    return summary


# ============================================================
# 9. EVALUATION
# ============================================================

def evaluate_case(
    env,
    model,
    name,
    scenario,
    seeds,
    stage=None,
):

    rows = [
        rollout(
            env,
            scenario,
            seed,
            model,
            curriculum_stage=stage,
        )
        for seed in seeds
    ]

    summary = extended_summary(rows)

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
        f"success={summary['team_success_count']}/{len(rows)} | "
        f"targets={summary['mean_targets_visited']:.2f}/3 | "
        f"A/B/C={summary['per_target_visit_counts']} | "
        f"collision={summary['collision_count']} | "
        f"boundary={summary['boundary_count']} | "
        f"timeouts={summary['timeout_count']} | "
        f"completion={completion_text} | "
        f"distance={summary['mean_total_team_distance_m']:.3f}m",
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
        f"{summary['all_robots_contributed']}/{len(rows)}",
        flush=True,
    )

    return summary, rows


# ============================================================
# 10. COMPARE PREVIOUS LEARNING RATE
# ============================================================

def compare_experiments(record):

    previous_path = (
        PREVIOUS_EXPERIMENT / "results.json"
    )

    if not previous_path.is_file():

        print(
            "Previous confirmation results unavailable.",
            flush=True,
        )

        return {}

    old_record = json.loads(
        previous_path.read_text()
    )

    if (
        old_record.get("cumulative_steps")
        != record["cumulative_steps"]
    ):

        print(
            "Previous experiment has different training steps.",
            flush=True,
        )

        return {}

    comparison = {}

    print(
        "\nLEARNING RATE COMPARISON",
        flush=True,
    )

    for name, new_summary in (
        record["validation"].items()
    ):

        if name not in old_record["validation"]:
            continue

        old_summary = old_record["validation"][name]

        old_seeds = [
            row["seed"]
            for row in old_record["episodes"][name]
        ]

        new_seeds = [
            row["seed"]
            for row in record["episodes"][name]
        ]

        if old_seeds != new_seeds:

            print(
                f"Skipping unmatched scenarios: {name}",
                flush=True,
            )

            continue

        comparison[name] = {
            "previous_lr": OLD_LEARNING_RATE,
            "new_lr": NEW_LEARNING_RATE,
            "previous_success":
                old_summary["team_success_count"],
            "new_success":
                new_summary["team_success_count"],
            "previous_boundary":
                old_summary["boundary_count"],
            "new_boundary":
                new_summary["boundary_count"],
            "previous_targets":
                old_summary["mean_targets_visited"],
            "new_targets":
                new_summary["mean_targets_visited"],
            "previous_completion_s":
                old_summary["mean_completion_time_success_s"],
            "new_completion_s":
                new_summary["mean_completion_time_success_s"],
        }

        print(
            f"COMPARISON | {name} | "
            f"success="
            f"{old_summary['team_success_count']}"
            f" -> {new_summary['team_success_count']} | "
            f"boundary="
            f"{old_summary['boundary_count']}"
            f" -> {new_summary['boundary_count']} | "
            f"targets="
            f"{old_summary['mean_targets_visited']:.2f}"
            f" -> {new_summary['mean_targets_visited']:.2f}",
            flush=True,
        )

    return comparison


# ============================================================
# 11. MAIN EXPERIMENT
# ============================================================

def main():

    if not source_summary["completed"]:
        raise RuntimeError(
            "Source experiment incomplete."
        )

    if (
        source_summary["cumulative_training_steps"]
        != EXPECTED_START_STEPS
    ):
        raise RuntimeError(
            "Unexpected source training steps."
        )

    previous = source_history[-1]

    if (
        previous["cumulative_steps"]
        != EXPECTED_START_STEPS
    ):
        raise RuntimeError(
            "Source validation history mismatch."
        )

    previous_passes = source_summary[
        "consecutive_stage_passes"
    ]

    if previous_passes != 1:
        raise RuntimeError(
            "Expected one previous qualifying checkpoint."
        )

    for name in (
        "curriculum_stage_1",
        "curriculum_stage_2",
    ):

        if (
            previous["validation"][name]["team_success_count"]
            < REQUIRED_SUCCESSES
        ):
            raise RuntimeError(
                "Previous checkpoint did not qualify."
            )

    env = None
    logger = None

    try:

        raw_env = CentralNavigationEnv(
            scenario="curriculum_parallel",
            observation_mode="collective",
            curriculum_stage=TRAINING_STAGE,
        )

        if (
            raw_env.task_version
            != source_config["task_version"]
        ):
            raise RuntimeError("Task version mismatch.")

        if (
            raw_env.reset_version
            != source_config["reset_version"]
        ):
            raise RuntimeError("Reset version mismatch.")

        if raw_env.observation_space.shape != (22,):
            raise RuntimeError(
                "Unexpected observation space."
            )

        if raw_env.action_space.shape != (6,):
            raise RuntimeError(
                "Unexpected action space."
            )

        coefficients = {
            "progress": raw_env.progress_weight,
            "first_visit": raw_env.visit_bonus,
            "completion": raw_env.completion_bonus,
            "time_per_second": raw_env.time_cost_per_second,
            "failure": raw_env.failure_penalty,
        }

        if (
            coefficients
            != source_config["reward_coefficients"]
        ):
            raise RuntimeError(
                "Reward coefficients changed."
            )

        # Load the original Stage 2 checkpoint.

        model = PPO.load(
            str(CHECKPOINT),
            device="cpu",
            force_reset=True,
        )

        if model.observation_space != raw_env.observation_space:
            raise RuntimeError(
                "Observation space mismatch."
            )

        if model.action_space != raw_env.action_space:
            raise RuntimeError(
                "Action space mismatch."
            )

        verification = verify_checkpoint(model)

        # Change only the learning rate.

        configure_learning_rate(model)

        # Verify modifying LR did not modify policy weights.

        if (
            policy_hash(model.policy.state_dict())
            != verification["source_policy_hash"]
        ):
            raise RuntimeError(
                "Policy weights changed before training."
            )

        print(
            "PASS: Policy unchanged after LR modification",
            flush=True,
        )

        OUTPUT.mkdir(parents=True, exist_ok=False)

        save_json(
            OUTPUT / "checkpoint_verification.json",
            verification,
        )

        env = Monitor(
            raw_env,
            filename=str(
                OUTPUT / "training.monitor.csv"
            ),
            info_keywords=(
                "team_success",
                "targets_visited",
                "coverage",
                "boundary_violation",
                "timeout",
                "total_team_distance_m",
            ),
        )

        model.set_env(
            env,
            force_reset=True,
        )

        logger = configure(
            str(OUTPUT / "ppo_logs"),
            ["stdout", "csv"],
        )

        model.set_logger(logger)

        config = {
            "experiment": "stage2_low_learning_rate",
            "task_version": raw_env.task_version,
            "reset_version": raw_env.reset_version,
            "source_checkpoint": str(CHECKPOINT),
            "starting_steps": EXPECTED_START_STEPS,
            "additional_steps": ADDITIONAL_STEPS,
            "training_stage": TRAINING_STAGE,
            "training_reset_seed": RESET_SEED,
            "original_learning_rate": OLD_LEARNING_RATE,
            "learning_rate": NEW_LEARNING_RATE,
            "n_steps": model.n_steps,
            "batch_size": model.batch_size,
            "n_epochs": model.n_epochs,
            "gamma": model.gamma,
            "gae_lambda": model.gae_lambda,
            "ent_coef": model.ent_coef,
            "reward_coefficients": coefficients,
            "validation_seeds": VALIDATION_SEEDS,
            "fresh_seeds": FRESH_SEEDS,
            "previous_consecutive_passes":
                previous_passes,
            "required_successes":
                REQUIRED_SUCCESSES,
            "required_consecutive_passes":
                REQUIRED_CONSECUTIVE_PASSES,
            "scope": (
                "Controlled learning-rate experiment "
                "from the same 204800-step checkpoint. "
                "Single training lineage. Previously fresh "
                "scenario seeds are now reused for comparison."
            ),
        }

        save_json(
            OUTPUT / "config.json",
            config,
        )

        experiment_start = time.perf_counter()

        print(
            "\nSTARTING STAGE 2 LOW-LR EXPERIMENT\n"
            f"Starting steps: {model.num_timesteps}\n"
            f"Starting updates: {model._n_updates}\n"
            f"Additional steps: {ADDITIONAL_STEPS}\n"
            f"Learning rate: {model.lr_schedule(1.0)}\n"
            f"Previous passes: {previous_passes}/2\n"
            f"Output: {OUTPUT}",
            flush=True,
        )

        # ====================================================
        # 12. CONTINUED TRAINING
        # ====================================================

        raw_env.set_curriculum_stage(TRAINING_STAGE)

        model.get_env().seed(RESET_SEED)

        started = time.perf_counter()

        model.learn(
            total_timesteps=ADDITIONAL_STEPS,
            reset_num_timesteps=False,
            log_interval=1,
        )

        training_seconds = (
            time.perf_counter() - started
        )

        expected_final = (
            EXPECTED_START_STEPS
            + ADDITIONAL_STEPS
        )

        if model.num_timesteps != expected_final:

            raise RuntimeError(
                "Unexpected final timestep count."
            )

        expected_updates = (
            EXPECTED_START_UPDATES
            + (
                ADDITIONAL_STEPS
                // (model.n_steps * model.n_envs)
            ) * model.n_epochs
        )

        if model._n_updates != expected_updates:

            raise RuntimeError(
                "Unexpected final PPO update count."
            )

        final_lr = float(
            model.policy.optimizer.param_groups[0]["lr"]
        )

        if not np.isclose(
            final_lr,
            NEW_LEARNING_RATE,
            rtol=1e-8,
            atol=1e-12,
        ):
            raise RuntimeError(
                "Learning rate reverted during training."
            )

        print(
            f"PASS: Final learning rate = {final_lr}",
            flush=True,
        )

        print(
            f"PASS: Final training steps = "
            f"{model.num_timesteps}",
            flush=True,
        )

        print(
            f"PASS: Final PPO updates = "
            f"{model._n_updates}",
            flush=True,
        )

        logger.record(
            "time/total_timesteps",
            model.num_timesteps,
        )

        logger.dump(
            step=model.num_timesteps
        )

        save_model(model, "latest_model")

        final_policy_hash = policy_hash(
            model.policy.state_dict()
        )

        save_json(
            OUTPUT / "run_summary.json",
            {
                "completed": False,
                "cumulative_training_steps":
                    int(model.num_timesteps),
                "training_wall_seconds":
                    training_seconds,
                "learning_rate": final_lr,
                "status":
                    "training_finished_validation_pending",
            },
        )

        print(
            "\nTRAINING FINISHED; STARTING VALIDATION",
            flush=True,
        )

        # ====================================================
        # 13. VALIDATION
        # ====================================================

        record = {
            "cumulative_steps": int(model.num_timesteps),
            "learning_rate": final_lr,
            "validation": {},
            "episodes": {},
        }

        cases = [
            (
                "curriculum_stage_1",
                "curriculum_parallel",
                VALIDATION_SEEDS,
                1,
            ),
            (
                "curriculum_stage_2",
                "curriculum_parallel",
                VALIDATION_SEEDS,
                2,
            ),
            (
                "fresh_stage_1",
                "curriculum_parallel",
                FRESH_SEEDS,
                1,
            ),
            (
                "fresh_stage_2",
                "curriculum_parallel",
                FRESH_SEEDS,
                2,
            ),
            (
                "stage_3_transfer",
                "curriculum_parallel",
                VALIDATION_SEEDS,
                3,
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

            summary, rows = evaluate_case(
                raw_env,
                model,
                name,
                scenario,
                seeds,
                stage,
            )

            record["validation"][name] = summary

            record["episodes"][name] = rows

            save_json(
                OUTPUT / "results.json",
                record,
            )

        fixed = rollout(
            raw_env,
            "parallel",
            42,
            model,
        )

        record["fixed_scenario"] = fixed

        print(
            f"FIXED | success={fixed['team_success']} | "
            f"targets={fixed['targets_visited']}/3",
            flush=True,
        )

        # ====================================================
        # 14. STAGE ADVANCEMENT CRITERION
        # ====================================================

        stage1_success = record["validation"][
            "curriculum_stage_1"
        ]["team_success_count"]

        stage2_success = record["validation"][
            "curriculum_stage_2"
        ]["team_success_count"]

        fresh1_success = record["validation"][
            "fresh_stage_1"
        ]["team_success_count"]

        fresh2_success = record["validation"][
            "fresh_stage_2"
        ]["team_success_count"]

        stage3_success = record["validation"][
            "stage_3_transfer"
        ]["team_success_count"]

        current_pass = (
            stage1_success >= REQUIRED_SUCCESSES
            and stage2_success >= REQUIRED_SUCCESSES
        )

        consecutive_passes = (
            previous_passes + 1
            if current_pass
            else 0
        )

        gate_passed = (
            consecutive_passes
            >= REQUIRED_CONSECUTIVE_PASSES
        )

        record["consecutive_stage_passes"] = (
            consecutive_passes
        )

        record["stage_gate_passed"] = gate_passed

        save_json(
            OUTPUT / "results.json",
            record,
        )

        if gate_passed:

            save_model(
                model,
                "qualified_model",
            )

        print(
            f"STAGE GATE | "
            f"retention={stage1_success}/20 | "
            f"stage2={stage2_success}/20 | "
            f"consecutive_passes="
            f"{consecutive_passes}/2",
            flush=True,
        )

        # ====================================================
        # 15. COMPARISON AND FINAL SUMMARY
        # ====================================================

        comparison = compare_experiments(record)

        save_json(
            OUTPUT / "learning_rate_comparison.json",
            comparison,
        )

        final_summary = {
            "completed": True,
            "experiment": "stage2_low_lr",
            "starting_training_steps":
                EXPECTED_START_STEPS,
            "additional_completed_steps":
                ADDITIONAL_STEPS,
            "cumulative_training_steps":
                int(model.num_timesteps),
            "starting_updates":
                EXPECTED_START_UPDATES,
            "final_updates":
                int(model._n_updates),
            "original_learning_rate":
                OLD_LEARNING_RATE,
            "new_learning_rate":
                final_lr,
            "training_wall_seconds":
                training_seconds,
            "total_wall_seconds":
                time.perf_counter() - experiment_start,
            "stage1_success":
                stage1_success,
            "stage2_success":
                stage2_success,
            "fresh_stage1_success":
                fresh1_success,
            "fresh_stage2_success":
                fresh2_success,
            "stage3_transfer_success":
                stage3_success,
            "consecutive_stage_passes":
                consecutive_passes,
            "stage_gate_passed":
                gate_passed,
            "source_policy_hash":
                verification["source_policy_hash"],
            "loaded_policy_hash":
                verification["loaded_policy_hash"],
            "final_policy_hash":
                final_policy_hash,
            "checkpoint_verified": True,
            "source_checkpoint":
                str(CHECKPOINT),
            "latest_checkpoint":
                str(OUTPUT / "latest_model.zip"),
            "qualified_checkpoint": (
                str(OUTPUT / "qualified_model.zip")
                if gate_passed else None
            ),
        }

        save_json(
            OUTPUT / "run_summary.json",
            final_summary,
        )

        print(
            "\nSTAGE 2 LOW-LR EXPERIMENT COMPLETE",
            flush=True,
        )

        print(
            json.dumps(
                final_summary,
                indent=2,
            ),
            flush=True,
        )

        print(
            f"Results saved in: {OUTPUT}",
            flush=True,
        )

    finally:

        if env is not None:
            env.close()

        if logger is not None:
            logger.close()


# ============================================================
# 16. APPLICATION SHUTDOWN
# ============================================================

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