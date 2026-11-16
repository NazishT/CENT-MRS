"""Continue the unchanged fixed-parallel PPO experiment to 307,200 steps."""

from navigation import CentralNavigationEnv, simulation_app

import json
import time
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor


def evaluate(model, env):
    observation, _ = env.reset(seed=42)
    total_reward = 0.0

    while True:
        action, _ = model.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        if terminated or truncated:
            return {
                **info,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "episode_reward": float(total_reward),
            }


def main():
    project = Path(__file__).resolve().parent
    source = project / "outputs/ppo_parallel_100k/model.zip"
    output = project / "outputs/ppo_parallel_300k"
    additional_steps = 204800

    if not source.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {source}")
    if (output / "model.zip").exists():
        raise FileExistsError(
            f"A completed run already exists at {output}"
        )

    output.mkdir(parents=True, exist_ok=True)

    env = Monitor(
        CentralNavigationEnv(),
        filename=str(output / "training"),
        info_keywords=(
            "team_success",
            "robots_reached",
            "boundary_violation",
            "timeout",
        ),
    )

    model = PPO.load(str(source), env=env, device="cpu")
    initial_steps = int(model.num_timesteps)

    config = {
        "source_checkpoint": str(source),
        "initial_training_steps": initial_steps,
        "additional_requested_steps": additional_steps,
        "expected_cumulative_steps": initial_steps + additional_steps,
        "scenario": "fixed_parallel",
        "settings": "Inherited unchanged from source checkpoint",
        "environment": "Unchanged navigation.py",
    }
    (output / "config.json").write_text(
        json.dumps(config, indent=2) + "\n"
    )

    print(f"\nContinuing from {initial_steps} steps", flush=True)
    started = time.perf_counter()

    model.learn(
        total_timesteps=additional_steps,
        reset_num_timesteps=False,
    )

    training_seconds = time.perf_counter() - started
    completed_steps = int(model.num_timesteps) - initial_steps

    model.save(str(output / "model"))
    loaded = PPO.load(str(output / "model"), device="cpu")

    results = {
        "cumulative_training_steps": int(model.num_timesteps),
        "additional_completed_steps": completed_steps,
        "training_wall_seconds": training_seconds,
        "training_steps_per_second": completed_steps / training_seconds,
        "evaluation": evaluate(loaded, env),
        "scope": "Single deterministic rollout on the fixed training scenario",
    }

    (output / "results.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )

    print("\nCONTINUED TRAINING COMPLETE", flush=True)
    print(json.dumps(results, indent=2), flush=True)
    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()