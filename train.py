"""Command-line entry point for training the accessible web RL agent."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import ray
from ray import air, tune
from ray.rllib.algorithms.ppo import PPOConfig
from ray.tune.registry import register_env

from a11y_rl.env import A11yWebEnv


def disable_ray_process_scan() -> None:
    """Ray tries to enumerate processes via sysctl; block that in sandbox."""
    try:
        from ray._private import services  # type: ignore

        def _no_gcs_addresses():
            return []

        services.find_gcs_addresses = _no_gcs_addresses  # type: ignore[assignment]
    except Exception:  # noqa: BLE001
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url",
        default="https://www.gov.uk",
        help="Seed website base URL to start from.",
    )
    parser.add_argument(
        "--axe-script",
        type=Path,
        default=None,
        help="Path to axe.min.js fetched from axe-core distribution.",
    )
    parser.add_argument(
        "--headless",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run browser in headless mode (default true).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="Number of rollout workers for PPO.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=80,
        help="Max steps per episode.",
    )
    parser.add_argument(
        "--start-paths",
        type=str,
        default="/",
        help="Comma-separated relative paths to sample on reset.",
    )
    parser.add_argument(
        "--expected-violations",
        type=str,
        default="",
        help="Comma-separated axe rule ids expected per episode.",
    )
    parser.add_argument(
        "--stop-iters",
        type=int,
        default=50,
        help="Number of PPO iterations to run.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results"),
        help="Directory for Ray AIR outputs.",
    )
    return parser.parse_args()


def create_env(config: Dict) -> A11yWebEnv:
    return A11yWebEnv(config)


def main() -> None:
    args = parse_args()
    register_env("A11yWebEnv-v0", create_env)

    env_config = {
        "base_url": args.base_url,
        "axe_script_path": str(args.axe_script) if args.axe_script else None,
        "headless": args.headless,
        "max_steps": args.max_steps,
        "start_paths": [p.strip() for p in args.start_paths.split(",") if p.strip()],
        "expected_violation_ids": [
            rid.strip() for rid in args.expected_violations.split(",") if rid.strip()
        ],
    }

    disable_ray_process_scan()
    ray.init(ignore_reinit_error=True, include_dashboard=False, num_cpus=max(1, args.num_workers))
    algo_config = (
        PPOConfig()
        .environment(env="A11yWebEnv-v0", env_config=env_config)
        .rollouts(num_rollout_workers=args.num_workers)
        .framework("torch")
        .training(
            lr=3e-4,
            train_batch_size=4000,
            model={"fcnet_hiddens": [512, 256]},
        )
    )

    local_dir = args.output.resolve()
    tuner = tune.Tuner(
        "PPO",
        run_config=air.RunConfig(
            stop={"training_iteration": args.stop_iters},
            local_dir=str(local_dir),
        ),
        param_space=algo_config.to_dict(),
    )
    results = tuner.fit()
    print("Training finished. Best result:")
    print(results.get_best_result(metric="episode_reward_mean", mode="max"))
    print("Environment config used:")
    print(json.dumps(env_config, indent=2))


if __name__ == "__main__":
    main()
