"""Replay no-battery control (R0) on the exact training episodes of one run seed.

CityLearn 3.0.2 drops the ``random_episode_split`` flag (the constructor passes it
to the loader as ``random_episode``), so training episode k covers hours
k .. k+167 of the training block. Training returns therefore follow the season.
This script rebuilds the same episode sequence (same windows, same reset seeds,
so the same outages) for a run seed and records R0's return per episode, so
learning curves can be shown as "agent return minus R0 return on the same
episodes".

Every arm with the same run seed sees the same episodes, so one replay per seed
serves all arms.

    python -m scripts.part_c_r0_training_windows --seed 0 --episodes 1197
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--episodes", type=int, default=1197)
    parser.add_argument("--episode-steps", type=int, default=168)
    parser.add_argument("--out", type=Path, default=Path("results/part_c/training_analysis/r0_windows"))
    args = parser.parse_args()

    from marl.envs.district_env import DistrictBatteryEnv
    from marl.mappo import MAPPOConfig
    from marl.mappo.message_env import make_message_env

    env = DistrictBatteryEnv(split="train", episode_time_steps=args.episode_steps)
    config = MAPPOConfig.for_arm("M0", seed=args.seed, total_steps=200_000)
    message_env = make_message_env(env, config)
    message_env.auto_reset = False
    zero = [np.zeros(1, dtype=np.float32) for _ in range(env.n_agents)]

    rows = []
    for episode in range(args.episodes):
        message_env.reset()
        start, end = env.episode_window()
        total, steps = 0.0, 0
        while True:
            _, _, reward, done, _, _ = message_env.step(zero)
            total += float(reward[0, 0])
            steps += 1
            if done:
                break
        rows.append(dict(episode=episode, start=start, end=end, steps=steps,
                         reset_seed=message_env.reset_seeds[-1], r0_return=total))

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"r0_seed{args.seed}.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} episodes to {path}")


if __name__ == "__main__":
    main()
