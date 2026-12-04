"""Learning curves relative to no-battery control (R0) on the same episodes.

Raw training returns follow the season because CityLearn 3.0.2 trains on
sequential windows (episode k covers hours k..k+167; see
``scripts/part_c_r0_training_windows.py``). For every update this script
subtracts R0's mean return on exactly the episodes that finished in that update
(same windows, same outages), then plots a 10-update rolling mean per seed and
the mean and 95% t-interval over seeds per arm.

    python -m scripts.part_c_r0_training_windows --seed 0   # once per seed 0-4
    python -m scripts.part_c_learning_curves_vs_r0
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ARMS = {
    "M0": "runs/M0_s{seed}.jsonl",
    "M1": "runs/M1_s{seed}.jsonl",
    "M1-RND": "runs/M1-RND_s{seed}.jsonl",
    "I0": "runs/extended/I0_s{seed}.jsonl",
    "M-FULL": "runs/extended/M-FULL_s{seed}.jsonl",
}
SEEDS = range(5)
WINDOW = 10


def load_updates(path: Path):
    with path.open() as handle:
        records = [json.loads(line) for line in handle][1:]   # first line is the config
    return records


def load_r0(path: Path) -> np.ndarray:
    with path.open() as handle:
        return np.array([float(row["r0_return"]) for row in csv.DictReader(handle)])


def relative_curve(updates, r0_returns):
    """Per update: agent mean episode return minus R0's on the same episodes."""
    out, ends, cursor = [], [], 0
    for update in updates:
        n = int(update["episodes"])
        if n == 0 or update["ep_return_mean"] is None:
            out.append(np.nan)
        else:
            if cursor + n > len(r0_returns):
                raise ValueError("R0 replay has fewer episodes than the training log")
            out.append(float(update["ep_return_mean"]) - float(np.mean(r0_returns[cursor:cursor + n])))
        cursor += n
        ends.append(cursor)
    return np.array(out), np.array(ends)


def rolling(x, window):
    series = np.full_like(x, np.nan)
    for i in range(len(x)):
        chunk = x[max(0, i - window + 1):i + 1]
        chunk = chunk[np.isfinite(chunk)]
        if chunk.size:
            series[i] = chunk.mean()
    return series


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r0-dir", type=Path, default=Path("results/part_c/training_analysis/r0_windows"))
    parser.add_argument("--out", type=Path, default=Path("results/part_c/training_analysis"))
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats

    r0 = {seed: load_r0(args.r0_dir / f"r0_seed{seed}.csv") for seed in SEEDS}
    summary_rows = []
    curves = {}
    steps = None
    for arm, pattern in ARMS.items():
        per_seed = []
        for seed in SEEDS:
            updates = load_updates(Path(pattern.format(seed=seed)))
            rel, ends = relative_curve(updates, r0[seed])
            per_seed.append(rolling(rel, WINDOW))
            steps = np.array([u["env_steps"] for u in updates])
            summary_rows.append(dict(
                arm=arm, seed=seed,
                first10_vs_r0=float(np.nanmean(rel[:WINDOW])),
                last10_vs_r0=float(np.nanmean(rel[-WINDOW:])),
                last50_vs_r0=float(np.nanmean(rel[-50:])),
                first10_raw=float(np.mean([u["ep_return_mean"] for u in updates[:WINDOW]])),
                last10_raw=float(np.mean([u["ep_return_mean"] for u in updates[-WINDOW:]])),
                first10_r0=float(np.mean(r0[seed][:ends[WINDOW - 1]])),
                last10_r0=float(np.mean(r0[seed][ends[-WINDOW - 1]:ends[-1]]))))
        curves[arm] = np.vstack(per_seed)

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "learning_curves_vs_r0_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for arm, matrix in curves.items():
        mean = np.nanmean(matrix, axis=0)
        sem = np.nanstd(matrix, axis=0, ddof=1) / np.sqrt(matrix.shape[0])
        half = stats.t.ppf(0.975, matrix.shape[0] - 1) * sem
        ax.plot(steps, mean, label=arm, linewidth=1.6)
        ax.fill_between(steps, mean - half, mean + half, alpha=0.15)
    ax.axhline(0, color="grey", linestyle="--", linewidth=1, label="R0 (same episodes)")
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Training return minus R0 return")
    ax.grid(alpha=0.3)
    ax.legend(ncol=3, fontsize=9)
    # episode k starts at training hour k, so the top axis shows the window start
    episodes_per_step = 1197 / 200_000
    top = ax.secondary_xaxis("top", functions=(lambda s: s * episodes_per_step,
                                               lambda h: h / episodes_per_step))
    top.set_xlabel("Start hour of the training window")
    fig.tight_layout()
    fig.savefig(args.out / "learning_curves_vs_r0.png", dpi=200)
    print(f"wrote {args.out / 'learning_curves_vs_r0.png'}")


if __name__ == "__main__":
    main()
