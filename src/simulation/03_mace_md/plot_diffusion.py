#!/usr/bin/env python3
"""Batch MSD + diffusion coefficient over multiple trajectories."""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

from plot_msd import analyze_trajectory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute D(T) from multiple trajectories",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--traj-dir", default=".", help="Directory containing trajectories")
    parser.add_argument("--pattern", default="md_*K.xyz", help="Trajectory filename pattern")
    parser.add_argument("--time-step", type=float, default=0.5, help="Time step (fs)")
    parser.add_argument("--output-dir", default=None, help="Output directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = os.path.join(args.traj_dir, "diffusion_analysis", "data")
    os.makedirs(output_dir, exist_ok=True)

    pattern = os.path.join(args.traj_dir, args.pattern)
    traj_files = glob.glob(pattern)
    if not traj_files and args.pattern.endswith(".xyz"):
        alt_pattern = os.path.join(args.traj_dir, args.pattern.replace(".xyz", ".traj"))
        traj_files = glob.glob(alt_pattern)

    if not traj_files:
        print(f"No trajectories found with pattern: {pattern}")
        return

    results = []
    for traj in sorted(traj_files):
        res = analyze_trajectory(traj, args.time_step, output_dir)
        if res:
            results.append(res)

    results.sort()

    results_path = Path(output_dir) / "diffusion_results.txt"
    with results_path.open("w") as f:
        f.write("# Temp(K) D(cm^2/s) R2\n")
        for temp, D, r2 in results:
            f.write(f"{temp} {D:.6e} {r2:.4f}\n")

    print(f"Wrote {results_path}")


if __name__ == "__main__":
    main()
