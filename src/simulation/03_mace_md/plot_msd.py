#!/usr/bin/env python3
"""Plot MSD and estimate diffusion coefficient for a single trajectory."""
from __future__ import annotations

import argparse
import os
import re
import numpy as np
import matplotlib.pyplot as plt
from ase.io import read, write
import MDAnalysis as mda
from MDAnalysis.analysis import msd


def extract_temperature(filename: str) -> int | None:
    match = re.search(r"(\d+)K", filename)
    return int(match.group(1)) if match else None


def analyze_trajectory(traj_file: str, timestep_fs: float = 0.5, output_dir: str | None = None):
    temperature = extract_temperature(traj_file)
    if not temperature:
        print(f"Cannot extract temperature from {traj_file}")
        return None

    if traj_file.endswith(".traj"):
        atoms_list = read(traj_file, index=":")
        xyz_file = f"temp_{temperature}K.xyz"
        write(xyz_file, atoms_list)
        traj_file = xyz_file

    universe = mda.Universe(traj_file)
    timestep_ps = timestep_fs / 1000.0
    for ts in universe.trajectory:
        ts.dt = timestep_ps

    protons = universe.select_atoms("name H")
    if len(protons) == 0:
        print("No H atoms found")
        return None

    msd_analysis = msd.EinsteinMSD(protons, msd_type="xyz", fft=False)
    msd_analysis.run(verbose=False)

    time = np.arange(len(msd_analysis.results.timeseries)) * timestep_ps
    msd_total = msd_analysis.results.timeseries

    n = len(time) // 2
    slope = np.polyfit(time[-n:], msd_total[-n:], 1)[0]
    D = slope / 6 * 1e-4

    msd_pred = slope * time[-n:]
    r_squared = 1 - np.sum((msd_total[-n:] - msd_pred) ** 2) / np.sum(
        (msd_total[-n:] - np.mean(msd_total[-n:])) ** 2
    )

    plt.figure(figsize=(6, 4))
    plt.plot(time, msd_total, "b-", linewidth=1.5)
    plt.plot(time[-n:], msd_pred, "r--", linewidth=2, label=f"Fit: D = {D:.2e}")
    plt.xlabel("Time (ps)")
    plt.ylabel("H atoms MSD (A^2)")
    plt.title(f"{temperature}K: D = {D:.2e} cm^2/s (R^2 = {r_squared:.3f})")
    plt.grid(True, alpha=0.3)
    plt.legend()

    output_path = f"msd_{temperature}K.png"
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, output_path)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    if os.path.exists(f"temp_{temperature}K.xyz"):
        os.remove(f"temp_{temperature}K.xyz")

    return temperature, D, r_squared


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot MSD for a single trajectory",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--traj", required=True, help="Trajectory file (xyz or traj)")
    parser.add_argument("--time-step", type=float, default=0.5, help="Time step (fs)")
    parser.add_argument("--output-dir", default=".", help="Output directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    analyze_trajectory(args.traj, args.time_step, args.output_dir)


if __name__ == "__main__":
    main()
