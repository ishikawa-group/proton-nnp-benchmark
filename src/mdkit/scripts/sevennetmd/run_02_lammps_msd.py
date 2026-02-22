#!/usr/bin/env python3
"""Extract D from LAMMPS msd.dat output."""
from __future__ import annotations

import argparse
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute diffusion coefficient from LAMMPS msd.dat",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", required=True, help="LAMMPS msd.dat")
    parser.add_argument("--timestep_fs", type=float, default=0.5, help="Timestep (fs)")
    parser.add_argument("--output", default="diffusion_coeff.txt", help="Output file")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = []
    with open(args.input) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            data.append([float(x) for x in parts])

    arr = np.array(data)
    steps = arr[:, 0]
    msd = arr[:, 1]

    time_ps = steps * args.timestep_fs / 1000.0
    n = len(time_ps) // 2
    slope = np.polyfit(time_ps[-n:], msd[-n:], 1)[0]
    D = slope / 6 * 1e-4  # cm^2/s

    with open(args.output, "w") as f:
        f.write(f"D {D:.6e} cm^2/s\n")

    print(f"D = {D:.3e} cm^2/s")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
