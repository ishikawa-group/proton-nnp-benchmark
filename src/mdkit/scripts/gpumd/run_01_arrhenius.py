#!/usr/bin/env python3
"""Arrhenius fit from GPUMD msd.out-derived diffusion coefficients.

Expected input format (two columns):
T(K)  D(cm^2/s)
"""
from __future__ import annotations

import argparse
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Arrhenius fit from D(T)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", required=True, help="D(T) file: T D")
    parser.add_argument("--output", default="arrhenius_parameters.txt", help="Output parameters")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = []
    with open(args.input) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            t, d = line.split()[:2]
            data.append((float(t), float(d)))

    if len(data) < 2:
        print("Need >= 2 temperatures")
        return

    temperatures = np.array([t for t, _ in data])
    diffusion_coeffs = np.array([d for _, d in data])

    inv_T = 1000 / temperatures
    ln_D = np.log(diffusion_coeffs)

    slope, intercept = np.polyfit(inv_T, ln_D, 1)
    Ea = -slope * 8.617e-5
    D0 = np.exp(intercept)

    with open(args.output, "w") as f:
        f.write(f"Activation energy: {Ea:.4f} eV\n")
        f.write(f"Pre-exponential factor: {D0:.6e} cm^2/s\n")
        f.write(f"Temperature range: {temperatures.min()}-{temperatures.max()} K\n")

    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
