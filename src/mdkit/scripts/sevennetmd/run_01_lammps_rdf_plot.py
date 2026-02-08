#!/usr/bin/env python3
"""Plot RDF from LAMMPS rdf.dat (produced by compute rdf + fix ave/time)."""
from __future__ import annotations

import argparse
import numpy as np
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot RDF from LAMMPS rdf.dat",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", required=True, help="LAMMPS rdf.dat")
    parser.add_argument("--output", default="rdf_lammps.png", help="Output PNG")
    return parser.parse_args()


def load_rdf(path: str) -> np.ndarray:
    data = []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            data.append([float(x) for x in parts])
    return np.array(data)


def main() -> None:
    args = parse_args()
    data = load_rdf(args.input)
    r = data[:, 1] if data.shape[1] > 1 else data[:, 0]

    plt.figure(figsize=(6, 4))
    start_col = 2 if data.shape[1] > 2 else 1
    for i in range(start_col, data.shape[1]):
        plt.plot(r, data[:, i], label=f"g{i-start_col+1}")
    plt.xlabel("r (A)")
    plt.ylabel("g(r)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(args.output, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
