#!/usr/bin/env python3
"""Plot RDF from GPUMD rdf.out.

This is a lightweight parser for rdf.out: assumes first column is r,
subsequent columns are g(r) for different pairs.
"""
from __future__ import annotations

import argparse
import numpy as np
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot RDF from rdf.out",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", required=True, help="rdf.out file")
    parser.add_argument("--output", default="rdf.png", help="Output PNG")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = np.loadtxt(args.input)
    r = data[:, 0]
    plt.figure(figsize=(6, 4))
    for i in range(1, data.shape[1]):
        plt.plot(r, data[:, i], label=f"g{i}")
    plt.xlabel("r (A)")
    plt.ylabel("g(r)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(args.output, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
