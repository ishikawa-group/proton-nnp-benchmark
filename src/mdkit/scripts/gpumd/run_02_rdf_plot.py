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
    parser.add_argument(
        "--columns",
        default="",
        help="Comma-separated g(r) column indices (1-based, excluding r column). Empty means plot all.",
    )
    parser.add_argument(
        "--label-prefix",
        default="g",
        help="Label prefix for plotted series.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = np.loadtxt(args.input)
    r = data[:, 0]
    ncols = data.shape[1] - 1

    if args.columns.strip():
        selected = []
        for token in args.columns.split(","):
            token = token.strip()
            if not token:
                continue
            idx = int(token)
            if idx < 1 or idx > ncols:
                raise ValueError(f"column {idx} out of range 1..{ncols}")
            selected.append(idx)
    else:
        selected = list(range(1, ncols + 1))

    plt.figure(figsize=(6, 4))
    for i in selected:
        plt.plot(r, data[:, i], label=f"{args.label_prefix}{i}")
    plt.xlabel("r (A)")
    plt.ylabel("g(r)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(args.output, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
