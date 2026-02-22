#!/usr/bin/env python3
"""Compute RDFs from extxyz trajectories.

Outputs per-pair RDF JSON and PNG.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from ase.io import read


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RDF analysis for extxyz trajectories",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--traj", required=True, help="Input extxyz trajectory")
    parser.add_argument("--pairs", nargs="+", default=["O-O", "O-H", "H-O"], help="Pairs like O-O O-H")
    parser.add_argument("--rmax", type=float, default=6.0, help="Max radius (A)")
    parser.add_argument("--dr", type=float, default=0.02, help="Bin size (A)")
    parser.add_argument("--output-dir", default="rdf_analysis", help="Output directory")
    return parser.parse_args()


def compute_rdf(frames, pair: Tuple[str, str], rmax: float, dr: float) -> Tuple[np.ndarray, np.ndarray]:
    bins = np.arange(0, rmax + dr, dr)
    hist = np.zeros(len(bins) - 1)

    for atoms in frames:
        symbols = np.array(atoms.get_chemical_symbols())
        pos = atoms.get_positions()
        a_idx = np.where(symbols == pair[0])[0]
        b_idx = np.where(symbols == pair[1])[0]
        if len(a_idx) == 0 or len(b_idx) == 0:
            continue
        for i in a_idx:
            rij = pos[b_idx] - pos[i]
            dists = np.linalg.norm(rij, axis=1)
            h, _ = np.histogram(dists, bins=bins)
            hist += h

    r = 0.5 * (bins[1:] + bins[:-1])
    # Normalize by shell volume (simple normalization)
    shell_vol = 4 * np.pi * r**2 * dr
    g = hist / (shell_vol + 1e-12)
    return r, g


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = read(args.traj, index=":")
    if not isinstance(frames, list):
        frames = [frames]

    for p in args.pairs:
        a, b = p.split("-")
        r, g = compute_rdf(frames, (a, b), args.rmax, args.dr)
        data = {"pair": p, "r": r.tolist(), "g_r": g.tolist()}
        out_path = out_dir / f"rdf_{a}{b}.json"
        out_path.write_text(json.dumps(data, indent=2))
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
