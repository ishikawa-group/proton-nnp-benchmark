#!/usr/bin/env python3
"""Stratified pre-sampling for AIMD trajectories before FPS."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from ase.io import read, write


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pre-sample merged AIMD trajectory by temperature.")
    p.add_argument("--input", default="2_aimd_merged.extxyz", help="Merged AIMD extxyz file")
    p.add_argument("--output", default="2_aimd_presampled.extxyz", help="Output pre-sampled extxyz")
    p.add_argument("--stride", type=int, default=10, help="Temporal de-correlation stride")
    p.add_argument("--per-temp", type=int, default=800, help="Target structures per temperature")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    inp = Path(args.input)
    if not inp.exists():
        raise SystemExit(f"Missing input file: {inp}")

    frames = read(str(inp), index=":")
    groups = defaultdict(list)
    for at in frames:
        t = at.info.get("temperature")
        if t is None:
            raise SystemExit("Missing 'temperature' in frame metadata. Re-run merge step.")
        groups[int(t)].append(at)

    selected = []
    for t in sorted(groups):
        arr = groups[t][:: max(1, args.stride)]
        if len(arr) > args.per_temp:
            idx = np.linspace(0, len(arr) - 1, args.per_temp, dtype=int)
            arr = [arr[i] for i in idx]
        selected.extend(arr)
        print(f"T={t}K: original={len(groups[t])}, after_stride={len(groups[t][::max(1, args.stride)])}, kept={len(arr)}")

    write(args.output, selected)
    print(f"Saved {len(selected)} frames -> {args.output}")


if __name__ == "__main__":
    main()
