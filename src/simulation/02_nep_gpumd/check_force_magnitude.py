#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import math


def load_natoms(model_xyz: Path) -> int:
    with model_xyz.open("r", encoding="utf-8") as f:
        first = f.readline().strip()
    return int(first)


def parse_force_vectors(force_file: Path) -> list[tuple[float, float, float]]:
    vectors: list[tuple[float, float, float]] = []
    for raw in force_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            nums = [float(x) for x in parts]
        except ValueError:
            continue
        fx, fy, fz = nums[-3], nums[-2], nums[-1]
        vectors.append((fx, fy, fz))
    return vectors


def summarize(mags: list[float]) -> tuple[float, float, float]:
    mags_sorted = sorted(mags)
    n = len(mags_sorted)
    idx95 = max(0, min(n - 1, int(math.ceil(0.95 * n)) - 1))
    mean_v = sum(mags_sorted) / n
    return mags_sorted[-1], mags_sorted[idx95], mean_v


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize force magnitude from GPUMD force.out")
    parser.add_argument("--force", type=Path, default=Path("force.out"), help="Path to GPUMD force output")
    parser.add_argument("--model", type=Path, default=Path("model.xyz"), help="Path to model.xyz (for natoms)")
    parser.add_argument(
        "--first-frame-only",
        action="store_true",
        help="Only analyze the first frame using natoms from model.xyz",
    )
    args = parser.parse_args()

    if not args.force.is_file():
        raise FileNotFoundError(f"force file not found: {args.force}")
    if args.first_frame_only and not args.model.is_file():
        raise FileNotFoundError(f"model file not found: {args.model}")

    vectors = parse_force_vectors(args.force)
    if not vectors:
        raise RuntimeError("No force vectors parsed from force file")

    if args.first_frame_only:
        natoms = load_natoms(args.model)
        if len(vectors) < natoms:
            raise RuntimeError(
                f"Parsed {len(vectors)} force vectors, less than natoms={natoms}."
            )
        vectors = vectors[:natoms]

    mags = [math.sqrt(fx * fx + fy * fy + fz * fz) for fx, fy, fz in vectors]
    max_f, p95_f, mean_f = summarize(mags)

    print(f"Samples: {len(mags)}")
    print(f"Max |F|      : {max_f:.6f} eV/Ang")
    print(f"P95 |F|      : {p95_f:.6f} eV/Ang")
    print(f"Mean |F|     : {mean_f:.6f} eV/Ang")

    if max_f > 10.0:
        print("Flag: VERY_LARGE_FORCE (max > 10 eV/Ang)")
    elif max_f > 5.0:
        print("Flag: LARGE_FORCE (max > 5 eV/Ang)")
    else:
        print("Flag: OK_RANGE (max <= 5 eV/Ang)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
