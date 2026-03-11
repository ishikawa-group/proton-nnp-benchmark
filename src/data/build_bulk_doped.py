#!/usr/bin/env python3
"""Build a single Y-doped BaZrO3 bulk structure (optional protons)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ase.io import read, write

from generate_bulk_doped_structures import generate_doped_structure


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build one doped BaZrO3 bulk structure with optional protons",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", "-i", default="BaZrO3.cif", help="Input structure file (CIF, POSCAR, etc.)")
    parser.add_argument("--supercell", "-s", nargs=3, type=int, default=[4, 4, 4], help="Supercell dimensions")
    parser.add_argument("--dopant", "-d", default="Y", help="Dopant element symbol")
    parser.add_argument("--host", "-t", default="Zr", help="Host element to replace")
    parser.add_argument(
        "--ratio",
        "-r",
        type=float,
        default=0.125,
        help="Doping ratio (0-1). Default 0.125 for a single Y in 2x2x2, ~3 Y in 3x3x3",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (set None for stochastic)")
    parser.add_argument("--no-proton", action="store_true", help="Do not add protons")
    parser.add_argument(
        "--n-protons",
        type=int,
        default=0,
        help="Number of protons to add (if adding protons). Leave 0 to auto-set for charge neutrality",
    )
    parser.add_argument("--output-dir", "-o", default="bulk_structures", help="Directory to write outputs")
    parser.add_argument("--output-base", default="POSCAR_final_bulk_doped", help="Base filename (no suffix)")
    parser.add_argument(
        "--format",
        "-f",
        default="poscar",
        choices=["poscar", "cif", "xyz", "json"],
        help="Output file format",
    )
    parser.add_argument("--metadata", help="Optional JSON metadata output path (defaults beside structure)")
    parser.add_argument("--min-yy-distance", type=float, default=5.0, help="Minimum Y-Y separation (Å)")
    parser.add_argument("--screening-radius", type=float, default=4.0, help="O screening radius around dopants (Å)")
    parser.add_argument("--min-hh-distance", type=float, default=2.0, help="Minimum H-H separation (Å)")
    return parser.parse_args()


def count_host_sites(input_file: str, host: str, supercell: list[int]) -> int:
    """Count host atoms in input and scale by supercell."""
    atoms = read(input_file)
    base_host = sum(1 for a in atoms if a.symbol == host)
    return base_host * supercell[0] * supercell[1] * supercell[2]


def main() -> None:
    args = parse_args()

    # Auto-set proton count to dopant count when not provided
    proton_count = None if (args.n_protons == 0 and not args.no_proton) else args.n_protons

    structure, metadata = generate_doped_structure(
        input_file=args.input,
        supercell_matrix=args.supercell,
        doping_fraction=args.ratio,
        dopant=args.dopant,
        host=args.host,
        random_seed=args.seed,
        add_proton_flag=not args.no_proton,
        n_protons=proton_count,
        use_distance_constraints=True,
        min_yy_distance=args.min_yy_distance,
        screening_radius=args.screening_radius,
        min_hh_distance=args.min_hh_distance,
    )

    # Write structure with fixed naming similar to surface scripts
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = args.format.lower()
    if suffix == "poscar":
        suffix = "vasp"
    tag = "H" if (not args.no_proton and (proton_count if proton_count is not None else metadata.get("n_protons", 0)) > 0) else "clean"
    out_path = output_dir / f"{args.output_base}_{tag}"
    write(out_path, structure, format=suffix)

    # Optional metadata
    metadata_path = Path(args.metadata) if args.metadata else output_dir / f"{args.output_base}_{tag}.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)


if __name__ == "__main__":
    main()


"""
Example usage:
python build_bulk_doped.py \
  --input BaZrO3.cif \
  --supercell 2 2 2 \
  --dopant Y \
  --host Zr \
  --ratio 0.125 \
  --seed 42 \
  --output-dir bulk_structures \
  --output-base POSCAR_BaZrO3_Y12p5 \
  --format poscar
"""