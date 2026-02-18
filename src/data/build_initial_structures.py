#!/usr/bin/env python3
"""Build initial BYZ structures from a config file.

Creates multiple candidate POSCARs for AIMD starting points.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from ase.io import write

from generate_bulk_doped_structures import generate_doped_structure

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Path) -> Dict[str, Any]:
    if path.suffix.lower() in {".json"}:
        return json.loads(path.read_text())

    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "PyYAML is required for YAML configs. Install with: pip install pyyaml"
        ) from exc

    return yaml.safe_load(path.read_text())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build initial doped structures from config",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    default_cfg = REPO_ROOT / "configs/metadata.yaml"
    parser.add_argument(
        "--config",
        "-c",
        default=str(default_cfg),
        help="Path to metadata config (YAML or JSON)",
    )
    parser.add_argument(
        "--input",
        "-i",
        default=str(REPO_ROOT / "src/data/BaZrO3.cif"),
        help="Input structure (CIF/POSCAR)",
    )
    parser.add_argument(
        "--n-candidates",
        "-n",
        type=int,
        default=4,
        help="Number of candidate structures",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed (incremented for each candidate)",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        default=str(REPO_ROOT / "src/data/aimd_structures"),
        help="Output directory for POSCAR_*",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(Path(args.config))

    system = config.get("system", {})
    supercell = system.get("supercell", [2, 2, 2])
    dopant = system.get("dopant", {}).get("element", "Y")
    host = system.get("dopant", {}).get("site", "Zr")
    # Accept perovskite sublattice notation from config (B-site -> Zr in BaZrO3).
    if isinstance(host, str) and host.upper() == "B":
        host = "Zr"
    ratio = system.get("dopant", {}).get("fraction", 0.125)

    # Rule: H count equals Y count (auto)
    add_proton = True
    n_protons = None

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for i in range(args.n_candidates):
        seed = args.seed + i if args.seed is not None else None
        structure, metadata = generate_doped_structure(
            input_file=args.input,
            supercell_matrix=supercell,
            doping_fraction=ratio,
            dopant=dopant,
            host=host,
            random_seed=seed,
            add_proton_flag=add_proton,
            n_protons=n_protons,
            use_distance_constraints=True,
        )

        out_path = output_dir / f"POSCAR_{i+1:03d}"
        write(out_path, structure, format="vasp")

        meta_path = output_dir / f"POSCAR_{i+1:03d}.json"
        meta_path.write_text(json.dumps(metadata, indent=2))

    print(f"Created {args.n_candidates} structures in {output_dir}")


if __name__ == "__main__":
    main()
