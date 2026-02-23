#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from ase.io import read


TYPE_MAP = {"H": 0, "O": 1, "Zr": 2, "Ba": 3, "Y": 4}


def write_gpumd_xyz(atoms, output_path: Path) -> None:
    symbols = atoms.get_chemical_symbols()
    unsupported = sorted(set(symbols) - set(TYPE_MAP.keys()))
    if unsupported:
        raise ValueError(f"Unsupported elements for GPUMD type map: {unsupported}")

    occupancy_dict = {str(i): {sym: 1.0} for i, sym in enumerate(symbols)}
    occupancy_json = json.dumps(occupancy_dict)

    cell = atoms.get_cell()
    lattice_str = " ".join(f"{cell.flat[i]:.1f}" for i in range(9))
    header = (
        f'Lattice="{lattice_str}" '
        f"Properties=species:S:1:pos:R:3:spacegroup_kinds:I:1:group:I:1 "
        f'spacegroup="P 1" unit_cell=conventional '
        f'occupancy="_JSON {occupancy_json}" pbc="T T T"'
    )

    with output_path.open("w", encoding="utf-8") as handle:
        handle.write(f"{len(atoms)}\n")
        handle.write(header + "\n")
        for index, (symbol, pos) in enumerate(zip(symbols, atoms.positions)):
            group = TYPE_MAP[symbol]
            handle.write(
                f"{symbol:8s} {pos[0]:15.8f} {pos[1]:15.8f} {pos[2]:15.8f} {index:8d} {group:8d}\n"
            )


def main() -> int:
    default_root = Path(__file__).resolve().parents[2]
    root = Path(os.environ.get("ROOT", str(default_root))).resolve()
    data_dir = root / "src" / "data"
    mlmd_dir = data_dir / "mlmd_structures"
    build_script = data_dir / "build_bulk_doped.py"
    input_cif = data_dir / "BaZrO3.cif"
    out_model = mlmd_dir / "model.xyz"

    model_supercell = os.environ.get("MODEL_SUPERCELL", "4 4 4").split()
    model_doping_ratio = os.environ.get("MODEL_DOPING_RATIO", "0.125")
    model_seed = os.environ.get("MODEL_SEED", "42")

    if len(model_supercell) != 3:
        print(f"ERROR: MODEL_SUPERCELL must be 3 integers, got: {' '.join(model_supercell)}")
        return 1

    if not build_script.is_file():
        print(f"ERROR: build script not found at {build_script}")
        return 1
    if not input_cif.is_file():
        print(f"ERROR: input structure not found at {input_cif}")
        return 1
    mlmd_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(build_script),
        "--input",
        str(input_cif),
        "--supercell",
        *model_supercell,
        "--ratio",
        model_doping_ratio,
        "--seed",
        model_seed,
        "--output-dir",
        str(mlmd_dir),
        "--output-base",
        "model",
        "--format",
        "poscar",
    ]

    subprocess.run(cmd, check=True)

    model_h = mlmd_dir / "model_H"
    model_clean = mlmd_dir / "model_clean"

    source_model = None
    if model_h.is_file():
        source_model = model_h
    elif model_clean.is_file():
        source_model = model_clean

    if source_model is not None:
        atoms = read(source_model, format="vasp")
        atoms.pbc = [True, True, True]
        write_gpumd_xyz(atoms, out_model)

    if not out_model.is_file():
        print(f"ERROR: failed to generate {out_model}")
        return 1

    print(f"Generated: {out_model}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
