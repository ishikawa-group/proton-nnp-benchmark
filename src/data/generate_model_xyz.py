#!/usr/bin/env python3
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from ase.io import read, write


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
        write(out_model, atoms, format="extxyz")

    if not out_model.is_file():
        print(f"ERROR: failed to generate {out_model}")
        return 1

    print(f"Generated: {out_model}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
