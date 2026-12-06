"""Merge all AIMD frames into one candidate pool (40000 structures).

Input:  runs/02_dft_dataset/aimd/*/XDATCAR
Output: runs/02_dft_dataset/aimd_merged.extxyz
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse

from ase.io import read, write

from parameters import FILES


def merge_aimd(aimd_dir: Path, out: Path):
    frames = []
    for xdatcar in sorted(aimd_dir.glob("*/XDATCAR")):
        T = int(xdatcar.parent.name.rsplit("_", 1)[-1].rstrip("K"))
        for i, atoms in enumerate(read(xdatcar, ":")):
            atoms.info.update(source=xdatcar.parent.name, frame=i, temperature=T)
            frames.append(atoms)
    write(out, frames)
    return len(frames)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aimd-dir", default="runs/02_dft_dataset/aimd")
    ap.add_argument("--out", default=str(FILES["aimd_merged"]))
    args = ap.parse_args(argv)
    print(f"{merge_aimd(Path(args.aimd_dir), Path(args.out))} candidate frames -> {args.out}")


if __name__ == "__main__":
    main()
