#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _common import find_dat_files, load_numeric_table


def _find_diffusion_files(root: Path) -> list[Path]:
    files: list[Path] = []
    files.extend(find_dat_files(root, "msd", "DIFFUSION_COEFFICIENT.dat"))
    files.extend(find_dat_files(root, "diffusion", "DIFFUSION_COEFFICIENT.dat"))
    if files:
        return sorted(set(files))

    candidates = (
        sorted(root.glob("**/msd/*.dat"))
        + sorted(root.glob("**/msd/*.DAT"))
        + sorted(root.glob("**/diffusion/*.dat"))
        + sorted(root.glob("**/diffusion/*.DAT"))
    )
    return sorted(set(p for p in candidates if "diff" in p.name.lower()))


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot DIFFUSION_COEFFICIENT.dat to Diffusion.png")
    parser.add_argument("results_root", nargs="?", default="results")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.results_root).expanduser().resolve()
    files = _find_diffusion_files(root)
    if not files:
        print(f"[WARN] no diffusion .dat found under: {root}")
        return 0

    made = 0
    for dat in files:
        png = dat.with_name("Diffusion.png")
        if png.exists() and not args.overwrite:
            continue
        try:
            data = load_numeric_table(dat)
            plt.figure(figsize=(5.2, 3.6), dpi=150)
            plt.plot(data[:, 0], data[:, 1], linewidth=1.2)
            plt.xlabel("Time")
            plt.ylabel("Diffusion Coefficient")
            plt.title(dat.parent.parent.name)
            plt.tight_layout()
            plt.savefig(png, dpi=200)
            plt.close()
            made += 1
            print(f"[OK  ] {png}")
        except Exception as exc:
            print(f"[INFO] skip {dat}: {exc}")
    print(f"[DONE] Diffusion plots generated: {made}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
