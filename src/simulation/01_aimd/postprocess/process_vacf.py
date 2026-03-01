#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _common import find_dat_files, load_numeric_table


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot VACF.dat to VACF.png")
    parser.add_argument("results_root", nargs="?", default="results")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.results_root).expanduser().resolve()
    files = find_dat_files(root, "vacf", "VACF.dat")
    if not files:
        print(f"[WARN] no VACF.dat found under: {root}")
        return 0

    made = 0
    for dat in files:
        png = dat.with_name("VACF.png")
        if png.exists() and not args.overwrite:
            continue
        try:
            data = load_numeric_table(dat)
            plt.figure(figsize=(5.2, 3.6), dpi=150)
            plt.plot(data[:, 0], data[:, 1], linewidth=1.2)
            plt.xlabel("Time")
            plt.ylabel("VACF")
            plt.title(dat.parent.parent.name)
            plt.tight_layout()
            plt.savefig(png, dpi=200)
            plt.close()
            made += 1
            print(f"[OK  ] {png}")
        except Exception as exc:
            print(f"[INFO] skip {dat}: {exc}")
    print(f"[DONE] VACF plots generated: {made}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
