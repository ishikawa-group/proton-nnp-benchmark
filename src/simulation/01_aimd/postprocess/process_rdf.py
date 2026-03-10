#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _common import find_dat_files, load_numeric_table


def _find_rdf_files(root: Path) -> list[Path]:
    files = find_dat_files(root, "rdf", "RDF.dat")
    if files:
        return files
    candidates = sorted(root.glob("**/rdf/*.dat")) + sorted(root.glob("**/rdf/*.DAT"))
    keywords = ("rdf", "gofr", "g_r", "radial")
    return [p for p in candidates if any(k in p.name.lower() for k in keywords)]


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot RDF.dat to RDF.png")
    parser.add_argument("results_root", nargs="?", default="results")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.results_root).expanduser().resolve()
    files = _find_rdf_files(root)
    if not files:
        print(f"[WARN] no rdf .dat found under: {root}")
        return 0

    made = 0
    for dat in files:
        png = dat.with_name("RDF.png")
        if png.exists() and not args.overwrite:
            continue
        try:
            data = load_numeric_table(dat)
            plt.figure(figsize=(5.2, 3.6), dpi=150)
            plt.plot(data[:, 0], data[:, 1], linewidth=1.2)
            plt.xlabel("r")
            plt.ylabel("g(r)")
            plt.title(dat.parent.parent.name)
            plt.tight_layout()
            plt.savefig(png, dpi=200)
            plt.close()
            made += 1
            print(f"[OK  ] {png}")
        except Exception as exc:
            print(f"[INFO] skip {dat}: {exc}")
    print(f"[DONE] RDF plots generated: {made}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
