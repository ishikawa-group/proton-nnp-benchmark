#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _common import (
    KB_EV_PER_K,
    extract_task_group,
    extract_temperature_k,
    find_dat_files,
)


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


def _extract_diffusion_value(dat: Path) -> float | None:
    try:
        data = np.genfromtxt(dat, comments="#", invalid_raise=False)
    except Exception:
        return None

    if data is None:
        return None

    data = np.asarray(data)
    if data.size == 0:
        return None

    if data.ndim == 1:
        vals = data[np.isfinite(data) & (data > 0)]
        if vals.size == 0:
            return None
        return float(vals[-1])

    if data.shape[1] < 2:
        return None

    cols = data[:, 1:]
    best_last: float | None = None
    best_count = -1
    for idx in range(cols.shape[1]):
        col = cols[:, idx]
        valid = col[np.isfinite(col) & (col > 0)]
        count = int(valid.size)
        if count == 0:
            continue
        last_val = float(valid[-1])
        if count > best_count:
            best_count = count
            best_last = last_val

    return best_last


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute Arrhenius Ea from diffusion outputs")
    parser.add_argument("results_root", nargs="?", default="results")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.results_root).expanduser().resolve()
    files = _find_diffusion_files(root)
    if not files:
        print(f"[WARN] no diffusion .dat found under: {root}")
        return 0

    grouped: dict[str, list[tuple[int, float, Path]]] = defaultdict(list)
    skipped_no_temp = 0
    skipped_no_diff = 0

    for dat in files:
        temp_k = extract_temperature_k(dat)
        if temp_k is None:
            skipped_no_temp += 1
            continue
        d_val = _extract_diffusion_value(dat)
        if d_val is None:
            skipped_no_diff += 1
            continue
        task_group = extract_task_group(dat)
        grouped[task_group].append((temp_k, d_val, dat))

    if not grouped:
        print("[WARN] no valid temperature-diffusion pairs for Ea fitting")
        print(
            f"[INFO] skipped files: no_temp={skipped_no_temp}, no_positive_diff={skipped_no_diff}"
        )
        return 0

    summary_csv = root / "Ea_summary.csv"
    rows: list[dict[str, str]] = []

    for task_group, items in sorted(grouped.items()):
        items = sorted(items, key=lambda x: x[0])
        if len(items) < 2:
            print(f"[INFO] skip {task_group}: need >=2 temperatures")
            continue

        temps = np.array([t for t, _, _ in items], dtype=float)
        diffs = np.array([d for _, d, _ in items], dtype=float)

        valid = np.isfinite(diffs) & (diffs > 0)
        temps = temps[valid]
        diffs = diffs[valid]
        if len(temps) < 2:
            print(f"[INFO] skip {task_group}: valid points < 2")
            continue

        x = 1.0 / temps
        y = np.log(diffs)
        slope, intercept = np.polyfit(x, y, 1)
        ea_ev = -slope * KB_EV_PER_K

        group_dir = root / task_group
        group_dir.mkdir(parents=True, exist_ok=True)
        fig_path = group_dir / "Arrhenius_Ea.png"
        if not fig_path.exists() or args.overwrite:
            x_fit = np.linspace(x.min(), x.max(), 100)
            y_fit = slope * x_fit + intercept
            plt.figure(figsize=(5.2, 3.6), dpi=150)
            plt.scatter(x, y, s=25, label="Data")
            plt.plot(x_fit, y_fit, linewidth=1.2, label=f"Ea={ea_ev:.4f} eV")
            plt.xlabel("1/T (1/K)")
            plt.ylabel("ln(D)")
            plt.title(task_group)
            plt.legend()
            plt.tight_layout()
            plt.savefig(fig_path, dpi=200)
            plt.close()

        txt_path = group_dir / "Ea.txt"
        txt_path.write_text(
            "\n".join(
                [
                    f"task_group={task_group}",
                    f"Ea_eV={ea_ev:.8f}",
                    f"fit: ln(D)=slope*(1/T)+intercept",
                    f"slope={slope:.8e}",
                    f"intercept={intercept:.8e}",
                    "points:",
                ]
                + [f"T={int(t)}K D={d:.8e}" for t, d, _ in items]
            )
            + "\n",
            encoding="utf-8",
        )

        rows.append(
            {
                "task_group": task_group,
                "Ea_eV": f"{ea_ev:.8f}",
                "n_points": str(len(temps)),
                "figure": str(fig_path),
                "text": str(txt_path),
            }
        )
        print(f"[OK  ] {task_group}: Ea={ea_ev:.6f} eV")

    if rows:
        with summary_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["task_group", "Ea_eV", "n_points", "figure", "text"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"[DONE] Ea summary: {summary_csv}")
        print(
            f"[INFO] skipped files: no_temp={skipped_no_temp}, no_positive_diff={skipped_no_diff}"
        )
    else:
        print("[WARN] no Ea outputs generated")
        print(
            f"[INFO] skipped files: no_temp={skipped_no_temp}, no_positive_diff={skipped_no_diff}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
