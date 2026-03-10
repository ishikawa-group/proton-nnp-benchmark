#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import re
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


def _load_from_msd_fit_summary(root: Path) -> dict[str, list[tuple[int, float, float | None, Path]]]:
    summary_csv = root / "msd_fit_summary.csv"
    if not summary_csv.is_file():
        return {}

    grouped: dict[str, list[tuple[int, float, float | None, Path]]] = defaultdict(list)
    with summary_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            task_group = (row.get("task_group") or "").strip()
            temp_raw = (row.get("temperature_K") or "").strip()
            d_raw = (row.get("D_cm2_s") or "").strip()
            d_std_raw = (row.get("D_cm2_s_std") or "").strip()
            src_raw = (row.get("source") or "").strip()
            if not task_group or not temp_raw or not d_raw:
                continue
            try:
                temp_k = int(float(temp_raw))
                d_val = float(d_raw)
            except ValueError:
                continue
            if not np.isfinite(d_val) or d_val <= 0:
                continue
            d_std = None
            if d_std_raw:
                try:
                    parsed = float(d_std_raw)
                    if np.isfinite(parsed) and parsed > 0:
                        d_std = parsed
                except ValueError:
                    d_std = None
            source = Path(src_raw) if src_raw else summary_csv
            grouped[task_group].append((temp_k, d_val, d_std, source))

    return grouped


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
            return _extract_diffusion_value_fallback(dat)
        return float(vals[-1])

    if data.shape[1] < 2:
        return _extract_diffusion_value_fallback(dat)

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

    if best_last is not None:
        return best_last
    return _extract_diffusion_value_fallback(dat)


def _extract_diffusion_value_fallback(dat: Path) -> float | None:
    float_pattern = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
    candidate_values: list[float] = []

    try:
        lines = dat.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return None

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        numbers = [float(m.group(0)) for m in float_pattern.finditer(stripped)]
        if len(numbers) < 2:
            continue

        row_candidates = [v for v in numbers[1:] if np.isfinite(v) and v > 0]
        if row_candidates:
            candidate_values.append(row_candidates[-1])

    if not candidate_values:
        return None
    return float(candidate_values[-1])


def _load_from_diffusion_files(root: Path) -> tuple[dict[str, list[tuple[int, float, float | None, Path]]], int, int, int]:
    files = _find_diffusion_files(root)
    if not files:
        return {}, 0, 0, 0

    grouped: dict[str, list[tuple[int, float, float | None, Path]]] = defaultdict(list)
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
        grouped[task_group].append((temp_k, d_val, None, dat))

    return grouped, skipped_no_temp, skipped_no_diff, len(files)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute Arrhenius Ea from diffusion outputs")
    parser.add_argument("results_root", nargs="?", default="results")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.results_root).expanduser().resolve()
    grouped = _load_from_msd_fit_summary(root)
    skipped_no_temp = 0
    skipped_no_diff = 0
    scanned_files = 0
    if grouped:
        print(f"[INFO] using MSD fit summary: {root / 'msd_fit_summary.csv'}")
    else:
        grouped, skipped_no_temp, skipped_no_diff, scanned_files = _load_from_diffusion_files(root)
        if not grouped:
            if scanned_files == 0:
                print(f"[WARN] no diffusion .dat found under: {root}")
            else:
                print("[WARN] no valid temperature-diffusion pairs for Ea fitting")
                print(
                    f"[INFO] scanned_files={scanned_files}, no_temp={skipped_no_temp}, no_positive_diff={skipped_no_diff}"
                )
            return 0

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

        temps = np.array([t for t, _, _, _ in items], dtype=float)
        diffs = np.array([d for _, d, _, _ in items], dtype=float)
        diff_stds = np.array([
            np.nan if s is None else float(s) for _, _, s, _ in items
        ], dtype=float)

        valid = np.isfinite(diffs) & (diffs > 0)
        temps = temps[valid]
        diffs = diffs[valid]
        diff_stds = diff_stds[valid]
        if len(temps) < 2:
            print(f"[INFO] skip {task_group}: valid points < 2")
            continue

        x = 1.0 / temps
        y = np.log(diffs)
        sigma_ln = np.where(np.isfinite(diff_stds) & (diff_stds > 0), diff_stds / diffs, np.nan)
        use_weighted = np.all(np.isfinite(sigma_ln) & (sigma_ln > 0))
        if use_weighted:
            weights = 1.0 / sigma_ln
            fit_res = np.polyfit(x, y, 1, w=weights, cov=True)
        else:
            fit_res = np.polyfit(x, y, 1, cov=True)
        coeffs, cov = fit_res
        slope = float(coeffs[0])
        intercept = float(coeffs[1])
        ea_ev = -slope * KB_EV_PER_K
        ea_std_ev = float(np.sqrt(cov[0, 0])) * KB_EV_PER_K if np.isfinite(cov[0, 0]) and cov[0, 0] >= 0 else float("nan")

        y_pred = slope * x + intercept
        ss_res = float(np.sum((y - y_pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

        group_dir = root / task_group
        group_dir.mkdir(parents=True, exist_ok=True)
        fig_path = group_dir / "Arrhenius_Ea.png"
        if not fig_path.exists() or args.overwrite:
            x_fit = np.linspace(x.min(), x.max(), 100)
            y_fit = slope * x_fit + intercept
            plt.figure(figsize=(5.2, 3.6), dpi=150)
            plt.scatter(x, y, s=25, label="Data")
            plt.plot(x_fit, y_fit, linewidth=1.2, label=f"Ea={ea_ev:.4f} eV")
            if np.any(np.isfinite(sigma_ln) & (sigma_ln > 0)):
                yerr = np.where(np.isfinite(sigma_ln) & (sigma_ln > 0), sigma_ln, np.nan)
                plt.errorbar(x, y, yerr=yerr, fmt="o", ms=4, alpha=0.7)
            plt.xlabel("1/T (1/K)")
            plt.ylabel("ln(D)")
            title_extra = "" if not np.isfinite(r2) else f", R²={r2:.3f}"
            plt.title(f"{task_group}{title_extra}")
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
                    f"Ea_std_eV={'' if not np.isfinite(ea_std_ev) else f'{ea_std_ev:.8f}'}",
                    f"R2={'' if not np.isfinite(r2) else f'{r2:.6f}'}",
                    f"fit: ln(D)=slope*(1/T)+intercept",
                    f"slope={slope:.8e}",
                    f"intercept={intercept:.8e}",
                    f"weighted_fit={use_weighted}",
                    "points:",
                ]
                + [f"T={int(t)}K D={d:.8e}" for t, d, _, _ in items]
            )
            + "\n",
            encoding="utf-8",
        )

        rows.append(
            {
                "task_group": task_group,
                "Ea_eV": f"{ea_ev:.8f}",
                "Ea_std_eV": "" if not np.isfinite(ea_std_ev) else f"{ea_std_ev:.8f}",
                "n_points": str(len(temps)),
                "R2": "" if not np.isfinite(r2) else f"{r2:.6f}",
                "figure": str(fig_path),
                "text": str(txt_path),
            }
        )
        if np.isfinite(ea_std_ev):
            print(f"[OK  ] {task_group}: Ea={ea_ev:.6f} ± {ea_std_ev:.6f} eV")
        else:
            print(f"[OK  ] {task_group}: Ea={ea_ev:.6f} eV")

    if rows:
        with summary_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["task_group", "Ea_eV", "Ea_std_eV", "n_points", "R2", "figure", "text"])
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
