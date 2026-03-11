#!/usr/bin/env python3
"""Export SevenNet pointwise prediction errors to CSV.

Outputs:
  - per_graph.csv: per-structure energy/stress label vs prediction
  - per_atom.csv: per-atom force components label vs prediction
  - metrics.txt: RMSE/R2 summary
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from ase.io import iread
from sevenn.calculator import SevenNetCalculator
from tqdm import tqdm

KBAR_PER_EV_A3 = 1602.1766208


def _pick_info_key(info, candidates):
    for k in candidates:
        if k in info:
            return k
    return None


def _pick_array_key(arrays, candidates):
    for k in candidates:
        if k in arrays:
            return k
    return None


def _r2(y_true, y_pred):
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.size == 0:
        return float("nan")
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot <= 0:
        return float("nan")
    ss_res = float(np.sum((yt - yp) ** 2))
    return 1.0 - ss_res / ss_tot


def main() -> None:
    p = argparse.ArgumentParser(description="Export SevenNet pointwise errors")
    p.add_argument("--trajectory", required=True, help="extxyz with reference labels")
    p.add_argument("--checkpoint", required=True, help="SevenNet checkpoint_best.pth")
    p.add_argument("--output_dir", required=True, help="Output directory")
    args = p.parse_args()

    traj_path = Path(args.trajectory)
    ckpt = Path(args.checkpoint)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    calc = SevenNetCalculator(str(ckpt))

    rows_graph = []
    rows_atom = []

    e_lab_all, e_pred_all = [], []
    f_lab_all, f_pred_all = [], []
    s_lab_all, s_pred_all = [], []

    for idx, atoms in enumerate(tqdm(iread(str(traj_path), index=':'), desc="SevenNet export")):
        # Read reference from loaded structure first.
        e_key = _pick_info_key(atoms.info, ["energy", "REF_energy", "DFT_energy", "free_energy"])
        s_key = _pick_info_key(atoms.info, ["stress", "REF_stress", "DFT_stress"])
        f_key = _pick_array_key(atoms.arrays, ["forces", "REF_forces", "DFT_forces"])

        ref_calc = atoms.calc

        e_label = None
        if e_key is not None:
            e_label = float(atoms.info[e_key])
        elif ref_calc is not None:
            try:
                e_label = float(atoms.get_potential_energy())
            except Exception:
                e_label = None

        f_label = None
        if f_key is not None:
            f_label = np.asarray(atoms.arrays[f_key], dtype=float)
        elif ref_calc is not None:
            try:
                f_label = np.asarray(atoms.get_forces(), dtype=float)
            except Exception:
                f_label = None

        s_label = None
        if s_key is not None:
            s_label = np.asarray(atoms.info[s_key], dtype=float).reshape(-1)
        elif ref_calc is not None:
            try:
                # ASE stress in eV/A^3, convert to kbar with sign convention used in your pipeline
                s_label = np.asarray(-atoms.get_stress() * KBAR_PER_EV_A3, dtype=float).reshape(-1)
            except Exception:
                s_label = None

        # Predict with SevenNet
        atoms.calc = calc
        e_pred = float(atoms.get_potential_energy())
        f_pred = np.asarray(atoms.get_forces(), dtype=float)
        s_pred = np.asarray(-atoms.get_stress() * KBAR_PER_EV_A3, dtype=float).reshape(-1)

        nat = len(atoms)
        if e_label is not None:
            e_lab_all.append(e_label / nat)
            e_pred_all.append(e_pred / nat)

        if f_label is not None:
            f_lab_all.append(f_label.reshape(-1))
            f_pred_all.append(f_pred.reshape(-1))

        if s_label is not None and s_label.size == s_pred.size:
            s_lab_all.append(s_label)
            s_pred_all.append(s_pred)

        row = {
            "frame": idx,
            "num_atoms": nat,
            "energy_label": np.nan if e_label is None else e_label,
            "energy_pred": e_pred,
            "energy_label_per_atom": np.nan if e_label is None else e_label / nat,
            "energy_pred_per_atom": e_pred / nat,
            "stress_xx_label": np.nan,
            "stress_yy_label": np.nan,
            "stress_zz_label": np.nan,
            "stress_xy_label": np.nan,
            "stress_yz_label": np.nan,
            "stress_zx_label": np.nan,
            "stress_xx_pred": np.nan,
            "stress_yy_pred": np.nan,
            "stress_zz_pred": np.nan,
            "stress_xy_pred": np.nan,
            "stress_yz_pred": np.nan,
            "stress_zx_pred": np.nan,
        }
        if s_label is not None and s_label.size >= 6:
            row.update({
                "stress_xx_label": float(s_label[0]),
                "stress_yy_label": float(s_label[1]),
                "stress_zz_label": float(s_label[2]),
                "stress_xy_label": float(s_label[3]),
                "stress_yz_label": float(s_label[4]),
                "stress_zx_label": float(s_label[5]),
            })
        if s_pred.size >= 6:
            row.update({
                "stress_xx_pred": float(s_pred[0]),
                "stress_yy_pred": float(s_pred[1]),
                "stress_zz_pred": float(s_pred[2]),
                "stress_xy_pred": float(s_pred[3]),
                "stress_yz_pred": float(s_pred[4]),
                "stress_zx_pred": float(s_pred[5]),
            })
        rows_graph.append(row)

        if f_label is not None:
            for ia in range(nat):
                rows_atom.append({
                    "frame": idx,
                    "atom_index": ia,
                    "fx_label": float(f_label[ia, 0]),
                    "fy_label": float(f_label[ia, 1]),
                    "fz_label": float(f_label[ia, 2]),
                    "fx_pred": float(f_pred[ia, 0]),
                    "fy_pred": float(f_pred[ia, 1]),
                    "fz_pred": float(f_pred[ia, 2]),
                })

    df_g = pd.DataFrame(rows_graph)
    df_a = pd.DataFrame(rows_atom)

    per_graph_csv = out / "per_graph.csv"
    per_atom_csv = out / "per_atom.csv"
    df_g.to_csv(per_graph_csv, index=False)
    df_a.to_csv(per_atom_csv, index=False)

    # Metrics
    emev_lab = np.asarray(e_lab_all, dtype=float) * 1000.0
    emev_pred = np.asarray(e_pred_all, dtype=float) * 1000.0
    if f_lab_all:
        fmev_lab = np.concatenate(f_lab_all) * 1000.0
        fmev_pred = np.concatenate(f_pred_all) * 1000.0
    else:
        fmev_lab = np.array([])
        fmev_pred = np.array([])
    if s_lab_all:
        sk_lab = np.concatenate(s_lab_all)
        sk_pred = np.concatenate(s_pred_all)
    else:
        sk_lab = np.array([])
        sk_pred = np.array([])

    e_rmse = float(np.sqrt(np.mean((emev_pred - emev_lab) ** 2))) if emev_lab.size else float("nan")
    f_rmse = float(np.sqrt(np.mean((fmev_pred - fmev_lab) ** 2))) if fmev_lab.size else float("nan")
    s_rmse = float(np.sqrt(np.mean((sk_pred - sk_lab) ** 2))) if sk_lab.size else float("nan")

    e_r2 = _r2(emev_lab, emev_pred)
    f_r2 = _r2(fmev_lab, fmev_pred)
    s_r2 = _r2(sk_lab, sk_pred)

    metrics = out / "metrics.txt"
    with metrics.open("w", encoding="utf-8") as f:
        f.write(f"Energy RMSE: {e_rmse:.6f} meV/atom\n")
        f.write(f"Energy R²:   {e_r2:.6f}\n")
        f.write(f"Force RMSE:  {f_rmse:.6f} meV/Å\n")
        f.write(f"Force R²:    {f_r2:.6f}\n")
        f.write(f"Stress RMSE: {s_rmse:.6f} kbar\n")
        f.write(f"Stress R²:   {s_r2:.6f}\n")
        f.write(f"Valid points: energy {emev_lab.size}/{emev_lab.size}, force {fmev_lab.size}/{fmev_lab.size}, stress {sk_lab.size}/{sk_lab.size}\n")

    print(f"Saved: {per_graph_csv}")
    print(f"Saved: {per_atom_csv}")
    print(f"Saved: {metrics}")


if __name__ == "__main__":
    main()
