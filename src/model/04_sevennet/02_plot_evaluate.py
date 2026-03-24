"""
SevenNet Model Evaluation and Plotting Script
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import csv
from scipy.stats import gaussian_kde
from tqdm import tqdm
import ase.io
from sevenn.calculator import SevenNetCalculator


EV_TO_MEV = 1000.0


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


def _density_scatter(ax, x, y, xlabel, ylabel, title):
    if len(x) == 0 or len(y) == 0:
        ax.set_axis_off()
        return
    idx = np.random.choice(len(x), 1000) if len(x) > 1000 else list(range(len(x)))
    xsam = [x[i] for i in idx]
    ysam = [y[i] for i in idx]
    xy = np.vstack([x, y])
    xysam = np.vstack([xsam, ysam])
    zsam = gaussian_kde(xysam)
    z = zsam.pdf(xy)
    order = z.argsort()
    x = [x[i] for i in order]
    y = [y[i] for i in order]
    z = [z[i] for i in order]
    ax.scatter(x, y, c=z, s=4, cmap='plasma')
    mini = min(min(x), min(y))
    maxi = max(max(x), max(y))
    ran = (maxi - mini) / 20
    ax.plot([mini - ran, maxi + ran], [mini - ran, maxi + ran], color='grey', linestyle='dashed')
    ax.set_xlim(mini - ran, maxi + ran)
    ax.set_ylim(mini - ran, maxi + ran)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_aspect('equal')
    ax.set_title(title)


def _finite_pair(x, y):
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    m = np.isfinite(xa) & np.isfinite(ya)
    return xa[m], ya[m], int(np.sum(m)), len(xa)


def r2_score(y_true, y_pred):
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.size == 0 or yp.size == 0:
        return float("nan")
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot == 0.0:
        return float("nan")
    ss_res = float(np.sum((yt - yp) ** 2))
    return 1.0 - ss_res / ss_tot


def evaluate_trajectory(trajectory_file, checkpoint_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    print(f"Loading checkpoint: {checkpoint_path}")
    calc = SevenNetCalculator(checkpoint_path)
    print(f"Loading trajectory: {trajectory_file}")
    traj = ase.io.read(trajectory_file, index=':', format='extxyz')

    dft_energy, dft_forces, dft_stress = [], [], []
    nnp_energy, nnp_forces, nnp_stress = [], [], []
    to_kbar = 1602.1766208

    print("Evaluating structures...")
    first_info_keys = None
    first_array_keys = None
    per_graph_rows = []
    per_atom_rows = []
    frame_idx = -1

    for atoms in tqdm(traj):
        frame_idx += 1
        # Read reference labels first (before attaching SevenNet calculator).
        # extxyz labels may be in atoms.info/arrays OR in atoms.calc results
        # (ASE SinglePointCalculator behavior).
        if first_info_keys is None:
            first_info_keys = sorted(list(atoms.info.keys()))
            first_array_keys = sorted(list(atoms.arrays.keys()))

        e_key = _pick_info_key(atoms.info, ["energy", "free_energy", "REF_energy", "DFT_energy"])
        f_key = _pick_array_key(atoms.arrays, ["forces", "force", "REF_forces", "DFT_forces"])
        s_key = _pick_info_key(atoms.info, ["stress", "REF_stress", "DFT_stress"])

        ref_calc = atoms.calc

        e_ref_val = None
        f_ref_arr = None
        s_ref_arr = None

        if e_key is not None:
            e_ref_val = atoms.info[e_key] / len(atoms)
            dft_energy.append(e_ref_val)
        elif ref_calc is not None:
            try:
                e_ref_val = atoms.get_potential_energy() / len(atoms)
                dft_energy.append(e_ref_val)
            except Exception:
                pass

        if f_key is not None:
            f_ref_arr = np.asarray(atoms.arrays[f_key], dtype=float)
            dft_forces.append(f_ref_arr)
        elif ref_calc is not None:
            try:
                f_ref_arr = np.asarray(atoms.get_forces(), dtype=float)
                dft_forces.append(f_ref_arr)
            except Exception:
                pass

        if s_key is not None:
            s_ref_arr = -1 * np.asarray(atoms.info[s_key], dtype=float) * to_kbar
            dft_stress.append(s_ref_arr)
        elif ref_calc is not None:
            try:
                s_ref_arr = -1 * np.asarray(atoms.get_stress(), dtype=float) * to_kbar
                dft_stress.append(s_ref_arr)
            except Exception:
                pass

        # Then predict with SevenNet
        atoms.calc = calc
        e_pred_val = atoms.get_potential_energy() / len(atoms)
        f_pred_arr = np.asarray(atoms.get_forces(), dtype=float)
        s_pred_arr = -1 * np.asarray(atoms.get_stress(), dtype=float) * to_kbar

        nnp_energy.append(e_pred_val)
        nnp_forces.append(f_pred_arr)
        nnp_stress.extend(s_pred_arr)

        if e_ref_val is not None and np.isfinite(e_ref_val) and np.isfinite(e_pred_val):
            per_graph_rows.append({
                "frame": frame_idx,
                "energy_label_per_atom": float(e_ref_val),
                "energy_pred_per_atom": float(e_pred_val),
            })

        if f_ref_arr is not None:
            nat = min(len(f_ref_arr), len(f_pred_arr))
            for i in range(nat):
                fx_l, fy_l, fz_l = map(float, f_ref_arr[i])
                fx_p, fy_p, fz_p = map(float, f_pred_arr[i])
                if np.isfinite([fx_l, fy_l, fz_l, fx_p, fy_p, fz_p]).all():
                    per_atom_rows.append({
                        "frame": frame_idx,
                        "atom_index": i,
                        "fx_label": fx_l,
                        "fy_label": fy_l,
                        "fz_label": fz_l,
                        "fx_pred": fx_p,
                        "fy_pred": fy_p,
                        "fz_pred": fz_p,
                    })

    dft_forces = np.concatenate([f.reshape(-1,) for f in dft_forces]) if dft_forces else np.array([])
    nnp_forces = np.concatenate([f.reshape(-1,) for f in nnp_forces]) if nnp_forces else np.array([])
    dft_stress = np.concatenate([s.reshape(-1,) for s in dft_stress]) if dft_stress else np.array([])
    nnp_stress = np.concatenate([s.reshape(-1,) for s in nnp_stress]) if nnp_stress else np.array([])

    if len(dft_energy) == 0 and len(dft_forces) == 0 and len(dft_stress) == 0:
        msg = (
            "No reference labels found in trajectory. "
            "Expected one of energy/REF_energy/DFT_energy, "
            "forces/REF_forces/DFT_forces, stress/REF_stress/DFT_stress."
        )
        print(f"Error: {msg}")
        metrics_file = os.path.join(output_dir, 'metrics.txt')
        with open(metrics_file, 'w') as f:
            f.write(f"Error: {msg}\n")
            f.write(f"Trajectory: {trajectory_file}\n")
            f.write(f"First info keys: {first_info_keys}\n")
            f.write(f"First array keys: {first_array_keys}\n")
        return float("nan"), float("nan"), float("nan")

    # Filter invalid numeric values before metrics/plots
    dft_energy_f, nnp_energy_f, n_energy_valid, n_energy_total = _finite_pair(dft_energy, nnp_energy)
    dft_forces_f, nnp_forces_f, n_force_valid, n_force_total = _finite_pair(dft_forces, nnp_forces)
    dft_stress_f, nnp_stress_f, n_stress_valid, n_stress_total = _finite_pair(dft_stress, nnp_stress)

    def rmse(a, b):
        return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2))) if len(a) and len(b) else float("nan")

    dft_energy_mev = dft_energy_f * EV_TO_MEV
    nnp_energy_mev = nnp_energy_f * EV_TO_MEV
    dft_forces_mev = dft_forces_f * EV_TO_MEV
    nnp_forces_mev = nnp_forces_f * EV_TO_MEV

    energy_rmse = rmse(dft_energy_mev, nnp_energy_mev)
    force_rmse = rmse(dft_forces_mev, nnp_forces_mev)
    stress_rmse = rmse(dft_stress_f, nnp_stress_f)
    energy_r2 = r2_score(dft_energy_mev, nnp_energy_mev)
    force_r2 = r2_score(dft_forces_mev, nnp_forces_mev)
    stress_r2 = r2_score(dft_stress_f, nnp_stress_f)

    print(f"\n=== Evaluation Results ===")
    print(f"Energy RMSE: {energy_rmse:.6f} meV/atom")
    print(f"Energy R²:   {energy_r2:.6f}")
    print(f"Force RMSE:  {force_rmse:.6f} meV/Å")
    print(f"Force R²:    {force_r2:.6f}")
    print(f"Stress RMSE: {stress_rmse:.6f} kbar")
    print(f"Stress R²:   {stress_r2:.6f}")
    print(f"Valid points: energy {n_energy_valid}/{n_energy_total}, "
          f"force {n_force_valid}/{n_force_total}, stress {n_stress_valid}/{n_stress_total}")

    metrics_file = os.path.join(output_dir, 'metrics.txt')
    with open(metrics_file, 'w') as f:
        f.write(f"Energy RMSE: {energy_rmse:.6f} meV/atom\n")
        f.write(f"Energy R²:   {energy_r2:.6f}\n")
        f.write(f"Force RMSE:  {force_rmse:.6f} meV/Å\n")
        f.write(f"Force R²:    {force_r2:.6f}\n")
        f.write(f"Stress RMSE: {stress_rmse:.6f} kbar\n")
        f.write(f"Stress R²:   {stress_r2:.6f}\n")
        f.write(
            f"Valid points: energy {n_energy_valid}/{n_energy_total}, "
            f"force {n_force_valid}/{n_force_total}, stress {n_stress_valid}/{n_stress_total}\n"
        )

    if n_energy_valid == 0 and n_force_valid == 0 and n_stress_valid == 0:
        msg = (
            "All prediction/reference pairs are non-finite. "
            "Model outputs may contain NaN/Inf or label conversion failed."
        )
        print(f"Error: {msg}")
        with open(metrics_file, 'a') as f:
            f.write(f"Error: {msg}\n")
        return energy_rmse, force_rmse, stress_rmse

    # Export pointwise prediction/reference pairs for downstream distribution plots.
    infer_dir = os.path.join(output_dir, "inference_results")
    os.makedirs(infer_dir, exist_ok=True)
    per_graph_path = os.path.join(infer_dir, "per_graph.csv")
    per_atom_path = os.path.join(infer_dir, "per_atom.csv")

    with open(per_graph_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "energy_label_per_atom", "energy_pred_per_atom"])
        w.writeheader()
        for row in per_graph_rows:
            w.writerow(row)

    with open(per_atom_path, "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["frame", "atom_index", "fx_label", "fy_label", "fz_label", "fx_pred", "fy_pred", "fz_pred"],
        )
        w.writeheader()
        for row in per_atom_rows:
            w.writerow(row)

    # 2x2 summary figure
    fig, axs = plt.subplots(2, 2, figsize=(10, 9))
    _density_scatter(
        axs[0, 0],
        dft_energy_f, nnp_energy_f,
        "DFT energy (eV/atom)", "SevenNet energy (eV/atom)",
        "Energy"
    )
    _density_scatter(
        axs[0, 1],
        dft_forces_f, nnp_forces_f,
        r"DFT force (eV/$\AA$)", r"SevenNet force (eV/$\AA$)",
        "Force"
    )
    _density_scatter(
        axs[1, 0],
        dft_stress_f, nnp_stress_f,
        "DFT stress (kbar)", "SevenNet stress (kbar)",
        "Stress"
    )
    axs[1, 1].axis("off")
    axs[1, 1].text(
        0.05, 0.8,
        f"Energy RMSE: {energy_rmse:.4f} meV/atom\n"
        f"Energy R²:   {energy_r2:.4f}\n"
        f"Force RMSE:  {force_rmse:.4f} meV/Å\n"
        f"Force R²:    {force_r2:.4f}\n"
        f"Stress RMSE: {stress_rmse:.4f} kbar\n"
        f"Stress R²:   {stress_r2:.4f}",
        fontsize=10
    )
    fig.tight_layout()
    plot_path = os.path.join(output_dir, "summary_2x2.png")
    fig.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved: {plot_path}")
    plt.close(fig)

    return energy_rmse, force_rmse, stress_rmse


def plot_loss_curve_from_lc(checkpoint_path, output_dir):
    run_dir = os.path.dirname(checkpoint_path)
    lc_path = os.path.join(run_dir, "lc.csv")
    if not os.path.isfile(lc_path):
        print(f"Skip loss plot: lc.csv not found at {lc_path}")
        return

    with open(lc_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        headers = reader.fieldnames or []

    if not rows or not headers:
        print("Skip loss plot: empty lc.csv")
        return

    def _find_col(keys, must_have):
        lower = {k: k.lower() for k in keys}
        for k, v in lower.items():
            if all(token in v for token in must_have):
                return k
        return None

    epoch_col = _find_col(headers, ["epoch"])
    train_loss_col = _find_col(headers, ["trainset", "totalloss"])
    valid_loss_col = _find_col(headers, ["validset", "totalloss"])

    if epoch_col is None:
        print("Skip loss plot: epoch column not found in lc.csv")
        return
    if train_loss_col is None and valid_loss_col is None:
        print("Skip loss plot: TotalLoss columns not found in lc.csv")
        return

    epochs = []
    train_losses = []
    valid_losses = []

    for r in rows:
        try:
            e = float(r[epoch_col])
        except Exception:
            continue
        epochs.append(e)
        if train_loss_col is not None:
            try:
                train_losses.append(float(r[train_loss_col]))
            except Exception:
                train_losses.append(np.nan)
        if valid_loss_col is not None:
            try:
                valid_losses.append(float(r[valid_loss_col]))
            except Exception:
                valid_losses.append(np.nan)

    if len(epochs) == 0:
        print("Skip loss plot: no valid numeric rows in lc.csv")
        return

    plt.figure(figsize=(6, 4))
    if train_loss_col is not None:
        plt.plot(epochs, train_losses, label="train TotalLoss", linewidth=1.5)
    if valid_loss_col is not None:
        plt.plot(epochs, valid_losses, label="valid TotalLoss", linewidth=1.5)
    plt.xlabel("Epoch")
    plt.ylabel("TotalLoss")
    plt.title("SevenNet Loss Curve")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    out = os.path.join(output_dir, "loss_curve.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Plot saved: {out}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate SevenNet model')
    parser.add_argument('--trajectory', type=str, required=True,
                       help='Test trajectory file (extxyz)')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Model checkpoint path')
    parser.add_argument('--output_dir', type=str, default='./evaluation',
                       help='Output directory')
    
    args = parser.parse_args()
    
    evaluate_trajectory(args.trajectory, args.checkpoint, args.output_dir)
    plot_loss_curve_from_lc(args.checkpoint, args.output_dir)


if __name__ == '__main__':
    main()
