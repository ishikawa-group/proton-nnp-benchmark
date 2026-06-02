#!/usr/bin/env python3
"""Analyze NEP 1 ns 9-replica NVT/NVE validation for R1-2."""
from __future__ import annotations

from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/Users/brian/Desktop/nve_nep_1ns_9rep_01')
OUT_FIG = Path('docs/revision_round1/figures/R1-2')
OUT_TAB = Path('docs/revision_round1/tables')
OUT_FIG.mkdir(parents=True, exist_ok=True)
OUT_TAB.mkdir(parents=True, exist_ok=True)

REPS = [f'rep{i}' for i in range(1, 10)]
N_ATOMS = 328
LENGTH_PS = 1000.0
TIMESTEP_FS = 0.5
THERMO_INTERVAL_STEPS = 1000
FIT_LO = 40.0
FIT_HI = 90.0
COLOR_NVT = '#0072B2'
COLOR_NVE = '#E69F00'

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9,
    'axes.labelsize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'axes.linewidth': 1.2,
    'lines.linewidth': 1.8,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
})


def load_thermo(path: Path) -> np.ndarray:
    data = np.loadtxt(path)
    return data if data.ndim > 1 else data[None, :]


def load_msd(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(path)
    return data[:, 0], data[:, 1] + data[:, 2] + data[:, 3]


def fit_slope(t: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    mask = (t >= FIT_LO) & (t <= FIT_HI)
    m, b = np.polyfit(t[mask], y[mask], 1)
    yhat = m * t[mask] + b
    ss_res = float(np.sum((y[mask] - yhat) ** 2))
    ss_tot = float(np.sum((y[mask] - np.mean(y[mask])) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    D = m / 6.0 * 1e-4
    return float(m), float(D), float(r2)


def mean_std(arrs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    a = np.vstack(arrs)
    return np.mean(a, axis=0), np.std(a, axis=0, ddof=1)


def main() -> None:
    rows = []
    nvt_curves = []
    nve_curves = []
    t_ref = None
    energy_curves = []
    e_t_ref = None

    for rep in REPS:
        rep_dir = ROOT / rep
        if not rep_dir.exists():
            raise FileNotFoundError(f'Missing {rep_dir}')

        th = load_thermo(rep_dir / 'nve_control' / 'thermo.out')
        e = th[:, 1] + th[:, 2]
        drift = (e[-1] - e[0]) / (N_ATOMS * LENGTH_PS) * 1000.0
        max_abs = float(np.max(np.abs(e - e[0])))
        et = np.arange(len(e), dtype=float) * THERMO_INTERVAL_STEPS * TIMESTEP_FS / 1000.0
        if e_t_ref is None:
            e_t_ref = et
        energy_curves.append(e - e[0])

        nvt_t, nvt_msd = load_msd(rep_dir / 'nvt_control' / 'msd.out')
        nve_t, nve_msd = load_msd(rep_dir / 'nve_control' / 'msd.out')
        if t_ref is None:
            t_ref = nvt_t
        nvt_curves.append(nvt_msd)
        nve_curves.append(nve_msd)
        nvt_m, nvt_D, nvt_r2 = fit_slope(nvt_t, nvt_msd)
        nve_m, nve_D, nve_r2 = fit_slope(nve_t, nve_msd)
        rows.append({
            'replica': rep,
            'energy_drift_meV_atom_ps': drift,
            'max_abs_delta_E_eV': max_abs,
            'nvt_slope_A2_ps_40_90ps': nvt_m,
            'nve_slope_A2_ps_40_90ps': nve_m,
            'nvt_D_cm2_s_40_90ps': nvt_D,
            'nve_D_cm2_s_40_90ps': nve_D,
            'nvt_r2_40_90ps': nvt_r2,
            'nve_r2_40_90ps': nve_r2,
            'nve_vs_nvt_D_percent': (nve_D - nvt_D) / nvt_D * 100.0,
        })

    csv_path = OUT_TAB / 'R1-2_nep_1ns_9rep_validation_summary.csv'
    with csv_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    def stat(key: str) -> tuple[float, float]:
        vals = np.array([r[key] for r in rows], dtype=float)
        return float(np.mean(vals)), float(np.std(vals, ddof=1))

    summary = {
        'n_replicas': len(rows),
        'energy_drift_mean_meV_atom_ps': stat('energy_drift_meV_atom_ps')[0],
        'energy_drift_std_meV_atom_ps': stat('energy_drift_meV_atom_ps')[1],
        'nvt_slope_mean_A2_ps': stat('nvt_slope_A2_ps_40_90ps')[0],
        'nvt_slope_std_A2_ps': stat('nvt_slope_A2_ps_40_90ps')[1],
        'nve_slope_mean_A2_ps': stat('nve_slope_A2_ps_40_90ps')[0],
        'nve_slope_std_A2_ps': stat('nve_slope_A2_ps_40_90ps')[1],
        'nve_vs_nvt_percent_mean': stat('nve_vs_nvt_D_percent')[0],
        'nve_vs_nvt_percent_std': stat('nve_vs_nvt_D_percent')[1],
    }
    summary_path = OUT_TAB / 'R1-2_nep_1ns_9rep_validation_ensemble_summary.csv'
    with summary_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)

    e_mean, e_std = mean_std(energy_curves)
    fig, ax = plt.subplots(figsize=(17.0 / 2.54, 8.5 / 2.54), dpi=600)
    for e in energy_curves:
        ax.plot(e_t_ref, e, color='0.75', lw=0.8, alpha=0.7)
    ax.plot(e_t_ref, e_mean, color=COLOR_NVT, label='Mean')
    ax.fill_between(e_t_ref, e_mean - e_std, e_mean + e_std, color=COLOR_NVT, alpha=0.18, linewidth=0)
    ax.axhline(0.0, color='0.25', lw=1.0, ls='--')
    ax.set_xlabel('Time (ps)')
    ax.set_ylabel(r'$E_{\mathrm{tot}}(t)-E_{\mathrm{tot}}(0)$ (eV)')
    ax.legend(frameon=True, loc='upper left')
    fig.tight_layout()
    fig.savefig(OUT_FIG / 'fig_R1-2_nep_1ns_9rep_energy_drift.png', dpi=600)
    fig.savefig(OUT_FIG / 'fig_R1-2_nep_1ns_9rep_energy_drift.pdf')
    plt.close(fig)

    nvt_mean, nvt_std = mean_std(nvt_curves)
    nve_mean, nve_std = mean_std(nve_curves)
    fig, ax = plt.subplots(figsize=(12.0 / 2.54, 8.5 / 2.54), dpi=600)
    for y in nvt_curves:
        ax.plot(t_ref, y, color=COLOR_NVT, lw=0.7, alpha=0.25)
    for y in nve_curves:
        ax.plot(t_ref, y, color=COLOR_NVE, lw=0.7, alpha=0.25)
    ax.plot(t_ref, nvt_mean, color=COLOR_NVT, label='NVT')
    ax.fill_between(t_ref, nvt_mean - nvt_std, nvt_mean + nvt_std, color=COLOR_NVT, alpha=0.16, linewidth=0)
    ax.plot(t_ref, nve_mean, color=COLOR_NVE, ls='--', label='NVE')
    ax.fill_between(t_ref, nve_mean - nve_std, nve_mean + nve_std, color=COLOR_NVE, alpha=0.16, linewidth=0)
    ax.axvspan(FIT_LO, FIT_HI, color='0.90', zorder=-1)
    ax.set_xlabel('Correlation time (ps)')
    ax.set_ylabel(r'Proton MSD ($\AA^2$)')
    ax.legend(frameon=True, loc='upper left')
    fig.tight_layout()
    fig.savefig(OUT_FIG / 'fig_R1-2_nep_1ns_9rep_nvt_nve_msd.png', dpi=600)
    fig.savefig(OUT_FIG / 'fig_R1-2_nep_1ns_9rep_nvt_nve_msd.pdf')
    plt.close(fig)

    print('summary:', summary)
    print(f'Wrote {csv_path}')
    print(f'Wrote {summary_path}')

if __name__ == '__main__':
    main()
