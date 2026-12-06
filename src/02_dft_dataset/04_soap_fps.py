"""SOAP + farthest point sampling of the merged AIMD pool.

For every structure s the atomic SOAP vectors p_i are aggregated into
    x_s = [mean_i(p_i), std_i(p_i)]
which is standardized feature-wise and L2-normalized. FPS then repeatedly adds
    j* = argmax_j min_{k in S} d(x_j, x_k)
with the cosine distance d = 1 - x_j . x_k. The first structure is the one
farthest from the pool mean. The SOAP-PCA projection is also written.

Parameters: DATASET["sampling"] in parameters.py.
Input:  runs/02_dft_dataset/aimd_merged.extxyz
Output: runs/02_dft_dataset/{selected.extxyz, selected_indices.txt, soap_pca.png}
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase.io import read, write

from constants import ELEMENTS
from parameters import DATASET, FILES


def structure_features(structures, r_cut, n_max, l_max, n_jobs):
    from dscribe.descriptors import SOAP

    soap = SOAP(species=ELEMENTS, r_cut=r_cut, n_max=n_max, l_max=l_max, periodic=True)
    atomic = soap.create(structures, n_jobs=n_jobs)
    X = np.array([np.hstack([p.mean(axis=0), p.std(axis=0)]) for p in atomic])
    sd = X.std(axis=0)
    sd[sd < 1e-12] = 1.0
    X = (X - X.mean(axis=0)) / sd
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def farthest_point_sampling(X, n_select):
    first = int(np.argmin(X @ X.mean(axis=0)))
    selected = [first]
    dmin = 1.0 - X @ X[first]
    dmin[first] = -np.inf
    while len(selected) < n_select:
        j = int(np.argmax(dmin))
        selected.append(j)
        dmin = np.minimum(dmin, 1.0 - X @ X[j])
        dmin[selected] = -np.inf
    return selected


def plot_pca(X, selected, path):
    Xc = X - X.mean(axis=0)
    _, s, vt = np.linalg.svd(Xc, full_matrices=False)
    Z = Xc @ vt[:2].T
    var = s**2 / np.sum(s**2)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(Z[:, 0], Z[:, 1], s=6, c="#B8B8B8", alpha=0.45, lw=0,
               label=f"AIMD candidates (n = {len(X):,})")
    ax.scatter(Z[selected, 0], Z[selected, 1], s=16, c="#D55E00", alpha=0.85, lw=0,
               label=f"FPS selected (n = {len(selected)})")
    ax.set_xlabel(f"PC1 ({var[0] * 100:.1f}%)")
    ax.set_ylabel(f"PC2 ({var[1] * 100:.1f}%)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=300)


def main(argv=None):
    cfg = DATASET["sampling"]
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cand", default=str(FILES["aimd_merged"]))
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--out", default=str(FILES["selected"]))
    ap.add_argument("--pca-plot", default="runs/02_dft_dataset/soap_pca.png")
    args = ap.parse_args(argv)

    pool = read(args.cand, index=":")
    X = structure_features(pool, cfg["soap"]["r_cut"], cfg["soap"]["n_max"], cfg["soap"]["l_max"], args.n_jobs)
    selected = farthest_point_sampling(X, cfg["n_select"])
    write(args.out, [pool[i] for i in selected])
    np.savetxt(args.out.rsplit(".", 1)[0] + "_indices.txt", selected, fmt="%d")
    plot_pca(X, selected, args.pca_plot)
    print(f"selected {len(selected)} of {len(pool)} structures -> {args.out}")


if __name__ == "__main__":
    main()
