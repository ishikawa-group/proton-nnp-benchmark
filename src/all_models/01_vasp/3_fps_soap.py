#!/usr/bin/env python3
"""Fast FPS on structure-level SOAP features."""

import argparse
import logging
import os
import time
from collections import defaultdict

import h5py
import matplotlib.pyplot as plt
import numpy as np
import psutil
from ase.io import read, write
from dscribe.descriptors import SOAP


def setup_logging(formula, save_path):
    os.makedirs(save_path, exist_ok=True)
    logger = logging.getLogger(f"fps.{formula}.{save_path}")
    logger.setLevel(logging.INFO)
    logger.handlers = []
    fh = logging.FileHandler(os.path.join(save_path, f"log_{formula}.txt"))
    fh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(fh)
    return logger


def setup_total_logging(save_path):
    os.makedirs(save_path, exist_ok=True)
    logger = logging.getLogger(f"fps.total.{save_path}")
    logger.setLevel(logging.INFO)
    logger.handlers = []
    fh = logging.FileHandler(os.path.join(save_path, "total.log"))
    fh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(fh)
    return logger


def save_soap_to_hdf5(soap_dict, path):
    with h5py.File(path, "w") as f:
        for key, arr_list in soap_dict.items():
            g = f.create_group(str(key))
            for i, arr in enumerate(arr_list):
                g.create_dataset(str(i), data=np.asarray(arr))


def compute_soap_descriptors(structures, n_jobs, species, r_cut, n_max, l_max):
    if not structures:
        return np.array([], dtype=np.float32)
    soap = SOAP(species=species, r_cut=r_cut, n_max=n_max, l_max=l_max)
    soap_descriptors = soap.create(structures, n_jobs=n_jobs)
    if len(structures) == 1:
        return np.array([soap_descriptors], dtype=np.float32)
    return np.array([i for i in soap_descriptors], dtype=np.float32)


def build_structure_features(structures, n_jobs, species, r_cut, n_max, l_max):
    soap = compute_soap_descriptors(structures, n_jobs, species, r_cut, n_max, l_max)
    if soap.size == 0:
        return np.array([])
    # Structure-level features: mean + std over atomic SOAP vectors.
    feats = [np.hstack([x.mean(axis=0), x.std(axis=0)]) for x in soap]
    X = np.asarray(feats, dtype=np.float64)
    # Standardize each feature dimension.
    X_mean = X.mean(axis=0, keepdims=True)
    X_std = X.std(axis=0, keepdims=True)
    X_std[X_std < 1e-12] = 1.0
    X = (X - X_mean) / X_std
    # L2 normalize for cosine similarity.
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms < 1e-12] = 1.0
    return X / norms


def fps_by_cosine_similarity(ref_X, cand_X, threshold=0.94, max_rounds=None, target_k=None):
    n_cand = cand_X.shape[0]
    selected_mask = np.zeros(n_cand, dtype=bool)
    selected_idx = []

    if ref_X.size > 0:
        max_sim = np.max(cand_X @ ref_X.T, axis=1)
    else:
        # Seed with first candidate.
        selected_idx.append(0)
        selected_mask[0] = True
        sim0 = cand_X @ cand_X[0]
        max_sim = sim0.copy()
        max_sim[0] = 1.0

    rounds = 0
    while True:
        if target_k is not None and len(selected_idx) >= target_k:
            break
        if max_rounds is not None and rounds >= max_rounds:
            break
        # Eligible candidates are those below similarity threshold and not yet selected.
        eligible = np.where((max_sim < threshold) & (~selected_mask))[0]
        if len(eligible) == 0:
            break
        pick = eligible[np.argmin(max_sim[eligible])]
        selected_idx.append(int(pick))
        selected_mask[pick] = True
        max_sim = np.maximum(max_sim, cand_X @ cand_X[pick])
        max_sim[pick] = 1.0
        rounds += 1
    return selected_idx, rounds


def _pca_2d(X):
    Xc = X - X.mean(axis=0, keepdims=True)
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    comp = Vt[:2].T
    Z = Xc @ comp
    var = (S ** 2) / max(1, X.shape[0] - 1)
    var_ratio = var[:2] / var.sum()
    return Z, var_ratio


def plot_soap_pca_2d(cand_X, selected_X, out_path):
    X = np.vstack([cand_X, selected_X])
    Z, var_ratio = _pca_2d(X)
    n_c = len(cand_X)
    Zc = Z[:n_c]
    Zs = Z[n_c:]

    plt.figure(figsize=(7, 6))
    plt.scatter(Zc[:, 0], Zc[:, 1], s=6, c="#c7c7c7", alpha=0.45, label=f"AIMD cand (n={n_c})")
    plt.scatter(Zs[:, 0], Zs[:, 1], s=16, c="#d62728", alpha=0.85, label=f"FPS selected (n={len(Zs)})")
    plt.xlabel(f"PC1 ({var_ratio[0] * 100:.1f}%)")
    plt.ylabel(f"PC2 ({var_ratio[1] * 100:.1f}%)")
    plt.title("FPS Coverage in SOAP-PCA Space")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def allocate_adaptive_quotas(temp_to_indices, cand_X, target_total_k, alpha):
    temps = sorted(temp_to_indices.keys(), key=str)
    caps = {t: len(temp_to_indices[t]) for t in temps}
    if target_total_k <= 0:
        return {t: 0 for t in temps}

    # Diversity proxy: feature variance sum in each temperature group.
    # cand_X is already standardized + L2-normalized.
    raw_scores = {}
    for t in temps:
        idxs = np.array(temp_to_indices[t], dtype=int)
        X = cand_X[idxs]
        if len(X) <= 1:
            score = 1e-12
        else:
            score = float(np.var(X, axis=0).sum())
        raw_scores[t] = max(score, 1e-12)

    weights = {t: raw_scores[t] ** alpha for t in temps}
    wsum = sum(weights.values())
    if wsum <= 0:
        weights = {t: 1.0 for t in temps}
        wsum = float(len(temps))

    ideal = {t: target_total_k * weights[t] / wsum for t in temps}
    base = {t: int(np.floor(min(caps[t], ideal[t]))) for t in temps}
    allocated = sum(base.values())
    remain = max(0, target_total_k - allocated)

    # Largest remainder method with cap constraints.
    rema = sorted(temps, key=lambda t: (ideal[t] - base[t]), reverse=True)
    for t in rema:
        if remain == 0:
            break
        if base[t] < caps[t]:
            base[t] += 1
            remain -= 1

    return base


def main(ref_file, cand_file, n_jobs, r_cut, n_max, l_max, threshold, dynamic_species, max_fps_rounds, per_temp_k, adaptive_temp_quota, target_total_k, quota_alpha, save_soap, save_dir, plot_2d):
    save_path = save_dir
    os.makedirs(save_path, exist_ok=True)

    total_logger = setup_total_logging(save_path)
    total_logger.info("Total Log begin")
    total_logger.info("Fast SOAP-FPS (structure-level)")
    start_time = time.time()

    ref_structures = [] if ref_file == "" else read(ref_file, index=":")
    cand_structures = read(cand_file, index=":")

    ref_dict = defaultdict(list)
    cand_dict = defaultdict(list)
    for structure in ref_structures:
        ref_dict[structure.get_chemical_formula()].append(structure)
    for structure in cand_structures:
        cand_dict[structure.get_chemical_formula()].append(structure)

    formula_num = len(cand_dict.keys())
    total_logger.info(f"There are {formula_num} formulas to process.")

    all_species = set()
    for key in cand_dict:
        all_species.update(cand_dict[key][0].get_chemical_symbols())
    for key in ref_dict:
        if len(ref_dict[key]) > 0:
            all_species.update(ref_dict[key][0].get_chemical_symbols())
    all_species = list(all_species)

    if n_jobs is None:
        n_jobs = psutil.cpu_count(logical=False)

    total_logger.info(f"All Species: {all_species}, Dynamic Species: {dynamic_species}")
    total_logger.info(f"n_jobs: {n_jobs}, max_fps_rounds: {max_fps_rounds}")
    total_logger.info(f"r_cut: {r_cut}, n_max: {n_max}, l_max: {l_max}, threshold: {threshold}")
    total_logger.info("---------")

    for i, formula in enumerate(cand_dict.keys()):
        total_logger.info(f"Processing formula {i+1}/{formula_num}: {formula}")
        logger = setup_logging(formula, save_path)
        formula_start_time = time.time()

        ref_s = ref_dict[formula]
        cand_s = cand_dict[formula]

        if dynamic_species:
            species = list(set(cand_s[0].get_chemical_symbols()))
        else:
            species = all_species

        logger.info("Computing structure-level SOAP features...")
        cand_X = build_structure_features(cand_s, n_jobs, species, r_cut, n_max, l_max)
        ref_X = build_structure_features(ref_s, n_jobs, species, r_cut, n_max, l_max) if len(ref_s) > 0 else np.array([])
        logger.info(f"Feature shape: cand={cand_X.shape}, ref={ref_X.shape}")

        selected_idx = []
        rounds = 0
        if (per_temp_k is not None and per_temp_k > 0) or adaptive_temp_quota:
            temp_to_indices = defaultdict(list)
            for idx, atoms in enumerate(cand_s):
                t = atoms.info.get("temperature")
                if t is None:
                    temp_to_indices["unknown"].append(idx)
                else:
                    temp_to_indices[int(t)].append(idx)

            if adaptive_temp_quota:
                quotas = allocate_adaptive_quotas(
                    temp_to_indices=temp_to_indices,
                    cand_X=cand_X,
                    target_total_k=target_total_k,
                    alpha=quota_alpha,
                )
                logger.info(
                    f"Adaptive per-temperature FPS enabled: target_total_k={target_total_k}, "
                    f"alpha={quota_alpha}, quotas={{{', '.join(f'{k}:{v}' for k, v in sorted(quotas.items(), key=lambda x: str(x[0])))}}}"
                )
            else:
                quotas = {t: min(per_temp_k, len(temp_to_indices[t])) for t in temp_to_indices}
                logger.info(f"Per-temperature FPS enabled: k={per_temp_k}, groups={list(sorted(temp_to_indices.keys(), key=str))}")

            for t in sorted(temp_to_indices.keys(), key=str):
                idxs = np.array(temp_to_indices[t], dtype=int)
                sub_X = cand_X[idxs]
                target_k = quotas[t]
                if target_k <= 0:
                    logger.info(f"T={t}: cand={len(sub_X)}, selected=0")
                    continue
                sub_sel, sub_rounds = fps_by_cosine_similarity(
                    ref_X=np.array([]),
                    cand_X=sub_X,
                    threshold=threshold,
                    max_rounds=None,
                    target_k=target_k,
                )
                selected_idx.extend(idxs[sub_sel].tolist())
                rounds += sub_rounds
                logger.info(f"T={t}: cand={len(sub_X)}, selected={len(sub_sel)}")
        else:
            selected_idx, rounds = fps_by_cosine_similarity(
                ref_X=ref_X,
                cand_X=cand_X,
                threshold=threshold,
                max_rounds=max_fps_rounds,
            )
        selected_structures = list(ref_s) + [cand_s[j] for j in selected_idx]
        logger.info(f"FPS rounds: {rounds}, selected from cand: {len(selected_idx)}")

        write(os.path.join(save_path, f"updated_ref_structures_{formula}.xyz"), selected_structures)
        logger.info(f"Saved selected structures: {len(selected_structures)}")

        if save_soap:
            save_soap_to_hdf5({formula: [cand_X[j] for j in selected_idx]}, os.path.join(save_path, f"updated_ref_soap_descriptors_{formula}.h5"))

        if plot_2d and len(selected_idx) > 0:
            plot_path = os.path.join(save_path, f"soap_pca_2d_{formula}.png")
            plot_soap_pca_2d(cand_X, cand_X[selected_idx], plot_path)
            logger.info(f"Saved plot: {plot_path}")

        formula_end_time = time.time()
        total_logger.info(f"End Ref structures: {len(selected_structures)}")
        total_logger.info(f"Done in {formula_end_time - formula_start_time:.2f} s")
        total_logger.info("---------")

    end_time = time.time()
    total_logger.info("All reactions processed successfully!")
    total_logger.info(f"Total processing time: {end_time - start_time:.2f} seconds")
    total_logger.info("Total Log end")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fast FPS selection using structure-level SOAP features.")
    parser.add_argument("--ref", type=str, default="", help="Reference XYZ file")
    parser.add_argument("--cand", type=str, required=True, help="Candidate XYZ file")
    parser.add_argument("--n_jobs", type=int, default=None, help="CPU jobs for SOAP")
    parser.add_argument("--batch_size", type=int, default=50, help="Unused (kept for CLI compatibility)")
    parser.add_argument("--r_cut", type=float, default=10.0, help="SOAP cutoff radius")
    parser.add_argument("--n_max", type=int, default=6, help="SOAP radial basis functions")
    parser.add_argument("--l_max", type=int, default=4, help="SOAP angular channels")
    parser.add_argument("--threshold", type=float, default=0.9, help="Cosine similarity threshold")
    parser.add_argument("--dynamic_species", action="store_true", help="Use species in current formula only")
    parser.add_argument("--max_fps_rounds", type=int, default=None, help="Maximum FPS rounds")
    parser.add_argument("--per_temp_k", type=int, default=0, help="If >0, run FPS separately for each temperature with this target count per temperature")
    parser.add_argument("--adaptive_temp_quota", action="store_true", help="Allocate per-temperature quotas from SOAP diversity")
    parser.add_argument("--target_total_k", type=int, default=500, help="Total target samples for adaptive per-temperature quota")
    parser.add_argument("--quota_alpha", type=float, default=0.7, help="Exponent alpha for adaptive quota weighting")
    parser.add_argument("--save_soap", action="store_true", help="Save selected SOAP vectors to h5")
    parser.add_argument("--save_dir", type=str, default="fps_results", help="Output directory")
    parser.add_argument("--plot_2d", action="store_true", help="Generate SOAP-PCA 2D plot")
    parser.add_argument("--plot_stride", type=int, default=20, help="Unused (kept for CLI compatibility)")
    args = parser.parse_args()

    main(
        args.ref,
        args.cand,
        args.n_jobs,
        args.r_cut,
        args.n_max,
        args.l_max,
        args.threshold,
        args.dynamic_species,
        args.max_fps_rounds,
        args.per_temp_k,
        args.adaptive_temp_quota,
        args.target_total_k,
        args.quota_alpha,
        args.save_soap,
        args.save_dir,
        args.plot_2d,
    )
