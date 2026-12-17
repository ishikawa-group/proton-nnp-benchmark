"""Calculation parameters, in the order of the Computational Methods section.

Every value used by the workflow is defined here once; the scripts in the numbered
folders import the dictionary of their section. Scripts are run from the
repository root; relative paths below refer to it, and all outputs go to runs/.
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Computational model of BZY
# --------------------------------------------------------------------------
STRUCTURES = {
    # cubic perovskite BaZrO3, Pm-3m; 2x2x2 -> 8.384 A, 4x4x4 -> 16.768 A
    "parent": {"spacegroup": 221, "a": 4.192,
               "sites": {"Ba": [0.0, 0.0, 0.0], "Zr": [0.5, 0.5, 0.5], "O": [0.0, 0.5, 0.5]}},
    "element_order": ["Ba", "Zr", "Y", "O", "H"],
    "dopant": "Y",
    "host": "Zr",
    "doping_fraction": 0.125,              # 12.5% Y on the B sub-lattice, one H per Y
    "constraints": {                       # for new Y/H arrangements (A); every H is on an O next to Y
        "min_yy_distance": 5.0,
        "min_hh_distance": 2.0,
    },
    "aimd_cells": {"supercell": [2, 2, 2], "n_configurations": 4},   # 41 atoms
    "md_cells": {"supercell": [4, 4, 4]},                            # 328 atoms
    # Y/H arrangements of the article: site IDs of Y in the AtoMosaic supercell, positions of H (A)
    "article": {
        "aimd_initial_001": {
            "Y": [6],
            "H": [[2.6840020049, 4.0283250054, 7.0547229867]],
        },
        "aimd_initial_002": {
            "Y": [1],
            "H": [[2.3439671474, 1.2208111318, 3.8273676663]],
        },
        "aimd_initial_003": {
            "Y": [31],
            "H": [[5.9130576865, 6.9455384807, 4.8144639813]],
        },
        "aimd_initial_004": {
            "Y": [21],
            "H": [[6.3425389801, 2.6343053028, 3.3748996998]],
        },
        "md_alt_arrangement": {
            "Y": [11, 86, 141, 161, 171, 236, 286, 296],
            "H": [[5.5601428400, 1.9801370389, 3.5460899994],
                  [10.3968991155, 3.0693254903, 4.1136946174],
                  [8.1964089420, 2.0706731736, 5.3264553329],
                  [5.6407360233, 4.5426159919, 6.9349294944],
                  [5.9670650662, 2.1519311243, 7.4597313823],
                  [11.3123159203, 2.3423798967, 8.8389144483],
                  [9.6878772633, 4.7635123822, 10.4005319747],
                  [7.8113139952, 2.7069751001, 10.9890581174]],
        },
        "md_production": {
            "Y": [41, 71, 116, 126, 161, 186, 271, 286],
            "H": [[10.3234583487, 6.7049354123, 5.0649602359],
                  [12.7473650095, 6.8035288724, 5.4723628164],
                  [9.8460233356, 3.7173521048, 5.7107799687],
                  [7.5807030678, 6.0418438748, 5.7834990577],
                  [8.7695881440, 9.6255071137, 6.0024064244],
                  [6.6017879280, 9.3100772038, 6.2222873771],
                  [11.0680020049, 8.2203250054, 7.0547229867],
                  [11.3964216918, 6.3850575234, 8.0506066589]],
        },
    },
}

# --------------------------------------------------------------------------
# DFT dataset (VASP, PBE, PAW, fixed cell)
# --------------------------------------------------------------------------
DATASET = {
    "potcar": {"Ba": "Ba_sv", "Zr": "Zr_sv", "Y": "Y_sv", "O": "O", "H": "H"},
    "common": {                            # relaxation, single points, NEB
        "PREC": "Accurate", "ENCUT": 520, "EDIFF": 1.0e-6, "ISMEAR": 0, "SIGMA": 0.05,
        "ISPIN": 1, "ISYM": 0, "LREAL": ".FALSE.", "LWAVE": ".FALSE.", "LCHARG": ".FALSE.",
    },
    "kpoints": [2, 2, 2],                  # Gamma-centred
    "relax": {"IBRION": 2, "ISIF": 2, "NSW": 200, "EDIFFG": -0.02},
    "aimd": {
        "temperatures": [550, 700, 850, 1000, 1150],
        "timestep_fs": 0.5,
        "length_ps": 10,
        "save_every_fs": 5,                # 4 cells x 5 T x 2000 frames = 40000 candidates
        "kpoints": [1, 1, 1],              # Gamma point
        "incar": {"PREC": "Normal", "ENCUT": 520, "EDIFF": 1.0e-5, "NELM": 40, "ALGO": "Fast", "LREAL": "Auto",
                  "IBRION": 0, "MDALGO": 2, "SMASS": 0.5, "ISYM": 0, "ISIF": 2,
                  "LWAVE": ".FALSE.", "LCHARG": ".FALSE."},
    },
    "single_point": {"IBRION": -1, "NSW": 0},
    # 2 ps AIMD restarts at 1000 K from common states; A = production settings,
    # B = tighter electronic convergence, C = B with half the time step
    "aimd_control": {"temperature": 1000, "length_ps": 2,
                     "conditions": {"A": {"POTIM": 0.5, "EDIFF": 1.0e-5, "NELM": 40},
                                    "B": {"POTIM": 0.5, "EDIFF": 1.0e-7, "NELM": 120},
                                    "C": {"POTIM": 0.25, "EDIFF": 1.0e-7, "NELM": 120}}},
    # Relaxation of the two 328-atom arrangements (Gamma point, same settings)
    "large_cell_relax": {"kpoints": [1, 1, 1]},
    "sampling": {"soap": {"r_cut": 6.0, "n_max": 8, "l_max": 6}, "n_select": 500},
    "split": {"n_holdout": 50, "seed": 0},  # 450 configurations remain for training
}

# --------------------------------------------------------------------------
# Fine-tuning on the common training pool
# --------------------------------------------------------------------------
FINETUNE = {
    "nep": {
        "foundation": "models/nep89_20250409.txt",
        "restart": "models/nep89_20250409.restart",
        "type": ["Ba", "Zr", "Y", "O", "H"],
        "fixed_by_nep89": {"version": 4, "zbl": 2, "cutoff": [6, 5], "n_max": [4, 4],
                           "basis_size": [8, 8], "l_max": [4, 2, 1], "neuron": 80},
        "lambda_1": 0.1, "lambda_e": 1, "lambda_f": 5, "lambda_v": 0.05,
        "batch": 5000, "population": 50, "generation": 60000,
        "seeds": [1, 2, 3],
    },
    "mace": {
        "foundation": "models/mace-mpa-0-medium.model",
        "energy_weight": 1.0, "forces_weight": 1.0,
        "lr": 0.001, "batch_size": 64, "max_num_epochs": 350,
        "valid_fraction": 0.1,             # drawn from the training pool only
        "default_dtype": "float64",
        "seeds": [123, 124, 125],
        # isolated-atom reference energies (E0s): one atom in a cubic box, spin polarized
        "isolated_atoms": {"cell": 25.0, "kpoints": [1, 1, 1],
                           "incar": {"ISPIN": 2, "MAGMOM": 1, "ALGO": "Normal", "LASPH": ".TRUE.",
                                     "IBRION": -1, "NSW": 0, "ISIF": 2}},
    },
    "sevennet": {
        "foundation": "SevenNet-Omni", "modal": "mpa",
        "lr": 0.005, "batch_size": 8, "epochs": 100,
        "force_weight": 0.1, "stress_weight": 1.0e-6,
        "valid_fraction": 0.1,
        "seeds": [1, 2, 3],
    },
}

# Model files. CHECKPOINTS are used through ASE (static errors, NNP NEB);
# MD_MODELS are the GPUMD / LAMMPS files written by src/03_finetuning/06_deploy_models.sh.
# Suffix _s2, _s3: the two additional training seeds.
_FT = "runs/03_finetuning"
CHECKPOINTS = {
    "nep_pt": FINETUNE["nep"]["foundation"],
    "mace_pt": FINETUNE["mace"]["foundation"],
    "sevennet_pt": FINETUNE["sevennet"]["foundation"],
}
MD_MODELS = {
    "nep_pt": FINETUNE["nep"]["foundation"],
    "mace_pt": "models/mace_pt/model-lammps.pt",
    "sevennet_pt": "models/sevennet_pt/deployed_serial.pt",
}
for _k, _tag in enumerate(("", "_s2", "_s3")):
    _nep, _mace, _7n = (FINETUNE[m]["seeds"][_k] for m in ("nep", "mace", "sevennet"))
    CHECKPOINTS[f"nep_ft{_tag}"] = MD_MODELS[f"nep_ft{_tag}"] = f"{_FT}/nep/seed{_nep}/nep.txt"
    CHECKPOINTS[f"mace_ft{_tag}"] = f"{_FT}/mace/seed{_mace}/MACE_FT_seed{_mace}.model"
    CHECKPOINTS[f"sevennet_ft{_tag}"] = f"{_FT}/sevennet/seed{_7n}/checkpoint_fine_tuned.pth"
    MD_MODELS[f"mace_ft{_tag}"] = f"models/mace_ft{_tag}/model-lammps.pt"
    MD_MODELS[f"sevennet_ft{_tag}"] = f"models/sevennet_ft{_tag}/deployed_serial.pt"

# --------------------------------------------------------------------------
# NNP molecular dynamics (fixed 16.768 A cell, 328 atoms)
# --------------------------------------------------------------------------
MD = {
    "temperatures": [700, 850, 1000, 1150],
    "n_runs": 3,                           # trajectories per temperature (initial velocities)
    "timestep_fs": 0.5,
    "length_ns": 1,                        # 2,000,000 steps
    "preoptimization": {"method": "fire", "fmax": 0.01, "max_steps": 1000},
    "thermostat": {"type": "nose-hoover-chain", "coupling_ps": 0.05,
                   "chain_length": {"gpumd": 4, "lammps": 3}},
    "output": {
        "proton_positions_fs": 50,         # MSD
        "thermo_fs": 500,                  # energies (NVE statistics)
        "all_atoms_fs": 500,               # RDFs
        "all_atoms_fs_descriptors": 50,    # fine-tuned runs at 1000 K (local descriptors)
    },
    "gpumd_msd": {"sample_fs": 50, "max_lag_ps": 100},
    "engines": {"nep": "gpumd", "mace": "lammps", "sevennet": "lammps"},
    "controls": {
        "nve": {"models": ["nep_ft", "mace_ft", "sevennet_ft"], "temperature": 1000,
                "lengths_ns": [0.05, 1], "timesteps_fs": [0.5, 0.25]},
        "timestep": {"models": ["nep_ft", "mace_ft", "sevennet_ft"], "timestep_fs": 0.25},
        "alt_arrangement": {"models": ["nep_ft"], "temperature": 1000,
                            "structure": "runs/01_structures/md_alt_arrangement/model.xyz"},
        "engine": {"models": ["nep_ft"], "engine": "lammps", "temperature": 1000,
                   "chain_length": 4},
        "training_seeds": {"models": [f"{m}_ft_s{k}" for m in ("nep", "mace", "sevennet")
                                      for k in (2, 3)]},
    },
    "structure": "runs/01_structures/md_production/model.xyz",
    "n_atoms": 328,
}

# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------
ANALYSIS = {
    "static": {"n_bootstrap": 10000, "seed": 0},     # whole configurations resampled, 95% CI
    "msd": {
        "frame_ps": MD["output"]["proton_positions_fs"] / 1000,
        "max_lag_ps": MD["gpumd_msd"]["max_lag_ps"],
        "sensitivity_max_lag_ps": [300, 500],        # 700 K only
        "fit_start_fraction": 0.5,                   # late-time window [0.5, 1.0] x max lag
    },
    "arrhenius": {"n_bootstrap": 10000, "seed": 0},  # parametric, log-normal
    "experiment": {"Ea_eV": 0.43, "D0_cm2_s": 24.7e-4},   # Kreuer (2003)
    "rdf": {"r_max": 6.0, "bins": 300},
    "local_descriptors": {"y_cutoff": 3.0, "persist_ps": 0.1, "temperature": 1000},
    "nve": {"short_window_ps": 50},                  # initial window of the NVE records
    "aimd_records": {"equilibration_ps": 2,          # restricted window starts at 2 ps
                     "windows_ps": [[2, 6], [6, 10]]},
    "yh_occupancy": {"cutoff": 3.0, "windows_ps": [[0, 5], [5, 10]]},   # 700 K AIMD
}

# --------------------------------------------------------------------------
# Proton-transfer and O-H rotation pathways
# --------------------------------------------------------------------------
NEB = {
    "paths": ["near_Y_transfer", "near_Y_rotation", "far_Y_transfer", "far_Y_rotation_1", "far_Y_rotation_2"],
    "pbe": {"n_images": 5, "fmax": 0.02,
            "incar": {"IBRION": 3, "POTIM": 0, "IOPT": 1, "SPRING": -5, "NSW": 500, "ISIF": 2}},  # VTST
    "nnp": {"n_images": 11,                # intermediate images; exceptions below
            "n_images_by_case": {"nep_ft/near_Y_rotation": 5, "nep_pt/far_Y_transfer": 15},
            "endpoint_fmax": 0.01, "neb_fmax": 0.01, "cineb_fmax": 0.02},
    "r2scan": {"incar": {"METAGGA": "R2SCAN", "LASPH": ".TRUE.", "LMAXTAU": 6}, "n_top_images": 1},
}

# --------------------------------------------------------------------------
# Files shared between stages
# --------------------------------------------------------------------------
RUNS = Path("runs")
FILES = {
    "aimd_initial": RUNS / "01_structures" / "aimd_initial",
    "aimd_merged": RUNS / "02_dft_dataset" / "aimd_merged.extxyz",
    "selected": RUNS / "02_dft_dataset" / "selected.extxyz",
    "dft_labels": RUNS / "02_dft_dataset" / "dft_labels.extxyz",
    "train_pool": RUNS / "02_dft_dataset" / "train_pool.extxyz",
    "holdout": RUNS / "02_dft_dataset" / "holdout.extxyz",
    "e0s": RUNS / "03_finetuning" / "mace" / "e0s.json",
    "static": RUNS / "05_analysis" / "static",
    "msd": RUNS / "05_analysis" / "lag100",
    "arrhenius": RUNS / "05_analysis" / "arrhenius",
    "neb": RUNS / "06_neb",
    "figures": RUNS / "figures",
}
