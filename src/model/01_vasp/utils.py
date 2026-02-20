import logging
import os

import h5py
import numpy as np


def setup_logging(formula, save_path):
    formula_path = os.path.join(save_path, formula)
    os.makedirs(formula_path, exist_ok=True)
    logger = logging.getLogger(f"fps.{formula}.{save_path}")
    logger.setLevel(logging.INFO)
    logger.handlers = []
    fh = logging.FileHandler(os.path.join(formula_path, "log.txt"))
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
