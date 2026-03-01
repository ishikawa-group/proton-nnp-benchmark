from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np

KB_EV_PER_K = 8.617333262e-5


def load_numeric_table(path: Path) -> np.ndarray:
    data = np.loadtxt(path)
    if data.ndim == 1:
        if data.size < 2:
            raise ValueError(f"insufficient numeric data in {path}")
        x = np.arange(data.size, dtype=float)
        y = data.astype(float)
        return np.column_stack((x, y))
    if data.shape[1] < 2:
        raise ValueError(f"need >=2 columns in {path}")
    return data[:, :2].astype(float)


def find_dat_files(results_root: Path, analysis_name: str, dat_name: str) -> list[Path]:
    pattern = f"**/{analysis_name}/{dat_name}"
    return sorted(results_root.glob(pattern))


def extract_task_group(path: Path) -> str:
    parts = path.parts
    for i, part in enumerate(parts):
        if part == "results" and i + 1 < len(parts):
            return parts[i + 1]
    return path.parent.parent.name


def extract_temperature_k(path: Path) -> int | None:
    for part in path.parts:
        m = re.fullmatch(r"(\d+)K", part)
        if m:
            return int(m.group(1))
    return None


def pick_last_positive(y: Iterable[float]) -> float | None:
    vals = [float(v) for v in y if np.isfinite(v) and v > 0]
    if not vals:
        return None
    return vals[-1]
