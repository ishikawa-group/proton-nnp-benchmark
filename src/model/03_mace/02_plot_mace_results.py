#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from ase.io import read


EV_TO_MEV = 1000.0


def _pick_energy_key(info: dict) -> str | None:
    keys = [k for k in info.keys() if "energy" in k.lower() and not k.startswith("REF_")]
    return sorted(keys)[0] if keys else None


def _pick_forces_key(arrays: dict) -> str | None:
    keys = [k for k in arrays.keys() if "force" in k.lower() and not k.startswith("REF_")]
    return sorted(keys)[0] if keys else None


def _rmse(a, b):
    x = np.asarray(a) - np.asarray(b)
    return float(np.sqrt(np.mean(x * x)))


def _mae(a, b):
    x = np.asarray(a) - np.asarray(b)
    return float(np.mean(np.abs(x)))


def _r2_score(x_true, y_pred):
    x = np.asarray(x_true, dtype=float)
    y = np.asarray(y_pred, dtype=float)
    if x.size == 0 or y.size == 0:
        return float("nan")
    denom = float(np.sum((x - np.mean(x)) ** 2))
    if denom == 0.0:
        return float("nan")
    resid = float(np.sum((x - y) ** 2))
    return 1.0 - resid / denom


def _pick_stress_key(info: dict) -> str | None:
    keys = [
        k for k in info.keys()
        if (("stress" in k.lower()) or ("virial" in k.lower())) and not k.startswith("REF_")
    ]
    return sorted(keys)[0] if keys else None


def _to_1d_float_array(value):
    arr = np.asarray(value)
    if arr.dtype.kind in "iuf":
        return arr.astype(float).reshape(-1)
    if isinstance(value, str):
        txt = value.strip().replace("[", " ").replace("]", " ").replace(",", " ")
        vals = np.fromstring(txt, sep=" ")
        if vals.size > 0:
            return vals.reshape(-1)
    return np.array([], dtype=float)


def collect_parity_data(ref_xyz: Path, pred_xyz: Path):
    ref = read(str(ref_xyz), ":")
    pred = read(str(pred_xyz), ":")
    n = min(len(ref), len(pred))
    ref = ref[:n]
    pred = pred[:n]

    # Energy parity (per atom, eV/atom)
    er, ep = [], []
    for a_ref, a_pred in zip(ref, pred):
        e_ref = a_ref.info.get("REF_energy")
        if e_ref is None:
            continue
        pred_key = _pick_energy_key(a_pred.info)
        if pred_key is None:
            continue
        e_pred = a_pred.info.get(pred_key)
        if e_pred is None:
            continue
        nat = len(a_ref)
        er.append(float(e_ref) / nat)
        ep.append(float(e_pred) / nat)

    # Force parity (all components, eV/A)
    fr, fp = [], []
    for a_ref, a_pred in zip(ref, pred):
        if "REF_forces" not in a_ref.arrays:
            continue
        pred_key = _pick_forces_key(a_pred.arrays)
        if pred_key is None:
            continue
        f_ref = np.asarray(a_ref.arrays["REF_forces"]).reshape(-1)
        f_pred = np.asarray(a_pred.arrays[pred_key]).reshape(-1)
        m = min(len(f_ref), len(f_pred))
        fr.extend(f_ref[:m].tolist())
        fp.extend(f_pred[:m].tolist())

    # Stress parity (all components)
    sr, sp = [], []
    stress_pairs = 0
    ref_stress_missing = 0
    pred_stress_missing = 0
    for a_ref, a_pred in zip(ref, pred):
        s_ref = a_ref.info.get("REF_stress")
        if s_ref is None:
            s_ref = a_ref.info.get("stress")
        if s_ref is None:
            ref_stress_missing += 1
            continue
        pred_key = _pick_stress_key(a_pred.info)
        if pred_key is None:
            pred_stress_missing += 1
            continue
        s_pred = a_pred.info.get(pred_key)
        if s_pred is None:
            pred_stress_missing += 1
            continue
        r = _to_1d_float_array(s_ref)
        p = _to_1d_float_array(s_pred)
        if len(r) == 0 or len(p) == 0:
            pred_stress_missing += 1
            continue
        m = min(len(r), len(p))
        sr.extend(r[:m].tolist())
        sp.extend(p[:m].tolist())
        stress_pairs += 1

    print(
        "[INFO] stress diagnostics: "
        f"pairs_used={stress_pairs}, "
        f"ref_missing={ref_stress_missing}, "
        f"pred_missing={pred_stress_missing}"
    )

    return er, ep, fr, fp, sr, sp


def _scatter_parity(
    ax,
    xr,
    xp,
    xlabel,
    ylabel,
    title_prefix,
    size=8,
    alpha=0.5,
    error_scale=1.0,
    error_unit="",
):
    if not xr or not xp:
        ax.set_axis_off()
        return
    lo = min(min(xr), min(xp))
    hi = max(max(xr), max(xp))
    ax.scatter(xr, xp, s=size, alpha=alpha)
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    r2 = _r2_score(xr, xp)
    mae_val = _mae(xr, xp) * error_scale
    rmse_val = _rmse(xr, xp) * error_scale
    unit_suffix = f" {error_unit}" if error_unit else ""
    ax.set_title(f"{title_prefix}  MAE={mae_val:.4f}{unit_suffix}, RMSE={rmse_val:.4f}{unit_suffix}, R²={r2:.4f}")


def plot_parity(ref_xyz: Path, pred_xyz: Path, out_dir: Path) -> None:
    er, ep, fr, fp, sr, sp = collect_parity_data(ref_xyz, pred_xyz)
    return er, ep, fr, fp, sr, sp


def _find_first_numeric_value(obj, key_hint: str):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if key_hint in str(k).lower() and isinstance(v, (int, float)):
                return float(v)
        for v in obj.values():
            out = _find_first_numeric_value(v, key_hint)
            if out is not None:
                return out
    elif isinstance(obj, list):
        for v in obj:
            out = _find_first_numeric_value(v, key_hint)
            if out is not None:
                return out
    return None


def _load_loss_from_json_lines(path: Path):
    xs, ys = [], []
    with path.open("r", encoding="utf-8") as f:
        for i, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            y = _find_first_numeric_value(obj, "loss")
            if y is None:
                continue
            x = _find_first_numeric_value(obj, "epoch")
            if x is None:
                x = _find_first_numeric_value(obj, "step")
            if x is None:
                x = float(len(xs) + 1)
            xs.append(float(x))
            ys.append(float(y))
    if not xs:
        return None
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


def plot_loss(out_dir: Path) -> None:
    train_txt = next(iter(sorted(out_dir.glob("*_train.txt"))), None)
    if train_txt is None:
        return None
    try:
        data = np.loadtxt(train_txt, comments="#")
    except ValueError:
        return _load_loss_from_json_lines(train_txt)
    if data.ndim == 1:
        data = np.expand_dims(data, axis=0)
    if data.shape[1] < 2:
        return _load_loss_from_json_lines(train_txt)
    x = data[:, 0]
    y = data[:, 1]
    return x, y


def plot_summary_2x2(out_dir: Path, loss_xy, parity_data):
    fig, axs = plt.subplots(2, 2, figsize=(10, 9))
    ax_loss = axs[0, 0]
    ax_e = axs[0, 1]
    ax_f = axs[1, 0]
    ax_s = axs[1, 1]

    if loss_xy is not None:
        x, y = loss_xy
        ax_loss.plot(x, y, lw=1.5)
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Loss")
        ax_loss.set_title("Training loss")
    else:
        ax_loss.set_axis_off()

    er, ep, fr, fp, sr, sp = parity_data
    _scatter_parity(
        ax_e,
        er,
        ep,
        "DFT Energy (eV/atom)",
        "MACE Energy (eV/atom)",
        "Energy",
        size=8,
        alpha=0.55,
        error_scale=EV_TO_MEV,
        error_unit="meV",
    )
    _scatter_parity(
        ax_f,
        fr,
        fp,
        "DFT Force (eV/A)",
        "MACE Force (eV/A)",
        "Force",
        size=3,
        alpha=0.3,
        error_scale=EV_TO_MEV,
        error_unit="meV",
    )
    _scatter_parity(ax_s, sr, sp, "DFT Stress", "MACE Stress", "Stress", size=6, alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_dir / "summary_2x2.png", dpi=220)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required=True)
    p.add_argument("--pred", required=True)
    p.add_argument("--out_dir", required=True)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    loss_xy = plot_loss(out_dir)
    parity_data = plot_parity(Path(args.ref), Path(args.pred), out_dir)
    plot_summary_2x2(out_dir, loss_xy, parity_data)


if __name__ == "__main__":
    main()
