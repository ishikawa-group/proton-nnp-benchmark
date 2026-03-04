"""
run_torch_sim_msd.py
====================
Run NVT-MD with a chosen MLIP model via TorchSim and compute H-atom MSD.

Usage
-----
python run_torch_sim_msd.py --model mace --temp 700
python run_torch_sim_msd.py --model sevennet --temp 1000 --steps 4000000
python run_torch_sim_msd.py --model mace --temp 700 --checkpoint /path/to/model.model

Supported --model keys: mace, sevennet
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from ase.io import read, write
from ase.optimize import FIRE


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True,
                   choices=["mace", "sevennet"],
                   help="MLIP model key")
    p.add_argument("--temp", type=float, required=True,
                   help="Temperature in K")
    p.add_argument("--steps", type=int, default=4_000_000,
                   help="Number of MD steps (default: 4000000 = 2 ns at 0.5 fs)")
    p.add_argument("--timestep", type=float, default=0.5e-3,  # ps
                   help="Timestep in ps (default: 0.5 fs)")
    p.add_argument("--model-name", default=None,
                   help="Optional sub-model name")
    p.add_argument("--checkpoint", default=None,
                   help="Optional finetuned checkpoint path. For mace, this is preferred over foundation model.")
    p.add_argument("--model-xyz",
                   default=str(Path(__file__).parent.parent.parent /
                               "data/mlmd_structures/model.xyz"),
                   help="Path to input structure")
    p.add_argument("--out-dir", default=None,
                   help="Output directory (default: results/<model>/T<temp>K)")
    p.add_argument("--traj-freq", type=int, default=1000,
                   help="Save trajectory every N steps")
    p.add_argument("--traj-format", default="h5md",
                   choices=["h5md", "extxyz", "both"],
                   help="Trajectory output format (default: h5md)")
    p.add_argument("--preopt-steps", type=int, default=500,
                   help="FIRE optimization steps before MD (default: 200, 0 disables)")
    p.add_argument("--preopt-fmax", type=float, default=0.01,
                   help="FIRE force convergence threshold in eV/Å (default: 0.01)")
    p.add_argument("--torch-compile", action="store_true",
                   help="Try torch.compile on underlying model for speed (best-effort, fallback on failure)")
    p.add_argument("--compile-mode", default="reduce-overhead",
                   choices=["default", "reduce-overhead", "max-autotune"],
                   help="torch.compile mode when --torch-compile is enabled")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Model loaders
# ---------------------------------------------------------------------------

def load_model(model_key: str, model_name: str | None, checkpoint: str | None, device: torch.device):
    """Return a TorchSim-compatible model wrapper."""

    if model_key == "mace":
        from mace.calculators.foundations_models import mace_mp
        from torch_sim.models.mace import MaceModel
        name = model_name or "medium"
        if checkpoint:
            try:
                raw = mace_mp(model=checkpoint, return_raw_model=True)
            except Exception as exc:
                print(f"[WARN] failed to load mace checkpoint: {checkpoint}")
                print(f"[WARN] reason: {exc}")
                print(f"[WARN] falling back to foundation model: {name}")
                raw = mace_mp(model=name, return_raw_model=True)
        else:
            raw = mace_mp(model=name, return_raw_model=True)
        return MaceModel(model=raw, device=device)

    elif model_key == "sevennet":
        from sevenn.calculator import SevenNetCalculator
        from torch_sim.models.sevennet import SevenNetModel
        name = model_name or "7net-0"
        target = checkpoint or name
        try:
            calc = SevenNetCalculator(target, device=device)
        except Exception:
            if checkpoint:
                print(f"[WARN] failed to load sevennet checkpoint: {checkpoint}")
                print(f"[WARN] falling back to pretrained model: {name}")
            calc = SevenNetCalculator(name, device=device)
        return SevenNetModel(model=calc.model, device=device)

    else:
        raise ValueError(f"Unknown model key: {model_key}")


def load_ase_calculator(model_key: str, model_name: str | None, checkpoint: str | None, device: torch.device):
    """Return ASE calculator for pre-MD geometry optimization."""

    if model_key == "mace":
        from mace.calculators.foundations_models import mace_mp
        name = model_name or "medium"
        if checkpoint:
            try:
                return mace_mp(model=checkpoint, device=device.type)
            except Exception as exc:
                print(f"[WARN] failed to load mace checkpoint for pre-opt: {checkpoint}")
                print(f"[WARN] reason: {exc}")
                print(f"[WARN] falling back to foundation model for pre-opt: {name}")
                return mace_mp(model=name, device=device.type)
        return mace_mp(model=name, device=device.type)

    if model_key == "sevennet":
        from sevenn.calculator import SevenNetCalculator
        name = model_name or "7net-0"
        target = checkpoint or name
        try:
            return SevenNetCalculator(target, device=device)
        except Exception:
            if checkpoint:
                print(f"[WARN] failed to load sevennet checkpoint for pre-opt: {checkpoint}")
                print(f"[WARN] falling back to pretrained model: {name}")
            return SevenNetCalculator(name, device=device)

    raise ValueError(f"Unknown model key: {model_key}")


# ---------------------------------------------------------------------------
# MSD computation from saved trajectory positions
# ---------------------------------------------------------------------------

def compute_msd(positions: np.ndarray, species: list[str], target: str = "H"):
    """
    Compute MSD for target species.

    Parameters
    ----------
    positions : (n_frames, n_atoms, 3)
    species   : list of element symbols length n_atoms
    target    : element to track

    Returns
    -------
    msd : (n_frames,) array  [Å²]
    """
    idx = [i for i, s in enumerate(species) if s == target]
    if not idx:
        raise ValueError(f"No atoms of species '{target}' found.")
    pos = positions[:, idx, :]          # (n_frames, n_target, 3)
    disp = pos - pos[0:1]               # displacement from t=0
    msd = np.mean(np.sum(disp**2, axis=-1), axis=-1)  # (n_frames,)
    return msd


def load_positions_from_trajectory(ts, traj_file: str):
    with ts.TorchSimTrajectory(traj_file) as traj:
        try:
            arr = np.asarray(traj.get_array("positions"))
            if arr.ndim >= 3 and arr.shape[-1] == 3:
                return arr, "positions"
        except Exception:
            pass

        try:
            arr = np.asarray(traj.get_array("position"))
            if arr.ndim >= 3 and arr.shape[-1] == 3:
                return arr, "position"
        except Exception:
            pass

        raise ValueError("Trajectory does not contain 'positions' (or fallback 'position') array.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    import torch_sim as ts

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device  : {device}")
    print(f"[INFO] model   : {args.model}" +
          (f" ({args.model_name})" if args.model_name else ""))
    if args.checkpoint:
        print(f"[INFO] ckpt    : {args.checkpoint}")
    print(f"[INFO] temp    : {args.temp} K")
    print(f"[INFO] steps   : {args.steps}")
    print(f"[INFO] xyz     : {args.model_xyz}")

    # Output directory
    out_dir = args.out_dir or str(
        Path(__file__).parent / f"results/{args.model}/T{int(args.temp)}K"
    )
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    keep_h5md = args.traj_format in ("h5md", "both")
    write_extxyz = args.traj_format in ("extxyz", "both")
    traj_file = str(Path(out_dir) / "trajectory.h5md")
    msd_file  = str(Path(out_dir) / "msd.out")
    opt_log_file = str(Path(out_dir) / "opt.log")
    opt_file  = str(Path(out_dir) / "optimized.xyz")
    print(f"[INFO] out_dir : {out_dir}")

    # Load structure
    atoms = read(args.model_xyz)
    species = atoms.get_chemical_symbols()
    print(f"[INFO] atoms   : {len(atoms)}  "
          f"({dict(zip(*np.unique(species, return_counts=True)))})")

    # Load model
    print(f"[INFO] loading model...")
    t0 = time.time()
    model = load_model(args.model, args.model_name, args.checkpoint, device)
    print(f"[INFO] model loaded in {time.time()-t0:.1f}s")
    # Optional speed-up: compile underlying torch module when available.
    # Keep this best-effort to avoid breaking production runs on unsupported stacks.
    if args.torch_compile and hasattr(torch, "compile"):
        try:
            torch.set_float32_matmul_precision("high")
            if hasattr(model, "model"):
                model.model = torch.compile(model.model, mode=args.compile_mode)
                print(f"[INFO] torch.compile enabled (mode={args.compile_mode}) on inner model")
            else:
                print("[WARN] model wrapper has no '.model'; skip torch.compile")
        except Exception as exc:
            print(f"[WARN] torch.compile failed, fallback to eager mode: {exc}")

    # Pre-MD optimization
    if args.preopt_steps > 0:
        print(f"[INFO] pre-opt : FIRE steps={args.preopt_steps}, fmax={args.preopt_fmax} eV/Å")
        t_opt = time.time()
        calc = load_ase_calculator(args.model, args.model_name, args.checkpoint, device)
        atoms.calc = calc
        opt = FIRE(atoms, logfile=opt_log_file)
        opt.run(fmax=args.preopt_fmax, steps=args.preopt_steps)
        write(opt_file, atoms, format="extxyz")
        print(f"[INFO] pre-opt finished in {time.time()-t_opt:.1f}s")
        print(f"[INFO] optimization log saved to {opt_log_file}")
        print(f"[INFO] optimized structure saved to {opt_file}")
    else:
        print("[INFO] pre-opt : skipped (--preopt-steps 0)")

    # Run NVT MD
    print("[INFO] starting MD...")
    t1 = time.time()
    final_state = ts.integrate(
        system=atoms,
        model=model,
        n_steps=args.steps,
        timestep=args.timestep,
        temperature=args.temp,
        integrator=ts.Integrator.nvt_langevin,
        trajectory_reporter=dict(
            filenames=[traj_file],
            state_frequency=args.traj_freq,
        ),
    )
    elapsed = time.time() - t1
    print(f"[INFO] MD finished in {elapsed:.1f}s  "
          f"({args.steps/elapsed:.0f} steps/s)")

    # Extract positions from trajectory and compute MSD
    print("[INFO] computing MSD...")
    positions, pos_key = load_positions_from_trajectory(ts, traj_file)
    print(f"[INFO] trajectory array key used: {pos_key}")

    if write_extxyz:
        extxyz_file = str(Path(out_dir) / "trajectory.extxyz")
        frames = []
        for frame_pos in positions:
            frame = atoms.copy()
            frame.set_positions(frame_pos)
            frames.append(frame)
        write(extxyz_file, frames, format="extxyz")
        print(f"[INFO] trajectory saved to {extxyz_file}")

    msd = compute_msd(positions, species, target="H")
    timestep_ps = args.timestep
    times = np.arange(len(msd)) * args.traj_freq * timestep_ps  # ps

    np.savetxt(msd_file,
               np.column_stack([times, msd]),
               header="time_ps  msd_A2",
               fmt="%.6f")
    print(f"[INFO] MSD saved to {msd_file}")

    if not keep_h5md and Path(traj_file).exists():
        Path(traj_file).unlink()
        print("[INFO] removed h5md trajectory (traj-format=extxyz)")

    # Simple diffusion coefficient estimate (Einstein relation, last 50%)
    half = len(msd) // 2
    if half > 1:
        slope = np.polyfit(times[half:], msd[half:], 1)[0]  # Å²/ps
        D = slope / 6.0 * 1e-4  # cm²/s  (1 Å²/ps = 1e-4 cm²/s)
        print(f"[INFO] D (H, {args.temp}K) ≈ {D:.3e} cm²/s")

        with open(Path(out_dir) / "diffusion.out", "w") as f:
            f.write(f"model       {args.model}\n")
            f.write(f"temperature {args.temp} K\n")
            f.write(f"D_H         {D:.6e} cm2/s\n")
            f.write(f"slope_msd   {slope:.6f} A2/ps\n")
            f.write(f"n_steps     {args.steps}\n")
            f.write(f"elapsed_s   {elapsed:.1f}\n")

    print("[DONE]")


if __name__ == "__main__":
    main()
