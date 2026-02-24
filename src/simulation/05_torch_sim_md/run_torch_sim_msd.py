"""
run_torch_sim_msd.py
====================
Run NVT-MD with a chosen MLIP model via TorchSim and compute H-atom MSD.

Usage
-----
python run_torch_sim_msd.py --model mace --temp 700
python run_torch_sim_msd.py --model sevennet --temp 1000 --steps 4000000
python run_torch_sim_msd.py --model fairchem --temp 850 --model-name esen-md-direct-all-omol
python run_torch_sim_msd.py --model orb --temp 850 --model-name orb_v3_conservative_inf_omat
python run_torch_sim_msd.py --model mace --temp 700 --checkpoint /path/to/model.model

Supported --model keys: mace, fairchem, sevennet, orb
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from ase.io import read, write
from ase.optimize import FIRE


FAIRCHEM_MODEL_ALIASES = {
    "eSEN-30M-OAM": "esen-md-direct-all-omol",
    "esen-30m-oam": "esen-md-direct-all-omol",
}

ORB_MODEL_ALIASES = {
    "orb": "orb_v3_conservative_inf_omat",
    "orb_v3": "orb_v3_conservative_inf_omat",
    "orb-v3": "orb_v3_conservative_inf_omat",
}


def resolve_fairchem_model_name(model_name: str | None) -> str:
    name = model_name or "esen-md-direct-all-omol"
    mapped = FAIRCHEM_MODEL_ALIASES.get(name, name)
    if mapped != name:
        print(f"[WARN] remap fairchem model '{name}' -> '{mapped}'")
    return mapped


def resolve_orb_model_name(model_name: str | None) -> str:
    name = model_name or "orb_v3_conservative_inf_omat"
    mapped = ORB_MODEL_ALIASES.get(name, name)
    if mapped != name:
        print(f"[WARN] remap orb model '{name}' -> '{mapped}'")
    return mapped


def load_orb_pretrained(model_name: str | None, device: torch.device):
    from orb_models.forcefield import pretrained

    name = resolve_orb_model_name(model_name)
    if not hasattr(pretrained, name):
        available = sorted(k for k in dir(pretrained) if k.startswith("orb_"))
        raise KeyError(
            f"Invalid ORB model_name '{name}'. Available pretrained ORB models: {available}"
        )
    return getattr(pretrained, name)(device=device, precision="float32-high")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True,
                   choices=["mace", "fairchem", "sevennet", "orb"],
                   help="MLIP model key")
    p.add_argument("--temp", type=float, required=True,
                   help="Temperature in K")
    p.add_argument("--steps", type=int, default=4_000_000,
                   help="Number of MD steps (default: 4000000 = 2 ns at 0.5 fs)")
    p.add_argument("--timestep", type=float, default=0.5e-3,  # ps
                   help="Timestep in ps (default: 0.5 fs)")
    p.add_argument("--model-name", default=None,
                   help="Optional sub-model name (e.g. esen-md-direct-all-omol for fairchem, orb_v3_conservative_inf_omat for orb)")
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
    p.add_argument("--thermo-freq", type=int, default=100,
                   help="Print thermo every N steps")
    p.add_argument("--traj-format", default="extxyz",
                   choices=["h5md", "extxyz", "both"],
                   help="Trajectory output format (default: extxyz)")
    p.add_argument("--preopt-steps", type=int, default=200,
                   help="FIRE optimization steps before MD (default: 200, 0 disables)")
    p.add_argument("--preopt-fmax", type=float, default=0.01,
                   help="FIRE force convergence threshold in eV/Å (default: 0.01)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Model loaders
# ---------------------------------------------------------------------------

def load_model(model_key: str, model_name: str | None, checkpoint: str | None, device: torch.device):
    """Return a TorchSim-compatible model wrapper."""

    if model_key == "mace":
        from mace.calculators.foundations_models import mace_mp
        from torch_sim.models.mace import MaceModel
        if checkpoint:
            raw = mace_mp(model=checkpoint, return_raw_model=True)
        else:
            name = model_name or "medium"
            raw = mace_mp(model=name, return_raw_model=True)
        return MaceModel(model=raw, device=device)

    elif model_key == "fairchem":
        from fairchem.core import pretrained_mlip
        from torch_sim.models.fairchem import FairChemModel
        name = resolve_fairchem_model_name(model_name)
        target = checkpoint or name
        try:
            predictor = pretrained_mlip.get_predict_unit(target, device=device)
        except Exception as exc:
            if checkpoint:
                print(f"[WARN] failed to load fairchem checkpoint: {checkpoint}")
                print(f"[WARN] falling back to pretrained model: {name}")
                predictor = pretrained_mlip.get_predict_unit(name, device=device)
            else:
                ckpts = tuple(pretrained_mlip._MODEL_CKPTS.checkpoints.keys())
                raise KeyError(
                    f"Invalid fairchem model_name '{name}'. Available models: {ckpts}"
                ) from exc
        return FairChemModel(model=predictor, device=device)

    elif model_key == "sevennet":
        from sevenn.sevennet_calculator import SevenNetCalculator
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

    elif model_key == "orb":
        from torch_sim.models.orb import OrbModel

        if checkpoint:
            return OrbModel(model=checkpoint, device=device)
        orb_ff = load_orb_pretrained(model_name, device)
        return OrbModel(model=orb_ff, device=device)

    else:
        raise ValueError(f"Unknown model key: {model_key}")


def load_ase_calculator(model_key: str, model_name: str | None, checkpoint: str | None, device: torch.device):
    """Return ASE calculator for pre-MD geometry optimization."""

    if model_key == "mace":
        from mace.calculators.foundations_models import mace_mp
        if checkpoint:
            return mace_mp(model=checkpoint, device=device.type)
        name = model_name or "medium"
        return mace_mp(model=name, device=device.type)

    if model_key == "fairchem":
        from fairchem.core import pretrained_mlip
        name = resolve_fairchem_model_name(model_name)
        target = checkpoint or name
        try:
            return pretrained_mlip.get_predict_unit(target, device=device)
        except Exception as exc:
            if checkpoint:
                print(f"[WARN] failed to load fairchem checkpoint for pre-opt: {checkpoint}")
                print(f"[WARN] falling back to pretrained model: {name}")
                return pretrained_mlip.get_predict_unit(name, device=device)
            ckpts = tuple(pretrained_mlip._MODEL_CKPTS.checkpoints.keys())
            raise KeyError(
                f"Invalid fairchem model_name '{name}'. Available models: {ckpts}"
            ) from exc

    if model_key == "sevennet":
        from sevenn.sevennet_calculator import SevenNetCalculator
        name = model_name or "7net-0"
        target = checkpoint or name
        try:
            return SevenNetCalculator(target, device=device)
        except Exception:
            if checkpoint:
                print(f"[WARN] failed to load sevennet checkpoint for pre-opt: {checkpoint}")
                print(f"[WARN] falling back to pretrained model: {name}")
            return SevenNetCalculator(name, device=device)

    if model_key == "orb":
        from orb_models.forcefield.calculator import ORBCalculator

        if checkpoint:
            orb_model = torch.load(checkpoint, map_location=device)
        else:
            orb_model = load_orb_pretrained(model_name, device)
        return ORBCalculator(model=orb_model, device=device)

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
    all_positions = []
    with ts.TorchSimTrajectory(traj_file) as traj:
        n_frames = traj.get_array("position").shape[0]
        for i in range(n_frames):
            all_positions.append(traj.get_array("position")[i])

    positions = np.array(all_positions)   # (n_frames, n_atoms, 3)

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
