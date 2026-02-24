"""
run_torch_sim_msd.py
====================
Run NVT-MD with a chosen MLIP model via TorchSim and compute H-atom MSD.

Usage
-----
python run_torch_sim_msd.py --model mace --temp 700
python run_torch_sim_msd.py --model sevennet --temp 1000 --steps 4000000
python run_torch_sim_msd.py --model fairchem --temp 850 --model-name eSEN-30M-OAM

Supported --model keys: mace, fairchem, sevennet, orb, mattersim, graph-pes, metatomic
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from ase.io import read


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True,
                   choices=["mace", "fairchem", "sevennet", "orb",
                            "mattersim", "graph-pes", "metatomic"],
                   help="MLIP model key")
    p.add_argument("--temp", type=float, required=True,
                   help="Temperature in K")
    p.add_argument("--steps", type=int, default=4_000_000,
                   help="Number of MD steps (default: 4000000 = 2 ns at 0.5 fs)")
    p.add_argument("--timestep", type=float, default=0.5e-3,  # ps
                   help="Timestep in ps (default: 0.5 fs)")
    p.add_argument("--model-name", default=None,
                   help="Optional sub-model name (e.g. eSEN-30M-OAM for fairchem)")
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
    return p.parse_args()


# ---------------------------------------------------------------------------
# Model loaders
# ---------------------------------------------------------------------------

def load_model(model_key: str, model_name: str | None, device: torch.device):
    """Return a TorchSim-compatible model wrapper."""

    if model_key == "mace":
        from mace.calculators.foundations_models import mace_mp
        from torch_sim.models.mace import MaceModel
        name = model_name or "medium"
        raw = mace_mp(model=name, return_raw_model=True)
        return MaceModel(model=raw, device=device)

    elif model_key == "fairchem":
        from fairchem.core import pretrained_mlip
        from torch_sim.models.fairchem import FairChemModel
        name = model_name or "eSEN-30M-OAM"
        predictor = pretrained_mlip.get_predict_unit(name, device=device)
        return FairChemModel(model=predictor, device=device)

    elif model_key == "sevennet":
        from sevenn.sevennet_calculator import SevenNetCalculator
        from torch_sim.models.sevennet import SevenNetModel
        name = model_name or "7net-0"
        calc = SevenNetCalculator(name, device=device)
        return SevenNetModel(model=calc.model, device=device)

    elif model_key == "orb":
        from orb_models.forcefield import pretrained
        from torch_sim.models.orb import OrbModel
        name = model_name or "orb-v2"
        orb = pretrained.orb_v2(device=device)
        return OrbModel(model=orb, device=device)

    elif model_key == "mattersim":
        from mattersim.forcefield import MatterSimCalculator
        from torch_sim.models.mattersim import MatterSimModel
        name = model_name or "MatterSim-v1-1M"
        calc = MatterSimCalculator(load_path=name, device=device)
        return MatterSimModel(model=calc.model, device=device)

    elif model_key == "graph-pes":
        from graph_pes.models import load_model as gpes_load
        from torch_sim.models.graph_pes import GraphPesModel
        name = model_name or "mace-mp"
        raw = gpes_load(name)
        return GraphPesModel(model=raw, device=device)

    elif model_key == "metatomic":
        import metatensor.torch  # noqa: F401
        from torch_sim.models.metatomic import MetatomicModel
        import torch
        name = model_name or "mace-mp-0-medium"
        raw = torch.jit.load(name)
        return MetatomicModel(model=raw, device=device)

    else:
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
    print(f"[INFO] temp    : {args.temp} K")
    print(f"[INFO] steps   : {args.steps}")
    print(f"[INFO] xyz     : {args.model_xyz}")

    # Output directory
    out_dir = args.out_dir or str(
        Path(__file__).parent / f"results/{args.model}/T{int(args.temp)}K"
    )
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    traj_file = str(Path(out_dir) / "trajectory.h5md")
    msd_file  = str(Path(out_dir) / "msd.out")
    log_file  = str(Path(out_dir) / "md.log")
    print(f"[INFO] out_dir : {out_dir}")

    # Load structure
    atoms = read(args.model_xyz)
    species = atoms.get_chemical_symbols()
    print(f"[INFO] atoms   : {len(atoms)}  "
          f"({dict(zip(*np.unique(species, return_counts=True)))})")

    # Load model
    print(f"[INFO] loading model...")
    t0 = time.time()
    model = load_model(args.model, args.model_name, device)
    print(f"[INFO] model loaded in {time.time()-t0:.1f}s")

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
    msd = compute_msd(positions, species, target="H")
    timestep_ps = args.timestep
    times = np.arange(len(msd)) * args.traj_freq * timestep_ps  # ps

    np.savetxt(msd_file,
               np.column_stack([times, msd]),
               header="time_ps  msd_A2",
               fmt="%.6f")
    print(f"[INFO] MSD saved to {msd_file}")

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
