"""Fine-tune MACE-MPA-0 (medium) with `mace_run_train`.

The DFT labels are stored under REF_energy / REF_forces. Validation uses a
fraction of the training pool only; the held-out set is not used. All
checkpoints are kept and the final-epoch model is used afterwards.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse
import subprocess

from ase.io import read, write

from parameters import FILES, FINETUNE


def write_ref_labels(train_pool: Path, out: Path):
    frames = read(train_pool, ":")
    for a in frames:
        a.info["REF_energy"] = a.get_potential_energy()
        a.arrays["REF_forces"] = a.get_forces()
        a.calc = None
    write(out, frames)


def command(cfg, train_file: Path, e0s: Path, foundation: str, seed: int, out: Path):
    return [
        "mace_run_train", f"--name=MACE_FT_seed{seed}", f"--foundation_model={foundation}",
        "--multiheads_finetuning=False", f"--train_file={train_file}",
        f"--valid_fraction={cfg['valid_fraction']}", f"--E0s={e0s}",
        "--energy_key=REF_energy", "--forces_key=REF_forces", "--model=MACE",
        f"--energy_weight={cfg['energy_weight']}", f"--forces_weight={cfg['forces_weight']}",
        f"--lr={cfg['lr']}", "--scaling=rms_forces_scaling", f"--batch_size={cfg['batch_size']}",
        f"--max_num_epochs={cfg['max_num_epochs']}", "--ema", "--ema_decay=0.99", "--amsgrad",
        f"--default_dtype={cfg['default_dtype']}", "--device=cuda", f"--seed={seed}",
        "--keep_checkpoints", f"--results_dir={out}", f"--log_dir={out}", f"--model_dir={out}",
        f"--checkpoints_dir={out / 'checkpoints'}",
    ]


def main(argv=None):
    cfg = FINETUNE["mace"]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-pool", default=str(FILES["train_pool"]))
    ap.add_argument("--e0s", default=str(FILES["e0s"]))
    ap.add_argument("--foundation", default=cfg["foundation"])
    ap.add_argument("--seed", type=int, default=cfg["seeds"][0])
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true", help="print the command only")
    args = ap.parse_args(argv)
    out = Path(args.out or f"runs/03_finetuning/mace/seed{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    train_file = out / "train_ref.extxyz"
    cmd = command(cfg, train_file, Path(args.e0s), args.foundation, args.seed, out)
    if args.dry_run:
        print(" ".join(cmd))
        return
    write_ref_labels(Path(args.train_pool), train_file)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
