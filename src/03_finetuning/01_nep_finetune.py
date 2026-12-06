"""Prepare a NEP89 fine-tuning run for GPUMD's `nep` executable.

Writes train.xyz (training pool with energy, forces and virial), nep.in and
nep.restart into the run directory. The final nep.txt after the full
schedule is used for evaluation and MD. Each training seed is a separate run
directory with identical inputs.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse
import shutil

from ase.io import read, write

from parameters import FILES, FINETUNE


def nep_in(cfg) -> str:
    f = cfg["fixed_by_nep89"]
    j = lambda v: " ".join(map(str, v)) if isinstance(v, list) else str(v)  # noqa: E731
    lines = [f"fine_tune  {Path(cfg['foundation']).name} nep.restart",
             f"type       {len(cfg['type'])} {' '.join(cfg['type'])}"]
    lines += [f"{k:10s} {j(v)}" for k, v in f.items()]
    for k in ("lambda_1", "lambda_e", "lambda_f", "lambda_v", "batch", "population", "generation"):
        lines.append(f"{k:10s} {cfg[k]}")
    lines.append("save_potential 5000 0 1")
    return "\n".join(lines) + "\n"


def prepare(train_pool: Path, run_dir: Path, foundation: Path, restart: Path):
    cfg = FINETUNE["nep"]
    run_dir.mkdir(parents=True, exist_ok=True)
    frames = read(train_pool, ":")
    for a in frames:
        a.info["energy"] = a.get_potential_energy()
    write(run_dir / "train.xyz", frames, format="extxyz")
    (run_dir / "nep.in").write_text(nep_in(cfg))
    shutil.copy(foundation, run_dir / Path(cfg["foundation"]).name)
    shutil.copy(restart, run_dir / "nep.restart")
    return len(frames)


def main(argv=None):
    cfg = FINETUNE["nep"]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-pool", default=str(FILES["train_pool"]))
    ap.add_argument("--foundation", default=cfg["foundation"])
    ap.add_argument("--restart", default=cfg["restart"])
    ap.add_argument("--seed", type=int, default=cfg["seeds"][0], help="training seed (run directory seed<N>)")
    args = ap.parse_args(argv)
    run_dir = Path(f"runs/03_finetuning/nep/seed{args.seed}")
    n = prepare(Path(args.train_pool), run_dir, Path(args.foundation), Path(args.restart))
    print(f"{run_dir}: train.xyz ({n} structures), nep.in; now run `nep` there")


if __name__ == "__main__":
    main()
