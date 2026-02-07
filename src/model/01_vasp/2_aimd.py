#!/usr/bin/env python3
"""Setup VASP AIMD tasks from relaxed structures."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from ase.io import read, write

REPO_ROOT = Path(__file__).resolve().parents[3]

# Defaults
DEFAULT_TEMPERATURES = [500, 600, 700, 800, 900, 1000, 1100, 1200]
DEFAULT_POTIM = 0.5
DEFAULT_DURATION_PS = 10.0
DEFAULT_SAVE_INTERVAL_FS = 5.0

# INCAR template (TEBEG/TEEND, NSW, POTIM, NBLOCK will be replaced)
INCAR_TEMPLATE = """# Y-doped BaZrO3 proton diffusion AIMD
PREC = Normal
ENCUT = 400
EDIFF = 1E-4
NELM = 40
ALGO = VeryFast
LREAL = Auto

GGA = PE

IBRION = 0
NSW = NSW_VALUE
POTIM = POTIM_VALUE
TEBEG = TEMP_VALUE
TEEND = TEMP_VALUE
MDALGO = 2
SMASS = 0.5

AMIX = 0.4
BMIX = 1.0
MAXMIX = 20

LCHARG = .FALSE.
LWAVE = .FALSE.
LVTOT = .FALSE.
NWRITE = 1
NBLOCK = NBLOCK_VALUE
KBLOCK = 100

ISYM = 0
ISIF = 2
IWAVPR = 11

NCORE = 4
"""

# KPOINTS content
KPOINTS_CONTENT = """Gamma
0
Gamma
1 1 1
0 0 0
"""


def load_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    if path.suffix.lower() in {".json"}:
        return json.loads(path.read_text())
    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "PyYAML is required for YAML configs. Install with: pip install pyyaml"
        ) from exc
    return yaml.safe_load(path.read_text())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Setup VASP AIMD tasks from relaxed structures",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    default_cfg = REPO_ROOT / "configs/metadata.yaml"
    parser.add_argument("--config", default=str(default_cfg), help="Config file (YAML/JSON)")
    parser.add_argument("--relax-dir", default="1_relax_tasks", help="Relaxation task directory")
    parser.add_argument("--output-dir", default="2_aimd_tasks", help="AIMD task directory")
    parser.add_argument("--temps", nargs="+", type=int, default=None, help="Temperature list")
    parser.add_argument("--timestep-fs", type=float, default=DEFAULT_POTIM, help="POTIM (fs)")
    parser.add_argument("--duration-ps", type=float, default=DEFAULT_DURATION_PS, help="MD duration (ps)")
    parser.add_argument(
        "--save-interval-fs",
        type=float,
        default=DEFAULT_SAVE_INTERVAL_FS,
        help="Trajectory save interval (fs)",
    )
    return parser.parse_args()


def compute_nsw(duration_ps: float, potim_fs: float) -> int:
    steps = int(round((duration_ps * 1000.0) / potim_fs))
    return max(1, steps)


def compute_nblock(save_interval_fs: float, potim_fs: float) -> int:
    steps = int(round(save_interval_fs / potim_fs))
    return max(1, steps)


def setup_aimd_task(contcar: Path, task_dir: Path, temperature: int, nsw: int, potim_fs: float, nblock: int):
    """Setup single AIMD task from relaxed CONTCAR."""
    task_dir.mkdir(parents=True, exist_ok=True)

    # Copy CONTCAR as POSCAR
    atoms = read(contcar, format="vasp")
    write(task_dir / "POSCAR", atoms, format="vasp", vasp5=True, direct=False)

    incar_content = (
        INCAR_TEMPLATE.replace("TEMP_VALUE", str(temperature))
        .replace("NSW_VALUE", str(nsw))
        .replace("POTIM_VALUE", f"{potim_fs:.3f}")
        .replace("NBLOCK_VALUE", str(nblock))
    )
    with open(task_dir / "INCAR", "w") as f:
        f.write(incar_content)

    with open(task_dir / "KPOINTS", "w") as f:
        f.write(KPOINTS_CONTENT)

    print(f"✓ {task_dir.name}")


def main() -> None:
    args = parse_args()
    cfg = load_config(Path(args.config))

    aimd_cfg = cfg.get("aimd", {})
    temperatures: List[int] = args.temps or aimd_cfg.get("temperatures_K", DEFAULT_TEMPERATURES)
    potim_fs = args.timestep_fs or aimd_cfg.get("timestep_fs", DEFAULT_POTIM)
    duration_ps = args.duration_ps or aimd_cfg.get("duration_ps", DEFAULT_DURATION_PS)
    save_interval_fs = args.save_interval_fs or aimd_cfg.get("save_interval_fs", DEFAULT_SAVE_INTERVAL_FS)

    nsw = compute_nsw(duration_ps, potim_fs)
    nblock = compute_nblock(save_interval_fs, potim_fs)

    relax_dir = Path(args.relax_dir)
    output_dir = Path(args.output_dir)

    contcar_files = sorted(relax_dir.glob("task_*/CONTCAR"))
    if not contcar_files:
        print("Error: No CONTCAR files found in relax/tasks/")
        print("Run relaxation calculations first")
        return

    print(f"Found {len(contcar_files)} relaxed structures")
    print(f"Temperatures: {temperatures}")
    print(f"NSW: {nsw}, POTIM: {potim_fs} fs, NBLOCK: {nblock}")
    print(f"Total tasks: {len(contcar_files) * len(temperatures)}")
    print("=" * 60)

    task_count = 0
    for contcar in contcar_files:
        struct_id = contcar.parent.name.replace("task_", "")
        for temp in temperatures:
            task_count += 1
            task_name = f"task_{struct_id}_{temp}K"
            task_dir = output_dir / task_name
            setup_aimd_task(contcar, task_dir, temp, nsw, potim_fs, nblock)

    print("=" * 60)
    print(f"Created {task_count} AIMD tasks in {output_dir}")


if __name__ == "__main__":
    main()
