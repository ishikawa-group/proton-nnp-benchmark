"""Trajectory readers and structure writers shared by the workflow stages."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from constants import ELEMENTS, GPUMD_GROUP, KB_EV
from parameters import ANALYSIS


def d_exp(T):
    """Experimental proton diffusion coefficient D_0 exp(-E_a / k_B T) in cm^2/s."""
    exp = ANALYSIS["experiment"]
    return exp["D0_cm2_s"] * np.exp(-exp["Ea_eV"] / (KB_EV * np.asarray(T, float)))


def write_gpumd_xyz(atoms, path):
    """GPUMD model.xyz with group ids Ba=0, Zr=1, Y=2, O=3, H=4."""
    cell = " ".join(f"{x:.8f}" for x in atoms.cell.array.flat)
    with open(path, "w") as f:
        f.write(f"{len(atoms)}\n")
        f.write(f'Lattice="{cell}" Properties=species:S:1:pos:R:3:group:I:1 pbc="T T T"\n')
        for s, p in zip(atoms.get_chemical_symbols(), atoms.positions):
            f.write(f"{s:4s} {p[0]:16.8f} {p[1]:16.8f} {p[2]:16.8f} {GPUMD_GROUP[s]:4d}\n")


def write_lammps_data(atoms, path):
    """LAMMPS data file with types Ba=1, Zr=2, Y=3, O=4, H=5."""
    from ase.io import write
    write(path, atoms, format="lammps-data", specorder=ELEMENTS, masses=True)


def minimum_image_unwrap(pos, cell_lengths):
    """Unwrap a (frames, atoms, 3) array of wrapped positions in an orthorhombic cell."""
    L = np.asarray(cell_lengths, float)
    step = np.diff(pos, axis=0)
    step -= L * np.round(step / L)
    return np.concatenate([pos[:1], pos[:1] + np.cumsum(step, axis=0)])


def read_lammps_dump(path, types=None):
    """Return (positions[frames, atoms, 3], box lengths) from a LAMMPS custom dump.

    Columns `id type x y z` or `id type xu yu zu`; atoms are sorted by id."""
    frames, box = [], None
    with open(path) as f:
        while True:
            line = f.readline()
            if not line:
                break
            if line.startswith("ITEM: NUMBER OF ATOMS"):
                n = int(f.readline())
            elif line.startswith("ITEM: BOX BOUNDS"):
                bounds = [f.readline().split()[:2] for _ in range(3)]
                box = np.array([float(hi) - float(lo) for lo, hi in bounds])
            elif line.startswith("ITEM: ATOMS"):
                cols = line.split()[2:]
                data = np.array([f.readline().split() for _ in range(n)], float)
                data = data[np.argsort(data[:, cols.index("id")])]
                if types is not None:
                    data = data[np.isin(data[:, cols.index("type")], types)]
                xyz = [c for c in cols if c in ("x", "y", "z", "xu", "yu", "zu")]
                frames.append(data[:, [cols.index(c) for c in xyz]])
    return np.array(frames), box


def read_proton_positions(run_dir):
    """Unwrapped proton positions (frames, n_H, 3) sampled every 50 fs.

    LAMMPS: h_unwrapped.lammpstrj (xu yu zu). GPUMD: movie.xyz written by
    `dump_position ... group 0 4`, unwrapped here with the minimum-image rule."""
    run_dir = Path(run_dir)
    lmp = run_dir / "h_unwrapped.lammpstrj"
    if lmp.exists():
        pos, _ = read_lammps_dump(lmp)
        return pos
    from ase.io import read
    frames = read(run_dir / "movie.xyz", index=":")
    L = frames[0].cell.lengths() if frames[0].cell.volume > 0 else _gpumd_box(run_dir)
    pos = np.array([a.positions for a in frames])
    return minimum_image_unwrap(pos, L)


def _gpumd_box(run_dir):
    from ase.io import read
    return read(Path(run_dir) / "model.xyz").cell.lengths()


def read_frames(path):
    """All-atom frames as a list of ASE Atoms (XDATCAR, GPUMD dump.xyz or LAMMPS dump)."""
    from ase.io import read
    path = str(path)
    if path.endswith(".lammpstrj"):
        from ase.data import atomic_numbers
        frames = read(path, index=":", format="lammps-dump-text")
        z = np.array([atomic_numbers[s] for s in ELEMENTS])
        for a in frames:  # ASE stores the LAMMPS type (1-5) as the atomic number
            a.set_atomic_numbers(z[a.numbers - 1])
        return frames
    return read(path, index=":")
