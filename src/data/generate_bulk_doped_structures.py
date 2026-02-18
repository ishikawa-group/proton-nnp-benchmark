#!/usr/bin/env python3
"""Generate Y-doped BaZrO3 bulk (optional protons) with distance constraints (multi-candidate)."""
from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from ase.atom import Atom
from ase.atoms import Atoms
from ase.build import make_supercell
from ase.io import read, write


def create_supercell(structure: Atoms, supercell_matrix: Union[List[int], np.ndarray]) -> Atoms:
    """Build a supercell from a diagonal list or full 3x3 matrix."""
    if isinstance(supercell_matrix, list):
        if len(supercell_matrix) == 3:
            P = np.diag(supercell_matrix)
        else:
            raise ValueError("Supercell matrix list must be length 3 for diagonal supercell.")
    elif isinstance(supercell_matrix, np.ndarray) and supercell_matrix.shape == (3, 3):
        P = supercell_matrix
    else:
        raise ValueError("Invalid supercell matrix provided.")

    supercell = make_supercell(structure, P)
    supercell.wrap()
    return supercell


def check_dopant_separation(structure: Atoms, dopant: str = "Y", min_yy_distance: float = 5.0) -> bool:
    """Return True if all dopants are at least min_yy_distance apart."""
    dopant_positions = [atom.position for atom in structure if atom.symbol == dopant]
    for i in range(len(dopant_positions)):
        for j in range(i + 1, len(dopant_positions)):
            dist = np.linalg.norm(dopant_positions[i] - dopant_positions[j])
            if dist < min_yy_distance:
                return False
    return True


def generate_dopant_configuration(
    host_indices: List[int],
    n_dopants: int,
    structure: Atoms,
    dopant: str = "Y",
    min_yy_distance: float = 5.0,
    max_attempts: int = 100,
) -> List[int]:
    """Pick dopant sites satisfying distance; fallback to random."""
    for attempt in range(max_attempts):
        candidate_indices = random.sample(host_indices, n_dopants)
        temp_structure = structure.copy()
        for idx in candidate_indices:
            temp_structure[idx].symbol = dopant
        if check_dopant_separation(temp_structure, dopant, min_yy_distance):
            return candidate_indices

    print(f"[warn] Could not satisfy Y-Y >= {min_yy_distance} Å after {max_attempts} attempts; using random choice.")
    return random.sample(host_indices, n_dopants)


def get_candidate_oxygen_sites(structure: Atoms, dopant: str = "Y", screening_radius: float = 4.0) -> List[int]:
    """O sites within screening_radius of any dopant (or all O if none)."""
    dopant_positions = [atom.position for atom in structure if atom.symbol == dopant]
    if len(dopant_positions) == 0:
        return [i for i, atom in enumerate(structure) if atom.symbol == "O"]

    candidate_o_indices = []
    for i, atom in enumerate(structure):
        if atom.symbol == "O":
            for dopant_pos in dopant_positions:
                dist = np.linalg.norm(atom.position - dopant_pos)
                if dist <= screening_radius:
                    candidate_o_indices.append(i)
                    break

    return candidate_o_indices


def check_proton_distances(structure: Atoms, min_hh_distance: float = 2.0) -> bool:
    """Ensure all H-H separations exceed min_hh_distance."""
    h_positions = [atom.position for atom in structure if atom.symbol == "H"]
    if len(h_positions) <= 1:
        return True
    for i in range(len(h_positions)):
        for j in range(i + 1, len(h_positions)):
            dist = np.linalg.norm(h_positions[i] - h_positions[j])
            if dist < min_hh_distance:
                return False
    return True


def check_new_proton_environment(
    structure: Atoms,
    proton_index: int,
    min_hh_distance: float = 2.0,
    min_h_cation_distances: Optional[Dict[str, float]] = None,
) -> bool:
    """Validate local environment around a newly added proton using MIC distances."""
    if min_h_cation_distances is None:
        min_h_cation_distances = {"Zr": 1.20, "Y": 1.20, "Ba": 1.80}

    symbols = structure.get_chemical_symbols()
    distances = structure.get_distances(proton_index, list(range(len(structure))), mic=True)

    for idx, (sym, dist) in enumerate(zip(symbols, distances)):
        if idx == proton_index:
            continue
        if sym == "H" and dist < min_hh_distance:
            return False
        min_dist = min_h_cation_distances.get(sym)
        if min_dist is not None and dist < min_dist:
            return False
    return True


def add_protons_with_constraints(
    structure: Atoms,
    n_protons: int,
    dopant: str = "Y",
    oh_distance: float = 0.98,
    screening_radius: float = 4.0,
    min_hh_distance: float = 2.0,
    min_h_cation_distances: Optional[Dict[str, float]] = None,
    max_attempts: int = 100,
) -> Atoms:
    new_structure = structure.copy()
    candidate_o_indices = get_candidate_oxygen_sites(new_structure, dopant, screening_radius)
    if len(candidate_o_indices) == 0:
        print("[warn] No screened O sites; using all O atoms for proton placement.")
        candidate_o_indices = [i for i, atom in enumerate(new_structure) if atom.symbol == "O"]

    dopant_positions = [atom.position for atom in new_structure if atom.symbol == dopant]
    scores = []
    for o_idx in candidate_o_indices:
        o_pos = new_structure[o_idx].position
        if dopant_positions:
            distances = [np.linalg.norm(o_pos - d_pos) for d_pos in dopant_positions]
            score = sum(1.0 / d for d in distances if d > 0)
            scores.append((o_idx, score))
        else:
            scores.append((o_idx, 1.0))
    scores.sort(key=lambda x: x[1], reverse=True)

    for attempt in range(max_attempts):
        temp_structure = new_structure.copy()
        added_protons = 0
        for o_idx, _ in scores:
            if added_protons >= n_protons:
                break
            o_pos = temp_structure[o_idx].position
            if dopant_positions:
                distances = [(np.linalg.norm(o_pos - d_pos), d_pos) for d_pos in dopant_positions]
                distances.sort(key=lambda x: x[0])
                nearest_distance, nearest_dopant_pos = distances[0]
                vec = nearest_dopant_pos - o_pos
                norm = np.linalg.norm(vec)
                unit_vec = vec / norm if norm > 0 else np.random.randn(3)
                if norm == 0:
                    unit_vec /= np.linalg.norm(unit_vec)
            else:
                unit_vec = np.random.randn(3)
                unit_vec /= np.linalg.norm(unit_vec)

            trial_dirs = [-unit_vec]
            for _ in range(24):
                rand = np.random.randn(3)
                rand /= np.linalg.norm(rand)
                trial_dirs.append(rand)

            placed = False
            for direction in trial_dirs:
                proton_pos = o_pos + direction * oh_distance
                temp_structure.append(Atom("H", position=proton_pos))
                proton_index = len(temp_structure) - 1
                if check_new_proton_environment(
                    temp_structure,
                    proton_index,
                    min_hh_distance=min_hh_distance,
                    min_h_cation_distances=min_h_cation_distances,
                ):
                    added_protons += 1
                    placed = True
                    break
                temp_structure.pop()
            if not placed:
                continue

        if added_protons == n_protons:
            temp_structure.wrap()
            return temp_structure

    if min_hh_distance > 1.5:
        print(f"[warn] Relaxing H-H distance to 1.5 Å from {min_hh_distance} Å and retrying.")
        return add_protons_with_constraints(
            new_structure,
            n_protons,
            dopant,
            oh_distance,
            screening_radius,
            1.5,
            min_h_cation_distances,
            max_attempts // 2,
        )

    raise ValueError(
        f"Could not place {n_protons} protons with min_hh_distance={min_hh_distance} Å. "
        "Consider relaxing constraints or enlarging the cell."
    )


def add_protons_simple(structure: Atoms, n_protons: int, dopant: str = "Y", oh_distance: float = 0.98) -> Atoms:
    new_structure = structure.copy()
    o_indices = [i for i, atom in enumerate(new_structure) if atom.symbol == "O"]
    dopant_positions = [atom.position for atom in new_structure if atom.symbol == dopant]

    if len(dopant_positions) == 0:
        selected = random.sample(o_indices, min(n_protons, len(o_indices)))
    else:
        scores = []
        for o_idx in o_indices:
            o_pos = new_structure[o_idx].position
            distances = [np.linalg.norm(o_pos - d_pos) for d_pos in dopant_positions]
            score = sum(1.0 / d for d in distances if d > 0)
            scores.append((o_idx, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        selected = [idx for idx, _ in scores[:n_protons]]

    for o_idx in selected:
        o_pos = new_structure[o_idx].position
        if dopant_positions:
            distances = [(np.linalg.norm(o_pos - d_pos), d_pos) for d_pos in dopant_positions]
            distances.sort(key=lambda x: x[0])
            nearest_distance, nearest_dopant_pos = distances[0]
            vec = nearest_dopant_pos - o_pos
            norm = np.linalg.norm(vec)
            if norm == 0:
                unit_vec = np.random.randn(3)
                unit_vec /= np.linalg.norm(unit_vec)
            else:
                unit_vec = vec / norm
        else:
            unit_vec = np.random.randn(3)
            unit_vec /= np.linalg.norm(unit_vec)
        proton_pos = o_pos - unit_vec * oh_distance
        new_structure.append(Atom("H", position=proton_pos))

    new_structure.wrap()
    return new_structure


def sort_atoms(structure: Atoms, host: str = "Zr", dopant: str = "Y") -> Atoms:
    def sort_key(atom):
        priority = {"Ba": 0, host: 1, dopant: 2, "O": 3, "H": 4}
        return (priority.get(atom.symbol, 99), atom.position[2], atom.position[1], atom.position[0])

    sorted_indices = sorted(range(len(structure)), key=lambda i: sort_key(structure[i]))
    return structure[sorted_indices]


def validate_structure(structure: Atoms, expected_composition: Optional[Dict[str, int]] = None) -> bool:
    charges = {"Ba": 2, "Zr": 4, "Y": 3, "O": -2, "H": 1}
    total_charge = sum(charges.get(atom.symbol, 0) for atom in structure)
    if total_charge != 0:
        print(f"[warn] Structure is not charge neutral: total charge = {total_charge}")
        return False

    if expected_composition:
        actual_composition = {}
        for atom in structure:
            actual_composition[atom.symbol] = actual_composition.get(atom.symbol, 0) + 1
        if actual_composition != expected_composition:
            print(f"[warn] Composition mismatch: expected {expected_composition}, got {actual_composition}")
            return False

    if not check_dopant_separation(structure, "Y", 5.0):
        print("[warn] Y-Y distance constraint violated")
    if not check_proton_distances(structure, 2.0):
        print("[warn] H-H distance constraint violated")
    for i, atom in enumerate(structure):
        if atom.symbol != "H":
            continue
        if not check_new_proton_environment(structure, i):
            print(f"[warn] Proton local environment constraint violated around atom index {i}")

    print("Structure validation passed")
    return True


def generate_doped_structure(
    input_file: str,
    supercell_matrix: List[int],
    doping_fraction: float,
    dopant: str = "Y",
    host: str = "Zr",
    random_seed: Optional[int] = None,
    add_proton_flag: bool = True,
    n_protons: Optional[int] = None,
    use_distance_constraints: bool = True,
    min_yy_distance: float = 5.0,
    screening_radius: float = 4.0,
    min_hh_distance: float = 2.0,
    min_h_cation_distances: Optional[Dict[str, float]] = None,
) -> Tuple[Atoms, Dict[str, Any]]:
    if random_seed is not None:
        random.seed(random_seed)
        np.random.seed(random_seed)

    structure = read(input_file)
    structure.wrap()
    supercell = create_supercell(structure, supercell_matrix)
    print(f"Created supercell with {len(supercell)} atoms.")

    host_indices = [i for i, atom in enumerate(supercell) if atom.symbol == host]
    n_dopants = max(1, int(round(len(host_indices) * doping_fraction)))
    print(f"Found {len(host_indices)} host ({host}) sites, doping {n_dopants} sites with {dopant}.")

    if use_distance_constraints:
        dopant_indices = generate_dopant_configuration(
            host_indices, n_dopants, supercell, dopant, min_yy_distance=min_yy_distance
        )
    else:
        dopant_indices = random.sample(host_indices, n_dopants)

    for idx in dopant_indices:
        supercell[idx].symbol = dopant

    if add_proton_flag:
        proton_count = n_protons if n_protons is not None else n_dopants
        if proton_count > 0:
            if use_distance_constraints:
                supercell = add_protons_with_constraints(
                    supercell,
                    proton_count,
                    dopant,
                    oh_distance=0.98,
                    screening_radius=screening_radius,
                    min_hh_distance=min_hh_distance,
                    min_h_cation_distances=min_h_cation_distances,
                )
            else:
                supercell = add_protons_simple(supercell, proton_count, dopant, oh_distance=0.98)

    supercell = sort_atoms(supercell, host, dopant)
    supercell.wrap()
    validate_structure(supercell)

    symbols = [atom.symbol for atom in supercell]
    composition = {symbol: symbols.count(symbol) for symbol in set(symbols)}

    metadata = {
        "input_file": input_file,
        "dopant": dopant,
        "host": host,
        "doping_fraction": doping_fraction,
        "composition": composition,
        "n_atoms": len(supercell),
        "add_proton": add_proton_flag,
        "n_protons": proton_count if add_proton_flag else 0,
        "use_distance_constraints": use_distance_constraints,
        "distance_parameters": {
            "y_screening_radius": screening_radius,
            "min_hh_distance": min_hh_distance,
            "min_yy_distance": min_yy_distance,
            "oh_distance": 0.98,
            "min_h_cation_distances": min_h_cation_distances
            if min_h_cation_distances is not None
            else {"Zr": 1.20, "Y": 1.20, "Ba": 1.80},
        },
    }
    return supercell, metadata


def generate_candidates(args: argparse.Namespace) -> List[Dict[str, Any]]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    candidate_list = []

    for i in range(args.n_candidates):
        seed = args.seed + i if args.seed is not None else None
        candidate_structure, metadata = generate_doped_structure(
            input_file=args.input,
            supercell_matrix=args.supercell,
            doping_fraction=args.ratio,
            dopant=args.dopant,
            host=args.host,
            random_seed=seed,
            add_proton_flag=not args.no_proton,
            n_protons=None if (args.n_protons == 0 and not args.no_proton) else args.n_protons,
            use_distance_constraints=True,
            min_yy_distance=args.min_yy_distance,
            screening_radius=args.screening_radius,
            min_hh_distance=args.min_hh_distance,
        )
        output_path = output_dir / f"POSCAR_{i+1:03d}"
        write(output_path, candidate_structure, format="vasp")

        candidate_list.append(metadata)

    return candidate_list


def setup_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate doped perovskite candidate structures with optional proton addition",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", "-i", default="BaZrO3.cif", help="Input structure file (CIF, POSCAR, etc.)")
    parser.add_argument("--supercell", "-s", nargs=3, type=int, default=[3, 3, 3], help="Supercell dimensions")
    parser.add_argument("--dopant", "-d", default="Y", help="Dopant element symbol")
    parser.add_argument("--host", "-t", default="Zr", help="Host element to replace")
    parser.add_argument(
        "--ratio",
        "-r",
        type=float,
        default=0.125,
        help="Doping ratio (0-1). Default 0.125 (1 Y in 2x2x2; ~3 Y in 3x3x3)",
    )
    parser.add_argument("--n_candidates", "-n", type=int, default=4, help="Number of candidate structures to generate")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed (incremented for each candidate)")
    parser.add_argument("--output_dir", "-o", default="training_structures_bulk", help="Output directory")
    parser.add_argument("--no_proton", action="store_true", help="Do not add protons")
    parser.add_argument(
        "--n_protons",
        type=int,
        default=0,
        help="Number of protons to add (if adding protons). Should equal number of Y dopants for charge neutrality",
    )
    parser.add_argument("--min_yy_distance", type=float, default=5.0, help="Minimum Y-Y separation (Å)")
    parser.add_argument("--screening_radius", type=float, default=4.0, help="O screening radius around dopants (Å)")
    parser.add_argument("--min_hh_distance", type=float, default=2.0, help="Minimum H-H separation (Å)")
    return parser


def main() -> None:
    parser = setup_argument_parser()
    args = parser.parse_args()
    generate_candidates(args)


if __name__ == "__main__":
    main()

    """Usage:
    python generate_bulk_doped_structures.py \
  --input BaZrO3.cif \
  --supercell 2 2 2 \
  --dopant Y \
  --host Zr \
  --ratio 0.125 \
  --n_candidates 4 \
  --seed 42 \
  --output_dir aimd_structures \

    """
