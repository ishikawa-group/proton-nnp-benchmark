import numpy as np
from conftest import load_script

from parameters import STRUCTURES

parent_cell = load_script("01_structures/01_build_structures.py").parent_cell


def test_parent_perovskite():
    atoms = parent_cell(STRUCTURES)
    assert sorted(atoms.get_chemical_symbols()) == ["Ba", "O", "O", "O", "Zr"]
    assert np.allclose(atoms.cell.lengths(), 4.192)
