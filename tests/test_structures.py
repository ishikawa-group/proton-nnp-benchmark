import numpy as np
from ase.io import read
from conftest import load_script

from parameters import STRUCTURES

script = load_script("01_structures/01_build_structures.py")


def test_parent_perovskite():
    atoms = script.parent_cell(STRUCTURES)
    assert sorted(atoms.get_chemical_symbols()) == ["Ba", "O", "O", "O", "Zr"]
    assert np.allclose(atoms.cell.lengths(), 4.192)


def test_structures_of_the_article(tmp_path):
    script.build(STRUCTURES, tmp_path)
    # Table S40: shortest distance from H to Y, O, Zr and Ba in the initial cells
    table = [(2.160, 0.980, 2.458, 2.017), (1.956, 0.980, 2.623, 2.245),
             (2.822, 0.980, 1.657, 2.328), (1.389, 0.980, 2.963, 2.695)]
    for i, expected in enumerate(table, 1):
        atoms = read(tmp_path / "aimd_initial" / f"POSCAR_{i:03d}", format="vasp")
        h = np.flatnonzero(atoms.symbols == "H")[0]
        found = [atoms.get_distances(h, np.flatnonzero(atoms.symbols == s), mic=True).min() for s in ("Y", "O", "Zr", "Ba")]
        assert np.allclose(found, expected, atol=6e-4)
    # Table S2: shortest Y-Y and H-H distances in the large cells
    for name, yy, hh in (("md_production", 5.93, 2.11), ("md_alt_arrangement", 5.93, 2.47)):
        atoms = read(tmp_path / name / "model.xyz")
        assert np.isclose(shortest(atoms, "Y"), yy, atol=0.005) and np.isclose(shortest(atoms, "H"), hh, atol=0.005)


def shortest(atoms, symbol):
    d = atoms[atoms.symbols == symbol].get_all_distances(mic=True)
    return d[np.triu_indices(len(d), 1)].min()


def test_new_structures_obey_the_rules():
    small = script.new_structures(STRUCTURES, [2, 2, 2], 4, seed=1)
    large = script.new_structures(STRUCTURES, [4, 4, 4], 2, seed=1)
    assert [a.symbols.formula.count() for a, _ in small] == [{"Ba": 8, "Zr": 7, "Y": 1, "O": 24, "H": 1}] * 4
    assert [a.symbols.formula.count() for a, _ in large] == [{"Ba": 64, "Zr": 56, "Y": 8, "O": 192, "H": 8}] * 2
    assert all(c.charge == 0 for _, c in small + large)
    for atoms, _ in large:
        assert shortest(atoms, "Y") >= 5.0 and shortest(atoms, "H") >= 2.0
        h, o, y = (np.flatnonzero(atoms.symbols == s) for s in "HOY")
        d = atoms.get_all_distances(mic=True)
        assert (d[np.ix_(o[d[np.ix_(h, o)].argmin(1)], y)].min(1) < 2.2).all()
    again = script.new_structures(STRUCTURES, [4, 4, 4], 2, seed=1)
    assert all(np.allclose(a.positions, b.positions) for (a, _), (b, _) in zip(large, again))
