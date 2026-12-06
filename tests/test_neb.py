import numpy as np
from conftest import load_script

_h = load_script("06_neb/04_energy_heights.py")
deviations, forward_reverse = _h.deviations, _h.forward_reverse


def test_forward_reverse():
    assert np.allclose(forward_reverse([0.0, 0.3, 0.5, 0.2, 0.1]), (0.5, 0.4))


def test_deviations_from_pbe():
    rows = [{"path": "a", "direction": "F", "PBE": 0.40, "nep_ft": 0.42},
            {"path": "a", "direction": "R", "PBE": 0.30, "nep_ft": 0.25}]
    (d,) = deviations(rows)
    assert d["method"] == "nep_ft"
    assert np.isclose(d["mean_abs_dev"], 0.035) and np.isclose(d["max_abs_dev"], 0.05)
