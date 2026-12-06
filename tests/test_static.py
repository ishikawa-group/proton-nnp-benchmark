import numpy as np
from conftest import load_script

_s = load_script("05_analysis/01_static_errors.py")
bootstrap_ci, rmse_e, rmse_f = _s.bootstrap_ci, _s.rmse_e, _s.rmse_f


def test_rmse_definitions():
    assert np.isclose(rmse_e(np.array([0.003, -0.004])), np.sqrt(12.5e-6))
    # two configurations: squared force errors summed over components
    assert np.isclose(rmse_f(np.array([4.0, 5.0]), np.array([3, 6])), 1.0)


def test_bootstrap_ci_contains_estimate():
    rng = np.random.default_rng(0)
    dE = rng.normal(0, 1e-3, 50)
    sq = rng.chisquare(3, 50) * 0.01
    n = np.full(50, 123)
    ci_e, ci_f = bootstrap_ci(dE, sq, n, 2000, np.random.default_rng(1))
    assert ci_e[0] < rmse_e(dE) < ci_e[1]
    assert ci_f[0] < rmse_f(sq, n) < ci_f[1]
