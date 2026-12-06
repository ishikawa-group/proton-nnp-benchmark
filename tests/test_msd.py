import numpy as np
from conftest import load_script

from trajectory_io import minimum_image_unwrap

_m = load_script("05_analysis/02_msd_diffusion.py")
diffusion_exponent, fit_diffusion, msd_fft = _m.diffusion_exponent, _m.fit_diffusion, _m.msd_fft


def brute_force_msd(pos, max_lag):
    return np.array([0.0] + [((pos[k:] - pos[:-k]) ** 2).sum(axis=2).mean() for k in range(1, max_lag + 1)])


def test_fft_matches_brute_force():
    rng = np.random.default_rng(1)
    pos = np.cumsum(rng.normal(size=(400, 5, 3)), axis=0)
    assert np.allclose(msd_fft(pos, 150), brute_force_msd(pos, 150), atol=1e-9)


def test_fit_recovers_diffusion_coefficient():
    t = np.linspace(0, 100, 2001)            # ps
    D_A2_ps = 0.02
    msd = 6 * D_A2_ps * t + 0.5
    D, slope, intercept = fit_diffusion(t, msd, 50, 100)
    assert slope == np.float64(slope) and np.isclose(slope, 6 * D_A2_ps)
    assert np.isclose(D, D_A2_ps * 1e-4)     # A^2/ps -> cm^2/s
    assert np.isclose(intercept, 0.5)


def test_alpha_is_one_for_linear_msd():
    t = np.linspace(0, 100, 1001)
    _, alpha = diffusion_exponent(t, 3.0 * t)
    assert np.allclose(alpha, 1.0)


def test_minimum_image_unwrap():
    L = np.array([10.0, 10.0, 10.0])
    true = np.cumsum(np.full((50, 1, 3), 0.7), axis=0)
    assert np.allclose(minimum_image_unwrap(true % L, L), true - true[0] + true[0] % L)
