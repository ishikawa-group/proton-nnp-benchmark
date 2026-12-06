"""Proton MSD and diffusion coefficient."""
import numpy as np


def msd_fft(pos, max_lag):
    """Multiple-time-origin MSD of unwrapped positions (frames, atoms, 3), lags 0..max_lag."""
    n = pos.shape[0]
    x = pos - pos.mean(axis=0)
    # MSD(k) = S1(k) - 2 S2(k), with S2 the position autocorrelation (FFT).
    f = np.fft.rfft(x, n=2 * n, axis=0)
    s2 = np.fft.irfft(f * f.conj(), axis=0)[:n].sum(axis=2) / (n - np.arange(n))[:, None]
    d = (x**2).sum(axis=2)
    q = 2 * d.sum(axis=0)
    s1 = np.empty((n, x.shape[1]))
    for k in range(n):
        q = q - (d[k - 1] if k else 0) - (d[n - k] if k else 0)
        s1[k] = q / (n - k)
    return (s1 - 2 * s2).mean(axis=1)[: max_lag + 1]


def fit_diffusion(t, msd, fit_start_ps, fit_end_ps):
    sel = (t >= fit_start_ps) & (t <= fit_end_ps)
    a, b = np.polyfit(t[sel], msd[sel], 1)
    return a / 6.0 * 1e-4, a, b


def diffusion_exponent(t, msd):
    sel = (t > 0) & (msd > 0)
    return t[sel], np.gradient(np.log(msd[sel]), np.log(t[sel]))
