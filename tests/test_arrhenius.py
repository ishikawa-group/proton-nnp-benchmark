import numpy as np
from conftest import load_script

from constants import KB_EV

_a = load_script("05_analysis/03_arrhenius.py")
bootstrap, fit, lognormal_params = _a.bootstrap, _a.fit, _a.lognormal_params


def test_fit_recovers_parameters():
    T = np.array([700, 850, 1000, 1150])
    D = 24.7e-4 * np.exp(-0.43 / (KB_EV * T))
    Ea, D0 = fit(T, D)
    assert np.isclose(Ea, 0.43) and np.isclose(D0, 24.7e-4)


def test_lognormal_moments():
    mu, sig = lognormal_params(np.array([2.0]), np.array([0.5]))
    x = np.exp(np.random.default_rng(0).normal(mu, sig, 400_000))
    assert np.isclose(x.mean(), 2.0, rtol=5e-3) and np.isclose(x.std(), 0.5, rtol=1e-2)


def test_bootstrap_centred_on_fit():
    T = np.array([700, 850, 1000, 1150])
    D = 1e-3 * np.exp(-0.3 / (KB_EV * T))
    Ea, D0 = bootstrap(T, D, 0.05 * D, 5000, np.random.default_rng(0))
    assert Ea.shape == (5000,)
    assert abs(np.median(Ea) - 0.3) < 0.01


def test_table1_seed_column(tmp_path):
    import csv

    main = _a.main

    T = [700, 850, 1000, 1150]
    files = []
    for name, cases in (("prod.csv", {"nep_pt": 0.40, "nep_ft": 0.42}),
                        ("seeds.csv", {"nep_ft_s2": 0.43, "nep_ft_s3": 0.41})):
        f = tmp_path / name
        with open(f, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["case", "T", "D_mean", "D_sd"])
            for c, ea in cases.items():
                for t in T:
                    d = 1e-3 * np.exp(-ea / (KB_EV * t))
                    w.writerow([c, t, d, 0.05 * d])
        files.append(str(f))
    main(files + ["--n-boot", "200", "--out", str(tmp_path / "out")])
    table = (tmp_path / "out" / "table1.txt").read_text()
    assert "0.420 +- 0.010" in table              # mean and sample SD of 0.42, 0.43, 0.41
