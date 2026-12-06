import numpy as np
from ase import Atoms
from conftest import load_script

nve = load_script("05_analysis/06_nve_energy.py")
host = load_script("05_analysis/07_host_com_correction.py")
yh = load_script("05_analysis/08_yh_rdf_diagnostics.py")
aimd = load_script("05_analysis/09_aimd_energy_records.py")
control = load_script("02_dft_dataset/08_aimd_control_inputs.py")


def test_nve_metrics_use_sample_sd():
    t = np.arange(5.0)
    E = np.array([0.0, 1.0, 0.0, 1.0, 3.0])
    m = nve.energy_metrics(t, E)
    assert np.isclose(m["sd_eV"], E.std(ddof=1))
    assert m["range_eV"] == 3.0
    assert np.isclose(m["fitted_change_eV"], np.polyfit(t, E, 1)[0] * 4)


def test_peak_width_of_gaussian():
    r = np.linspace(0, 6, 3001)
    g = 7.0 * np.exp(-0.5 * ((r - 2.25) / 0.2) ** 2)
    pos, height, fwhm = yh.peak_metrics(r, g)
    assert np.isclose(pos, 2.25) and np.isclose(height, 7.0)
    assert np.isclose(fwhm, 2 * np.sqrt(2 * np.log(2)) * 0.2, atol=1e-3)


def test_running_coordination_of_ideal_gas():
    r = np.linspace(0, 3, 3001)
    assert np.isclose(yh.running_coordination(r, np.ones_like(r), 0.01, 3.0), 0.01 * 4 / 3 * np.pi * 27, rtol=1e-4)


def test_host_com_removes_common_translation():
    frames = []
    for k in range(5):            # every atom moves by the same vector: proton MSD vanishes after correction
        shift = [0.3 * k, 0.0, 0.1 * k]
        frames.append(Atoms("ZrOH", positions=np.array([[0, 0, 0], [2, 0, 0], [2.9, 0, 0]]) + shift,
                            cell=[10, 10, 10], pbc=True))
    h = host.proton_positions(frames, remove_host_com=True)
    assert np.allclose(h - h[0], 0)
    assert not np.allclose(host.proton_positions(frames, False)[-1], h[-1])


def test_oszicar_and_convergence(tmp_path):
    (tmp_path / "OSZICAR").write_text(
        "DAV: 1 -0.1E+03\n"
        "     1 T=  1000. E= -.33000000E+03 F= -.33500000E+03 E0= -.33500000E+03  EK= 0.50000E+01 SP= 0.0 SK= 0.0\n"
        "     2 T=   990. E= -.33010000E+03 F= -.33400000E+03 E0= -.33400000E+03  EK= 0.40000E+01 SP= 0.0 SK= 0.0\n")
    (tmp_path / "OUTCAR").write_text("aborting loop because EDIFF is reached\naborting loop EDIFF was not reached\n")
    d = aimd.read_oszicar(tmp_path / "OSZICAR")
    assert d.shape == (2, 6) and np.isclose(d[1, 3] + d[1, 5], -330.0)
    assert aimd.unconverged_steps(tmp_path / "OUTCAR", len(d)) == 1


def test_aimd_control_conditions():
    a, c = control.control_incar("A"), control.control_incar("C")
    assert (a["POTIM"], a["EDIFF"], a["NELM"], a["NSW"]) == (0.5, 1e-5, 40, 4000)
    assert (c["POTIM"], c["EDIFF"], c["NELM"], c["NSW"]) == (0.25, 1e-7, 120, 8000)
    assert a["TEBEG"] == c["TEBEG"] == 1000


def test_lammps_log_energy(tmp_path):
    (tmp_path / "lammps.log").write_text("Step Temp TotEng\n0 1000 -10.0\n100 990 -10.5\nWARNING: x\n"
                                         "Loop time of 1.0 on 1 procs\nPerformance: 3.5 ns/day\n")
    assert np.allclose(nve.read_energy(tmp_path), [-10.0, -10.5])


def test_interval_mean_temperature():
    t = np.linspace(0, 2, 5)
    m = aimd.interval_metrics(t, np.zeros(5), -0.2 * t, np.array([990, 1000, 1010, 1000, 1000.0]))
    assert np.isclose(m["mean_T_K"], 1000) and np.isclose(m["extended_slope_eV_ps"], -0.2)


def test_single_point_convergence_check(tmp_path):
    import pytest
    labels = load_script("02_dft_dataset/06_collect_labels.py")
    for name, text in (("sp_001", "aborting loop because EDIFF is reached\n"),
                       ("sp_002", "aborting loop EDIFF was not reached\n")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "OUTCAR").write_text(text)
    assert labels.electronically_converged(tmp_path / "sp_001" / "OUTCAR")
    with pytest.raises(SystemExit, match="1 of 2 single points not converged: sp_002"):
        labels.collect_labels(tmp_path, tmp_path / "labels.extxyz")
    assert not (tmp_path / "labels.extxyz").exists()
