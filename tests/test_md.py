from collections import Counter

from conftest import load_script

from parameters import MD

jobs = load_script("04_md/md_jobs.py").jobs
gpumd = load_script("04_md/gpumd_input.py")
lammps = load_script("04_md/lammps_input.py")


def test_production_has_72_runs():
    prod = [j for j in jobs() if j.set == "production"]
    assert len(prod) == 72                        # 6 models x 4 temperatures x 3 runs
    assert Counter(j.T for j in prod) == {700: 18, 850: 18, 1000: 18, 1150: 18}
    assert len({j.directory for j in jobs()}) == len(jobs())


def test_training_seed_runs():
    runs = [j for j in jobs() if j.set == "training_seeds"]
    assert len(runs) == 72                        # 3 models x 2 extra seeds x 4 temperatures x 3 runs
    assert {j.case for j in runs} == {f"{m}_ft_s{k}" for m in ("nep", "mace", "sevennet") for k in (2, 3)}
    assert all(j.timestep_fs == 0.5 and j.length_ns == 1 for j in runs)


def test_engines_and_chain_lengths():
    for j in jobs():
        if j.set == "production":
            assert j.engine == ("gpumd" if j.model == "nep" else "lammps")
            assert j.chain_length == (4 if j.engine == "gpumd" else 3)


def test_gpumd_run_in():
    cfg = MD
    job = next(j for j in jobs() if j.set == "production" and j.engine == "gpumd" and j.T == 1000)
    text = gpumd.run_in(job, cfg)
    assert "ensemble nvt_nhc 1000 1000 100" in text      # 0.05 ps / 0.5 fs
    assert "compute_msd 100 2000 group 0 4" in text      # 50 fs sampling, 100 ps lag
    assert "run 2000000" in text                         # 1 ns
    assert text.index("minimize fire") < text.index("velocity")


def test_lammps_variables():
    cfg = MD
    job = next(j for j in jobs() if j.set == "production" and j.engine == "lammps")
    v = lammps.variables(job, cfg, "model.pt")
    assert v["dt"] == 0.0005 and v["steps"] == 2_000_000
    assert v["tdamp"] == 0.05 and v["tchain"] == 3
    assert v["every50fs"] == 100


def test_nve_time_step_pairs():
    runs = [j for j in jobs() if j.set == "nve"]
    assert len(runs) == 36                        # 2 lengths x 2 time steps x 3 models x 3 runs
    assert all(j.ensemble == "nve" and j.T == 1000 for j in runs)
    pairs = {}
    for j in runs:                                # same initial velocities for 0.5 and 0.25 fs
        pairs.setdefault((j.length_ns, j.case, j.run), set()).add((j.timestep_fs, j.seed))
    assert all(len({s for _, s in v}) == 1 and len(v) == 2 for v in pairs.values())
    assert str(runs[0].directory).startswith("runs/04_md/nve/0.05ns_dt0.5fs_")
