"""Manuscript values in parameters.py."""
import pytest

from parameters import ANALYSIS, CHECKPOINTS, DATASET, FINETUNE, MD, MD_MODELS, NEB, STRUCTURES


def test_section_2_1():
    assert STRUCTURES["parent"]["a"] == 4.192
    assert STRUCTURES["doping_fraction"] == 0.125


def test_section_2_2():
    assert DATASET["common"]["ENCUT"] == 520 and DATASET["relax"]["EDIFFG"] == -0.02
    assert DATASET["aimd"]["temperatures"] == [550, 700, 850, 1000, 1150]
    assert DATASET["sampling"]["n_select"] == 500 and DATASET["split"]["n_holdout"] == 50


def test_table_s5():
    nep, mace, sev = FINETUNE["nep"], FINETUNE["mace"], FINETUNE["sevennet"]
    assert (nep["lambda_e"], nep["lambda_f"], nep["lambda_v"], nep["generation"]) == (1, 5, 0.05, 60000)
    assert (mace["lr"], mace["batch_size"], mace["max_num_epochs"]) == (0.001, 64, 350)
    assert (sev["lr"], sev["batch_size"], sev["epochs"], sev["force_weight"]) == (0.005, 8, 100, 0.1)


def test_section_2_4():
    assert MD["temperatures"] == [700, 850, 1000, 1150]
    assert MD["timestep_fs"] == 0.5 and MD["length_ns"] == 1 and MD["n_runs"] == 3
    assert MD["thermostat"]["coupling_ps"] == 0.05


def test_analysis_and_neb():
    assert ANALYSIS["experiment"] == {"Ea_eV": 0.43, "D0_cm2_s": pytest.approx(24.7e-4)}
    assert ANALYSIS["msd"]["max_lag_ps"] == 100 and ANALYSIS["msd"]["frame_ps"] == 0.05
    assert len(NEB["paths"]) == 5 and NEB["pbe"]["n_images"] == 5


def test_every_case_has_model_files():
    cases = [f"{m}_pt" for m in ("nep", "mace", "sevennet")]
    cases += [f"{m}_ft{t}" for m in ("nep", "mace", "sevennet") for t in ("", "_s2", "_s3")]
    assert set(cases) == set(MD_MODELS) == set(CHECKPOINTS)
