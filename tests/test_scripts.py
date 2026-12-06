"""Every numbered script starts and prints its help from any working directory."""
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
SCRIPTS = sorted(p for p in SRC.glob("0[1-7]_*/*.py") if p.name[0].isdigit() or p.name.startswith("fig"))


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_help(script, tmp_path):
    if script.name == "05_sevennet_finetune.py":
        pytest.importorskip("sevenn")
    r = subprocess.run([sys.executable, str(script), "--help"], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_build_structures_and_prepare_md(tmp_path):
    run = lambda rel, *a: subprocess.run([sys.executable, str(SRC / rel), *a], cwd=tmp_path,  # noqa: E731
                                         capture_output=True, text=True, check=True)
    run("01_structures/01_build_structures.py")
    run("04_md/01_prepare_md.py", "--set", "production")
    run_dirs = list((tmp_path / "runs/04_md/production").glob("*/T*K/run*"))
    assert len(run_dirs) == 72
    assert (tmp_path / "runs/04_md/production/nep_ft/T1000K/run1/run.in").exists()
    assert (tmp_path / "runs/04_md/production/mace_ft/T1000K/run1/in.lammps").exists()
