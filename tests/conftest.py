"""Load the numbered workflow scripts as modules for testing."""
import importlib.util
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC / "00_common"))


def load_script(relative):
    """Import e.g. "05_analysis/02_msd_diffusion.py" (names starting with digits)."""
    path = SRC / relative
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))        # sibling helpers such as md_jobs.py
    name = "_".join(Path(relative).with_suffix("").parts)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def in_tmp(tmp_path, monkeypatch):
    """Run in an empty directory so that runs/ outputs stay in tmp."""
    monkeypatch.chdir(tmp_path)
    return tmp_path
