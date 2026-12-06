import numpy as np
from conftest import load_script

farthest_point_sampling = load_script("02_dft_dataset/04_soap_fps.py").farthest_point_sampling


def test_fps_picks_distinct_clusters_first():
    rng = np.random.default_rng(0)
    centres = np.eye(4)
    X = np.repeat(centres, 25, axis=0) + 0.01 * rng.normal(size=(100, 4))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    sel = farthest_point_sampling(X, 4)
    assert len(set(sel)) == 4
    assert sorted(i // 25 for i in sel) == [0, 1, 2, 3]
