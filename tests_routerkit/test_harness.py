import numpy as np
import pytest


def test_zscore_uses_only_fit_rows():
    from routerkit.signals import zscore_by_task
    cols = np.array([[0.0], [2.0], [100.0], [4.0]])
    tasks = np.array(["a", "a", "a", "b"])
    Z = zscore_by_task(cols, tasks, fit_idx=[0, 1, 3])          # row 2 (the outlier) is held out and must not shift the statistics
    assert abs(Z[0, 0] + 1) < 1e-6 and abs(Z[1, 0] - 1) < 1e-6 and Z[2, 0] == 5.0


def test_config_rejects_unknown_key(tmp_path=None):
    import os, tempfile
    from routerkit.config import Config
    p = os.path.join(tempfile.mkdtemp(), "c.toml")
    open(p, "w").write('compact = "a"\nfeatures = "b"\nbogus = 1\n')
    with pytest.raises(ValueError):
        Config.load(p)
