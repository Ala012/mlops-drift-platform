import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.monitor import drift_report


def make(n=400, shift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({f"f{i}": rng.normal(shift, 1, n) for i in range(10)})


def test_no_drift_on_same_distribution():
    _, share = drift_report(make(seed=1), make(seed=2))
    assert share < 0.2


def test_drift_detected_on_shifted_distribution():
    pvals, share = drift_report(make(seed=1), make(shift=1.0, seed=2))
    assert share == 1.0
    assert all(p < 0.01 for p in pvals.values())
