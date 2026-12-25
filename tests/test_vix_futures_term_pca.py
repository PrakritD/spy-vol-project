"""No-lookahead gate for the walk-forward term-structure PCA sizing signal.

Perturbs raw tenor levels strictly in the future tail of a synthetic panel and asserts
earlier PC2 scores and size multipliers are byte-identical, paired with an injected-peek
positive control.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from spyvol.futures import term_pca as T


def _synthetic_term_panel(n: int = 800, seed: int = 0) -> pd.DataFrame:
    """Daily panel with lagged tenor-level columns and t_30_90 for pc2_walkforward."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2012-01-02", periods=n)
    level = 20 + np.cumsum(rng.normal(0, 0.3, n))
    slope = rng.uniform(-3, 3, n)
    d = {"date": dates, "t_30_90": np.clip(1.0 - slope / 20, 0.7, 1.3)}
    for i, c in enumerate(T.TENOR_COLS):
        d[c + "_l"] = level + slope * (i + 1) / len(T.TENOR_COLS) + rng.normal(0, 0.5, n)
    return pd.DataFrame(d)


def test_pc2_walkforward_no_lookahead():
    n = 800
    panel = _synthetic_term_panel(n=n)
    pc2_0 = T.pc2_walkforward(panel)
    mult_0 = T.size_multiplier(pc2_0)

    perturbed = panel.copy()
    fut = perturbed.index >= (n - 100)
    rng = np.random.default_rng(99)
    for c in T.LAGGED_COLS:
        perturbed.loc[fut, c] = perturbed.loc[fut, c] * rng.uniform(0.5, 1.5, int(fut.sum()))
    pc2_1 = T.pc2_walkforward(perturbed)
    mult_1 = T.size_multiplier(pc2_1)

    c = min(len(pc2_0), len(pc2_1)) - 200
    assert c > 300
    np.testing.assert_array_equal(pc2_0[:c], pc2_1[:c])
    np.testing.assert_array_equal(mult_0[:c], mult_1[:c])


def test_pc2_gate_fires_on_injected_peek():
    """Positive control: full-sample PCA fit leaks future tail into earlier PC2 scores."""
    n = 800
    panel = _synthetic_term_panel(n=n)
    perturbed = panel.copy()
    fut = perturbed.index >= (n - 100)
    rng = np.random.default_rng(99)
    for c in T.LAGGED_COLS:
        perturbed.loc[fut, c] = perturbed.loc[fut, c] * rng.uniform(0.5, 1.5, int(fut.sum()))

    def _leaky_pc2(df: pd.DataFrame) -> np.ndarray:
        X = df[T.LAGGED_COLS].to_numpy()
        Xz = (X - X.mean(0)) / X.std(0)
        return PCA(n_components=3, random_state=0).fit_transform(Xz)[:, 1]

    c = n - 200
    assert not np.allclose(_leaky_pc2(panel)[:c], _leaky_pc2(perturbed)[:c], atol=1e-12)


def test_size_multiplier_bounded():
    panel = _synthetic_term_panel()
    pc2 = T.pc2_walkforward(panel)
    mult = T.size_multiplier(pc2)
    assert (mult >= 0).all() and (mult <= T.CAP).all()
