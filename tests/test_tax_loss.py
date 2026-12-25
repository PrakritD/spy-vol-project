"""Gates for the tax-loss trade: nothing earned on random walks, no use of the future."""

from __future__ import annotations

import numpy as np
import pandas as pd

from spyvol.regimes import tax_loss as T


def world(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("1990-01-01", "2010-03-01")
    cols = [*T.FUNDS[:20], "VWITX"]
    steps = 1 + rng.normal(0, 0.006, (len(idx), len(cols)))
    steps[:, -1] = 1.0                                  # no benchmark drift, so any profit is a leak
    return pd.DataFrame(10 * np.cumprod(steps, axis=0), idx, cols)


def test_null_world_earns_nothing_and_trades():
    runs = [T.run(w, w, T.DEV) for w in map(world, range(12))]
    assert min(len(r) for r in runs) >= 10, "vacuous: barely traded"
    assert abs(np.mean([r["gross"].mean() for r in runs])) < 0.002


def test_gate_fires_on_a_peek(monkeypatch):
    w, real = world(1), T.losers
    monkeypatch.setattr(T, "losers", lambda p, day: real(-p.shift(-25), day))   # picks later winners
    assert T.run(w, w, T.DEV)["gross"].mean() > 0.005


def test_selection_ignores_the_future():
    w = world(2)
    day = w.index[3000]
    shocked = w.copy()
    shocked.loc[shocked.index > day] *= 3
    assert T.losers(w, day) == T.losers(shocked, day) != []
