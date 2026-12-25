"""Shared synthetic panel generators and perturbation helpers for the spyvol test suite."""

from __future__ import annotations

import numpy as np
import pandas as pd

NEED = [
    "vixy_ret",
    "spy_ret",
    "vixy_vol21",
    "t_30_90",
    "t_9_30",
    "vix_z",
    "vvix_z",
    "gex_neg",
    "amihud_z",
    "rf_d",
]

PERTURB_COLS = [
    "vix",
    "vix3m",
    "vix9d",
    "vvix",
    "gex",
    "dix",
    "vixy_adj",
    "spy_adj",
    "spy_vol",
    "rv",
]


def synthetic_panel(n: int = 800, seed: int = 0) -> pd.DataFrame:
    """Raw daily panel matching ``carry.backtest.load_panel()`` schema."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2012-01-02", periods=n)
    spy = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    vix = np.clip(15 + np.cumsum(rng.normal(0, 0.5, n)) % 25 + rng.normal(0, 2, n), 9, 80)
    vix3m = vix * rng.uniform(0.92, 1.08, n)
    vix9d = vix * rng.uniform(0.9, 1.1, n)
    vvix = 80 + rng.normal(0, 10, n).cumsum() % 40 + 60
    vixy = 100 * np.exp(np.cumsum(rng.normal(-0.0025, 0.03, n)))
    gex = rng.normal(0.5, 1.0, n)
    return pd.DataFrame({
        "date": dates,
        "open": spy * rng.uniform(0.99, 1.01, n),
        "high": spy * rng.uniform(1.0, 1.02, n),
        "low": spy * rng.uniform(0.98, 1.0, n),
        "close": spy,
        "spy_close": spy,
        "spy_adj": spy,
        "spy_vol": rng.uniform(5e7, 1.5e8, n),
        "rv": np.abs(rng.normal(0.15, 0.05, n)) + 0.05,
        "vixy_adj": vixy,
        "vixy_vol": rng.uniform(1e6, 5e6, n),
        "gex": gex,
        "dix": rng.uniform(0.38, 0.46, n),
        "vix": vix,
        "vix3m": vix3m,
        "vix9d": vix9d,
        "vvix": vvix,
        "dgs3mo": np.full(n, 2.0),
    })


def perturb_tail(raw: pd.DataFrame, k: int = 100, seed: int = 99) -> pd.DataFrame:
    """Perturb every raw input strictly in the last ``k`` rows of ``raw``."""
    perturbed = raw.copy()
    n = len(perturbed)
    fut = perturbed.index >= (n - k)
    rng = np.random.default_rng(seed)
    for col in PERTURB_COLS:
        perturbed.loc[fut, col] = perturbed.loc[fut, col] * rng.uniform(0.5, 1.5, int(fut.sum()))
    if "vixy_open_adj" in perturbed.columns:
        perturbed.loc[fut, "vixy_open_adj"] = perturbed.loc[fut, "vixy_open_adj"] * rng.uniform(
            0.5, 1.5, int(fut.sum())
        )
    return perturbed
