"""No-lookahead gate for the constant-maturity VIX futures construction.

Perturbs raw settle prices strictly in the future tail of a synthetic multi-contract panel
and asserts every earlier roll weight and index return is unchanged, paired with an
injected-peek positive control.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from spyvol.futures import curve as V


def _synthetic_contracts(
    n_contracts: int = 6, life_days: int = 90, spacing_days: int = 30, seed: int = 0
) -> pd.DataFrame:
    """Staggered contracts (like real VX months) overlapping across trade dates."""
    rng = np.random.default_rng(seed)
    start0 = pd.Timestamp("2020-01-06")
    frames = []
    for i in range(n_contracts):
        expiry = start0 + pd.Timedelta(spacing_days * (i + 1), unit="D")
        trade_dates = pd.bdate_range(expiry - pd.Timedelta(life_days, unit="D"), expiry)
        n = len(trade_dates)
        settle = np.clip(15 + np.cumsum(rng.normal(0, 0.3, n)), 8, 40)
        frames.append(
            pd.DataFrame({
                "trade_date": trade_dates,
                "contract_code": f"C{i}",
                "expiry_date": expiry,
                "settle": settle,
            })
        )
    return pd.concat(frames, ignore_index=True)


def test_build_curve_no_lookahead():
    panel = _synthetic_contracts()
    curve0 = V.build_curve(panel)

    # Cut inside the 2-contract overlap so perturbed rows actually enter build_curve()
    cutoff = curve0["date"].max() - pd.Timedelta(15, unit="D")
    perturbed = panel.copy()
    fut = perturbed["trade_date"] > cutoff
    rng = np.random.default_rng(7)
    perturbed.loc[fut, "settle"] = perturbed.loc[fut, "settle"] * rng.uniform(0.5, 1.5, int(fut.sum()))
    curve1 = V.build_curve(perturbed)

    safe_end = cutoff - pd.Timedelta(5, unit="D")
    c0 = curve0[curve0["date"] <= safe_end].reset_index(drop=True)
    c1 = curve1[curve1["date"] <= safe_end].reset_index(drop=True)
    assert len(c0) > 20 and len(c0) == len(c1)

    np.testing.assert_array_equal(c0["dte1"].to_numpy(), c1["dte1"].to_numpy())
    np.testing.assert_array_equal(c0["dte2"].to_numpy(), c1["dte2"].to_numpy())
    np.testing.assert_allclose(c0["w1"].to_numpy(), c1["w1"].to_numpy(), atol=1e-12)
    np.testing.assert_allclose(
        c0["index_ret"].to_numpy(), c1["index_ret"].to_numpy(), atol=1e-12, equal_nan=True
    )


def test_build_curve_gate_fires_on_injected_peek():
    """Positive control: leaking future settle std into earlier index returns must fire."""
    panel = _synthetic_contracts()
    base_curve = V.build_curve(panel)
    cutoff = base_curve["date"].max() - pd.Timedelta(15, unit="D")
    perturbed = panel.copy()
    fut = perturbed["trade_date"] > cutoff
    rng = np.random.default_rng(7)
    perturbed.loc[fut, "settle"] = perturbed.loc[fut, "settle"] * rng.uniform(0.5, 1.5, int(fut.sum()))

    def _leaky_curve(p: pd.DataFrame) -> pd.DataFrame:
        c = V.build_curve(p)
        c["index_ret"] = c["index_ret"] / np.nanstd(c["index_ret"].to_numpy())
        return c

    safe_end = cutoff - pd.Timedelta(5, unit="D")
    c0 = _leaky_curve(panel)
    c1 = _leaky_curve(perturbed)
    r0 = c0.loc[c0["date"] <= safe_end, "index_ret"].dropna().to_numpy()
    r1 = c1.loc[c1["date"] <= safe_end, "index_ret"].dropna().to_numpy()
    assert not np.allclose(r0, r1, atol=1e-12)


def test_weights_sum_to_one_and_bounded():
    """w1+w2 == 1 always; both in [0, 1] by the clip in build_curve."""
    curve = V.build_curve(_synthetic_contracts())
    np.testing.assert_allclose(curve["w1"] + curve["w2"], 1.0, atol=1e-12)
    assert (curve["w1"] >= 0).all() and (curve["w1"] <= 1).all()


def test_front_is_nearer_expiry_than_second():
    curve = V.build_curve(_synthetic_contracts())
    assert (curve["dte1"] <= curve["dte2"]).all()
