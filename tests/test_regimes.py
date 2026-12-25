"""Gates for the regime loop: no edge in a no-edge world, no use of the future, both fire on a leak."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from spyvol.regimes import screen as R


def world(seed: int, n: int = 1500) -> dict:
    """Every price is a driftless random walk, unrelated to the signals."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2012-06-01", periods=n)

    def walk(vol: float) -> pd.DataFrame:
        half = vol / 2**.5
        steps = 1 + rng.normal(0, half, 2 * n).clip(-0.5, 0.5)
        path = 100 * np.cumprod(steps)
        return pd.DataFrame({"open": path[::2], "close": path[1::2]}, idx)

    vix = pd.Series(18 * np.exp(0.3 * np.sin(np.arange(n) / 40) + rng.normal(0, 0.05, n)), idx)
    level = 20 * np.cumprod(1 + rng.normal(0, 0.03, n))
    rows = []
    for e in pd.date_range(idx[0] + pd.Timedelta(20, "D"), periods=n // 21 + 14, freq="30D"):
        own = np.cumprod(1 + rng.normal(0, 0.01, n))
        live = (idx <= e) & (idx >= e - pd.Timedelta(260, "D"))
        rows.append(pd.DataFrame({"trade_date": idx[live], "contract_code": str(e.date()),
                                  "expiry_date": e, "settle": (level * own)[live]}))
    return {"SPY": walk(0.01), "IEF": walk(0.004), "VIXY": walk(0.04), "vix": vix,
            "vix3m": pd.Series(20.0, idx), "vx": pd.concat(rows, ignore_index=True),
            "assets": pd.DataFrame({"UVXY": 5e8, "SVXY": 3e8}, idx) * rng.uniform(0.8, 1.2, (n, 2)),
            "vx_dollars": pd.Series(rng.uniform(2e9, 4e9, n), idx), "events": idx[10::8]}


def gross_sharpe(b: pd.DataFrame) -> float:
    g = b["gross"].dropna()
    return float(g.mean() / g.std() * 252**.5)


@pytest.mark.parametrize("name", R.CANDIDATES)
def test_no_edge_in_a_null_world(name):
    books = [R.CANDIDATES[name](world(s)) for s in range(8)]
    assert min((b["pos"] != 0).mean() for b in books) > 0.03, "vacuous: barely traded"
    assert abs(np.mean([gross_sharpe(b) for b in books])) < 0.45     # standard error is about 0.15


def _shock_future(d: dict, cut: pd.Timestamp) -> dict:
    out, rng = {}, np.random.default_rng(99)
    for k, v in d.items():
        if k == "events":
            out[k] = v
        elif k == "vx":
            v = v.copy()
            late = v["trade_date"] > cut
            v.loc[late, "settle"] *= rng.uniform(0.5, 2, late.sum())
            out[k] = v
        else:
            v = v.copy()
            late = v.index > cut
            v.loc[late] = v.loc[late] * rng.uniform(0.5, 2, v.loc[late].shape)
            out[k] = v
    return out


@pytest.mark.parametrize("name", R.CANDIDATES)
def test_positions_ignore_the_future(name):
    d = world(1)
    cut = d["SPY"].index[900]
    a, b = R.CANDIDATES[name](d)["pos"], R.CANDIDATES[name](_shock_future(d, cut))["pos"]
    pd.testing.assert_series_equal(a.loc[:cut], b.loc[:cut])
    if name != "V3":                                    # V3 follows a published calendar only
        assert not np.allclose(a.loc[cut:].iloc[1:], b.loc[cut:].iloc[1:]), "the shock must matter"


def test_gate_fires_on_a_peek():
    d = world(2)
    pos = R.rebalancing_weight(d["SPY"]["close"], d["IEF"]["close"])
    leak = -pos.shift(-1).fillna(0.0)                   # tomorrow's signal contains tomorrow's return
    assert gross_sharpe(R._book(leak, d["SPY"]["close"].pct_change(), 0.0)) > 2


def test_rebalancing_sells_the_winner():
    d = world(3)
    up = pd.Series(100 * 1.004 ** np.arange(300), d["SPY"].index[:300])
    flat = pd.Series(100.0, up.index)
    assert R.rebalancing_weight(up, flat).iloc[5:].mean() < 0 < R.rebalancing_weight(flat, up).iloc[5:].mean()


def test_round_trip_costs():
    idx = pd.bdate_range("2020-01-01", periods=4)
    b = R._book(pd.Series([0, 1.0, 0, 0], idx), pd.Series(0.0, idx), 1e-3)
    assert b["cost"].sum() == pytest.approx(2e-3)
