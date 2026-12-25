"""Gates for the out-of-sample PCA study: no edge in a no-edge world, and honest roll costs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from spyvol.carry import backtest as S
from spyvol.futures import curve as V
from spyvol.futures import term_pca as T
from spyvol.futures import term_pca_oos as Q


def _null_world(seed: int, n: int = 1500) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Monthly contracts whose prices are martingales, so no sizing rule can earn anything."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2008-01-02", periods=n)
    level = 20 * np.exp(np.cumsum(rng.normal(0, 0.03, n) - 0.03**2 / 2))
    first = dates[0] + pd.Timedelta(20, unit="D")
    frames = []
    for e in pd.date_range(first, periods=n // 21 + 12, freq="30D"):
        own = np.exp(np.cumsum(rng.normal(0, 0.01, n) - 0.01**2 / 2))
        live = (dates <= e) & (dates >= e - pd.Timedelta(260, unit="D"))
        frames.append(pd.DataFrame({"trade_date": dates[live], "contract_code": str(e.date()),
                                    "expiry_date": e, "settle": (level * own)[live]}))
    p = pd.concat(frames).sort_values(["trade_date", "expiry_date"]).reset_index(drop=True)
    lv = V.build_term_structure(p)
    ratio = (lv["cm_30"] / lv["cm_90"]).shift(1)
    return p, pd.DataFrame({"date": lv["date"], "t_30_90": ratio, "rf_d": 0.0})


def _run(seed: int, peek: bool = False) -> tuple[float, float]:
    """(Sharpe of the PCA-sized sleeve, share of days with a position)."""
    p, signal = _null_world(seed)
    d = T.build_panel(p, signal, end="2100-01-01")
    if peek:                                   # gate on the return being earned: a deliberate leak
        d["t_30_90"] = np.where(d["index_ret"] < 0, 0.9, 1.1)
    r = Q.sleeves(d, p, Q.BASE_SIDE)[1][S.TRAIN0 + 60:]
    return float(r.mean() / r.std() * np.sqrt(252)), float((r != 0).mean())


def test_null_world_earns_nothing_and_trades():
    runs = [_run(s) for s in range(8)]
    assert min(active for _, active in runs) > 0.05, "vacuous: the strategy barely traded"
    assert np.mean([sharpe for sharpe, _ in runs]) < 0.3


def test_null_world_gate_fires_on_a_peek():
    assert np.mean([_run(s, peek=True)[0] for s in range(2)]) > 2.0


def test_costs_cover_the_roll_and_vanish_when_flat():
    p, signal = _null_world(3)
    d = T.build_panel(p, signal, end="2100-01-01")
    cost = Q.trading_cost(d, p, np.full(len(d), -0.2), Q.BASE_SIDE)
    per_side = 0.2 * Q.BASE_SIDE * float((1 / d["cm_30"]).mean())
    sides_per_year = cost[1:].sum() / per_side / (len(d) / 252)
    assert 15 < sides_per_year < 40            # one out, one in, about twelve times a year
    assert Q.trading_cost(d, p, np.zeros(len(d)), Q.BASE_SIDE).sum() == 0
