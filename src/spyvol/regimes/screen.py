"""Six trades against forced or constrained counterparties, one specification each.

Rules, costs, samples and pass marks are fixed in docs/REGIME-LOOP-PREREG.md. Every candidate
returns a frame of `pos` (set at close t), `gross` and `cost`, both booked on the day earned.

Run: python -m spyvol.regimes.screen dev      # all six
     python -m spyvol.regimes.screen holdout  # R1 only, the one that passed
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from spyvol._stats import hac_tstat
from spyvol.futures import term_pca_oos as Q

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data/raw/regimes"
PREREG = ROOT / "docs/REGIME-LOOP-PREREG.md"
OUT = ROOT / "results"

SIZE = 0.2
SPY_SIDE, IEF_SIDE, VIXY_SIDE = 1.1e-4, 1.6e-4, 4e-4
VX_SIDE_PTS = Q.BASE_SIDE
BORROW = 0.03 / 252
DELEVER = pd.Timestamp("2018-02-28")
DELTAS = np.arange(0, 0.0251, 0.001)
# Emergency or non-meeting statements: nobody could position for these the day before.
UNSCHEDULED = {"20191011", "20200303", "20200315", "20200323", "20200331", "20200827", "20250822"}

SAMPLES = {
    "R1": (("2003-01-01", "2023-03-17"), ("2023-03-18", "2026-12-24")),
    "V1": (("2011-02-01", "2018-12-31"), ("2019-01-01", "2026-12-24")),
    "V2": (("2014-07-01", "2018-12-31"), ("2019-01-01", "2026-12-24")),
    "V3": (("2011-02-01", "2018-12-31"), ("2019-01-01", "2026-12-24")),
    "V4": (("2014-07-01", "2018-12-31"), ("2019-01-01", "2026-12-24")),
    "V5": (("2011-02-01", "2018-12-31"), ("2019-01-01", "2026-12-24")),
}


# ------------------------------------------------------------------ data ----
def _px(ticker: str) -> pd.DataFrame:
    d = pd.read_parquet(RAW / f"{ticker}.parquet")
    d.index = pd.to_datetime(d.index).tz_localize(None)
    adj = d["Adj Close"] / d["Close"]
    return pd.DataFrame({"open": d["Open"] * adj, "close": d["Adj Close"]})


def _assets(ticker: str) -> pd.Series:
    d = pd.read_csv(RAW / f"{ticker}.csv")
    return d.set_index(pd.to_datetime(d["Date"]))["Assets Under Management"].sort_index()


def _dates(name: str) -> pd.DatetimeIndex:
    lines = (RAW / name).read_text().split()
    if name.startswith("fomc"):
        return pd.DatetimeIndex([pd.Timestamp(x) for x in lines if x not in UNSCHEDULED])
    good = [x for x in lines if len(x) == 10 and x[4] == x[7] == "-" and x[:4].isdigit()]
    return pd.DatetimeIndex(sorted(set(good)))


def load() -> dict:
    p = Q.spliced_panel()
    m = pd.read_parquet(Q.MODERN)
    m["trade_date"], m["expiry_date"] = pd.to_datetime(m["trade_date"]), pd.to_datetime(m["expiry_date"])
    m = m[m["expiry_date"] > m["trade_date"]].sort_values(["trade_date", "expiry_date"])
    front = m[m.groupby("trade_date").cumcount() < 2]
    return {
        "SPY": _px("SPY"), "IEF": _px("IEF"), "VIXY": _px("VIXY"),
        "vix": _px("VIX")["close"], "vix3m": _px("VIX3M")["close"],
        "assets": pd.DataFrame({t: _assets(t) for t in ("UVXY", "SVXY")}),
        "vx_dollars": (front["settle"] * 1000 * front["total_volume"]).groupby(front["trade_date"]).sum(),
        "vx": p[p["trade_date"] >= "2012-06-01"],
        "events": _dates("fomc_dates.txt").union(_dates("cpi_dates.txt")).union(_dates("nfp_dates.txt")),
    }


# ------------------------------------------------------------ candidates ----
def _book(pos: pd.Series, ret: pd.Series, side: float) -> pd.DataFrame:
    """One instrument held close to close. Trades to `pos[t]` at close t; borrow while short."""
    held = pos.shift(1).fillna(0.0)
    drift = held * (1 + ret.fillna(0.0))
    cost = (pos - drift).abs() * side
    return pd.DataFrame({"pos": pos, "gross": held * ret,
                         "cost": cost + held.clip(upper=0).abs() * BORROW})


def rebalancing_weight(spy: pd.Series, ief: pd.Series) -> pd.Series:
    """Harvey, Mazzoleni and Melone (2025), appendix B and section 4. Positive = long stocks."""
    idx = spy.index
    month = idx.to_period("M")
    # Position in the month is a calendar fact, known in advance.
    ends = (idx + pd.offsets.MonthEnd(0) + pd.Timedelta(1, "D")).to_numpy().astype("datetime64[D]")
    bdays_left = np.busday_count(idx.to_numpy().astype("datetime64[D]"), ends)   # includes today
    first = np.r_[True, month[1:] != month[:-1]]
    rs, rb = spy.pct_change().fillna(0).to_numpy(), ief.pct_change().fillna(0).to_numpy()
    n = len(idx)
    thr, cal = np.zeros(n), np.zeros(n)
    w, wc = np.full(len(DELTAS), 0.6), 0.6
    for t in range(n):
        if first[t]:
            wc = 0.6                                    # rebalanced at the last close of the prior month
        w = w * (1 + rs[t]) / (w * (1 + rs[t]) + (1 - w) * (1 + rb[t]))
        wc = wc * (1 + rs[t]) / (wc * (1 + rs[t]) + (1 - wc) * (1 + rb[t]))
        thr[t], cal[t] = (w - 0.6).mean(), wc - 0.6
        w = np.where(np.abs(w - 0.6) >= DELTAS, 0.6, w)
    week4 = bdays_left <= 5
    c = np.where(week4, np.sign(-cal), 0.0)
    prev = pd.Series(cal, idx).shift(4).to_numpy()      # the signal four days before the new month's first day
    c = np.where(first, np.sign(np.nan_to_num(prev)), c)
    return pd.Series(0.5 * (-thr / 0.015) + 0.5 * c, idx)


def r1(d: dict, fill: str = "close") -> pd.DataFrame:
    s, b = d["SPY"].align(d["IEF"], join="inner", axis=0)
    pos = rebalancing_weight(s["close"], b["close"])
    if fill == "open":                                  # decide at close t, trade at open t+1
        pos, s, b = pos.shift(1).fillna(0.0), s[["open"]].set_axis(["close"], axis=1), b[["open"]].set_axis(["close"], axis=1)
    rs, rb = s["close"].pct_change(), b["close"].pct_change()
    x, y = _book(pos, rs, SPY_SIDE), _book(-pos, rb, IEF_SIDE)
    borrow_free = pos.shift(1).abs().fillna(0.0) * BORROW  # SPY and IEF are easy to borrow
    return pd.DataFrame({"pos": pos, "gross": x["gross"] + y["gross"],
                         "cost": x["cost"] + y["cost"] - borrow_free})


def calm(d: dict) -> pd.Series:
    """VIX below VIX3M at close t."""
    v, v3 = d["vix"].align(d["vix3m"], join="inner")
    return (v < v3).reindex(d["VIXY"].index).ffill().fillna(False).astype(bool)


def full_day(d: dict) -> pd.DataFrame:
    return _book(-SIZE * calm(d).astype(float), d["VIXY"]["close"].pct_change(), VIXY_SIDE)


def v1(d: dict) -> pd.DataFrame:
    x = d["VIXY"]
    pos = -SIZE * calm(d).shift(1, fill_value=False).astype(float)
    night = x["open"] / x["close"].shift(1) - 1
    held = pos.shift(1).fillna(0.0)
    return pd.DataFrame({"pos": pos, "gross": held * night,
                         "cost": held.abs() * ((2 + night) * VIXY_SIDE + BORROW)})


def forced_flow(d: dict) -> pd.Series:
    """Leveraged-fund rebalancing at close t as a share of normal front-two VX dollar volume."""
    idx = d["VIXY"].index
    lev = np.where(idx >= DELEVER, 0.75, 2.0)           # L(L-1): 2x and -1x, then 1.5x and -0.5x
    assets = d["assets"].sum(axis=1, min_count=2).reindex(idx).shift(1)
    volume = d["vx_dollars"].reindex(idx).rolling(21).mean().shift(1)
    return lev * assets * d["VIXY"]["close"].pct_change() / volume


def v2(d: dict) -> pd.DataFrame:
    f = forced_flow(d)
    big = f.abs() > f.abs().rolling(252).quantile(0.9).shift(1)
    pos = (-SIZE * np.sign(f)).where(big, 0.0).fillna(0.0)
    return _book(pos, d["VIXY"]["close"].pct_change(), VIXY_SIDE)


def v3(d: dict) -> pd.DataFrame:
    idx = d["VIXY"].index
    event = pd.Series(idx.isin(d["events"]), idx)
    pos = -SIZE * event.shift(-1, fill_value=False).astype(float)   # release dates are published in advance
    return _book(pos, d["VIXY"]["close"].pct_change(), VIXY_SIDE)


def v5(d: dict) -> pd.DataFrame:
    on = calm(d)
    recent = (~on).astype(float).rolling(21).max().shift(1).fillna(0.0) > 0
    return _book(-SIZE * (on & recent).astype(float), d["VIXY"]["close"].pct_change(), VIXY_SIDE)


def tenor_weights(p: pd.DataFrame, px: pd.DataFrame, days: int) -> pd.DataFrame:
    """Weights on the two contracts either side of `days` to expiry; zero row if not bracketed."""
    expiry = p.groupby("contract_code")["expiry_date"].first().reindex(px.columns)
    w = np.zeros(px.shape)
    for i, day in enumerate(px.index):
        dte = (expiry - day).dt.days.to_numpy(float)
        live = np.flatnonzero(px.iloc[i].notna().to_numpy() & (dte > 0))
        live = live[np.argsort(dte[live])]
        k = int(np.searchsorted(dte[live], days))
        if 0 < k < len(live):
            lo, hi = live[k - 1], live[k]
            w[i, lo] = (dte[hi] - days) / (dte[hi] - dte[lo])
            w[i, hi] = 1 - w[i, lo]
    return pd.DataFrame(w, px.index, px.columns)


def v4(d: dict) -> pd.DataFrame:
    p = d["vx"]
    px = p.pivot(index="trade_date", columns="contract_code", values="settle").sort_index()
    ret = px.pct_change(fill_method=None).fillna(0.0)
    near, far = tenor_weights(p, px, 30), tenor_weights(p, px, 120)
    rn, rf = (near.shift(1) * ret).sum(axis=1), (far.shift(1) * ret).sum(axis=1)
    beta = rn.rolling(252).cov(rf) / rf.rolling(252).var()
    v, v3 = d["vix"].align(d["vix3m"], join="inner")
    on = (v < v3).reindex(px.index).fillna(False).astype(bool)
    ok = on & beta.notna() & (near.sum(axis=1) > 0) & (far.sum(axis=1) > 0)
    unit = ok.astype(float) * SIZE
    target = near.mul(-unit, axis=0) + far.mul(unit * beta.fillna(0.0), axis=0)
    held = target.shift(1).fillna(0.0)
    drift = held * (1 + ret)
    expiring = px.isna()                                # settled in cash, no trade
    cost = ((target - drift).abs().where(~expiring, 0.0) * VX_SIDE_PTS / px).sum(axis=1)
    return pd.DataFrame({"pos": -unit, "gross": (held * ret).sum(axis=1), "cost": cost})


CANDIDATES = {"R1": r1, "V1": v1, "V2": v2, "V3": v3, "V4": v4, "V5": v5}


# -------------------------------------------------------------- scoring ----
def score(b: pd.DataFrame) -> dict:
    net = (b["gross"] - b["cost"]).dropna()
    eq = (1 + net).cumprod()
    active = b["pos"].shift(1).fillna(0.0) != 0
    return {"n": len(net), "days_in_market": round(float(active.mean()), 3),
            "gross_pct_yr": float(b["gross"].mean() * 252e2), "cost_pct_yr": float(b["cost"].mean() * 252e2),
            "net_pct_yr": float(net.mean() * 252e2), "vol_pct_yr": float(net.std() * 252**.5 * 100),
            "sharpe": float(net.mean() / net.std() * 252**.5), "hac_t": hac_tstat(net.to_numpy()),
            "skew": float(net.skew()), "maxdd_pct": float((eq / eq.cummax() - 1).min() * 100)}


def by_regime(b: pd.DataFrame, vix: pd.Series) -> dict:
    """Net return per year above and below the trailing one-year median VIX, known the day before."""
    net = b["gross"] - b["cost"]
    hi = (vix > vix.rolling(252).median()).shift(1).reindex(net.index)
    return {k: float(net[hi == flag].mean() * 252e2) for k, flag in (("vix_high", True), ("vix_low", False))}


def develop(d: dict) -> dict:
    out = {}
    for name, f in CANDIDATES.items():
        (a, z), _ = SAMPLES[name]
        b = f(d).loc[a:z]
        s = score(b) | by_regime(b, d["vix"])
        s["passes"] = bool(s["net_pct_yr"] > 0 and s["hac_t"] >= 2 and s["gross_pct_yr"] >= 2 * s["cost_pct_yr"])
        if name in ("V1", "V5"):
            s["full_day_sharpe"] = score(full_day(d).loc[a:z])["sharpe"]
            s["passes"] = bool(s["passes"] and s["sharpe"] > s["full_day_sharpe"])
        out[name] = s
    return out


def scaled(b: pd.DataFrame) -> pd.Series:
    """Net returns scaled to 10% volatility on the trailing 126 days, at most 3x."""
    net = b["gross"] - b["cost"]
    return net * (0.10 / (net.rolling(126).std() * 252**.5)).shift(1).clip(upper=3)


def _plain(net: pd.Series) -> dict:
    b = pd.DataFrame({"pos": 1.0, "gross": net, "cost": 0.0})
    return {k: v for k, v in score(b).items() if k in ("sharpe", "hac_t", "net_pct_yr", "vol_pct_yr", "skew", "maxdd_pct")}


def book(d: dict, a: str, z: str) -> dict:
    x = pd.DataFrame({"rebalancing": scaled(r1(d)), "short_vol": scaled(full_day(d))}).loc[a:z].dropna()
    x["both"] = x.mean(axis=1)
    x["spy"] = d["SPY"]["close"].pct_change().reindex(x.index)
    out = {c: _plain(x[c]) for c in x}
    out["correlation"] = float(x["rebalancing"].corr(x["short_vol"]))
    out["window"] = [str(x.index[0].date()), str(x.index[-1].date())]
    return out


def holdout(d: dict) -> dict:
    (da, dz), (a, z) = SAMPLES["R1"]
    main_, late = r1(d).loc[a:z], r1(d, fill="open").loc[a:z]
    s = score(main_) | by_regime(main_, d["vix"])
    s["p_one_sided"] = float(norm.sf(s["hac_t"]))
    opened = score(late)
    return {"R1": s, "R1_next_open_fill": opened,
            "R1_by_year": {str(y): float(g.sum() * 100) for y, g in
                           (main_["gross"] - main_["cost"]).groupby(main_.index.year)},
            "passes": bool(s["net_pct_yr"] > 0 and s["p_one_sided"] < 0.05 and opened["net_pct_yr"] > 0),
            "book_holdout": book(d, a, z), "book_development": book(d, "2011-02-01", dz)}


def main() -> int:
    step = sys.argv[1] if len(sys.argv) == 2 else ""
    if step not in ("dev", "holdout"):
        raise SystemExit("usage: python -m spyvol.regimes.screen dev|holdout")
    res = (develop if step == "dev" else holdout)(load())
    (OUT / f"regime_loop_{step}_results.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
