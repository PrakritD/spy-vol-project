"""Phase 1: deep-history test (2011-2026), the powered multi-regime version.

The 21-month owned window nulled (Phase 0/0.5/0.5b) but was underpowered and one calm
regime. This re-runs the core question on ~15 years of free data through 2011/2015/2018/
2020/2022, where the negative-gamma (amplification) regime actually appears (9.1% of days).

Data (all free, verified, download-and-gitignore):
  SqueezeMetrics GEX/DIX (2011-05->), CBOE VIX (1990->), yfinance SPY OHLC + VIX3M/VIX9D/VVIX.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from spyvol._stats import (
    block_boot_metric_pval as boot_p,
)
from spyvol._stats import (
    cw_test,
    daily_yang_zhang_rv,
    dm_test,
    gaussian_crps,
    rolling_gex_percentile,
)
from spyvol._stats import wf_logit as _wf_logit
from spyvol._stats import wf_ols_crps as _wf_ols_crps

SPYVOL_ROOT = Path(__file__).resolve().parents[3]
REPO_ROOT = SPYVOL_ROOT
REPO = str(SPYVOL_ROOT)

TRAIN0 = 504        # ~2y initial train
REFIT_EVERY = 5     # refit cadence (days) for speed; predictions still daily OOS


def wf_ols_crps(X, y, refit: int = REFIT_EVERY):
    return _wf_ols_crps(X, y, train0=TRAIN0, refit=refit)


def wf_logit(X, y, refit: int = REFIT_EVERY):
    return _wf_logit(X, y, train0=TRAIN0, refit=refit)


def load_panel() -> pd.DataFrame:
    spy = pd.read_parquet(SPYVOL_ROOT / "data/raw/deep/SPY.parquet")[["date", "open", "high", "low", "close"]]
    spy["date"] = pd.to_datetime(spy["date"])
    rv = daily_yang_zhang_rv(spy)
    rv["ret"] = np.log(spy["close"] / spy["close"].shift(1)).to_numpy()
    sq = pd.read_csv(SPYVOL_ROOT / "data/raw/squeeze_dix.csv")
    sq["date"] = pd.to_datetime(sq["date"])
    vix = pd.read_csv(SPYVOL_ROOT / "data/raw/cboe_vix.csv")
    vix["date"] = pd.to_datetime(vix["DATE"])
    vix = vix[["date", "CLOSE"]].rename(columns={"CLOSE": "vix"})

    def yf(name: str) -> pd.DataFrame:
        d = pd.read_parquet(SPYVOL_ROOT / f"data/raw/deep/{name}.parquet")[["date", "close"]]
        d["date"] = pd.to_datetime(d["date"])
        return d.rename(columns={"close": name.lower()})

    df = rv.merge(sq[["date", "gex", "dix"]], on="date", how="inner").merge(vix, on="date", how="inner")
    for nm in ["VIX3M", "VIX9D", "VVIX"]:
        df = df.merge(yf(nm), on="date", how="left")
    return df.sort_values("date").reset_index(drop=True)


def main():
    df = load_panel()
    print(f"deep panel: {len(df)} rows  {df['date'].min().date()} -> {df['date'].max().date()}")

    lrv = np.log(df["rv"].clip(lower=1e-6))
    # HAR (info <= t-1)
    df["har_d"] = lrv.shift(1)
    df["har_w"] = lrv.rolling(5).mean().shift(1)
    df["har_m"] = lrv.rolling(22).mean().shift(1)
    # VIX family (info <= t-1)
    df["vix_l"] = df["vix"].shift(1)
    df["vix_z"] = ((df["vix"] - df["vix"].rolling(20).mean()) / df["vix"].rolling(20).std()).shift(1)
    df["t_9_30"] = (df["vix9d"] / df["vix"]).shift(1)
    df["t_30_90"] = (df["vix"] / df["vix3m"]).shift(1)
    df["vvix_vix"] = (df["vvix"] / df["vix"]).shift(1)
    # Gamma (info <= t-1)
    df["gex_pct"] = rolling_gex_percentile(df["gex"], window=252, min_periods=60, ignore_nan=False).shift(1)
    df["gex_neg"] = (df["gex"] < 0).astype(float).shift(1)
    df["dix_l"] = df["dix"].shift(1)
    # contamination-fixed target: RV[t] vs trailing mean ending t-1
    base = df["rv"].rolling(21).mean().shift(1)
    df["y_bin"] = (df["rv"] > base).astype(float)
    df["y"] = lrv

    vixf = ["vix_l", "vix_z", "t_9_30", "t_30_90", "vvix_vix"]
    gam = ["gex_pct", "gex_neg", "dix_l"]
    need = ["har_d", "har_w", "har_m", "y", "y_bin"] + vixf + gam
    d = df.dropna(subset=need).reset_index(drop=True)
    print(f"modeling rows: {len(d)}  {d['date'].min().date()} -> {d['date'].max().date()} | %neg-gamma={d['gex_neg'].mean()*100:.1f}%")

    d["era"] = np.where(d["date"] < "2020-01-01", "pre2020", np.where(d["date"] < "2022-01-01", "2020-21", "2022+"))
    print("\n=== mechanism (mean log-RV by gamma sign) ===")
    for era in ["ALL", "pre2020", "2020-21", "2022+"]:
        s = d if era == "ALL" else d[d["era"] == era]
        neg, pos = s.loc[s["gex_neg"] == 1, "y"], s.loc[s["gex_neg"] == 0, "y"]
        if len(neg) > 5 and len(pos) > 5:
            t, p = ttest_ind(neg, pos, equal_var=False)
            print(f"  {era:8s} short-g logRV={neg.mean():+.3f} (n={len(neg)}) vs long-g={pos.mean():+.3f} (n={len(pos)})  t={t:+.1f} p={p:.1e}")

    base_f = ["har_d", "har_w", "har_m"] + vixf
    Xb, Xg = d[base_f].to_numpy(), d[base_f + gam].to_numpy()
    y = d["y"].to_numpy()
    yb = d["y_bin"].to_numpy()
    c0, pred0 = wf_ols_crps(Xb, y)
    c1, pred1 = wf_ols_crps(Xg, y)
    p0 = wf_logit(Xb, yb)
    p1 = wf_logit(Xg, yb)
    oos = np.arange(TRAIN0, len(d))
    era_oos = d["era"].to_numpy()[oos]
    dates_oos = d["date"].to_numpy()[oos]

    print(f"\n=== incremental skill of gamma over VIX/HAR (OOS {pd.Timestamp(dates_oos[0]).date()} -> {pd.Timestamp(dates_oos[-1]).date()}, n={len(oos)}) ===")
    print(f"{'block':10s} {'n':>5s} {'dCRPS':>9s} {'DM':>6s} {'p(2s)':>6s} {'CW':>6s} {'p(1s)':>6s}   {'dAUC':>7s} {'p':>6s}   verdict")
    for blk in ["ALL", "pre2020", "2020-21", "2022+"]:
        sel = np.ones(len(oos), bool) if blk == "ALL" else (era_oos == blk)
        cc0, cc1 = c0[oos][sel], c1[oos][sel]
        db, dm, pdm = dm_test(cc0, cc1)
        _, cw, pcw = cw_test(y[oos][sel], pred0[oos][sel], pred1[oos][sel])
        a_obs, a_p = boot_p(yb[oos][sel], p0[oos][sel], p1[oos][sel], "auc")
        helps = (db > 0 and pdm < 0.05) or (a_obs > 0 and (a_p is not None and a_p < 0.05))
        hurts = db < 0 and pdm < 0.05
        v = "GAMMA HELPS" if helps else ("hurts(overfit)" if hurts else "null")
        print(f"{blk:10s} {sel.sum():5d} {db:+9.5f} {dm:+6.2f} {pdm:6.3f} {cw:+6.2f} {pcw:6.3f}   "
              f"{a_obs:+7.3f} {a_p if a_p is not None else float('nan'):6.3f}   {v}")

    print("\n=== VERDICT ===")
    db_all, _, p_all = dm_test(c0[oos], c1[oos])
    _, _, pcw_all = cw_test(y[oos], pred0[oos], pred1[oos])
    if db_all > 0 and p_all < 0.05:
        print(f"Gamma adds incremental skill over VIX/HAR on deep history (dCRPS={db_all:+.5f}, DM p={p_all:.3f}, CW p={pcw_all:.3f}).")
    else:
        print(f"NULL on deep history: gamma adds no incremental skill over VIX/HAR (dCRPS={db_all:+.5f}, DM p={p_all:.3f}, CW p={pcw_all:.3f}).")


__all__ = ["TRAIN0", "REFIT_EVERY", "boot_p", "cw_test", "dm_test", "gaussian_crps", "load_panel", "wf_logit", "wf_ols_crps"]


if __name__ == "__main__":
    main()
