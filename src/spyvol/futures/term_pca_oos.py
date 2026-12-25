"""Out-of-sample test of PCA slope sizing on 2014-2026 VIX futures.

Specification: docs/TERM-PCA-PREREG.md, frozen before the post-2013 futures data was fetched.
The signal is `term_pca` unchanged; what is new is the data and an explicit cost for every
contract traded, including the daily roll that the 2008-2013 study left out.

Run: python -m spyvol.futures.term_pca_oos
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from spyvol._stats import ci95, path_metrics, stationary_bootstrap_indices
from spyvol.carry import backtest as S
from spyvol.futures import curve as V
from spyvol.futures import term_pca as T

SPYVOL_ROOT = Path(__file__).resolve().parents[3]
MODERN = SPYVOL_ROOT / "data/raw/vix_futures/vix_futures_modern_panel.parquet"
OUT = SPYVOL_ROOT / "results/vix_futures_term_pca_oos_results.json"

SPLICE = pd.Timestamp("2014-01-01")
END = "2026-05-29"
FEE_PTS = 1.51 / 1000          # CFE customer fee per contract / $1000 multiplier
BASE_SIDE = 0.025 + FEE_PTS    # half of the 0.05-point outright tick, plus the fee
STRESS_SIDE = 0.05 + FEE_PTS   # a full tick
N_BOOT, MEAN_BLOCK, SEED = 5000, 90, 7
ERAS = [("2014-2017", "2014-01-01", "2018-01-01"), ("2018-2019", "2018-01-01", "2020-01-01"),
        ("2020-2021", "2020-01-01", "2022-01-01"), ("2022-2026", "2022-01-01", "2027-01-01")]


def spliced_panel() -> pd.DataFrame:
    """2008-2013 archive before SPLICE, current CBOE files from SPLICE on."""
    new = pd.read_parquet(MODERN)
    new = new.loc[new["settle"] > 0, ["trade_date", "contract_code", "expiry_date", "settle"]]
    old = V.load_futures_panel()
    p = pd.concat([old[old["trade_date"] < SPLICE], new[new["trade_date"] >= SPLICE]])
    # The splice renames contracts, so give both sides one name per expiry month.
    p["contract_code"] = p["expiry_date"].dt.strftime("%Y-%m")
    return p.sort_values(["trade_date", "expiry_date"]).reset_index(drop=True)


def trading_cost(d: pd.DataFrame, p: pd.DataFrame, pos: np.ndarray, side_pts: float) -> np.ndarray:
    """Daily cost, as a fraction of equity, of every contract traded at that day's close.

    `pos[i]` earns row i's return on weights set at close i-1, so close i trades from the
    drifted `pos[i] * w[i-1]` to `pos[i+1] * w[i]`. Expiring contracts settle in cash for free.
    """
    px = p.pivot(index="trade_date", columns="contract_code", values="settle").reindex(d["date"])
    expiry = p.groupby("contract_code")["expiry_date"].first().reindex(px.columns)
    col = {c: j for j, c in enumerate(px.columns)}
    n = len(d)
    w = np.zeros((n, len(col)))
    for k in (1, 2):
        w[np.arange(n), d[f"contract_code{k}"].map(col).to_numpy()] += d[f"w{k}"].to_numpy(float)
    settle = px.to_numpy()
    held, target = np.zeros_like(w), np.zeros_like(w)
    growth = np.nan_to_num(settle[1:] / settle[:-1], nan=1.0)
    held[1:] = pos[1:, None] * w[:-1] * growth
    target[:-1] = pos[1:, None] * w[:-1]
    target[-1] = held[-1]                       # no trade is assumed after the last row
    expiring = expiry.to_numpy()[None, :] <= d["date"].to_numpy()[:, None]
    traded = np.where(expiring, 0.0, np.abs(target - held))
    return (traded * side_pts / np.where(settle > 0, settle, np.inf)).sum(axis=1)


def sleeves(d: pd.DataFrame, p: pd.DataFrame, side_pts: float) -> tuple[np.ndarray, np.ndarray]:
    """Net daily excess returns of the binary gate and the PCA-sized gate."""
    flag = S.contango_flag(d)
    mult = T.size_multiplier(T.pc2_walkforward(d))
    out = []
    for size in (np.ones(len(d)), mult):
        pos = -S.NOTIONAL * flag * size
        gross = S.sleeve_excess(pos, d["index_ret"].to_numpy(), d["rf_d"].to_numpy(), 0.0, 0.0)
        out.append(gross - trading_cost(d, p, pos, side_pts))
    return out[0], out[1]


def compare(binary: np.ndarray, pca: np.ndarray) -> dict:
    """Paired stationary bootstrap of PCA minus binary."""
    idx = stationary_bootstrap_indices(len(binary), N_BOOT, MEAN_BLOCK, np.random.default_rng(SEED))
    b, q = path_metrics(binary[idx]), path_metrics(pca[idx])
    b0, q0 = path_metrics(binary[None]), path_metrics(pca[None])
    return {k: {"delta": float(q0[k][0] - b0[k][0]), "ci95": ci95(q[k] - b[k]),
                "p_not_better": float((q[k] <= b[k]).mean())} for k in ("sharpe", "calmar", "maxdd")}


def data_checks(d: pd.DataFrame, p: pd.DataFrame) -> dict:
    """Checks fixed in the pre-registration, computed before any return is read."""
    new = pd.read_parquet(MODERN)
    new = new[(new["settle"] > 0) & (new["trade_date"] < SPLICE)]
    new = new.assign(m=new["expiry_date"].dt.strftime("%Y-%m"))
    old = V.load_futures_panel()
    old = old.assign(m=old["expiry_date"].dt.strftime("%Y-%m"))
    both = new.merge(old, on=["trade_date", "m"], suffixes=("_new", "_old"))
    agree = (both["settle_new"] - both["settle_old"]).abs() <= 0.05
    live = set(zip(p["trade_date"], p["contract_code"], strict=True))
    exp = p.groupby("contract_code")["expiry_date"].first()
    missing = 0
    for i in range(1, len(d)):
        t = d["date"].iloc[i]
        for k in (1, 2):
            c = d[f"contract_code{k}"].iloc[i - 1]
            missing += (t, c) not in live and exp[c] >= t
    vix = pd.read_csv(SPYVOL_ROOT / "data/raw/cboe_vix.csv", parse_dates=["DATE"])
    last = p[p["trade_date"] == p["expiry_date"]].merge(vix, left_on="trade_date", right_on="DATE")
    last = last[last["trade_date"] >= SPLICE]
    return {"overlap_2013_rows": len(both), "overlap_2013_agree": float(agree.mean()),
            "missing_held_settles": int(missing), "missing_share": missing / (2 * len(d)),
            "expiry_settle_over_vix_open_median": float((last["settle"] / last["OPEN"]).median()),
            "max_calendar_gap_days": int(d["date"].diff().dt.days.max())}


def post_hoc(d: pd.DataFrame, p: pd.DataFrame) -> dict:
    """Not in the pre-registration: why the sized sleeve failed, and what the skipped days cost."""
    gate = S.contango_flag(d) > 0
    sized = T.size_multiplier(T.pc2_walkforward(d)) > 0
    new = (d["date"] >= SPLICE).to_numpy()
    warm = np.arange(len(d)) >= S.TRAIN0
    years = d["date"].dt.year
    a = V.load_term_structure_panel().merge(V.build_curve(p), on="date")
    a = a.dropna(subset=["index_ret", "t_30_90", "rf_d"]).reset_index(drop=True)
    a = a[a["date"] <= END].reset_index(drop=True)
    pos = -S.NOTIONAL * S.contango_flag(a)
    r = S.sleeve_excess(pos, a["index_ret"].to_numpy(), a["rf_d"].to_numpy(), 0.0, 0.0)
    r = (r - trading_cost(a, p, pos, BASE_SIDE))[(a["date"] >= SPLICE).to_numpy()]
    return {"sized_share_of_gate_days": {"2010-2013": float(sized[gate & warm & ~new].mean()),
                                         "2014-2026": float(sized[gate & new].mean())},
            "sized_share_of_all_days_by_year": {
                str(y): float((sized & gate)[(years == y).to_numpy()].mean())
                for y in sorted(years[new].unique())},
            "days_without_a_30_day_bracket": int(len(r) - new.sum()),
            "binary_gate_sharpe_all_days": S.metrics(r, None)["sharpe"]}


def main() -> int:
    p = spliced_panel()
    d = T.build_panel(p, end=END)
    checks = data_checks(d, p)
    print(json.dumps(checks, indent=2))
    if not (checks["overlap_2013_agree"] >= 0.99 and checks["missing_share"] <= 0.005
            and abs(checks["expiry_settle_over_vix_open_median"] - 1) <= 0.03
            and checks["max_calendar_gap_days"] <= 7):
        raise SystemExit("data checks failed; the pre-registration says to stop here")

    oos = (d["date"] >= SPLICE).to_numpy()
    dates = d["date"].to_numpy()[oos]
    base = [r[oos] for r in sleeves(d, p, BASE_SIDE)]
    names = ("binary_gate", "pca_sized_gate")
    primary = compare(*base)
    out = {
        "prereg": "docs/TERM-PCA-PREREG.md", "window": [str(dates[0])[:10], str(dates[-1])[:10]],
        "n": int(oos.sum()), "data_checks": checks,
        "side_cost_points": {"base": BASE_SIDE, "stress": STRESS_SIDE},
        "primary": {**primary, "passed": bool(primary["sharpe"]["ci95"][0] > 0)},
        "metrics": {n: {**S.metrics(r, dates, n), "hac_t": S.hac_tstat(r)}
                    for n, r in zip(names, base, strict=True)},
        "eras": {e: {n: S.subperiod(r, dates, lo, hi, n)["sharpe"]
                     for n, r in zip(names, base, strict=True)} for e, lo, hi in ERAS},
        "cost_sensitivity_sharpe": {
            lbl: {n: S.metrics(r[oos], dates)["sharpe"]
                  for n, r in zip(names, sleeves(d, p, c), strict=True)}
            for lbl, c in (("zero", 0.0), ("base", BASE_SIDE), ("stress", STRESS_SIDE))},
    }
    out["post_hoc"] = post_hoc(d, p)
    OUT.write_text(json.dumps(out, indent=2, default=float) + "\n")
    print(json.dumps({k: out[k] for k in ("window", "n", "primary", "eras",
                                          "cost_sensitivity_sharpe", "post_hoc")}, indent=2, default=float))
    for n in names:
        m = out["metrics"][n]
        print(f"{n}: Sharpe {m['sharpe']:+.2f} (HAC t {m['hac_t']:+.2f}) Calmar {m['calmar']:+.2f} "
              f"maxDD {m['maxdd']:.1%} CAGR {m['cagr']:.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
