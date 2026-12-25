"""Buy municipal closed-end funds that tax sellers are dumping in late December; sell in January.

Rules and pass marks are fixed in docs/TAX-LOSS-PREREG.md.

Run: python -m spyvol.regimes.tax_loss dev|holdout|review|signal
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import t as student

from spyvol.regimes.screen import OUT, RAW

FUNDS = ["AFB", "BHV", "BTT", "CEV", "DMB", "DSM", "DTF", "EIM", "EOT", "ETX", "EVN", "FMN", "IIM", "LEO", "MFM", "MHD", "MHF", "MIY", "MMD", "MMU", "MPA", "MQY", "MUA", "MUC", "MUJ", "MYN", "NAC", "NAD", "NAN", "NBH", "NCA", "NEA", "NIM", "NKX", "NMI", "NMS", "NMT", "NMZ", "NNY", "NPV", "NRK", "NUV", "NUW", "NVG", "NXP", "NZF", "OIA", "PCQ", "PML", "PMM", "PMO", "PNI", "RFM", "RFMZ", "RMI", "RMM", "SBI", "VCV", "VGM", "VKI", "VKQ", "VMO", "VPV", "VTN"]
COST, HEDGE, LOOKBACK, MIN_FUNDS = 0.0035, 1.5, 252, 5
DEV, HOLD = range(1991, 2010), range(2010, 2026)


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(price without distributions, total-return price), one column per ticker."""
    d = pd.read_parquet(RAW / "muni_cef.parquet")
    d["date"] = pd.to_datetime(d["date"]).dt.tz_localize(None)
    d = d[d["ticker"].isin([*FUNDS, "VWITX"])]
    return tuple(d.pivot(index="date", columns="ticker", values=c) for c in ("Close", "Adj Close"))


def losers(price: pd.DataFrame, day: pd.Timestamp) -> list[str]:
    """Funds priced below their level 252 trading days before `day`."""
    past = price.loc[:day].iloc[-LOOKBACK - 1:]
    if len(past) <= LOOKBACK:
        return []
    funds = [f for f in price.columns if f in FUNDS]
    return [f for f in funds if past[f].notna().all() and past[f].iloc[-1] < past[f].iloc[0]]


def trade(price: pd.DataFrame, total: pd.DataFrame, year: int, month: int = 12) -> dict | None:
    """The trade opened at the end of `month`; None if too few funds show a loss."""
    start = pd.Period(year=year, month=month, freq="M")
    here, after = price.index[price.index.to_period("M") == start], price.index[price.index.to_period("M") == start + 1]
    if len(here) < 5 or len(after) == 0:
        return None
    pick = losers(price, here[-5])
    if len(pick) < MIN_FUNDS:
        return None
    r = total.loc[after[-1]] / total.loc[here[-4]] - 1
    fund, bench = float(r[pick].mean()), float(r["VWITX"])
    return {"year": year, "funds": len(pick), "fund_ret": fund, "bench_ret": bench,
            "gross": fund - HEDGE * bench, "net": fund - HEDGE * bench - COST, "net_unhedged": fund - COST}


def forward_picks(price: pd.DataFrame, day: pd.Timestamp, n: int = 6, floor: float = 5e5) -> pd.DataFrame:
    """The paper trade of docs/TAX-LOSS-FORWARD-PREREG.md: deepest one-year losses that trade enough."""
    d = pd.read_parquet(RAW / "muni_cef.parquet", columns=["date", "ticker", "Close", "Volume"])
    d = d[pd.to_datetime(d["date"]).dt.tz_localize(None) <= day]
    traded = (d["Close"] * d["Volume"]).groupby(d["ticker"]).apply(lambda x: x.iloc[-63:].median())
    past = price.loc[:day].iloc[-LOOKBACK - 1:]
    out = pd.DataFrame({"close": past.iloc[-1], "loss_1y": past.iloc[-1] / past.iloc[0] - 1, "dollars_a_day": traded})
    return out.loc[losers(price, day)].query("dollars_a_day >= @floor").nsmallest(n, "loss_1y")


def run(price: pd.DataFrame, total: pd.DataFrame, years, month: int = 12) -> pd.DataFrame:
    return pd.DataFrame([x for y in years if (x := trade(price, total, y, month))])


def summary(d: pd.DataFrame) -> dict:
    x, n = d["net"], len(d)
    t = float(x.mean() / x.std() * np.sqrt(n))
    return {"trades": n, "mean_net_pct": float(x.mean() * 100), "sd_pct": float(x.std() * 100), "t": t,
            "p_one_sided": float(student.sf(t, n - 1)), "share_positive": float((x > 0).mean()),
            "worst_pct": float(x.min() * 100), "mean_gross_pct": float(d["gross"].mean() * 100),
            "mean_net_unhedged_pct": float(d["net_unhedged"].mean() * 100),
            "worst_net_unhedged_pct": float(d["net_unhedged"].min() * 100)}


def review(price: pd.DataFrame, total: pd.DataFrame) -> dict:
    """Checks made after the holdout, following a referee review. They cannot change the verdict."""
    d = run(price, total, [*DEV, *HOLD])
    betas = []
    for y in d["year"]:
        day = price.index[(price.index.year == y) & (price.index.month == 12)][-5]
        r = total.loc[:day].iloc[-LOOKBACK - 1:].pct_change(5, fill_method=None)
        betas.append(r[losers(price, day)].mean(axis=1).cov(r["VWITX"]) / r["VWITX"].var())
    d["beta"] = betas
    measured = d.assign(net=d["fund_ret"] - d["beta"] * d["bench_ret"] - COST)
    hold = d["year"] >= HOLD[0]
    return {"holdout_measured_beta": summary(measured[hold]), "all_measured_beta": summary(measured),
            "all": summary(d), "mean_beta_holdout": float(d.loc[hold, "beta"].mean()),
            "holdout_without_2018_2022": summary(d[hold & ~d["year"].isin([2018, 2022])]),
            "holdout_placebo_mean_net_pct_by_month": {m: float(run(price, total, HOLD, m)["net"].mean() * 100) for m in range(1, 12)},
            "highest_passing_cost_pct": float(100 * (d.loc[hold, "gross"].mean() - student.ppf(0.95, hold.sum() - 1)
                                                     * d.loc[hold, "gross"].std() / hold.sum() ** 0.5))}


def main() -> int:
    step = sys.argv[1] if len(sys.argv) == 2 else ""
    price, total = load()
    if step == "signal":
        day = price.index[-1]
        print(f"{day.date()}: {len(losers(price, day))} of {price.iloc[-1][FUNDS].notna().sum()} funds show a one-year loss")
        print(forward_picks(price, day).round(4).to_string())
        return 0
    if step == "review":
        res = review(price, total)
        (OUT / "tax_loss_review_results.json").write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res, indent=1))
        return 0
    if step not in ("dev", "holdout"):
        raise SystemExit("usage: python -m spyvol.regimes.tax_loss dev|holdout|review|signal")
    d = run(price, total, DEV if step == "dev" else HOLD)
    res = summary(d) | {"by_winter": d.round(5).to_dict("records")}
    if step == "dev":
        other = {m: float(run(price, total, DEV, m)["net"].mean() * 100) for m in range(1, 12)}
        res["placebo_mean_net_pct_by_month"] = other
        res["passes"] = bool(res["t"] >= 2 and res["mean_gross_pct"] >= 200 * COST
                             and res["mean_net_pct"] > max(other.values()))
    else:
        res["passes"] = bool(res["mean_net_pct"] > 0 and res["p_one_sided"] < 0.05 and res["mean_net_unhedged_pct"] > 0)
    (OUT / f"tax_loss_{step}_results.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "by_winter"}, indent=1))
    print(d.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
