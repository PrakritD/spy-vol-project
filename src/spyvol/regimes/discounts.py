"""Do muni-fund discounts widen into late December and close in January?

A check on the mechanism behind `tax_loss.py`, run after its holdout and after a referee review.
It cannot change that verdict. Price against the fund's own asset value needs no market hedge.

Run: python -m spyvol.regimes.discounts
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from spyvol.regimes import tax_loss as T
from spyvol.regimes.screen import OUT, RAW


def ratio(price: pd.DataFrame) -> pd.DataFrame:
    """Price over net asset value. Rows outside 0.5 to 1.5 are treated as bad data."""
    nav = pd.read_parquet(RAW / "muni_nav.parquet")
    nav["date"] = pd.to_datetime(nav["date"]).dt.tz_localize(None)
    nav = nav.pivot(index="date", columns="ticker", values="Close").reindex(price.index)
    q = price[nav.columns] / nav
    return q.where((q > 0.5) & (q < 1.5))


def moves(price: pd.DataFrame, q: pd.DataFrame) -> pd.DataFrame:
    """One row per month-end: the change in price/NAV before entry and over the holding window."""
    rows, periods = [], price.index.to_period("M")
    for m in periods.unique()[:-1]:
        here, after = price.index[periods == m], price.index[periods == m + 1]
        if len(here) < 15 or len(after) < 15:
            continue
        lose = T.losers(price, here[-5])
        run_up = np.log(q.loc[here[-4]] / q.loc[here[0]])
        hold = np.log(q.loc[after[-1]] / q.loc[here[-4]]).dropna()
        if len(hold) < 10:
            continue
        a, b = hold.reindex(lose).dropna(), hold.drop(lose, errors="ignore")
        rows.append({"year": m.year, "month": m.month, "funds": len(hold), "losers": len(a), "before": run_up.mean(),
                     "hold": hold.mean(), "losers_hold": a.mean() if len(a) >= 5 else np.nan,
                     "gap": a.mean() - b.mean() if min(len(a), len(b)) >= 5 else np.nan})
    return pd.DataFrame(rows)


def stat(x: pd.Series) -> dict:
    x = x.dropna()
    return {"n": len(x), "mean_pct": float(x.mean() * 100), "t": float(x.mean() / x.std() * len(x) ** 0.5),
            "share_positive": float((x > 0).mean())}


def main() -> int:
    price, _ = T.load()
    d = moves(price, ratio(price))
    dec = d[d["month"] == 12]
    res = {"funds": int(d["funds"].max()), "first_winter": int(dec["year"].min()),
           "december": {c: stat(dec[c]) for c in ("before", "hold", "losers_hold", "gap")},
           "other_months": {c: stat(d.loc[d["month"] != 12, c]) for c in ("before", "hold", "losers_hold", "gap")},
           "mean_hold_pct_by_month": (d.groupby("month")["hold"].mean() * 100).round(3).to_dict(),
           "december_since_2010": {c: stat(dec.loc[dec["year"] >= 2010, c]) for c in ("before", "hold", "losers_hold", "gap")},
           "december_few_losers": stat(dec.loc[dec["losers"] < 5, "hold"]),
           "by_winter": dec.round(4).replace({np.nan: None}).to_dict("records")}
    (OUT / "tax_loss_discount_results.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "by_winter"}, indent=1))
    print(dec.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
