"""Forward check of the headline rule on sessions after the committed results end.

Specification: docs/TERM-PCA-PREREG.md, Part B. Descriptive only: a few months cannot confirm
or reject a Sharpe near 0.5. Inputs go to data/raw/forward/, so the pinned files behind the
committed results are never touched.

Run: python -m spyvol.carry.forward
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from spyvol.carry import backtest as S
from spyvol.carry.paper_log import _index_series
from spyvol.ingest._compat import fetch_fred
from spyvol.ingest.deep_pull import _flatten_yf

SPYVOL_ROOT = Path(__file__).resolve().parents[3]
RAW = SPYVOL_ROOT / "data/raw/forward/panel.parquet"
START, END = "2026-06-01", "2026-12-24"


def fetch_panel() -> pd.DataFrame:
    """Daily VIX, VIX3M, rf, VIXY and SPY from a little before START, cached on first use."""
    if RAW.exists():
        return pd.read_parquet(RAW)
    import yfinance as yf
    d = _index_series("VIX", "^VIX").rename(columns={"close": "vix"}).merge(
        _index_series("VIX3M", "^VIX3M").rename(columns={"close": "vix3m"}), on="date")
    for t in ("VIXY", "SPY"):
        px = _flatten_yf(yf.download(t, start="2026-05-15", end="2026-12-25", auto_adjust=False,
                                     progress=False))
        px["date"] = pd.to_datetime(px["date"])
        px[f"{t}_open"] = px["open"] * px["adj_close"] / px["close"]
        d = d.merge(px[["date", "adj_close", f"{t}_open"]].rename(columns={"adj_close": t}), on="date")
    rf = fetch_fred("DGS3MO", "2026-05-01", END)
    d["rf_d"] = rf.reindex(d["date"], method="ffill").to_numpy() / 100 / S.ANN
    RAW.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(RAW, index=False)
    return d


def next_open_returns(pos: np.ndarray, d: pd.DataFrame, bps: float, borrow: float) -> np.ndarray:
    """The old position earns the overnight move, the new one earns open to close."""
    prev = np.concatenate([[0.0], pos[:-1]])
    night = (d["VIXY_open"] / d["VIXY"].shift(1) - 1).to_numpy()
    day = (d["VIXY"] / d["VIXY_open"] - 1).to_numpy()
    gross = prev * night + pos * day - pos * d["rf_d"].to_numpy()
    asset = d["VIXY"].pct_change().to_numpy()
    turnover = np.abs(pos - prev) + np.abs(pos) * np.abs(asset - gross)
    return gross - turnover * bps / 1e4 - np.abs(pos) * borrow / S.ANN


def main() -> int:
    d = fetch_panel()
    d["t_30_90"] = (d["vix"] / d["vix3m"]).shift(1)
    pos = -S.NOTIONAL * S.contango_flag(d)
    cost, rf = S.CostCfg(), d["rf_d"].to_numpy()
    vixy = d["VIXY"].pct_change().to_numpy()
    arms = {
        "carry_same_close": S.sleeve_excess(pos, vixy, rf, cost.vixy_bps, cost.borrow_ann),
        "carry_next_open": next_open_returns(pos, d, cost.vixy_bps, cost.borrow_ann),
        "spy_excess": d["SPY"].pct_change().to_numpy() - rf,
    }
    w = ((d["date"] >= START) & (d["date"] <= END)).to_numpy()
    n = int(w.sum())
    out = {"prereg": "docs/TERM-PCA-PREREG.md#part-b", "n": n,
           "window": [str(x.date()) for x in d.loc[w, "date"].iloc[[0, -1]]],
           "in_market": float((pos[w] != 0).mean()), "sharpe_se": float(np.sqrt(S.ANN / n)),
           "arms": {}}
    for k, r in arms.items():
        m = S.metrics(r[w], d.loc[w, "date"].to_numpy(), k)
        out["arms"][k] = {"total_return": m["final_equity"] - 1, "sharpe": m["sharpe"],
                          "maxdd": m["maxdd"]}
    path = SPYVOL_ROOT / "results/forward_results.json"
    path.write_text(json.dumps(out, indent=2, default=float) + "\n")
    print(path.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
