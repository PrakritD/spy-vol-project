"""Fetch the free inputs of the regime loop into data/raw/regimes.

Yahoo prices, ProShares fund assets, and Federal Reserve and ALFRED release dates. Yahoo revises
history, so a refetch can move results slightly; manifest.sha256 records the files behind them.

Run: python -m spyvol.ingest.regimes_pull
"""

from __future__ import annotations

import hashlib
import re

import pandas as pd
import requests
import yfinance as yf

from spyvol.regimes.screen import RAW
from spyvol.regimes.tax_loss import FUNDS

END = "2026-12-25"
FED = "https://www.federalreserve.gov/monetarypolicy/"


def yahoo(tickers: list[str], start: str) -> pd.DataFrame:
    return yf.download(tickers, start=start, end=END, auto_adjust=False, progress=False, group_by="ticker")


def long_table(d: pd.DataFrame, cols: list[str], names: dict[str, str]) -> pd.DataFrame:
    parts = [d[k][cols].dropna(subset=["Close"]).assign(ticker=v) for k, v in names.items()]
    out = pd.concat([p for p in parts if len(p) > 300])
    out.index.name = "date"
    return out.reset_index()


def text(url: str) -> str:
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    return r.text


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    d = yahoo(["SPY", "IEF", "VIXY", "^VIX", "^VIX3M"], "2002-07-01")
    for t in d.columns.levels[0]:
        d[t].dropna(how="all").to_parquet(RAW / f"{t.strip('^')}.parquet")
    for t in ("UVXY", "SVXY"):
        (RAW / f"{t}.csv").write_text(text(f"https://accounts.profunds.com/etfdata/ByFund/{t}-historical_nav.csv"))
    pages = [text(f"{FED}fomccalendars.htm")] + [text(f"{FED}fomchistorical{y}.htm") for y in range(2011, 2021)]
    days = sorted(set(re.findall(r"monetary(20\d{6})a", " ".join(pages))))
    (RAW / "fomc_dates.txt").write_text("\n".join(days) + "\n")
    for name, rid in (("cpi", 10), ("nfp", 50)):
        (RAW / f"{name}_dates.txt").write_text(text(f"https://alfred.stlouisfed.org/release/downloaddates?rid={rid}&ff=txt"))
    funds = [*FUNDS, "VWITX"]
    long_table(yahoo(funds, "1990-01-01"), ["Close", "Adj Close", "Volume"], {f: f for f in funds}).to_parquet(RAW / "muni_cef.parquet")
    nav = {f"X{f}X": f for f in FUNDS}
    long_table(yahoo(list(nav), "1990-01-01"), ["Close"], nav).to_parquet(RAW / "muni_nav.parquet")
    files = sorted(f for f in RAW.iterdir() if f.name != "manifest.sha256")
    (RAW / "manifest.sha256").write_text("".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n" for f in files))
    print(f"wrote {len(files)} files to {RAW}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
