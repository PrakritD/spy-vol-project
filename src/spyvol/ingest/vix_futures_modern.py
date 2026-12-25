"""Fetch CBOE's current per-contract VX files (2013 onward), free of charge.

`vix_futures_pull.py` reads an abandoned archive that stops in February 2018. CBOE also
publishes one CSV per listed contract under a different path, indexed by a JSON list that
carries each contract's true expiry date. Only monthly contracts (`duration_type == "M"`) are
used, matching the 2008-2013 study.

Expiry comes from the list, never from a file's last row: contracts that are still trading
have not reached their last row yet.

Run: python -m spyvol.ingest.vix_futures_modern
"""

from __future__ import annotations

import io
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import requests

from spyvol.ingest._compat import sha256_file

SPYVOL_ROOT = Path(__file__).resolve().parents[3]
RAW = SPYVOL_ROOT / "data" / "raw"
PANEL_PATH = RAW / "vix_futures" / "vix_futures_modern_panel.parquet"
MANIFEST = RAW / "vix_futures_modern_manifest.json"
LIST_URL = "https://www.cboe.com/us/futures/market_statistics/historical_data/product/list/VX/"
FILE_ROOT = "https://cdn.cboe.com/"
UA = {"User-Agent": "Mozilla/5.0"}


def _fetch(entry: dict) -> pd.DataFrame:
    r = requests.get(FILE_ROOT + entry["path"], headers=UA, timeout=30)
    r.raise_for_status()
    lines = r.text.splitlines()
    head = next(i for i, ln in enumerate(lines) if ln.startswith("Trade Date"))
    df = pd.read_csv(io.StringIO("\n".join(ln.rstrip(",") for ln in lines[head:])))
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["expiry_date"] = pd.Timestamp(entry["expire_date"])
    df["contract_code"] = "VX_" + entry["expire_date"]
    return df[["trade_date", "contract_code", "expiry_date", "settle", "total_volume",
               "open_interest"]]


def main() -> int:
    r = requests.get(LIST_URL, headers=UA, timeout=30)
    r.raise_for_status()
    entries = [e for year in r.json().values() for e in year if e["duration_type"] == "M"]
    with ThreadPoolExecutor(8) as ex:
        frames = list(ex.map(_fetch, entries))
    panel = pd.concat(frames, ignore_index=True).sort_values(["expiry_date", "trade_date"])
    if panel.duplicated(["trade_date", "contract_code"]).any():
        raise ValueError("duplicate (trade_date, contract) rows in the CBOE files")
    PANEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(PANEL_PATH, index=False)
    MANIFEST.write_text(json.dumps({
        "source": LIST_URL, "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "contracts": len(entries), "rows": len(panel), "sha256": sha256_file(PANEL_PATH),
        "start": str(panel["trade_date"].min().date()), "end": str(panel["trade_date"].max().date()),
    }, indent=2) + "\n")
    print(f"{len(entries)} contracts, {len(panel)} rows -> {PANEL_PATH.relative_to(SPYVOL_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
