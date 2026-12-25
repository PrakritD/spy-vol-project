"""Pull risk-free rate series from FRED for IV inversion.

Uses the public, key-free FRED CSV endpoint via ``ingest._compat.fetch_fred``
(backed by ``quantcore.data.adapters.fred`` in the monorepo, or ``requests``
standalone). Output columns, dtypes, and rows are unchanged.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from spyvol.ingest._compat import fetch_fred

SPYVOL_ROOT = Path(__file__).resolve().parents[3]
REPO_ROOT = SPYVOL_ROOT
OUT_DIR = SPYVOL_ROOT / "data" / "raw" / "fred"


def pull(series: list[str], start: str, end: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for code in series:
        df = fetch_fred(code, start, end).rename_axis("date").reset_index()
        df.columns = ["date", code.lower()]
        path = OUT_DIR / f"{code.lower()}.parquet"
        df.to_parquet(path, index=False)
        print(f"  {code} -> {path.relative_to(REPO_ROOT)} ({len(df)} rows)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    pull(cfg["fred"], cfg["start"], cfg["end"])


if __name__ == "__main__":
    main()
