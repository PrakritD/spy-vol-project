"""Capacity check for the VRP-carry strategy (STRATEGY.md §5).

The strategy trades VIXY at 0.2x book notional (``NOTIONAL`` in carry/backtest.py); a flip
(contango <-> backwardation) moves the whole 0.2x book through the market. Compares that flip
size against VIXY's dollar ADV across representative book sizes.

Run: python -m spyvol.carry.capacity -> results/capacity_results.json
"""

from __future__ import annotations

import json
from pathlib import Path

from spyvol.carry.backtest import NOTIONAL, load_panel

SPYVOL_ROOT = Path(__file__).resolve().parents[3]
FLIP_FRACTION = NOTIONAL
BOOK_SIZES = [1_000_000, 10_000_000, 50_000_000]


def main() -> None:
    d = load_panel()
    dollar_vol = d["vixy_vol"] * d["vixy_adj"]
    adv_21d = dollar_vol.rolling(21).median()
    typical_adv = float(adv_21d.median())
    recent_adv = float(adv_21d.dropna().iloc[-1])

    with (SPYVOL_ROOT / "results/execution_lag_results.json").open() as fh:
        flips = json.load(fh)["flips"]

    table = []
    for book in BOOK_SIZES:
        flip_dollars = FLIP_FRACTION * book
        table.append({
            "book_usd": book,
            "flip_trade_usd": flip_dollars,
            "flip_pct_of_typical_adv": flip_dollars / typical_adv,
            "flip_pct_of_recent_adv": flip_dollars / recent_adv,
        })

    out = {
        "note": "adjusted-close x share volume is an approximation for dollar ADV (no VWAP data free)",
        "vixy_dollar_adv": {"typical_21d_median": typical_adv, "most_recent_21d_median": recent_adv},
        "flip_fraction_of_book": FLIP_FRACTION,
        "flips_per_year": flips["per_year"],
        "capacity_table": table,
    }
    with (SPYVOL_ROOT / "results/capacity_results.json").open("w") as f:
        json.dump(out, f, indent=2)

    print(f"VIXY dollar ADV: typical (full-sample median of 21d rolling median) "
          f"${typical_adv:,.0f}, most recent ${recent_adv:,.0f}")
    print(f"{'book':>12s} {'flip trade':>14s} {'% typical ADV':>14s} {'% recent ADV':>14s}")
    for row in table:
        print(f"${row['book_usd']:>10,.0f} ${row['flip_trade_usd']:>12,.0f} "
              f"{row['flip_pct_of_typical_adv']*100:>13.2f}% {row['flip_pct_of_recent_adv']*100:>13.2f}%")
    print("saved results/capacity_results.json")


if __name__ == "__main__":
    main()
