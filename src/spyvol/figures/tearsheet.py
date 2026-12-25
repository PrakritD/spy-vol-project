"""One-page risk tearsheet for the VRP-carry strategy: STRATEGY.md's risk-desk subsection.

Reads artifacts written by spyvol.carry.backtest and spyvol.carry.risk_tearsheet:
  results/strategy_equity.parquet
  results/strategy_results.json
  results/risk_tearsheet_results.json
Produces:
  results/figures/risk_tearsheet.png
  report/risk_tearsheet.pdf
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SPYVOL_ROOT = Path(__file__).resolve().parents[3]
FIG = SPYVOL_ROOT / "results" / "figures"
REPORT = SPYVOL_ROOT / "report"

GREEN, GREY, RED, BLUE = "#27ae60", "#7f8c8d", "#c0392b", "#2c6fbb"


def dd(curve: pd.Series) -> np.ndarray:
    a = curve.to_numpy()
    return a / np.maximum.accumulate(a) - 1.0


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)

    eq = pd.read_parquet(SPYVOL_ROOT / "results" / "strategy_equity.parquet")
    eq["date"] = pd.to_datetime(eq["date"])
    with (SPYVOL_ROOT / "results" / "strategy_results.json").open() as fh:
        R = json.load(fh)
    with (SPYVOL_ROOT / "results" / "risk_tearsheet_results.json").open() as fh:
        RT = json.load(fh)
    H = R["headline_metrics"]

    fig = plt.figure(figsize=(13.5, 11))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.1, 1.1, 1.3], hspace=0.55, wspace=0.28)

    ax = fig.add_subplot(gs[0, 0])
    ax.plot(eq["date"], eq["carry"], color=GREEN, lw=1.7, label=f"VRP carry (Sharpe {H['sharpe']:.2f})")
    ax.plot(eq["date"], eq["spy_total"], color=GREY, lw=1.1, alpha=0.9, label="Buy-hold SPY")
    ax.set_yscale("log")
    ax.set_ylabel("growth of $1 (log)")
    ax.set_title("Equity", fontsize=11)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax.grid(alpha=0.25, which="both")

    ax = fig.add_subplot(gs[0, 1])
    ax.fill_between(
        eq["date"], dd(eq["carry"]) * 100, 0, color=GREEN, alpha=0.55,
        label=f"VRP carry (maxDD {H['maxdd']*100:.0f}%)",
    )
    ax.plot(eq["date"], dd(eq["spy_total"]) * 100, color=GREY, lw=1.1, label="Buy-hold SPY")
    ax.set_ylabel("drawdown (%)")
    ax.set_title("Drawdown", fontsize=11)
    ax.legend(loc="lower left", fontsize=8, framealpha=0.9)
    ax.grid(alpha=0.25)

    ax = fig.add_subplot(gs[1, 0])
    var_es = RT["var_es"]
    labels = [
        "VaR 99%\n(historical)",
        "ES 99%\n(historical)",
        "VaR 99%\n(Cornish-Fisher)",
        "ES 99%\n(Cornish-Fisher)",
    ]
    vals = [
        var_es["historical"]["var_99_1d"] * 100,
        var_es["historical"]["es_99_1d"] * 100,
        var_es["cornish_fisher"]["var_99_1d"] * 100,
        var_es["cornish_fisher"]["es_99_1d"] * 100,
    ]
    colors = [BLUE, "#1c4e7a", RED, "#7a1f14"]
    bars = ax.bar(range(4), vals, color=colors, alpha=0.9)
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("1-day loss (%)")
    ax.set_title("99% 1-day VaR / Expected Shortfall,\ncarry sleeve daily returns", fontsize=11)
    for b, v in zip(bars, vals, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}%", ha="center", fontsize=8.5)
    ax.grid(alpha=0.25, axis="y")

    ax = fig.add_subplot(gs[1, 1])
    rb = RT["rolling_beta"]
    r = eq["carry"].to_numpy(float)
    r = r / np.concatenate(([1.0], r[:-1])) - 1.0
    m = eq["spy_total"].to_numpy(float)
    m = m / np.concatenate(([1.0], m[:-1])) - 1.0
    win = rb["window_days"]
    cov = pd.Series(r).rolling(win).cov(pd.Series(m))
    var = pd.Series(m).rolling(win).var()
    beta = (cov / var).to_numpy()
    ax.plot(eq["date"], beta, color=BLUE, lw=1.3)
    ax.axhline(rb["mean"], color="k", ls="--", lw=0.9, label=f"mean {rb['mean']:+.2f}")
    ax.set_ylabel(f"rolling {win}d beta vs SPY")
    ax.set_title(f"Rolling beta ({win}d, ~6mo window)", fontsize=11)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)

    ax = fig.add_subplot(gs[2, :])
    ax.axis("off")
    episodes = RT["stress_table"]["episodes"]
    col_labels = ["Scenario", "SPY move", "Strategy move", "Days pk->trough", "% days in-mkt"]
    rows = [
        [
            e["scenario"],
            f"{e['spy_move_pct']:+.1f}%",
            f"{e['strategy_move_pct']:+.1f}%",
            str(e["days_peak_to_trough"]),
            f"{e['pct_days_in_market']:.0f}%",
        ]
        for e in episodes
    ]
    col_widths = [0.34, 0.16, 0.18, 0.18, 0.14]
    tbl = ax.table(
        cellText=rows,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
        colWidths=col_widths,
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.6)
    for (row, col), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_facecolor("#2c3e50")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#f2f2f2" if row % 2 == 0 else "white")
        if col == 0:
            cell.set_text_props(ha="left")
            cell.PAD = 0.02
    ax.set_title(
        "Stress scenarios: SPY total-return drawdowns > 10%, reformatted from "
        "factor_regression_results.json's co-drawdown table",
        fontsize=11,
        pad=14,
    )

    fig.suptitle(
        "Risk tearsheet: VRP-carry strategy (short VIXY in contango), 2011-2026",
        fontsize=13,
        y=0.995,
    )
    png_out = FIG / "risk_tearsheet.png"
    pdf_out = REPORT / "risk_tearsheet.pdf"
    fig.savefig(png_out, dpi=150, bbox_inches="tight")
    fig.savefig(pdf_out, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {png_out}")
    print(f"wrote {pdf_out}")


if __name__ == "__main__":
    main()
