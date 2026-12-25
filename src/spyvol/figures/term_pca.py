"""PCA sizing against the plain gate, before and after the pre-registered cutoff.

Run: python -m spyvol.figures.term_pca
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from spyvol.carry import backtest as S
from spyvol.futures import term_pca as T
from spyvol.futures import term_pca_oos as Q

SPYVOL_ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    p = Q.spliced_panel()
    d = T.build_panel(p, end=Q.END)
    arms = [r[S.TRAIN0:] for r in Q.sleeves(d, p, Q.BASE_SIDE)]
    dates = d["date"].to_numpy()[S.TRAIN0:]
    oos = dates >= Q.SPLICE.to_datetime64()
    res = json.loads(Q.OUT.read_text())["metrics"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, width_ratios=[1, 1.9])
    for ax, mask, title in ((axes[0], ~oos, "Original window, 2010-2013"),
                            (axes[1], oos, "Pre-registered test, 2014-2026")):
        for r, name, color in zip(arms, ("Plain contango gate", "PCA-sized gate"),
                                  ("#5b6770", "#c2410c"), strict=True):
            eq = np.cumprod(1 + r[mask])
            ax.plot(dates[mask], eq, color=color, lw=1.6)
            sharpe = r[mask].mean() / r[mask].std() * np.sqrt(S.ANN)
            ax.annotate(f"{name}\nSharpe {sharpe:.2f}", (dates[mask][-1], eq[-1]), xytext=(6, 0),
                        textcoords="offset points", color=color, fontsize=9, va="center")
        ax.xaxis.set_major_locator(mdates.YearLocator(1 if ax is axes[0] else 2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_title(title, loc="left", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        ax.margins(x=0.01)
    assert abs(sharpe - res["pca_sized_gate"]["sharpe"]) < 1e-9
    axes[0].set_ylabel("Growth of 1, excess of cash, net of costs")
    fig.tight_layout(w_pad=2)
    fig.savefig(SPYVOL_ROOT / "results/figures/term_pca_oos.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
