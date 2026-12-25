"""Figure for FORECASTING.md.

Reads results/forecast_bench_results.json (written by spyvol.forecasting.benchmark).
Produces results/figures/forecast_bench.png: per-model mean CRPS with 95% CI, one panel
per regime block (overall / pre2020 / 2020-21 / 2022+). Lower is better.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SPYVOL_ROOT = Path(__file__).resolve().parents[3]
FIG = SPYVOL_ROOT / "results" / "figures"

MODELS = ["har", "har_vix", "mlp", "qgb"]
LABELS = {"har": "HAR", "har_vix": "HAR+VIX", "mlp": "MLP", "qgb": "Quantile GBM"}
COLORS = {"har": "#7f8c8d", "har_vix": "#2c6fbb", "mlp": "#c0392b", "qgb": "#27ae60"}
BLOCKS = ["overall", "pre2020", "2020-21", "2022+"]
BLOCK_LABELS = {"overall": "Overall", "pre2020": "Pre-2020", "2020-21": "2020-21", "2022+": "2022+"}


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    with (SPYVOL_ROOT / "results" / "forecast_bench_results.json").open() as fh:
        R = json.load(fh)

    fig, axes = plt.subplots(1, 4, figsize=(14, 4.2), sharey=False)

    for ax, blk in zip(axes, BLOCKS, strict=True):
        stats = R["models_by_era"][blk]
        means = [stats[m]["mean_crps"] for m in MODELS]
        los = [stats[m]["mean_crps"] - stats[m]["crps_ci95"][0] for m in MODELS]
        his = [stats[m]["crps_ci95"][1] - stats[m]["mean_crps"] for m in MODELS]
        x = np.arange(len(MODELS))
        ax.bar(
            x,
            means,
            yerr=[los, his],
            capsize=4,
            color=[COLORS[m] for m in MODELS],
            alpha=0.9,
        )
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[m] for m in MODELS], rotation=30, ha="right", fontsize=8.5)
        ax.set_title(f"{BLOCK_LABELS[blk]}  (n={stats['qgb']['n']})", fontsize=10)
        ax.grid(alpha=0.25, axis="y")
        if blk == "overall":
            ax.set_ylabel("mean CRPS (lower is better)")

    fig.suptitle(
        "Next-day RV forecast: gradient boosting does not beat HAR+VIX in any period\n"
        "and a small neural network is worse; all scored on the same quantile grid",
        fontsize=11.5,
    )
    fig.text(
        0.5,
        -0.02,
        "95% CI from Newey-West SE of the mean CRPS. Common evaluation window across all "
        "four models (n given per panel).",
        ha="center",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout()
    out = FIG / "forecast_bench.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
