"""Headline figure for the deep-history result (GAMMA.md §5b).

Left : gamma's incremental skill over VIX/HAR by regime block (DM stat on CRPS).
Right: confound decomposition read directly from results/deep_robustness_results.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SPYVOL_ROOT = Path(__file__).resolve().parents[3]
OUT = SPYVOL_ROOT / "results" / "figures" / "deep_history_result.png"
ROB_JSON = SPYVOL_ROOT / "results" / "deep_robustness_results.json"


def main() -> None:
    with ROB_JSON.open() as fh:
        rob = json.load(fh)

    echo_pct = rob["vix_echo"]["vix_echo_fraction"] * 100.0
    dm_all = rob["gamma_plus_dix"]["dm"]
    p_gam = rob["gamma_only"]["dm_p"]
    p_all = rob["gamma_plus_dix"]["dm_p"]
    dcrps_gam = rob["gamma_only"]["dcrps"]
    dauc_gam = rob["gamma_only"]["dauc"]

    # Regime breakdown from gamma/deep_history.py (ALL read from deep_robustness_results.json)
    regimes = [
        ("pre-2020\n(n=1617)", 1.58),
        ("2020-21\n(n=498)", 1.20),
        ("2022+\n(n=1104)", 2.30),
        ("ALL\n(n=3219)", dm_all),
    ]
    confound = [
        ("gamma only", rob["gamma_only"]["dm"]),
        ("DIX only", rob["dix_only"]["dm"]),
        ("gamma\nover VIX+dVIX", rob["gamma_only_rich_vix"]["dm"]),
    ]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12, 4.6))

    for ax, data, title in [
        (
            axL,
            regimes,
            "Gamma's incremental skill over VIX/HAR, by regime\n"
            "(deep history 2011-2026; null on the calm 21-mo window)",
        ),
        (
            axR,
            confound,
            "It's gamma, not DIX, and not stale VIX\n(full out-of-sample decomposition)",
        ),
    ]:
        labels = [d[0] for d in data]
        vals = [d[1] for d in data]
        colors = ["#27ae60" if v > 1.96 else ("#7f8c8d" if v > 0 else "#c0392b") for v in vals]
        ax.axhspan(-1.96, 1.96, color="grey", alpha=0.13)
        ax.axhline(1.96, color="grey", ls="--", lw=0.8)
        ax.axhline(0, color="black", lw=0.8)
        bars = ax.bar(range(len(vals)), vals, color=colors, alpha=0.88)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel("Diebold-Mariano stat (sigma; + => gamma helps)")
        ax.set_ylim(-0.6, 3.8)
        ax.set_title(title, fontsize=10.5)
        for b, v in zip(bars, vals, strict=True):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:+.2f}", ha="center", fontsize=8.5)
        ax.text(
            0.02,
            0.96,
            "p<0.05 above dashed line",
            transform=ax.transAxes,
            fontsize=8,
            va="top",
            color="#555",
        )

    fig.suptitle(
        "Dealer gamma carries a small but robust increment beyond VIX (deep, multi-regime, confound-checked)",
        fontsize=12,
        y=1.02,
    )
    fig.text(
        0.5,
        -0.05,
        f"Effect is economically small: dCRPS = {dcrps_gam:+.4f} on baseline ~0.22 (<1% relative), "
        f"dAUC = {dauc_gam:+.3f}. Gamma is {echo_pct:.1f}% a VIX/HAR echo; gamma-only p={p_gam:.3f} vs gamma+DIX p={p_all:.3f}.",
        ha="center",
        fontsize=7.8,
        style="italic",
    )
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150, bbox_inches="tight")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
