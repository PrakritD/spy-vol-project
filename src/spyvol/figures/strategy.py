"""Headline + research figures for the VRP-carry strategy (STRATEGY.md).

Reads artifacts written by spyvol.carry.backtest:
  results/strategy_equity.parquet  (equity curves + in-market flag + VIX/VIX3M)
  results/strategy_results.json    (metrics, ladder, attribution, robustness, event_windows)
Produces:
  results/figures/strategy_hero.png      (README hero: equity + drawdown)
  results/figures/strategy_headline.png  (2x2: equity / drawdown / blowup-dodge / borrow)
  results/figures/strategy_research.png  (construction ladder + signal attribution)
  results/rolling_metrics_results.json   (rolling 756-day Sharpe/Calmar summary quoted in STRATEGY.md)

The strategy's durable edge is drawdown control (Calmar 0.53 vs SPY 0.36); titles and panels
cite metrics verbatim from strategy_results.json.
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

GREEN, GREY, RED, BLUE = "#27ae60", "#7f8c8d", "#c0392b", "#2c6fbb"
WIN = 756  # ~3 trading years


def dd(curve: pd.Series) -> np.ndarray:
    a = curve.to_numpy()
    return a / np.maximum.accumulate(a) - 1.0


def recover_returns(equity: pd.Series) -> np.ndarray:
    """Same convention as the notebook reconciliation cell: curve base = 1.0."""
    e = equity.to_numpy()
    return e / np.concatenate([[1.0], e[:-1]]) - 1.0


def rolling_sharpe(r: np.ndarray, win: int) -> np.ndarray:
    s = pd.Series(r)
    return (s.rolling(win).mean() / s.rolling(win).std() * np.sqrt(252)).to_numpy()


def _window_calmar(w: np.ndarray) -> float:
    e = np.cumprod(1 + w)
    mdd = (e / np.maximum.accumulate(e) - 1.0).min()
    cagr = e[-1] ** (252 / len(w)) - 1.0
    return cagr / abs(mdd) if mdd < 0 else np.nan


def rolling_calmar(r: np.ndarray, win: int) -> np.ndarray:
    return pd.Series(r).rolling(win).apply(_window_calmar, raw=True).to_numpy()


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    eq = pd.read_parquet(SPYVOL_ROOT / "results" / "strategy_equity.parquet")
    eq["date"] = pd.to_datetime(eq["date"])
    with (SPYVOL_ROOT / "results" / "strategy_results.json").open() as fh:
        R = json.load(fh)
    with (SPYVOL_ROOT / "results" / "factor_regression_results.json").open() as fh:
        FACTOR = json.load(fh)

    H = R["headline_metrics"]
    SPYx = R["benchmarks"]["buy-hold SPY (excess)"]

    # =================== FIGURE 0: README hero ===================
    fig, (axE, axD) = plt.subplots(
        2, 1, figsize=(11, 7.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )

    axE.plot(eq["date"], eq["carry"], color=GREEN, lw=2.2, label="Short VIXY in contango")
    axE.plot(eq["date"], eq["spy_excess"], color=GREY, lw=1.4, alpha=0.85, label="Buy-and-hold SPY")
    axE.set_yscale("log")
    axE.set_ylabel("growth of $1, excess of cash (log)", fontsize=11)
    axE.legend(loc="upper left", fontsize=11, framealpha=0.9)
    axE.grid(alpha=0.25, which="both")
    axE.set_title(
        f"Shallower drawdowns, lower return: Sharpe {H['sharpe']:.2f} against {SPYx['sharpe']:.2f} for SPY",
        fontsize=15,
        fontweight="bold",
        pad=12,
    )

    axD.fill_between(eq["date"], dd(eq["carry"]) * 100, 0, color=GREEN, alpha=0.55)
    axD.plot(eq["date"], dd(eq["spy_excess"]) * 100, color=GREY, lw=1.2)
    axD.set_ylabel("drawdown (%)", fontsize=11)
    axD.grid(alpha=0.25)

    for ep in FACTOR["co_drawdowns"]:
        if "2018-01" in ep["spy_peak"]:
            label, xdate = "Volmageddon", ep["spy_peak"]
        elif "2020-02" in ep["spy_peak"]:
            label, xdate = "COVID crash", ep["spy_peak"]
        else:
            continue
        for a in (axE, axD):
            a.axvline(pd.Timestamp(xdate), color=RED, ls="--", lw=1.0, alpha=0.6)
        axD.text(
            pd.Timestamp(xdate),
            axD.get_ylim()[0] * 0.92,
            label,
            color=RED,
            fontsize=8.5,
            rotation=90,
            va="bottom",
            ha="right",
            alpha=0.85,
        )

    fig.tight_layout()
    hero_path = FIG / "strategy_hero.png"
    fig.savefig(hero_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", hero_path)

    # =================== FIGURE 1: 2x2 headline dashboard ===================
    fig, ax = plt.subplots(2, 2, figsize=(13.5, 9))

    a = ax[0, 0]
    a.plot(
        eq["date"], eq["carry"], color=GREEN, lw=1.9,
        label=f"VRP carry (Sharpe {H['sharpe']:.2f}, maxDD {H['maxdd']*100:.0f}%)",
    )
    a.plot(
        eq["date"], eq["spy_excess"], color=GREY, lw=1.3, alpha=0.9,
        label=f"Buy-hold SPY (Sharpe {SPYx['sharpe']:.2f}, maxDD {SPYx['maxdd']*100:.0f}%)",
    )
    a.plot(eq["date"], eq["constant"], color=RED, lw=1.0, alpha=0.65, label="Unfiltered constant short")
    a.set_yscale("log")
    a.set_ylabel("growth of $1, excess of cash (log)")
    a.set_title(
        f"Growth: {H['final_equity']:.1f}x with the filter, "
        f"{eq['constant'].iloc[-1]:.1f}x without it,\n{eq['spy_excess'].iloc[-1]:.1f}x for SPY",
        fontsize=10.5,
    )
    a.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    a.grid(alpha=0.25, which="both")

    a = ax[0, 1]
    a.fill_between(
        eq["date"], dd(eq["carry"]) * 100, 0, color=GREEN, alpha=0.55,
        label=f"VRP carry (maxDD {H['maxdd']*100:.0f}%)",
    )
    a.plot(
        eq["date"], dd(eq["spy_excess"]) * 100, color=GREY, lw=1.2,
        label=f"Buy-hold SPY (maxDD {SPYx['maxdd']*100:.0f}%)",
    )
    a.set_ylabel("drawdown (%)")
    a.set_title(
        f"Drawdown: {H['maxdd']*100:.0f}% vs SPY {SPYx['maxdd']*100:.0f}%\n"
        f"Calmar {H['calmar']:.2f} vs {SPYx['calmar']:.2f} (under half the depth)",
        fontsize=10.5,
    )
    a.legend(loc="lower left", fontsize=9, framealpha=0.9)
    a.grid(alpha=0.25)

    # (1,0) blowup dodging read directly from strategy_results.json event_windows
    a = ax[1, 0]
    ev_src = R["event_windows"]
    event_specs = [
        ("Volmageddon\n2018", "Volmageddon 2018"),
        ("COVID\n2020", "COVID crash 2020"),
        ("2022\nbear", "2022 bear"),
    ]
    events = [
        (lbl, ev_src[key]["strategy_ret"] * 100.0, ev_src[key]["long_vixy_ret"] * 100.0)
        for lbl, key in event_specs
    ]
    x = np.arange(len(events))
    w = 0.38
    a.bar(x - w / 2, [e[1] for e in events], w, color=GREEN, label="strategy P&L")
    a.bar(x + w / 2, [e[2] for e in events], w, color=RED, alpha=0.75, label="long-VIXY move")
    a.axhline(0, color="k", lw=0.8)
    a.set_xticks(x)
    a.set_xticklabels([e[0] for e in events], fontsize=9)
    a.set_ylabel("% over event window")
    a.set_title("Volatility spikes: the filter flattens into\nbackwardation, then re-enters", fontsize=10.5)
    for xi, (_, s, lv) in zip(x, events, strict=True):
        a.text(xi - w / 2, s + (5 if s > 0 else -11), f"{s:+.0f}", ha="center", fontsize=8)
        a.text(xi + w / 2, lv + 6, f"{lv:+.0f}", ha="center", fontsize=8)
    a.legend(fontsize=9)
    a.grid(alpha=0.25, axis="y")

    a = ax[1, 1]
    cb = R["cost_borrow_sharpe"]
    bx = [int(k.replace("pct", "")) for k in cb]
    by = list(cb.values())
    a.plot(bx, by, "o-", color=GREEN, lw=1.8, label="carry Sharpe")
    a.axhline(SPYx["sharpe"], color=GREY, ls="--", lw=1.1, label=f"SPY Sharpe (excess {SPYx['sharpe']:.2f})")
    a.axvline(3, color=BLUE, ls=":", lw=1.0)
    a.text(3.2, 0.42, "headline\n3%/yr", fontsize=7.5, color=BLUE)
    a.set_xlabel("VIXY borrow fee (%/yr), the binding cost")
    a.set_ylabel("Sharpe (@10bps spread)")
    a.set_title(
        "Borrow sensitivity: the carry stays profitable and the\n"
        "drawdown edge over SPY holds past 20%/yr borrow",
        fontsize=10.5,
    )
    a.legend(fontsize=8.5, loc="upper right")
    a.grid(alpha=0.25)

    fig.suptitle(
        "Short-vol VRP carry (short VIXY only in contango): 2011-2026, net of costs+borrow, every blowup in-sample\n"
        f"{H['cagr']*100:.1f}%/yr at Calmar {H['calmar']:.2f} and a {H['maxdd']*100:.0f}% drawdown, under half of "
        f"SPY's {SPYx['maxdd']*100:.0f}% (Calmar {SPYx['calmar']:.2f}) through Volmageddon and COVID",
        fontsize=12,
        y=1.0,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    head_path = FIG / "strategy_headline.png"
    fig.savefig(head_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", head_path)

    # =================== FIGURE 2: ladder + signal attribution ===================
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 5))

    ladder = R["ladder"]
    order = [
        "1. constant short (no controls)",
        "2. + vol-targeting (no filter)",
        "3. + CONTANGO FILTER  <<HEADLINE",
        "   alt: continuous roll-yield",
        "4. + extra signal gates (full)",
    ]
    short = ["constant\nshort", "+ vol-\ntargeting", "+ CONTANGO\nFILTER", "alt: roll-\nyield", "+ extra\ngates"]
    sh = [ladder[k]["sharpe"] for k in order]
    cols = [GREEN if "CONTANGO" in k else (BLUE if "roll" in k else GREY) for k in order]
    b = axL.bar(range(len(sh)), sh, color=cols, alpha=0.9)
    axL.set_xticks(range(len(short)))
    axL.set_xticklabels(short, fontsize=8.5)
    axL.set_ylabel("Sharpe (full sample, net)")
    axL.axhline(SPYx["sharpe"], color="k", ls="--", lw=0.9)
    axL.text(0.02, SPYx["sharpe"] + 0.012, f"SPY Sharpe {SPYx['sharpe']:.2f}", fontsize=8, color="#333")
    axL.set_title(
        "Construction ladder: the contango filter is the lever\n"
        "it doubles Calmar and halves drawdown; extra gates only cost carry",
        fontsize=11,
    )
    for bi, v in zip(b, sh, strict=True):
        axL.text(bi.get_x() + bi.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", fontsize=8.5)
    axL.set_ylim(0, max(max(sh), SPYx["sharpe"]) * 1.18)

    attrib = R["addon_attrib"]
    feats = ["gamma", "vvix", "vix_z", "liquidity"]
    dcal = [attrib[f]["calmar"] - H["calmar"] for f in feats]
    b2 = axR.barh(range(len(feats)), dcal, color=[GREEN if v > 0 else RED for v in dcal], alpha=0.9)
    axR.axvline(0, color="k", lw=0.9)
    axR.set_yticks(range(len(feats)))
    axR.set_yticklabels([f"+ {f}" for f in feats], fontsize=9.5)
    axR.set_xlabel("delta Calmar vs the filter-only headline")
    axR.set_title(
        "Signal attribution (add-one): no overlay improves on the\n"
        "filter; gamma is null, consistent with GAMMA.md (97.8% VIX echo)",
        fontsize=11,
    )
    for bi, v in zip(b2, dcal, strict=True):
        axR.text(0.004, bi.get_y() + bi.get_height() / 2, f"{v:+.2f}", va="center", ha="left", fontsize=8.5, color="#333")
    axR.set_xlim(min(dcal) * 1.25, 0.03)
    axR.invert_yaxis()

    fig.suptitle(
        "Research depth: the term-structure filter carries the edge; vol-targeting, gamma, and extra gates do not",
        fontsize=12,
        y=1.02,
    )
    fig.text(
        0.5,
        -0.04,
        f"Net of 10bps + 3%/yr borrow. Deflated Sharpe {R['dsr']['range'][0]:.2f}-{R['dsr']['range'][1]:.2f} "
        f"over {R['dsr']['n_trials']} variants; bootstrap P(SR<=0)={R['bootstrap_ci_vs0'][2]:.3f} vs zero. "
        "SPY-timing sleeve is a null (OOS AUC 0.51).",
        ha="center",
        fontsize=8,
        style="italic",
    )
    fig.tight_layout()
    res_path = FIG / "strategy_research.png"
    fig.savefig(res_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", res_path)

    # =================== Rolling 3y Sharpe / Calmar summary JSON (cited in STRATEGY.md) ===================
    r_carry_full = recover_returns(eq["carry"])
    r_spyx_full = recover_returns(eq["spy_excess"])
    roll_sh_carry = rolling_sharpe(r_carry_full, WIN)
    roll_cal_carry = rolling_calmar(r_carry_full, WIN)
    roll_cal_spyx = rolling_calmar(r_spyx_full, WIN)

    valid_sh = roll_sh_carry[~np.isnan(roll_sh_carry)]
    valid_cal_c = roll_cal_carry[~np.isnan(roll_cal_carry)]
    valid_cal_s = roll_cal_spyx[~np.isnan(roll_cal_spyx)]
    n_common = min(len(valid_cal_c), len(valid_cal_s))
    rolling_summary = {
        "window_days": WIN,
        "n_windows": len(valid_sh),
        "rolling_sharpe_carry": {
            "min": float(valid_sh.min()),
            "median": float(np.median(valid_sh)),
            "max": float(valid_sh.max()),
            "pct_positive": float((valid_sh > 0).mean()),
        },
        "rolling_calmar_carry_gt_spy_pct": float(
            (valid_cal_c[-n_common:] > valid_cal_s[-n_common:]).mean()
        ),
    }
    roll_path = SPYVOL_ROOT / "results" / "rolling_metrics_results.json"
    with roll_path.open("w") as f:
        json.dump(rolling_summary, f, indent=2)
    print("wrote", roll_path)


if __name__ == "__main__":
    main()
