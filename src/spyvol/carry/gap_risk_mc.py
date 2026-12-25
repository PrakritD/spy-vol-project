"""Regime-conditional Monte Carlo for the carry sleeve's residual gap risk.

Single-series Politis-Romano stationary block bootstrap over the carry sleeve's historical
(date, return, inmkt) sequence to estimate P(maxDD worse than -20% / -25% / -30%) over a
full backtest-length horizon.

Run: python -m spyvol.carry.gap_risk_mc
Output: results/gap_risk_mc_results.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from spyvol._stats import (
    ANN,
    path_metrics,
    sample_metrics,
    stationary_bootstrap_indices,
)
from spyvol._stats import (
    ci95 as ci,
)

SPYVOL_ROOT = Path(__file__).resolve().parents[3]
REPO_ROOT = SPYVOL_ROOT
EQUITY_PATH = SPYVOL_ROOT / "results" / "strategy_equity.parquet"
OUT_PATH = SPYVOL_ROOT / "results" / "gap_risk_mc_results.json"

N_DRAWS = 5000
SEED = 7
MAIN_BLOCK = 90
SENSITIVITY_BLOCKS = (30, 180)
DD_THRESHOLDS = (-0.20, -0.25, -0.30)
CHUNK = 500

CAVEAT = (
    "Bootstrap paths scramble the ordering of historical blocks, so resampled maxDD draws "
    "measure the dispersion of the carry sleeve's own drawdown risk under exchangeable-block "
    "resampling of its own history, not a forecast of the next realized drawdown."
)


def load_carry_series() -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Daily carry-sleeve returns and contango-gate regime label from the equity curves."""
    df = pd.read_parquet(EQUITY_PATH)
    dates = pd.DatetimeIndex(df["date"])
    eq = df["carry"].to_numpy(float)
    r = eq / np.concatenate(([1.0], eq[:-1])) - 1.0
    inmkt = df["inmkt"].to_numpy(float)
    return r, inmkt, dates


def run_bootstrap(
    r: np.ndarray, inmkt: np.ndarray, mean_block: float, n_draws: int, seed: int
) -> dict:
    n = len(r)
    rng = np.random.default_rng([seed, int(mean_block)])
    maxdd_parts: list[np.ndarray] = []
    sharpe_parts: list[np.ndarray] = []
    calmar_parts: list[np.ndarray] = []
    inmkt_frac_parts: list[np.ndarray] = []
    for lo in range(0, n_draws, CHUNK):
        idx = stationary_bootstrap_indices(n, min(CHUNK, n_draws - lo), mean_block, rng)
        m = path_metrics(r[idx])
        maxdd_parts.append(m["maxdd"])
        sharpe_parts.append(m["sharpe"])
        calmar_parts.append(m["calmar"])
        inmkt_frac_parts.append(inmkt[idx].mean(axis=1))
    maxdd = np.concatenate(maxdd_parts)
    sharpe = np.concatenate(sharpe_parts)
    calmar = np.concatenate(calmar_parts)
    inmkt_frac = np.concatenate(inmkt_frac_parts)
    return {
        "mean_block_days": mean_block,
        "n_draws": n_draws,
        "maxdd_ci95": ci(maxdd),
        "maxdd_median": float(np.median(maxdd)),
        "maxdd_mean": float(np.mean(maxdd)),
        "sharpe_ci95": ci(sharpe),
        "calmar_ci95": ci(calmar),
        "mean_inmkt_fraction": float(np.mean(inmkt_frac)),
        "p_maxdd_worse_than_-20pct": float((maxdd < DD_THRESHOLDS[0]).mean()),
        "p_maxdd_worse_than_-25pct": float((maxdd < DD_THRESHOLDS[1]).mean()),
        "p_maxdd_worse_than_-30pct": float((maxdd < DD_THRESHOLDS[2]).mean()),
    }


def main() -> None:
    r, inmkt, dates = load_carry_series()
    point = sample_metrics(r)
    point["inmkt_fraction"] = float(np.mean(inmkt))

    results = {
        "method": (
            "Single-series Politis-Romano stationary bootstrap (geometric block lengths, "
            "wrap-around) over the carry sleeve's own historical (date, return, inmkt) "
            "sequence; blocks are contiguous historical stretches, so each resampled block "
            "keeps its historical return and contango-gate regime label paired."
        ),
        "caveat": CAVEAT,
        "data": {
            "source": "results/strategy_equity.parquet",
            "columns": ["carry", "inmkt"],
            "n_days": len(r),
            "start": str(dates[0].date()),
            "end": str(dates[-1].date()),
        },
        "seed": SEED,
        "point_estimate": point,
        "main": run_bootstrap(r, inmkt, MAIN_BLOCK, N_DRAWS, SEED),
        "sensitivity": {
            str(b): run_bootstrap(r, inmkt, b, N_DRAWS, SEED)
            for b in SENSITIVITY_BLOCKS
        },
    }

    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")

    print(f"Data: {results['data']['start']} .. {results['data']['end']}  "
          f"({results['data']['n_days']} days)  draws={N_DRAWS}  seed={SEED}")
    print(f"Point: carry maxDD {point['maxdd']:.1%}  Sharpe {point['sharpe']:.2f}  "
          f"Calmar {point['calmar']:.2f}  in-market fraction {point['inmkt_fraction']:.1%}\n")
    hdr = (f"{'block':>6} {'maxDD 95% CI':>18} {'median maxDD':>13} {'P(DD<-20%)':>11} "
           f"{'P(DD<-25%)':>11} {'P(DD<-30%)':>11} {'mean in-mkt frac':>17}")
    print(hdr)
    print("-" * len(hdr))
    for label, res in [("30", results["sensitivity"]["30"]),
                       ("90", results["main"]),
                       ("180", results["sensitivity"]["180"])]:
        dd = res["maxdd_ci95"]
        print(f"{label:>6} {f'[{dd[0]:.1%}, {dd[1]:.1%}]':>18} "
              f"{res['maxdd_median']:>13.1%} "
              f"{res['p_maxdd_worse_than_-20pct']:>11.3f} "
              f"{res['p_maxdd_worse_than_-25pct']:>11.3f} "
              f"{res['p_maxdd_worse_than_-30pct']:>11.3f} "
              f"{res['mean_inmkt_fraction']:>17.1%}")
    print(f"\nCaveat: {CAVEAT}")
    print(f"Wrote {OUT_PATH.relative_to(SPYVOL_ROOT)}")


__all__ = ["ANN", "ci", "load_carry_series", "path_metrics", "run_bootstrap", "sample_metrics", "stationary_bootstrap_indices"]


if __name__ == "__main__":
    main()
