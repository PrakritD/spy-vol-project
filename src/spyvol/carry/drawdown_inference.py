"""Bootstrap inference for the drawdown edge of the VRP-carry strategy.

Runs a paired Politis-Romano stationary bootstrap (geometric block lengths, wrap-around)
on the carry and SPY excess-return streams to put 95% CIs on Calmar, dCalmar, and dmaxDD.

Run: python -m spyvol.carry.drawdown_inference
Output: results/drawdown_inference_results.json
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
OUT_PATH = SPYVOL_ROOT / "results" / "drawdown_inference_results.json"

N_DRAWS = 5000
SEED = 7
MAIN_BLOCK = 90
SENSITIVITY_BLOCKS = (15, 180)
DD_THRESHOLD = -0.25
CHUNK = 500

CAVEAT = (
    "Bootstrap paths scramble regime ordering; resampled maxDD/Calmar draws measure "
    "the dispersion of drawdown risk under exchangeable-block resampling, not a "
    "forecast of the next realized drawdown."
)


def load_returns() -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Daily excess returns for the carry sleeve and SPY from the equity curves."""
    df = pd.read_parquet(EQUITY_PATH)
    dates = pd.DatetimeIndex(df["date"])
    out = []
    for col in ("carry", "spy_excess"):
        eq = df[col].to_numpy(float)
        r = eq / np.concatenate(([1.0], eq[:-1])) - 1.0
        out.append(r)
    return out[0], out[1], dates


def run_bootstrap(
    r_carry: np.ndarray, r_spy: np.ndarray, mean_block: float, n_draws: int, seed: int
) -> dict:
    n = len(r_carry)
    rng = np.random.default_rng([seed, int(mean_block)])
    acc: dict[str, list[np.ndarray]] = {}
    for lo in range(0, n_draws, CHUNK):
        idx = stationary_bootstrap_indices(n, min(CHUNK, n_draws - lo), mean_block, rng)
        mc = path_metrics(r_carry[idx])
        ms = path_metrics(r_spy[idx])
        for k, v in mc.items():
            acc.setdefault(f"carry_{k}", []).append(v)
        for k, v in ms.items():
            acc.setdefault(f"spy_{k}", []).append(v)
    d = {k: np.concatenate(v) for k, v in acc.items()}
    d_calmar = d["carry_calmar"] - d["spy_calmar"]
    d_maxdd = d["carry_maxdd"] - d["spy_maxdd"]
    d_sharpe = d["carry_sharpe"] - d["spy_sharpe"]
    return {
        "mean_block_days": mean_block,
        "n_draws": n_draws,
        "carry_calmar_ci95": ci(d["carry_calmar"]),
        "spy_calmar_ci95": ci(d["spy_calmar"]),
        "delta_calmar_ci95": ci(d_calmar),
        "delta_calmar_median": float(np.median(d_calmar)),
        "carry_maxdd_ci95": ci(d["carry_maxdd"]),
        "spy_maxdd_ci95": ci(d["spy_maxdd"]),
        "delta_maxdd_ci95": ci(d_maxdd),
        "delta_maxdd_median": float(np.median(d_maxdd)),
        "carry_sharpe_ci95": ci(d["carry_sharpe"]),
        "delta_sharpe_ci95": ci(d_sharpe),
        "p_carry_calmar_gt_spy": float((d_calmar > 0).mean()),
        "p_carry_maxdd_shallower": float((d_maxdd > 0).mean()),
        "p_carry_maxdd_worse_than_-25pct": float((d["carry_maxdd"] < DD_THRESHOLD).mean()),
    }


def main() -> None:
    r_carry, r_spy, dates = load_returns()
    point = {
        "carry": sample_metrics(r_carry),
        "spy_excess": sample_metrics(r_spy),
    }
    point["delta_calmar"] = point["carry"]["calmar"] - point["spy_excess"]["calmar"]
    point["delta_maxdd"] = point["carry"]["maxdd"] - point["spy_excess"]["maxdd"]

    results = {
        "method": (
            "Paired Politis-Romano stationary bootstrap (geometric block lengths, "
            "wrap-around); the same resampled date indices are applied to both the "
            "carry and SPY excess-return streams, so every draw is a paired comparison."
        ),
        "caveat": CAVEAT,
        "data": {
            "source": "results/strategy_equity.parquet",
            "columns": ["carry", "spy_excess"],
            "n_days": len(r_carry),
            "start": str(dates[0].date()),
            "end": str(dates[-1].date()),
        },
        "seed": SEED,
        "point_estimates": point,
        "main": run_bootstrap(r_carry, r_spy, MAIN_BLOCK, N_DRAWS, SEED),
        "sensitivity": {
            str(b): run_bootstrap(r_carry, r_spy, b, N_DRAWS, SEED)
            for b in SENSITIVITY_BLOCKS
        },
    }

    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")

    pt_c, pt_s = point["carry"], point["spy_excess"]
    print(f"Data: {results['data']['start']} .. {results['data']['end']}  "
          f"({results['data']['n_days']} days)  draws={N_DRAWS}  seed={SEED}")
    print(f"Point: carry Calmar {pt_c['calmar']:.2f}  maxDD {pt_c['maxdd']:.1%}   "
          f"SPY Calmar {pt_s['calmar']:.2f}  maxDD {pt_s['maxdd']:.1%}\n")
    hdr = (f"{'block':>6} {'carry Calmar 95% CI':>22} {'dCalmar 95% CI':>20} "
           f"{'dmaxDD 95% CI':>20} {'P(dCal>0)':>10} {'P(shallower)':>13} {'P(DD<-25%)':>11}")
    print(hdr)
    print("-" * len(hdr))
    for label, res in [("90", results["main"]),
                       ("15", results["sensitivity"]["15"]),
                       ("180", results["sensitivity"]["180"])]:
        cc = res["carry_calmar_ci95"]
        dc = res["delta_calmar_ci95"]
        dm = res["delta_maxdd_ci95"]
        print(f"{label:>6} {f'[{cc[0]:.2f}, {cc[1]:.2f}]':>22} "
              f"{f'[{dc[0]:.2f}, {dc[1]:.2f}]':>20} "
              f"{f'[{dm[0]:+.1%}, {dm[1]:+.1%}]':>20} "
              f"{res['p_carry_calmar_gt_spy']:>10.3f} "
              f"{res['p_carry_maxdd_shallower']:>13.3f} "
              f"{res['p_carry_maxdd_worse_than_-25pct']:>11.3f}")
    print(f"\nCaveat: {CAVEAT}")
    print(f"Wrote {OUT_PATH.relative_to(SPYVOL_ROOT)}")


__all__ = ["ANN", "ci", "load_returns", "path_metrics", "run_bootstrap", "sample_metrics", "stationary_bootstrap_indices"]


if __name__ == "__main__":
    main()
