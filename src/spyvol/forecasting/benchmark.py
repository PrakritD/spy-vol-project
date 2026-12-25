"""FORECASTING.md: walk-forward probabilistic volatility forecasting benchmark.

Target: next-day log realized volatility (Yang-Zhang RV). Baselines are HAR (Corsi 2009)
and HAR+VIX-family; challengers are quantile gradient boosting and a small MLP. All are scored
by CRPS on one 11-point quantile grid; point forecasts get a causal 63-day residual sigma. Expanding walk-forward, monthly refit, 5-day embargo, train-only
standardization.

Run: python -m spyvol.forecasting.benchmark
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor

from spyvol._stats import cw_test, dm_test, newey_west_mean_var
from spyvol.carry.backtest import build_signals, load_panel

SPYVOL_ROOT = Path(__file__).resolve().parents[3]
REPO_ROOT = SPYVOL_ROOT

TRAIN0 = 504          # ~2y initial train, matches ml_size_positions/timing_positions
REFIT_EVERY = 21      # monthly refit
EMBARGO = 5           # purge/embargo days between train end and prediction
SIGMA_WINDOW = 63     # trailing residuals used for the rolling-variance CRPS sigma
SIGMA_MIN_PERIODS = 21
QUANTILES = np.array([0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95])
GBM_N_ESTIMATORS = 60
GBM_MAX_DEPTH = 2
MLP_HIDDEN = (8,)
SEED = 7

HAR_FEATS = ["har_d", "har_w", "har_m"]
VIX_FEATS = ["har_d", "har_w", "har_m", "vix_l", "t_30_90", "vvix_l"]


def add_forecast_columns(d: pd.DataFrame) -> pd.DataFrame:
    """Add lagged ``vvix_l`` and next-day log-RV ``target`` to a ``build_signals`` panel."""
    d = d.copy()
    d["vvix_l"] = d["vvix"].shift(1)
    d["target"] = np.log(d["rv"].clip(lower=1e-6))
    return d


def build_panel() -> pd.DataFrame:
    """Reuse the flagship panel + HAR/VIX feature construction."""
    return add_forecast_columns(build_signals(load_panel()))


def _rolling_sigma(
    y: np.ndarray,
    pred: np.ndarray,
    window: int = SIGMA_WINDOW,
    min_periods: int = SIGMA_MIN_PERIODS,
) -> np.ndarray:
    """Causal rolling std of PAST residuals only (``shift(1)`` before ``.rolling``)."""
    resid = pd.Series(y - pred)
    return resid.shift(1).rolling(window, min_periods=min_periods).std().to_numpy()


def _pinball(y: np.ndarray, q_hat: np.ndarray, tau: np.ndarray) -> np.ndarray:
    diff = y - q_hat
    return np.where(diff >= 0, tau * diff, (tau - 1) * diff)


def grid_crps(y: np.ndarray, pred: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """CRPS of a Gaussian forecast on the same QUANTILES grid that scores the GBM.

    The grid average sits below the closed form, so mixing the two favors the GBM.
    """
    q_hat = pred[:, None] + sigma[:, None] * norm.ppf(QUANTILES)[None, :]
    return 2.0 * _pinball(y[:, None], q_hat, QUANTILES[None, :]).mean(axis=1)


def wf_ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Expanding walk-forward OLS point forecast used for HAR and HAR+VIX."""
    n = len(y)
    pred = np.full(n, np.nan)
    valid = ~np.isnan(X).any(1) & ~np.isnan(y)
    for start in range(TRAIN0, n, REFIT_EVERY):
        end = min(start + REFIT_EVERY, n)
        tr = valid[: start - EMBARGO]
        Xtr, ytr = X[: start - EMBARGO][tr], y[: start - EMBARGO][tr]
        if len(ytr) < 100:
            continue
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd[sd == 0] = 1.0
        A = np.column_stack([np.ones(len(ytr)), (Xtr - mu) / sd])
        beta, *_ = np.linalg.lstsq(A, ytr, rcond=None)
        blk_ok = valid[start:end]
        if blk_ok.any():
            Xblk = (X[start:end][blk_ok] - mu) / sd
            pred[start:end][blk_ok] = beta[0] + Xblk @ beta[1:]
    return pred


def _fit_mlp_block(
    X: np.ndarray,
    y: np.ndarray,
    valid: np.ndarray,
    start: int,
    end: int,
    hidden: tuple[int, ...],
    seed: int,
) -> tuple[int, int, np.ndarray | None, np.ndarray | None, int]:
    tr = valid[: start - EMBARGO]
    Xtr, ytr = X[: start - EMBARGO][tr], y[: start - EMBARGO][tr]
    if len(ytr) < 100:
        return start, end, None, None, 0
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    mdl = MLPRegressor(
        hidden_layer_sizes=hidden,
        activation="relu",
        alpha=1e-3,
        max_iter=2000,
        random_state=seed,
    )
    mdl.fit((Xtr - mu) / sd, ytr)
    n_params = int(sum(c.size for c in mdl.coefs_) + sum(b.size for b in mdl.intercepts_))
    blk_ok = valid[start:end]
    if not blk_ok.any():
        return start, end, blk_ok, None, n_params
    return start, end, blk_ok, mdl.predict((X[start:end][blk_ok] - mu) / sd), n_params


def wf_mlp(
    X: np.ndarray,
    y: np.ndarray,
    hidden=MLP_HIDDEN,
    seed: int = SEED,
) -> tuple[np.ndarray, int]:
    """Feedforward MLP point forecast on tabular HAR+VIX features with walk-forward refits."""
    n = len(y)
    pred = np.full(n, np.nan)
    valid = ~np.isnan(X).any(1) & ~np.isnan(y)
    starts = list(range(TRAIN0, n, REFIT_EVERY))
    n_jobs = min(len(starts), os.cpu_count() or 4) if n > 1000 and len(starts) > 4 else 1
    if n_jobs > 1:
        blocks = Parallel(n_jobs=n_jobs)(
            delayed(_fit_mlp_block)(X, y, valid, s, min(s + REFIT_EVERY, n), hidden, seed)
            for s in starts
        )
    else:
        blocks = [
            _fit_mlp_block(X, y, valid, s, min(s + REFIT_EVERY, n), hidden, seed) for s in starts
        ]
    param_count = 0
    for start, end, blk_ok, preds, n_params in blocks:
        param_count = n_params
        if blk_ok is not None and preds is not None:
            pred[start:end][blk_ok] = preds
    return pred, param_count


def _fit_qgb_block(
    X: np.ndarray,
    y: np.ndarray,
    valid: np.ndarray,
    start: int,
    end: int,
    quantiles: np.ndarray,
    n_estimators: int,
    max_depth: int,
    seed: int,
    mid_idx: int,
) -> tuple[int, int, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    tr = valid[: start - EMBARGO]
    Xtr, ytr = X[: start - EMBARGO][tr], y[: start - EMBARGO][tr]
    if len(ytr) < 100:
        return start, end, None, None, None
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    Xs = (Xtr - mu) / sd
    mdls = [
        GradientBoostingRegressor(
            loss="quantile",
            alpha=float(q),
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=seed,
        ).fit(Xs, ytr)
        for q in quantiles
    ]
    blk_ok = valid[start:end]
    if not blk_ok.any():
        return start, end, blk_ok, None, None
    Xblk = (X[start:end][blk_ok] - mu) / sd
    qhats = np.sort(np.column_stack([m.predict(Xblk) for m in mdls]), axis=1)
    crps_blk = 2.0 * _pinball(y[start:end][blk_ok, None], qhats, quantiles[None, :]).mean(axis=1)
    return start, end, blk_ok, crps_blk, qhats[:, mid_idx]


def wf_qgb(
    X: np.ndarray,
    y: np.ndarray,
    quantiles: np.ndarray = QUANTILES,
    n_estimators: int = GBM_N_ESTIMATORS,
    max_depth: int = GBM_MAX_DEPTH,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Walk-forward quantile gradient boosting: one GradientBoostingRegressor per quantile."""
    n = len(y)
    crps = np.full(n, np.nan)
    med_pred = np.full(n, np.nan)
    valid = ~np.isnan(X).any(1) & ~np.isnan(y)
    mid_idx = int(np.argmin(np.abs(quantiles - 0.5)))
    starts = list(range(TRAIN0, n, REFIT_EVERY))
    n_jobs = min(len(starts), os.cpu_count() or 4) if n > 1000 and len(starts) > 4 else 1
    if n_jobs > 1:
        blocks = Parallel(n_jobs=n_jobs)(
            delayed(_fit_qgb_block)(
                X, y, valid, s, min(s + REFIT_EVERY, n), quantiles, n_estimators, max_depth, seed, mid_idx
            )
            for s in starts
        )
    else:
        blocks = [
            _fit_qgb_block(
                X, y, valid, s, min(s + REFIT_EVERY, n), quantiles, n_estimators, max_depth, seed, mid_idx
            )
            for s in starts
        ]
    for start, end, blk_ok, crps_blk, med_blk in blocks:
        if blk_ok is not None and crps_blk is not None:
            crps[start:end][blk_ok] = crps_blk
            med_pred[start:end][blk_ok] = med_blk
    return crps, med_pred


def crps_ci(crps_arr: np.ndarray, mask: np.ndarray, z: float = 1.96) -> tuple[float, float, float]:
    """Newey-West mean + CI for a CRPS series.

    ``newey_west_mean_var`` already returns the long-run variance of the sample mean
    (divided by ``n``), so taking its square root directly gives the HAC standard error.
    """
    x = crps_arr[mask]
    n = len(x)
    lag = max(1, round(n ** (1 / 3)))
    se = np.sqrt(newey_west_mean_var(x - x.mean(), lag))
    m = float(x.mean())
    return m, m - z * se, m + z * se


def summarize(crps_arr: np.ndarray, mask: np.ndarray) -> dict:
    m, lo, hi = crps_ci(crps_arr, mask)
    return {"n": int(mask.sum()), "mean_crps": m, "crps_ci95": [lo, hi]}


def cmp_dm(crps0: np.ndarray, crps1: np.ndarray, mask: np.ndarray) -> dict:
    d_mean, stat, p = dm_test(crps0[mask], crps1[mask])
    return {"n": int(mask.sum()), "dcrps": float(d_mean), "dm_stat": float(stat), "dm_p": float(p)}


def cmp_cw(y: np.ndarray, pred0: np.ndarray, pred1: np.ndarray, mask: np.ndarray) -> dict:
    _, stat, p = cw_test(y[mask], pred0[mask], pred1[mask])
    return {"cw_stat": float(stat), "cw_p": float(p)}


def main() -> int:
    d = build_panel()
    y = d["target"].to_numpy()
    era = d["era"].to_numpy()
    Xhar = d[HAR_FEATS].to_numpy()
    Xvix = d[VIX_FEATS].to_numpy()

    print(f"panel: n={len(d)}  train0={TRAIN0}  refit_every={REFIT_EVERY}d  embargo={EMBARGO}d")

    pred_har = wf_ols(Xhar, y)
    crps_har = grid_crps(y, pred_har, _rolling_sigma(y, pred_har))

    pred_vix = wf_ols(Xvix, y)
    crps_vix = grid_crps(y, pred_vix, _rolling_sigma(y, pred_vix))

    pred_mlp, mlp_params = wf_mlp(Xvix, y)
    crps_mlp = grid_crps(y, pred_mlp, _rolling_sigma(y, pred_mlp))

    crps_gbm, _ = wf_qgb(Xvix, y)

    common = np.isfinite(crps_har) & np.isfinite(crps_vix) & np.isfinite(crps_mlp) & np.isfinite(crps_gbm)
    print(f"common evaluation window: {int(common.sum())} days "
          f"({d['date'].iloc[np.where(common)[0][0]].date()} -> {d['date'].iloc[np.where(common)[0][-1]].date()})")

    results: dict = {
        "protocol": {
            "train0": TRAIN0,
            "refit_every": REFIT_EVERY,
            "embargo": EMBARGO,
            "sigma_window": SIGMA_WINDOW,
            "quantile_grid": QUANTILES.tolist(),
        },
        "models": {
            "har": {**summarize(crps_har, common), "features": HAR_FEATS},
            "har_vix": {**summarize(crps_vix, common), "features": VIX_FEATS},
            "mlp": {
                **summarize(crps_mlp, common),
                "features": VIX_FEATS,
                "hidden_layer_sizes": list(MLP_HIDDEN),
                "param_count": mlp_params,
            },
            "qgb": {
                **summarize(crps_gbm, common),
                "features": VIX_FEATS,
                "n_estimators": GBM_N_ESTIMATORS,
                "max_depth": GBM_MAX_DEPTH,
                "n_quantile_models": len(QUANTILES),
            },
        },
        "comparisons": {},
        "multiplicity": {
            "n_comparisons": 12,
            "note": (
                "3 model-comparison pairs (HAR vs HAR+VIX nested-CW+DM, HAR+VIX vs "
                "QGB non-nested-DM, HAR+VIX vs MLP non-nested-DM), each run overall "
                "plus 3 regime blocks = 12 tests. No formal multiplicity correction "
                "(e.g. Bonferroni) is applied; p-values are reported raw and this "
                "count is stated so a reader can judge for themselves."
            ),
        },
    }

    per_model_crps = {"har": crps_har, "har_vix": crps_vix, "mlp": crps_mlp, "qgb": crps_gbm}
    blocks = {
        "overall": np.ones(len(d), dtype=bool),
        "pre2020": era == "pre2020",
        "2020-21": era == "2020-21",
        "2022+": era == "2022+",
    }
    results["models_by_era"] = {}
    for name, blk in blocks.items():
        m = common & blk
        results["comparisons"][name] = {
            "har_vs_har_vix": {**cmp_dm(crps_har, crps_vix, m), **cmp_cw(y, pred_har, pred_vix, m)},
            "har_vix_vs_qgb": cmp_dm(crps_vix, crps_gbm, m),
            "har_vix_vs_mlp": cmp_dm(crps_vix, crps_mlp, m),
        }
        results["models_by_era"][name] = {mn: summarize(mc, m) for mn, mc in per_model_crps.items()}
        print(f"[{name:8s} n={int(m.sum()):5d}] "
              f"HAR {results['comparisons'][name]['har_vs_har_vix']} | "
              f"QGB {results['comparisons'][name]['har_vix_vs_qgb']} | "
              f"MLP {results['comparisons'][name]['har_vix_vs_mlp']}")

    out_path = SPYVOL_ROOT / "results" / "forecast_bench_results.json"
    with out_path.open("w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
