"""Shared statistical, econometric, bootstrap, and causal feature helpers for ``spyvol``.

Centralizes routines that were previously duplicated across analysis and feature modules
so CRPS, Diebold-Mariano, Clark-West, Newey-West HAC, ROC AUC, walk-forward OLS/logit,
stationary block bootstrap, Yang-Zhang RV, and rolling percentile logic stay single-sourced.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

SPYVOL_ROOT = Path(__file__).resolve().parents[2]
ANN = 252


def daily_yang_zhang_rv(ohlc: pd.DataFrame) -> pd.DataFrame:
    """Single-day Yang-Zhang-style RV from daily OHLC (overnight + Garman-Klass).

    Input columns: date, open, high, low, close (daily bars).
    Output: date, rv (annualized, sqrt(252) scaling).
    Reference: Yang & Zhang (2000); Garman-Klass (1980).
    """
    df = ohlc.copy().sort_values("date").reset_index(drop=True)
    log_o = np.log(df["open"].astype(float))
    log_h = np.log(df["high"].astype(float))
    log_l = np.log(df["low"].astype(float))
    log_c = np.log(df["close"].astype(float))
    log_c_prev = log_c.shift(1)

    overnight = (log_o - log_c_prev) ** 2
    gk = 0.5 * (log_h - log_l) ** 2 - (2.0 * np.log(2.0) - 1.0) * (log_c - log_o) ** 2
    per_day_var = overnight + gk
    rv = np.sqrt(252.0 * per_day_var.clip(lower=0.0))
    return pd.DataFrame({"date": df["date"], "rv": rv.to_numpy()})


def gaussian_crps(
    y: np.ndarray | float,
    mu: np.ndarray | float,
    s: np.ndarray | float,
) -> np.ndarray | float:
    """Closed-form Continuous Ranked Probability Score for a Gaussian predictive distribution."""
    s_safe = np.maximum(s, 1e-9)
    z = (y - mu) / s_safe
    return s_safe * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))


def newey_west_mean_var(d: np.ndarray, lag: int | None = None) -> float:
    """Newey-West long-run variance of the sample mean ``d.mean()`` (already divided by ``n``)."""
    x = np.asarray(d, float)
    n = len(x)
    if n == 0:
        return np.nan
    x = x - x.mean()
    if lag is None:
        lag = max(1, round(n ** (1 / 3)))
    s = (x @ x) / n
    for k in range(1, lag + 1):
        s += 2.0 * (1.0 - k / (lag + 1)) * (x[k:] @ x[:-k]) / n
    return float(s / max(n, 1))


_nw_var = newey_west_mean_var


def hac_tstat(r: np.ndarray) -> float:
    """Newey-West HAC t-statistic testing whether ``mean(r) > 0``."""
    x = np.asarray(r, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 10 or x.std() == 0:
        return np.nan
    return float(x.mean() / np.sqrt(newey_west_mean_var(x)))


def r2_ols(y: np.ndarray, X: np.ndarray) -> float:
    """In-sample OLS R-squared with an automatic intercept column."""
    yv = np.asarray(y, float)
    A = np.column_stack([np.ones(len(yv)), np.asarray(X, float)])
    beta, *_ = np.linalg.lstsq(A, yv, rcond=None)
    resid = yv - A @ beta
    ss_tot = float(((yv - yv.mean()) ** 2).sum())
    return float(1.0 - (resid @ resid) / ss_tot) if ss_tot > 0 else np.nan


def hac_ols(
    y: np.ndarray,
    X: np.ndarray,
    lag: int | None = None,
    *,
    add_intercept: bool = False,
) -> dict:
    """OLS regression with Bartlett-kernel Newey-West HAC standard errors."""
    yv = np.asarray(y, float)
    A = np.asarray(X, float)
    if add_intercept:
        A = np.column_stack([np.ones(len(A)), A])
    n = len(yv)
    beta, *_ = np.linalg.lstsq(A, yv, rcond=None)
    e = yv - A @ beta
    if lag is None:
        lag = max(1, round(n ** (1 / 3)))
    Xe = A * e[:, None]
    S = Xe.T @ Xe
    for j in range(1, lag + 1):
        G = Xe[j:].T @ Xe[:-j]
        S += (1.0 - j / (lag + 1)) * (G + G.T)
    XtX_inv = np.linalg.pinv(A.T @ A)
    V = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.clip(np.diag(V), 0.0, None))
    t = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 0)
    ss_res = float(e @ e)
    ss_tot = float(((yv - yv.mean()) ** 2).sum())
    return {
        "beta": beta,
        "se": se,
        "t": t,
        "n": n,
        "lag": lag,
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan,
    }


def dm_test(l0: np.ndarray, l1: np.ndarray, h: int = 1) -> tuple[float, float, float]:
    """Two-sided Diebold-Mariano test on loss differential ``l0 - l1`` (positive favors model 1)."""
    d = np.asarray(l0, float) - np.asarray(l1, float)
    n = len(d)
    if n < 10:
        return float(d.mean()), np.nan, np.nan
    lag = max(1, round(n ** (1 / 3)))
    st = d.mean() / np.sqrt(newey_west_mean_var(d, lag)) * np.sqrt(
        (n + 1 - 2 * h + h * (h - 1) / n) / n
    )
    return float(d.mean()), float(st), float(2.0 * (1.0 - norm.cdf(abs(st))))


def cw_test(y: np.ndarray, pred0: np.ndarray, pred1: np.ndarray) -> tuple[float, float, float]:
    """One-sided Clark-West (2007) nested predictive-accuracy test (upper tail favors model 1)."""
    yv = np.asarray(y, float)
    p0 = np.asarray(pred0, float)
    p1 = np.asarray(pred1, float)
    f = (yv - p0) ** 2 - (yv - p1) ** 2 + (p0 - p1) ** 2
    n = len(f)
    if n < 10:
        return float(f.mean()), np.nan, np.nan
    lag = max(1, round(n ** (1 / 3)))
    st = f.mean() / np.sqrt(newey_west_mean_var(f, lag))
    return float(f.mean()), float(st), float(1.0 - norm.cdf(st))


def fast_roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    """Tie-exact Mann-Whitney U computation equivalent to ``sklearn.metrics.roc_auc_score``."""
    yv = np.asarray(y)
    sv = np.asarray(score, float)
    pos = yv == 1
    n1 = int(pos.sum())
    n0 = len(yv) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = rankdata(sv, method="average")
    u1 = float(ranks[pos].sum()) - n1 * (n1 + 1) / 2.0
    return u1 / (n1 * n0)


def block_boot_metric_pval(
    y: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    metric: str = "auc",
    nb: int = 2000,
    seed: int = 7,
) -> tuple[float, float]:
    """Moving block-bootstrap two-sided p-value for ``metric(p1) - metric(p0)``."""
    yv = np.asarray(y)
    p0v = np.asarray(p0, float)
    p1v = np.asarray(p1, float)
    n = len(yv)
    bs = max(5, round(n ** (1 / 3)))
    rng = np.random.default_rng(seed)

    def _score(yy: np.ndarray, pp: np.ndarray) -> float:
        if metric == "auc":
            return fast_roc_auc(yy, pp)
        return float(-log_loss(yy, np.clip(pp, 1e-6, 1.0 - 1e-6), labels=[0, 1]))

    obs = _score(yv, p1v) - _score(yv, p0v)
    k = int(np.ceil(n / bs))
    hi_start = max(1, n - bs + 1)
    offsets = np.arange(bs)
    diffs = []
    for _ in range(nb):
        st = rng.integers(0, hi_start, size=k)
        idx = (st[:, None] + offsets[None, :]).ravel()[:n]
        yy = yv[idx]
        n1 = int((yy == 1).sum())
        if n1 == 0 or n1 == len(yy):
            continue
        diffs.append(_score(yy, p1v[idx]) - _score(yy, p0v[idx]))
    if not diffs:
        return float(obs), np.nan
    arr = np.asarray(diffs, float)
    return float(obs), float(2.0 * min((arr <= 0).mean(), (arr >= 0).mean()))


def wf_ols_crps(
    X: np.ndarray,
    y: np.ndarray,
    *,
    train0: int = 504,
    refit: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Expanding walk-forward standardized OLS with Gaussian CRPS, batch-predicted per refit block."""
    n = len(y)
    crps = np.full(n, np.nan)
    pred = np.full(n, np.nan)
    for start in range(train0, n, refit):
        end = min(start + refit, n)
        Xtr, ytr = X[:start], y[:start]
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd[sd == 0] = 1.0
        A = np.column_stack([np.ones(start), (Xtr - mu) / sd])
        beta, *_ = np.linalg.lstsq(A, ytr, rcond=None)
        sig = (ytr - A @ beta).std(ddof=A.shape[1])
        Xblk = (X[start:end] - mu) / sd
        p_blk = beta[0] + Xblk @ beta[1:]
        pred[start:end] = p_blk
        crps[start:end] = gaussian_crps(y[start:end], p_blk, sig)
    return crps, pred


def wf_logit(
    X: np.ndarray,
    y: np.ndarray,
    *,
    train0: int = 504,
    refit: int = 5,
    c: float = 1.0,
) -> np.ndarray:
    """Expanding walk-forward standardized logistic regression, batch-predicted per refit block."""
    n = len(y)
    p = np.full(n, np.nan)
    for start in range(train0, n, refit):
        end = min(start + refit, n)
        ytr = y[:start]
        if len(np.unique(ytr)) < 2:
            p[start:end] = ytr.mean()
            continue
        Xtr = X[:start]
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd[sd == 0] = 1.0
        clf = LogisticRegression(C=c, max_iter=2000).fit((Xtr - mu) / sd, ytr)
        p[start:end] = clf.predict_proba((X[start:end] - mu) / sd)[:, 1]
    return p


def stationary_bootstrap_indices(
    n: int,
    n_draws: int,
    mean_block: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """``(n_draws, n)`` index matrix from the Politis-Romano stationary bootstrap."""
    p = 1.0 / mean_block
    restart = rng.random((n_draws, n)) < p
    restart[:, 0] = True
    starts = rng.integers(0, n, size=(n_draws, n)).astype(np.int64)
    pos = np.arange(n, dtype=np.int64)
    start_pos = np.maximum.accumulate(np.where(restart, pos[None, :], -1), axis=1)
    offset = pos[None, :] - start_pos
    start_val = np.take_along_axis(starts, start_pos, axis=1)
    return (start_val + offset) % n


def path_metrics(r: np.ndarray) -> dict[str, np.ndarray]:
    """Vectorized Sharpe / maxDD / CAGR / Calmar for a ``(draws, n)`` return matrix."""
    arr = np.asarray(r, float)
    n = arr.shape[1]
    log_eq = np.cumsum(np.log1p(arr), axis=1)
    dd_log = log_eq - np.maximum.accumulate(log_eq, axis=1)
    maxdd = np.expm1(dd_log.min(axis=1))
    cagr = np.expm1(log_eq[:, -1] * (ANN / n))
    sd = arr.std(axis=1)
    sharpe = np.where(sd > 0, arr.mean(axis=1) / np.where(sd > 0, sd, 1.0) * np.sqrt(ANN), 0.0)
    dd_denom = np.where(maxdd < 0, np.abs(maxdd), 1.0)
    calmar = np.where(maxdd < 0, cagr / dd_denom, np.nan)
    return {"sharpe": sharpe, "maxdd": maxdd, "cagr": cagr, "calmar": calmar}


def sample_metrics(r: np.ndarray) -> dict[str, float]:
    """Single-path wrapper around :func:`path_metrics` returning Python floats."""
    m = path_metrics(np.asarray(r, float)[None, :])
    return {k: float(v[0]) for k, v in m.items()}


def ci95(x: np.ndarray) -> list[float]:
    """2.5th and 97.5th percentiles of ``x`` as ``[lo, hi]``."""
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def rolling_gex_percentile(
    s: pd.Series,
    window: int = 252,
    min_periods: int = 60,
    *,
    ignore_nan: bool = True,
) -> pd.Series:
    """Unshifted rolling empirical percentile ``P(x_t > x_{window})`` matching pandas rolling apply."""
    arr = s.to_numpy(dtype=float)
    n = len(arr)
    out = np.full(n, np.nan, dtype=float)
    edge_hi = min(n, window - 1)
    for i in range(edge_hi):
        w = arr[: i + 1]
        if ignore_nan:
            n_valid = int(np.count_nonzero(~np.isnan(w)))
            if n_valid >= min_periods:
                out[i] = np.count_nonzero(w < w[-1]) / n_valid
        elif len(w) >= min_periods and not np.isnan(w).any():
            out[i] = np.count_nonzero(w < w[-1]) / len(w)
    if n >= window:
        win = sliding_window_view(arr, window)
        cur = win[:, -1:]
        if ignore_nan:
            n_valid = np.count_nonzero(~np.isnan(win), axis=1)
            ok = n_valid >= min_periods
            pct = np.divide(
                np.count_nonzero(win < cur, axis=1),
                np.where(ok, n_valid, 1),
            )
            out[window - 1 :] = np.where(ok, pct, np.nan)
        else:
            has_nan = np.isnan(win).any(axis=1)
            ok = ~has_nan if window >= min_periods else np.zeros(len(win), dtype=bool)
            pct = np.count_nonzero(win < cur, axis=1) / window
            out[window - 1 :] = np.where(ok, pct, np.nan)
    return pd.Series(out, index=s.index, dtype=float)
