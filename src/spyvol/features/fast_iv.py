"""Vectorized Black-Scholes IV inversion: a faster, numerically-validated drop-in for bulk
panel builds.

``spyvol.features.gex.implied_vol`` is a per-row Brent-bracketed scalar solve; over this
project's full OPRA panel (~670K contract-days), per-call Python/scipy overhead puts the full
panel at hours rather than seconds. This module solves the SAME equation with vectorized
bisection (all contracts updated together each iteration, ~26 iterations total to reach 1e-7
tolerance on [1e-4, 5.0]), validated element-wise against ``spyvol.features.gex.implied_vol``
in ``tests/test_fast_iv.py``.

``spyvol.features.gex``'s scalar implied_vol/compute_contract_greeks are left completely
untouched; this module is used for bulk feature builds (``spyvol.features.assemble``) and
profile/surface scripts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def _bs_price_vec(S, K, Tsafe, r, q, sigma, is_call):
    sqrtT = np.sqrt(Tsafe)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma * sigma) * Tsafe) / (sigma * sqrtT)
    d2 = d1 - sigma * sqrtT
    disc_s = S * np.exp(-q * Tsafe)
    disc_k = K * np.exp(-r * Tsafe)
    nd1 = norm.cdf(d1)
    nd2 = norm.cdf(d2)
    return np.where(
        is_call,
        disc_s * nd1 - disc_k * nd2,
        disc_k * (1.0 - nd2) - disc_s * (1.0 - nd1),
    )


def implied_vol_vectorized(
    price: np.ndarray,
    S: np.ndarray,
    K: np.ndarray,
    T: np.ndarray,
    r: np.ndarray,
    q: np.ndarray,
    is_call: np.ndarray,
    lo: float = 1e-4,
    hi: float = 5.0,
    tol: float = 1e-7,
    max_iter: int = 60,
) -> np.ndarray:
    """Vectorized bisection BS IV, updating only valid bracketed contracts per iteration.

    Returns NaN where price is below intrinsic, non-finite, non-positive, T<=0, or unbracketed
    by [lo, hi] -- matching the guard rails in ``spyvol.features.gex.implied_vol``.
    """
    price = np.asarray(price, float)
    S = np.asarray(S, float)
    K = np.asarray(K, float)
    T = np.asarray(T, float)
    r = np.asarray(r, float)
    q = np.asarray(q, float)
    is_call = np.asarray(is_call, bool)

    intrinsic = np.where(is_call, np.maximum(S - K, 0.0), np.maximum(K - S, 0.0))
    valid = (T > 0) & np.isfinite(price) & (price > 0) & (price >= intrinsic - 1e-6)

    out = np.full(S.shape, np.nan, dtype=float)
    if not valid.any():
        return out

    Sv, Kv, Tv, rv, qv, pv, icv = (
        S[valid],
        K[valid],
        T[valid],
        r[valid],
        q[valid],
        price[valid],
        is_call[valid],
    )
    lo_arr = np.full_like(Sv, lo)
    hi_arr = np.full_like(Sv, hi)
    f_lo = _bs_price_vec(Sv, Kv, Tv, rv, qv, lo_arr, icv) - pv
    f_hi = _bs_price_vec(Sv, Kv, Tv, rv, qv, hi_arr, icv) - pv
    bracketed = (f_lo * f_hi) <= 0
    if not bracketed.any():
        return out

    Sv, Kv, Tv, rv, qv, pv, icv = (
        Sv[bracketed],
        Kv[bracketed],
        Tv[bracketed],
        rv[bracketed],
        qv[bracketed],
        pv[bracketed],
        icv[bracketed],
    )
    lo_arr = lo_arr[bracketed]
    hi_arr = hi_arr[bracketed]
    f_lo = f_lo[bracketed]

    for _ in range(max_iter):
        mid = 0.5 * (lo_arr + hi_arr)
        f_mid = _bs_price_vec(Sv, Kv, Tv, rv, qv, mid, icv) - pv
        go_right = (f_lo * f_mid) > 0
        lo_arr = np.where(go_right, mid, lo_arr)
        f_lo = np.where(go_right, f_mid, f_lo)
        hi_arr = np.where(go_right, hi_arr, mid)
        if float(np.max(hi_arr - lo_arr)) < tol:
            break

    valid_idx = np.flatnonzero(valid)[bracketed]
    out[valid_idx] = 0.5 * (lo_arr + hi_arr)
    return out


def compute_contract_greeks_fast(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorized equivalent of ``spyvol.features.gex.compute_contract_greeks``."""
    out = df.copy()
    out["dte_years"] = (pd.to_datetime(out["expiry"]) - pd.to_datetime(out["date"])).dt.days / 365.0
    out["is_call"] = out["option_type"].str.upper().eq("C")

    S = out["spot"].to_numpy()
    K = out["strike"].to_numpy()
    T = out["dte_years"].to_numpy()
    r = out["r"].to_numpy()
    q = out["q"].to_numpy()
    price = out["price"].to_numpy()
    is_call = out["is_call"].to_numpy()

    iv = implied_vol_vectorized(price, S, K, T, r, q, is_call)
    Tsafe = np.where(T > 0, T, 1.0)
    sigma = np.where(np.isnan(iv), 1.0, iv)
    sqrtT = np.sqrt(Tsafe)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma * sigma) * Tsafe) / (sigma * sqrtT)
    pdf = norm.pdf(d1)
    nd1 = norm.cdf(d1)
    disc_q = np.exp(-q * Tsafe)
    delta = disc_q * np.where(is_call, nd1, nd1 - 1.0)
    gamma = disc_q * pdf / (S * sigma * sqrtT)
    nanmask = np.isnan(iv)
    delta = np.where(nanmask, np.nan, delta)
    gamma = np.where(nanmask, np.nan, gamma)

    out["iv"] = iv
    out["delta"] = delta
    out["gamma"] = gamma
    return out
