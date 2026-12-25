"""forecasting/benchmark.py leakage tests: perturbing the raw panel strictly in the future tail
must not change any walk-forward prediction in the safe early region, paired with a
deliberate injected-peek positive control verifying the detector fires on a leak.
"""

from __future__ import annotations

import numpy as np

from spyvol.carry import backtest as S
from spyvol.forecasting import benchmark as F

from .conftest import perturb_tail, synthetic_panel


def _panels(n: int = 800, seed: int = 0):
    raw = synthetic_panel(n=n, seed=seed)
    d0 = F.add_forecast_columns(S.build_signals(raw))
    d1 = F.add_forecast_columns(S.build_signals(perturb_tail(raw, k=100, seed=99)))
    return d0, d1


def test_no_lookahead_wf_ols():
    """HAR and HAR+VIX share this function; HAR+VIX is the superset feature set."""
    n = 800
    d0, d1 = _panels(n=n)
    pred0 = F.wf_ols(d0[F.VIX_FEATS].to_numpy(), d0["target"].to_numpy())
    pred1 = F.wf_ols(d1[F.VIX_FEATS].to_numpy(), d1["target"].to_numpy())
    c = n - 200
    assert c > 100
    np.testing.assert_array_equal(pred0[:c], pred1[:c])


def test_no_lookahead_wf_mlp():
    n = 800
    d0, d1 = _panels(n=n)
    pred0, _ = F.wf_mlp(d0[F.VIX_FEATS].to_numpy(), d0["target"].to_numpy())
    pred1, _ = F.wf_mlp(d1[F.VIX_FEATS].to_numpy(), d1["target"].to_numpy())
    c = n - 200
    assert c > 100
    np.testing.assert_allclose(pred0[:c], pred1[:c], rtol=1e-10, atol=1e-12)


def test_no_lookahead_wf_qgb():
    n = 800
    d0, d1 = _panels(n=n)
    crps0, med0 = F.wf_qgb(d0[F.VIX_FEATS].to_numpy(), d0["target"].to_numpy(), n_estimators=15)
    crps1, med1 = F.wf_qgb(d1[F.VIX_FEATS].to_numpy(), d1["target"].to_numpy(), n_estimators=15)
    c = n - 200
    assert c > 100
    np.testing.assert_allclose(med0[:c], med1[:c], rtol=1e-10, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(crps0[:c], crps1[:c], rtol=1e-10, atol=1e-12, equal_nan=True)


def test_no_lookahead_gate_fires_on_injected_peek():
    """Positive control: fitting OLS on the full sample (in-sample leak) must fail the gate."""
    n = 800
    d0, d1 = _panels(n=n)

    def _leaky_ols(d) -> np.ndarray:
        X = d[F.VIX_FEATS].to_numpy()
        y = d["target"].to_numpy()
        ok = ~np.isnan(X).any(1) & ~np.isnan(y)
        A = np.column_stack([np.ones(ok.sum()), X[ok]])
        beta, *_ = np.linalg.lstsq(A, y[ok], rcond=None)
        pred = np.full(len(y), np.nan)
        pred[ok] = A @ beta
        return pred

    pred0 = _leaky_ols(d0)
    pred1 = _leaky_ols(d1)
    c = n - 200
    ok = np.isfinite(pred0[:c]) & np.isfinite(pred1[:c])
    assert ok.any()
    assert not np.allclose(pred0[:c][ok], pred1[:c][ok], atol=1e-12)


def test_crps_ci_tracks_classic_se_when_iid():
    """Regression test: crps_ci must not divide by n twice (half-width ~ 1.96 * sd / sqrt(n))."""
    rng = np.random.default_rng(42)
    n = 2000
    x = rng.normal(0.25, 0.10, size=n)
    mask = np.ones(n, dtype=bool)
    m, lo, hi = F.crps_ci(x, mask)
    half_width = 0.5 * (hi - lo)
    expected_hw = 1.96 * x.std() / np.sqrt(n)
    assert abs(m - x.mean()) < 1e-12
    assert 0.75 * expected_hw < half_width < 1.25 * expected_hw


def test_grid_crps_matches_qgb_scoring():
    """Point models and the GBM must share one scoring rule: same quantiles, same score."""
    rng = np.random.default_rng(0)
    y, pred, sigma = rng.normal(size=50), rng.normal(size=50), np.full(50, 0.7)
    q_hat = pred[:, None] + sigma[:, None] * F.norm.ppf(F.QUANTILES)
    want = [2 * np.mean([max(q * (yi - h), (q - 1) * (yi - h)) for q, h in zip(F.QUANTILES, row, strict=True)])
            for yi, row in zip(y, q_hat, strict=True)]
    np.testing.assert_allclose(F.grid_crps(y, pred, sigma), want)
