"""Strategy tests: data-free (synthetic panels), so CI runs without gitignored data.

Enforces no look-ahead by perturbing raw inputs strictly in the future tail and asserting
earlier positions and cumulative P&L are byte-identical, paired with a deliberate injected-peek
positive control that proves the detector actually fires when future data leaks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from spyvol.carry import backtest as S
from spyvol.carry import execution_lag as EL

from .conftest import NEED, perturb_tail, synthetic_panel


def _run_carry(
    panel: pd.DataFrame,
    addons: frozenset[str] = frozenset(),
    *,
    use_rollyield: bool = False,
):
    """build_signals -> carry positions -> excess P&L on a synthetic panel."""
    d = S.build_signals(panel)
    d = d.dropna(subset=NEED).reset_index(drop=True)
    pos = S.carry_rollyield(d) if use_rollyield else S.carry_positions(d, addons=addons)
    pnl = S.sleeve_excess(
        pos,
        d["vixy_ret"].to_numpy(),
        d["rf_d"].to_numpy(),
        S.CostCfg().vixy_bps,
        S.CostCfg().borrow_ann,
    )
    return d, pos, pnl


def test_no_lookahead_end_to_end():
    """Perturbing raw inputs in the future tail must leave earlier positions and P&L identical."""
    n = 800
    panel = synthetic_panel(n=n)
    _, pos0, pnl0 = _run_carry(panel)
    _, pos1, pnl1 = _run_carry(perturb_tail(panel, k=100, seed=99))

    c = min(len(pos0), len(pos1)) - 200
    assert c > 100
    np.testing.assert_array_equal(pos0[:c], pos1[:c])
    np.testing.assert_allclose(np.nancumsum(pnl0[:c]), np.nancumsum(pnl1[:c]), atol=1e-12)


def test_no_lookahead_gate_fires_on_injected_peek():
    """Positive control: normalizing vol-target by full-sample mean must fail the causality gate."""
    n = 800
    panel = synthetic_panel(n=n)
    perturbed = perturb_tail(panel, k=100, seed=99)

    def _leaky_positions(raw: pd.DataFrame) -> np.ndarray:
        d = S.build_signals(raw).dropna(subset=NEED).reset_index(drop=True)
        # Deliberate full-sample leak: the exact bug carry/backtest.py warns against
        vt = S.voltarget_size(d["vixy_vol21"])
        return S.carry_positions(d) * (vt / vt.mean())

    pos0 = _leaky_positions(panel)
    pos1 = _leaky_positions(perturbed)
    c = min(len(pos0), len(pos1)) - 200
    assert not np.allclose(pos0[:c], pos1[:c], atol=1e-12), "detector failed to catch injected look-ahead"


def test_addons_and_rollyield_are_causal():
    """Every risk overlay add-on and continuous roll-yield sizing must satisfy causality."""
    n = 800
    panel = synthetic_panel(n=n)
    perturbed = perturb_tail(panel, k=100, seed=77)

    for addon in ("gamma", "vvix", "vix_z", "liquidity", "voltarget"):
        _, pos0, pnl0 = _run_carry(panel, addons=frozenset({addon}))
        _, pos1, pnl1 = _run_carry(perturbed, addons=frozenset({addon}))
        c = min(len(pos0), len(pos1)) - 200
        assert c > 100
        np.testing.assert_array_equal(pos0[:c], pos1[:c])
        np.testing.assert_allclose(np.nancumsum(pnl0[:c]), np.nancumsum(pnl1[:c]), atol=1e-12)

    _, pos0, pnl0 = _run_carry(panel, use_rollyield=True)
    _, pos1, pnl1 = _run_carry(perturbed, use_rollyield=True)
    c = min(len(pos0), len(pos1)) - 200
    np.testing.assert_array_equal(pos0[:c], pos1[:c])
    np.testing.assert_allclose(np.nancumsum(pnl0[:c]), np.nancumsum(pnl1[:c]), atol=1e-12)


def test_execution_lag_open_fill_is_causal():
    """Open-fill execution-lag P&L must be unaffected by future-tail perturbations."""
    n = 800
    rng = np.random.default_rng(11)
    panel = synthetic_panel(n=n)
    panel["vixy_open_adj"] = panel["vixy_adj"] * rng.uniform(0.98, 1.02, n)
    perturbed = perturb_tail(panel, k=100, seed=55)

    d0 = S.build_signals(panel).dropna(subset=NEED).reset_index(drop=True)
    d1 = S.build_signals(perturbed).dropna(subset=NEED).reset_index(drop=True)
    cost = S.CostCfg()
    r0 = EL.open_fill_excess(S.carry_positions(d0), d0, cost)
    r1 = EL.open_fill_excess(S.carry_positions(d1), d1, cost)

    c = min(len(r0), len(r1)) - 200
    assert c > 100
    np.testing.assert_allclose(r0[:c], r1[:c], atol=1e-12)


def test_contango_flag_uses_lagged_data():
    """contango_flag at row t must reflect VIX/VIX3M at t-1, not t."""
    d = S.build_signals(synthetic_panel())
    flag = S.contango_flag(d)
    raw_contango_prev = (d["vix"] / d["vix3m"] < 1.0).shift(1)
    ok = ~raw_contango_prev.isna()
    np.testing.assert_array_equal(flag[ok.to_numpy()], raw_contango_prev[ok].astype(float).to_numpy())


def test_costs_only_reduce_returns():
    """Adding spread + borrow can only lower the excess return stream, never raise it."""
    d, pos, _ = _run_carry(synthetic_panel())
    vret, rf = d["vixy_ret"].to_numpy(), d["rf_d"].to_numpy()
    free = S.sleeve_excess(pos, vret, rf, 0.0, 0.0)
    costed = S.sleeve_excess(pos, vret, rf, 20.0, 0.05)
    assert np.nansum(costed) <= np.nansum(free) + 1e-12


def test_metrics_sanity():
    rng = np.random.default_rng(1)
    r = rng.normal(0.0005, 0.01, 2000)
    m = S.metrics(r, None, "synthetic")
    assert m["sharpe"] > 0 and m["maxdd"] <= 0 and np.isfinite(m["calmar"])
    flat = S.metrics(np.zeros(100), None, "flat")
    assert not np.isfinite(flat.get("sharpe", np.nan))


def test_deflated_sharpe_is_a_probability():
    rng = np.random.default_rng(2)
    r = rng.normal(0.0004, 0.012, 1500)
    out = S.deflated_sharpe(r, n_trials=10, sr_trials_std=0.02)
    assert 0.0 <= out["dsr"] <= 1.0 and 0.0 <= out["psr_vs0"] <= 1.0


def test_timing_sleeve_is_lagged_and_flat_in_warmup():
    d = S.build_signals(synthetic_panel(n=900))
    d = d.dropna(subset=NEED).reset_index(drop=True)
    pos, _ = S.timing_positions(d)
    assert np.all(pos[: S.TRAIN0] == 0.0)


def test_timing_sleeve_is_causal():
    """Perturbing raw inputs in the future tail leaves earlier timing positions identical."""
    n = 1100
    panel = synthetic_panel(n=n)
    d0 = S.build_signals(panel).dropna(subset=NEED).reset_index(drop=True)
    pos0, _ = S.timing_positions(d0)

    d1 = S.build_signals(perturb_tail(panel, k=100, seed=321)).dropna(subset=NEED).reset_index(drop=True)
    pos1, _ = S.timing_positions(d1)

    c = min(len(pos0), len(pos1)) - 200
    assert c > S.TRAIN0
    np.testing.assert_array_equal(pos0[:c], pos1[:c])


def test_metrics_golden_values():
    """Pin metric formulas to closed-form values on an alternating +1.1%/-0.9% series."""
    r = np.tile([0.011, -0.009], 500)
    m = S.metrics(r, None, "golden")
    np.testing.assert_allclose(m["sharpe"], 0.001 / 0.01 * np.sqrt(S.ANN), rtol=1e-9)
    np.testing.assert_allclose(m["maxdd"], -0.009, rtol=1e-9)
    np.testing.assert_allclose(m["cagr"], (1.011 * 0.991) ** (S.ANN / 2) - 1, rtol=1e-9)
    np.testing.assert_allclose(m["calmar"], m["cagr"] / 0.009, rtol=1e-9)
    np.testing.assert_allclose(m["ann_vol"], 0.01 * np.sqrt(S.ANN), rtol=1e-9)


def test_deflated_sharpe_golden_values():
    """DSR equals PSR-vs-0 with zero trial dispersion and strictly decreases with n_trials."""
    r = np.tile([0.011, -0.009], 500)
    ds0 = S.deflated_sharpe(r, n_trials=2, sr_trials_std=0.0)
    assert ds0["dsr"] == ds0["psr_vs0"]
    np.testing.assert_allclose(ds0["psr_vs0"], norm.cdf(0.1 * np.sqrt(999)), rtol=1e-3)
    ds_few = S.deflated_sharpe(r, n_trials=5, sr_trials_std=0.02)
    ds_many = S.deflated_sharpe(r, n_trials=100, sr_trials_std=0.02)
    assert ds_many["dsr"] < ds_few["dsr"] < ds0["dsr"]


def test_hac_tstat_tracks_classic_t_when_iid():
    """On an iid series the Newey-West t sits near the classic t and stays positive."""
    rng = np.random.default_rng(5)
    x = rng.normal(0.0005, 0.01, 3000)
    t_hac = S.hac_tstat(x)
    t_classic = x.mean() / (x.std() / np.sqrt(len(x)))
    assert 0.8 < t_hac / t_classic < 1.2
    assert t_hac > 0


def test_pinned_headline_on_synthetic_panel():
    """Regression pin: carry pipeline on the seeded synthetic panel stays numerically identical."""
    _, pos, pnl = _run_carry(synthetic_panel(n=800))
    m = S.metrics(pnl, None, "pin")
    assert m["n"] == 739
    assert int((pos != 0).sum()) == 359
    np.testing.assert_allclose(m["sharpe"], 0.7824559317, atol=1e-8)
    np.testing.assert_allclose(m["maxdd"], -0.0805927764, atol=1e-8)


def test_ml_sizing_is_causal_and_lagged():
    """Perturbing raw inputs in the future tail leaves earlier walk-forward Ridge positions identical."""
    n = 1100
    panel = synthetic_panel(n=n)
    d0 = S.build_signals(panel).dropna(subset=NEED).reset_index(drop=True)
    pos0, _ = S.ml_size_positions(d0)

    d1 = S.build_signals(perturb_tail(panel, k=100, seed=123)).dropna(subset=NEED).reset_index(drop=True)
    pos1, _ = S.ml_size_positions(d1)

    c = min(len(pos0), len(pos1)) - 200
    assert c > S.TRAIN0
    np.testing.assert_array_equal(pos0[:c], pos1[:c])
    assert np.any(pos0[:c] != 0.0)
