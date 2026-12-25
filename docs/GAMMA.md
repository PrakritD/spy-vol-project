# Does Dealer Gamma Carry Volatility Information Beyond VIX?

Short-gamma days carry much higher realized volatility than long-gamma days (Welch t = +27.6 across 2011–2026). Almost all of that relationship disappears once you control for VIX: **97.8%** of dealer gamma's R² on log realized volatility sits inside a standard VIX/HAR baseline (standalone R² 0.307 vs 0.0067 incremental). A small gamma-specific increment survives on 15 years of daily data (gamma-only Diebold-Mariano p = 0.001 on CRPS; Clark-West p < 0.001), but it is under 1% of baseline CRPS and degrades P&L when used as a trading overlay in [`STRATEGY.md`](STRATEGY.md).

Whether machine learning forecasts volatility better on the same data is a separate question, answered in [`FORECASTING.md`](FORECASTING.md).

---

## 1. Question and test design

When options dealers are net long gamma, delta-hedging buys dips and sells rallies, dampening realized volatility. When net short gamma, hedging trades with the move and amplifies volatility.

Testing whether gamma predicts realized volatility on its own is uninformative because VIX already prices forward variance. The useful test is incremental:

> **Does dealer gamma improve out-of-sample next-day realized-volatility forecasts on top of a VIX/HAR baseline, and by how much?**

I ran this test twice: first on 21 months of paid OPRA option-chain data (2024-08 to 2026-03), where every formulation came back flat in a single calm regime, and then on 15 years of free daily SqueezeMetrics data (2011–2026) to check whether the first null was just low statistical power.

## 2. Data

| Source | What | Window |
|---|---|---|
| **SqueezeMetrics** `DIX.csv` | daily dealer **GEX** and DIX for the S&P | **2011-05 → 2026-05** (3,791 rows) |
| **CBOE** `VIX_History.csv` | VIX | 1990 → 2026 |
| **yfinance** | SPY OHLC (Yang-Zhang RV), VIX3M / VIX9D / VVIX | 2010/2011 → 2026 |
| Databento OPRA (owned) | signed net gamma and by-strike profile, 21-month sub-study | 2024-08 → 2026-03 |
| FRED | DGS3MO risk-free | daily |

All inputs are free except the OPRA pull; raw files are fetched locally and git-ignored. SqueezeMetrics' `gex` is negative on **9.1%** of the deep window (~345 short-gamma days clustered in 2011, 2015, 2018, 2020, and 2022), giving enough amplification episodes to test what the calm 21-month OPRA window missed.

## 3. Method

- **Contamination-fixed target.** The binary RV-regime label compares next-day RV against a trailing baseline ending at `t−1`, excluding the target day itself.
- **Strict causality.** Every predictor enters at `t−1` or earlier, with gamma lagged for OCC's T-1 open-interest publication.
- **Expanding walk-forward.** Roughly 2-year initial training window, ~3,200 out-of-sample days.
- **Nested forecast tests.** Diebold-Mariano on the CRPS differential (VIX/HAR vs +gamma) using Newey-West HAC variance and the Harvey small-sample adjustment, paired with Clark-West to account for DM's conservative bias on nested models. Binary targets are scored via OOS log-loss and AUC with stationary block-bootstrap p-values.
- **Per-regime splits.** Reported separately for pre-2020, 2020–21, and 2022+ around the 0DTE structural break.
- **Confound checks.** Separate gamma from DIX (dark-pool flow) and control for lagged ΔVIX so gamma cannot proxy for a stale VIX level.

Implementation: [`src/spyvol/gamma/deep_history.py`](../src/spyvol/gamma/deep_history.py), [`src/spyvol/gamma/deep_robustness.py`](../src/spyvol/gamma/deep_robustness.py), and the 21-month sub-study in [`src/spyvol/gamma/opra_level.py`](../src/spyvol/gamma/opra_level.py), [`src/spyvol/gamma/opra_dynamics.py`](../src/spyvol/gamma/opra_dynamics.py), and [`src/spyvol/gamma/opra_profile.py`](../src/spyvol/gamma/opra_profile.py).

CRPS is evaluated against a Gaussian predictive density using the train-window residual standard deviation. Daily log-RV residuals are fat-tailed, so absolute CRPS levels are not calibrated probabilities; both nested models share the same density specification, and DM/CW test their loss difference.

## 4. Unconditional relationship across regimes

Mean log realized vol by dealer-gamma sign (deep history):

| Era | short-gamma logRV | long-gamma logRV | Welch t |
|---|---|---|---|
| 2011–2026 (all) | **−1.41** (n=338) | −2.29 (n=3,385) | **+27.6** |
| pre-2020 | −1.48 | −2.38 | +20.4 |
| 2020–21 | −0.99 | −2.12 | +9.9 |
| 2022+ | −1.49 | −2.18 | +16.9 |

Short-gamma days print much higher realized volatility in every era (p ≈ 0). The next section tests how much of this survives controlling for VIX/HAR.

## 5. Results

### 5a. The 21-month OPRA window: null across six formulations

On 2024-08 to 2026-03 (415 days, one calm regime), signed OPRA gamma added zero incremental skill beyond VIX/HAR across six formulations: level, intraday range (pinning), mean-reversion, downside tails, regime direction, and by-strike profile shape. The by-strike profile features overfit and degraded out-of-sample CRPS. Because that sample had few stress days, I moved to the 15-year series before concluding the effect was zero. Code: `src/spyvol/gamma/opra_*.py`.

![21-month sub-study: no incremental skill across six formulations](../results/figures/gamma_null_summary.png)

### 5b. Deep history (2011–2026): small increment, 97.8% VIX overlap

Incremental OOS skill of gamma+DIX over VIX/HAR:

| Block | n (OOS) | dCRPS | DM p (2-sided) | CW p (1-sided) | ΔAUC | AUC p | Verdict |
|---|---|---|---|---|---|---|---|
| **All** | 3,219 | +0.0020 | **0.006** | **<0.001** | +0.007 | **0.003** | gamma helps |
| pre-2020 | 1,617 | +0.0016 | 0.115 | **<0.001** | +0.005 | 0.192 | null (positive) |
| 2020–21 | 498 | +0.0022 | 0.229 | **0.004** | +0.009 | 0.108 | null (positive) |
| 2022+ | 1,104 | +0.0024 | **0.021** | **<0.001** | +0.007 | 0.067 | gamma helps |

DM is conservative on nested models because estimation noise in the added parameters pushes the test statistic toward zero, while one-sided Clark-West adjusts for that bias and is significant in every block.

Because SqueezeMetrics bundles GEX with DIX (a dark-pool flow series), the confound check splits them and adds lagged ΔVIX to the baseline (`results/deep_robustness_results.json`):

| Added to VIX/HAR | DM p (2-sided) | CW p (1-sided) | AUC p |
|---|---|---|---|
| **gamma only** (gex pct + neg-flag) | **0.001** | **<0.001** | **0.001** |
| DIX only | 0.97 (null) | **0.007** (significant) | 0.78 |
| gamma, over VIX **+ ΔVIX** baseline | **0.001** | **<0.001** | 0.001 |

Gamma-only is cleaner than gamma+DIX (DM p = 0.001 vs 0.006) and holds identically after adding ΔVIX to the baseline. DIX-only is the one row where DM (0.97) and CW (0.007) disagree; since CW can credit noisy extra parameters, DIX-only stays unresolved and is not treated as a signal.

The effect size is tiny: dCRPS is +0.0018 to +0.0020 on a baseline CRPS around 0.22 (under 1% relative), and ΔAUC is +0.007. Regressing log-RV on gamma alone vs VIX/HAR vs both (`src/spyvol/gamma/deep_robustness.py`) puts **97.8%** of gamma's R² inside VIX/HAR: standalone R² of 0.307 falls to 0.0067 incremental once VIX/HAR is included.

![Deep-history result: a small but robust gamma-specific increment](../results/figures/deep_history_result.png)

### 5c. Nonlinearity probe and put-call skew

A learned-flip check ([`src/spyvol/gamma/learned_flip.py`](../src/spyvol/gamma/learned_flip.py)) shows the daily gamma-to-RV link is a smooth gradient in gamma percentile without a sharp threshold at zero; a regime-switching specification does not beat the linear gamma term (DM p = 0.35).

On the same 21-month OPRA option chain (415 days, 265 OOS), I also tested 25-delta put-call skew under the identical walk-forward protocol ([`src/spyvol/gamma/opra_skew.py`](../src/spyvol/gamma/opra_skew.py), `results/opra_skew_results.json`). Both raw skew (dCRPS −0.00086, DM p = 0.004) and normalized skew (dCRPS −0.00069, DM p = 0.026) degraded CRPS relative to HAR+VIX.

![SPY options smile, ATM term structure, and 25-delta risk reversal from OPRA statistics](../results/figures/iv_surface.png)

## 6. Summary

1. **Power vs absence:** On the calm 21-month OPRA window (415 days), gamma showed no effect in any of the six formulations. Extending to 15 years (3,219 OOS days) recovered a statistically real, gamma-specific increment (gamma-only DM p = 0.001; survives DIX and VIX+ΔVIX controls), showing the short sample was underpowered for a sub-1% effect.
2. **Economic irrelevance at daily frequency:** Because 97.8% of gamma's explanatory power for log-RV is already inside VIX/HAR (incremental dCRPS ≈ +0.002 on baseline ~0.22, ΔAUC +0.007), every trading overlay built on it loses money after friction (`STRATEGY.md` §4b). Two practical constraints explain the small size: dealers pricing VIX are the same participants hedging gamma, and daily bars average over intraday hedging flows. Testing intraday data with an independent gamma reconstruction would be the only meaningful next test of the mechanism.
3. **Separate nulls and cross-study search:** Put-call skew underperformed HAR+VIX on the 21-month OPRA sample (`src/spyvol/gamma/opra_skew.py`). A pre-registered study of ETP short-interest crowding also returned a null (`docs/CROWDING.md`), and [`docs/CROWDING.md`](CROWDING.md) §6 notes the cross-study multiple-testing caveat that applies across all results in this repo.

## 7. Reproduce

```bash
# after: pip install -e ".[dev]"
python -m spyvol.gamma.deep_history       # deep-history test, per-regime
python -m spyvol.gamma.deep_robustness         # gamma-vs-DIX + richer-VIX decomposition
python -m spyvol.gamma.opra_level             # 21-month OPRA sub-study (level)
python -m spyvol.gamma.opra_dynamics           # 21-month sub-study (path/dynamics/tails/regime)
python -m spyvol.gamma.opra_profile          # 21-month sub-study (profile shape)
python -m spyvol.features.opra_panel                # raw OPRA DBN -> options_panel.parquet
python -m spyvol.features.assemble configs/features.yaml   # -> features_panel.parquet
python -m spyvol.gamma.opra_skew                # 21-month sub-study (put-call skew)
python -m spyvol.figures.iv_surface
```

## 8. References

- Bollerslev, T., G. Tauchen, and H. Zhou (2009). *Expected Stock Returns and Variance Risk Premia.* Review of Financial Studies 22(11), 4463–4492.
- Clark, T. and K. West (2007). *Approximately Normal Tests for Equal Predictive Accuracy in Nested Models.* Journal of Econometrics 138(1), 291–311.
- Corsi, F. (2009). *A Simple Approximate Long-Memory Model of Realized Volatility.* Journal of Financial Econometrics 7(2), 174–196.
- Diebold, F. and R. Mariano (1995). *Comparing Predictive Accuracy.* Journal of Business and Economic Statistics 13(3), 253–263.
- Gneiting, T. and A. Raftery (2007). *Strictly Proper Scoring Rules, Prediction, and Estimation.* JASA 102(477), 359–378.
- Harvey, D., S. Leybourne, and P. Newbold (1997). *Testing the Equality of Prediction Mean Squared Errors.* International Journal of Forecasting 13(2), 281–291.
