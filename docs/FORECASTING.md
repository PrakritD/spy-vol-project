# Can Machine Learning Beat HAR+VIX at Forecasting Volatility?

No. Over 3,348 out-of-sample days, quantile gradient boosting scores about the same as HAR+VIX, a linear model (0.8% worse on CRPS, p = 0.22). A 65-parameter neural network is 4.2% worse (p = 5.2 × 10⁻⁵). Adding VIX to the plain HAR model is what helps.

> **Correction, 2026-12-25.** An earlier version said gradient boosting won by 2.9%. That compared two scoring formulas: an 11-quantile approximation for gradient boosting and the exact formula for the others. The approximation gives lower scores. All models now use the same one, and the win disappears.

## Setup and results

Learned models failed to improve the trading rule in [`STRATEGY.md`](STRATEGY.md) §4c–4d. This study asks whether they do better at an easier target, volatility itself:

> **Can quantile gradient boosting or a small MLP beat HAR+VIX out of sample on next-day log realized volatility?**

**Target**: next-day log Yang-Zhang realized volatility (`rv`) on the deep-history panel, with all predictors lagged to `t−1`.

**Baselines**: HAR (Corsi 2009: daily, weekly, and monthly lagged log-RV) and HAR+VIX (adding VIX level, `VIX/VIX3M`, and VVIX).

**Challengers**: quantile gradient boosting (11-point quantile grid, 60 trees, depth 2) and a small MLP (one hidden layer, 8 units, 65 parameters). Limiting the test to two model families keeps multiple-testing overhead low on ~3,700 daily rows.

**Protocol**: expanding walk-forward, 504-day initial train, 21-day refit, train-only standardization, 5-day embargo. Every model is scored on CRPS (a score for the whole forecast distribution, lower is better), approximated on the same 11 quantiles. HAR, HAR+VIX and the MLP give point forecasts, so each gets a normal distribution whose width is the standard deviation of its last 63 errors. Every model passes a future-perturbation leakage test in [`tests/test_forecast_bench.py`](../tests/test_forecast_bench.py).

Mean CRPS by model and regime (lower is better, common 3,348-day OOS window, `results/forecast_bench_results.json`):

| Model | Overall | Pre-2020 | 2020-21 | 2022+ |
|---|---|---|---|---|
| HAR | 0.2371 | 0.2334 | 0.2622 | 0.2316 |
| **HAR+VIX** | **0.2226** | **0.2163** | **0.2510** | **0.2195** |
| MLP (65 params) | 0.2319 | 0.2215 | 0.2829 | 0.2249 |
| Quantile GBM | 0.2245 | 0.2175 | 0.2583 | 0.2199 |

![Per-model CRPS by regime](../results/figures/forecast_bench.png)

Pairwise tests (dCRPS = row-model CRPS minus comparison-model CRPS; positive favors the comparison model):

| Comparison | Block | dCRPS | DM p | CW p |
|---|---|---|---|---|
| HAR vs **HAR+VIX** (nested) | Overall | +0.0146 | 1.3 × 10⁻¹⁰ | < 10⁻¹⁵ |
| | Pre-2020 | +0.0171 | 6.2 × 10⁻¹³ | < 10⁻¹⁵ |
| | 2020-21 | +0.0113 | 0.27 (null) | 5.2 × 10⁻⁵ |
| | 2022+ | +0.0121 | 5.2 × 10⁻⁶ | < 10⁻¹⁵ |
| HAR+VIX vs **Quantile GBM** | Overall | −0.0019 | 0.22 (null) | n/a |
| | Pre-2020 | −0.0012 | 0.39 (null) | n/a |
| | 2020-21 | −0.0073 | 0.40 (null) | n/a |
| | 2022+ | −0.0004 | 0.75 (null) | n/a |
| HAR+VIX vs **MLP** | Overall | −0.0093 | 5.2 × 10⁻⁵ (MLP worse) | n/a |
| | Pre-2020 | −0.0052 | 0.021 (MLP worse) | n/a |
| | 2020-21 | −0.0319 | 0.0010 (MLP worse) | n/a |
| | 2022+ | −0.0055 | 0.054 (null) | n/a |

Gradient boosting is slightly behind HAR+VIX in every period, never by a significant amount. The neural network does worst in 2020–21, when volatility moved outside the range it was trained on.

The 12 p-values are not adjusted for multiple testing. The overall VIX and neural-network results are strong enough to survive an adjustment.

## Reproduce

```bash
make deep
python -m spyvol.forecasting.benchmark    # -> results/forecast_bench_results.json
python -m spyvol.figures.forecast
```

## References

- Corsi, F. (2009). *A Simple Approximate Long-Memory Model of Realized Volatility.* Journal of Financial Econometrics 7(2), 174–196.
- Diebold, F. and R. Mariano (1995). *Comparing Predictive Accuracy.* Journal of Business and Economic Statistics 13(3), 253–263.
- Gneiting, T. and A. Raftery (2007). *Strictly Proper Scoring Rules, Prediction, and Estimation.* JASA 102(477), 359–378.
