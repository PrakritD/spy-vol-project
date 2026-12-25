# Can Machine Learning Beat HAR+VIX at Forecasting Volatility?

Yes, modestly, and the choice of model matters. Over 3,348 out-of-sample days, quantile gradient boosting beats HAR+VIX by 2.9% on CRPS (p = 1.2 × 10⁻⁵), while a 65-parameter neural network loses by 4.2% (p = 5.5 × 10⁻⁵). The better forecast does not feed the trading rule in [`STRATEGY.md`](STRATEGY.md).

## Setup and results

In `STRATEGY.md`, walk-forward Ridge sizing (Calmar 0.24 within gate, 0.15 replacing gate vs 0.53 binary), a logistic direction sleeve (OOS AUC 0.51), and the gamma overlay (ΔSharpe −0.05) all lost to the untuned contango rule. To check whether nonlinear models add anything on this daily panel when aimed at volatility forecasting instead of binary trade timing, I ran a direct comparison on next-day log-RV:

> **Can quantile gradient boosting or a small MLP beat HAR+VIX out of sample on next-day log realized volatility?**

**Target**: next-day log Yang-Zhang realized volatility (`rv`) on the deep-history panel, with all predictors lagged to `t−1`.

**Baselines**: HAR (Corsi 2009: daily, weekly, and monthly lagged log-RV) and HAR+VIX (adding VIX level, `VIX/VIX3M`, and VVIX).

**Challengers**: quantile gradient boosting (11-point quantile grid, 60 trees, depth 2) and a small MLP (one hidden layer, 8 units, 65 parameters). Limiting the test to two model families keeps multiple-testing overhead low on ~3,700 daily rows.

**Protocol**: expanding walk-forward, 504-day initial train, 21-day refit, train-only standardization, 5-day embargo. Scored on CRPS using a causal 63-day rolling residual sigma for the point-forecast models so forecast spread adapts to volatility clustering. Every model passes a future-perturbation leakage test in [`tests/test_forecast_bench.py`](../tests/test_forecast_bench.py).

Mean CRPS by model and regime (lower is better, common 3,348-day OOS window, `results/forecast_bench_results.json`):

| Model | Overall | Pre-2020 | 2020-21 | 2022+ |
|---|---|---|---|---|
| HAR | 0.2463 | 0.2424 | 0.2722 | 0.2406 |
| HAR+VIX | 0.2312 | 0.2247 | 0.2604 | 0.2282 |
| MLP (65 params) | 0.2409 | 0.2301 | 0.2936 | 0.2338 |
| **Quantile GBM** | **0.2245** | **0.2175** | **0.2583** | **0.2199** |

![Per-model CRPS by regime](../results/figures/forecast_bench.png)

Pairwise tests (dCRPS = row-model CRPS minus comparison-model CRPS; positive favors the comparison model):

| Comparison | Block | dCRPS | DM p | CW p |
|---|---|---|---|---|
| HAR vs **HAR+VIX** (nested) | Overall | +0.0151 | 1.2 × 10⁻¹⁰ | < 10⁻¹⁵ |
| | Pre-2020 | +0.0178 | 4.9 × 10⁻¹³ | < 10⁻¹⁵ |
| | 2020-21 | +0.0117 | 0.27 (null) | 5.2 × 10⁻⁵ |
| | 2022+ | +0.0124 | 9.2 × 10⁻⁶ | < 10⁻¹⁵ |
| HAR+VIX vs **Quantile GBM** | Overall | +0.0068 | 1.2 × 10⁻⁵ | n/a |
| | Pre-2020 | +0.0071 | 1.2 × 10⁻⁶ | n/a |
| | 2020-21 | +0.0021 | 0.81 (null) | n/a |
| | 2022+ | +0.0083 | 3.6 × 10⁻¹⁰ | n/a |
| HAR+VIX vs **MLP** | Overall | −0.0097 | 5.5 × 10⁻⁵ (MLP worse) | n/a |
| | Pre-2020 | −0.0055 | 0.021 (MLP worse) | n/a |
| | 2020-21 | −0.0331 | 9.4 × 10⁻⁴ (MLP worse) | n/a |
| | 2022+ | −0.0056 | 0.061 (null) | n/a |

Quantile GBM improves CRPS by **2.9%** over HAR+VIX overall (p = 1.2 × 10⁻⁵) and by 8.9% over plain HAR, with significance in pre-2020 and 2022+. The 2020–21 block (n = 505) has the same sign but is underpowered.

The 65-parameter MLP loses by **4.2%** overall (p = 5.5 × 10⁻⁵), driven heavily by 2020–21 volatility jumps where a small smooth feedforward net extrapolates poorly.

All 12 pairwise tests (3 pairs × 4 blocks) are reported unadjusted; both headline comparisons clear p < 0.001 easily. This is a standalone forecasting benchmark and does not feed the trading rule in `STRATEGY.md`.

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
