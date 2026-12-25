# Robustness checks

Extended sensitivity checks supporting [`STRATEGY.md`](STRATEGY.md) §5. Futures results are in [`FUTURES.md`](FUTURES.md). Each script runs standalone and writes its own JSON artifact under `results/`.

---

## Cross-vehicle generalization

Running the identical untuned `VIX < VIX3M` rule at 0.20 notional across three other volatility ETPs ([`src/spyvol/carry/cross_vehicle.py`](../src/spyvol/carry/cross_vehicle.py), `results/cross_vehicle_results.json`):

| Vehicle | Window | Sharpe | Calmar | maxDD |
|---|---|---|---|---|
| VIXY (headline) | 2011–2026 | 0.72 | 0.53 | −15.4% |
| VXX (short) | 2018–2026 | 0.52 | 0.36 | −15.6% |
| VIXY, same window as VXX | 2018–2026 | 0.50 | 0.36 | −15.4% |
| SVXY (long, no borrow), pooled | 2011–2026 | 0.73 | 0.55 | −11.6% |
| SVXY, pre deleverage (−1x) | 2011–2018-02 | 1.00 | 0.99 | −11.6% |
| SVXY, post deleverage (−0.5x) | 2018-02–2026 | 0.44 | 0.31 | −8.3% |
| UVXY (short, 2x) | 2011–2026 | 0.85 | 0.73 | −22.5% |

Relaunched VXX matches VIXY closely over 2018–2026 (Sharpe 0.52 vs 0.50, maxDD −15.6% vs −15.4%).

Long SVXY avoids stock-loan borrow altogether. While still −1x (2011–2018-02), it posts Sharpe 1.00 and Calmar 0.99. After ProShares cut leverage to −0.5x on 2018-02-28, Sharpe drops to 0.44 and Calmar to 0.31. Because the leverage cut changed the product structurally, the two periods are split for inference and never pooled.

Shorting 2x UVXY lifts Sharpe (0.85) and Calmar (0.73) at the cost of a −22.5% drawdown, worse than both the −15.4% headline and −20.1% next-open VIXY figures. None of these vehicles eliminates carry friction: VIXY and VXX pay borrow, while post-2018 SVXY embeds −0.5x daily compounding drag inside its NAV.

## Deflated Sharpe under a larger trial count

The headline reports DSR 0.64–0.79 at N = 22 variants (`results/strategy_results.json`). Holding dispersion fixed at higher hypothetical trial counts yields 0.49–0.69 at N = 50 and 0.37–0.60 at N = 100. The Bailey–López-de-Prado theoretical dispersion stays above 0.5 across all three counts, while the stricter empirical-dispersion bound crosses below 0.5 by N = 100.

Because Bailey–López-de-Prado assumes i.i.d. returns and multi-day carry stretches create serial correlation (Lo 2002), DSR carries no autocorrelation adjustment here; the stationary block bootstraps in `STRATEGY.md` §5 handle temporal dependence directly.

## Block-length sensitivity in the bootstraps

Shorter blocks break up multi-week volatility clusters and widen resampled drawdowns in both bootstraps:

- Paired drawdown bootstrap (`results/drawdown_inference_results.json`), P(maxDD worse than −25%): 0.27 at 15-day mean blocks, 0.084 at the reported 90-day blocks, and 0.036 at 180-day blocks.
- Gap-risk bootstrap (`results/gap_risk_mc_results.json`), P(maxDD worse than −20% / −25% / −30%): 49%/19%/7% at 30-day mean blocks, 31%/8%/2% at reported 90-day blocks, and 20%/4%/1% at 180-day blocks.

Both measure resampling uncertainty on historical dynamics, not forward drawdown forecasts.
