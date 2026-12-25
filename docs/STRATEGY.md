# The Strategy: Short-Volatility Carry

> **Project status:** Closed on 2026-10-05 as a fairly priced risk premium (CAPM beta 0.43, alpha +3.0%/yr at t = 1.22, post-2018 Sharpe 0.49 on VIXY and 0.44 on −0.5x SVXY). Kept as a reproducible empirical study.

Index implied volatility trades above realized volatility most of the time, and front-month VIX futures usually sit in contango. Shorting a front-month VIX ETP collects both the implied-realized spread and daily roll decay, then gives back years of carry in a few days during volatility spikes.

The baseline rule here comes from Simon and Campasano (2014): short a fixed notional of VIXY when `VIX < VIX3M`, and stay flat when the curve inverts. Over 2011-05-03 to 2026-05-29 (3,791 trading days, covering Aug-2015, Volmageddon 2018, COVID 2020, and 2022), net of 10 bps turnover and 3%/yr borrow, this rule compounds at **8.1%/yr excess of cash** (~9.9%/yr total return) with a **−15.4% maximum drawdown** (−20.1% with next-open fills, §5) against SPY's −33.8% excess drawdown. Full-sample Sharpe is **0.72** vs SPY's **0.76**; the strategy loses on risk-adjusted return and shows its separation only in drawdown depth.

I built [`GAMMA.md`](GAMMA.md) to test whether dealer gamma or other daily signals could improve this benchmark. Across 22 variants (§4b–4d), every overlay and learned sizing rule made performance worse. Implementation: [`src/spyvol/carry/backtest.py`](../src/spyvol/carry/backtest.py).

**Literature baseline.** Shorting VIX futures or ETPs in contango is well established: Simon and Campasano (2014) test the VIX futures basis; Cooper (2013) studies ETP implementations; Whaley (2013) measures roll decay; Alexander and Korovilas (2012) analyze regime behavior; Cheng (2019) models time-varying VIX risk premia. The contribution here is stress-testing that baseline through every post-2011 blowup with explicit borrow sweeps, next-open fill lag, factor regressions, selection-aware DSR across 22 variants, and the failed overlays.

---

## 1. The premium and the vehicle

The carry comes from two mechanical sources. First, implied variance in VIX prices persistent hedging demand above subsequent realized variance. Second, when the front of the VIX futures curve is in contango, a long futures-rolling fund sells cheaper near-month contracts to buy pricier second-month contracts each day; shorting that fund collects the roll bleed. Neither source depends on forecasting volatility direction.

The vehicle is **short VIXY** (ProShares VIX Short-Term Futures ETF, inception Jan-2011), which rolls the front two VIX futures months. Negative roll yield causes VIXY to decay at roughly **−48%/yr** long-only over this sample, so shorting it captures the VRP and roll directly. VIXY is also a single, un-spliced free series covering August 2015, Volmageddon (Feb-2018), COVID (Mar-2020), and 2022 at full severity, including the events that terminated XIV. Because VIXY is chronically hard to borrow, §5 treats borrow cost as the primary friction.

## 2. The rule

> **Short a fixed, modest notional (0.2x) of VIXY whenever `VIX < VIX3M`. Flatten otherwise.**

No threshold was fitted on this sample: `VIX/VIX3M < 1.0` is the published contango boundary from Simon and Campasano (2014). Both indices are end-of-day, so the signal is read from the prior close and held over the next close-to-close session (`tests/test_strategy.py` enforces this no-lookahead invariant via future-perturbation checks). P&L is close-to-close, transaction costs are 10 bps per unit of turnover, and the short position pays an annualized borrow fee swept in §5.

## 3. Performance

Both the strategy and "SPY (excess)" are quoted excess of the risk-free rate (avg ≈ 1.6%/yr over the window); "SPY (total return)" is the standard buy-and-hold benchmark.

| | Sharpe | Sortino | Calmar | CAGR | Ann vol | maxDD |
|---|---|---|---|---|---|---|
| **Contango-filtered carry** | 0.72 | 0.78 | **0.53** | 8.1% | 11.9% | **−15.4%** |
| Buy-hold SPY (excess-of-rf) | 0.76 | 0.93 | 0.36 | 12.3% | 17.2% | −33.8% |
| Buy-hold SPY (total return) | 0.85 | 1.05 | 0.42 | 14.1% | 17.2% | −33.7% |
| 0.6x SPY (vol-matched, excess) | 0.76 | 0.93 | 0.35 | 7.6% | 10.3% | −21.3% |

The carry compounds 3.2x over the window with a steep left tail (skew −1.31, excess kurtosis 6.1) that reflects short-volatility exposure. Maximum drawdown is under half of SPY's (−15.4% vs −33.8%), and in a paired block-bootstrap it is shallower than SPY in 96% of resamples (§5). The Calmar gap (0.53 vs 0.36) is large in point estimate, but its 95% bootstrap CI (−0.36 to +0.48) spans zero. On Sharpe and Sortino the strategy trails buy-and-hold SPY.

![Headline dashboard: equity, drawdown, blowup-dodging, borrow sensitivity](../results/figures/strategy_headline.png)

**Behavior across stress episodes (in-sample):** the filter flattens the short as the term structure inverts into a spike and re-enters once contango returns:

| Event | strategy P&L over window | long-VIXY move | time in-market |
|---|---|---|---|
| **Volmageddon 2018** | **−3.9%** | +75% | 54% |
| **COVID crash 2020** | **−5.6%** | +273% | 12% |
| 2022 bear | −2.1% | −25% | 94% |

A daily signal cannot react inside the intraday Feb-5-2018 spike, which accounts for the −3.9% window loss, while stepping out before the bulk of the post-spike move.

## 4. Where the profit comes from

### 4a. Attribution: the contango filter drives the result

Adding controls one layer at a time isolates where the drawdown reduction comes from:

| Construction | Sharpe | Calmar | maxDD |
|---|---|---|---|
| 1. constant short, no controls | 0.55 | 0.22 | −32.0% |
| 2. + causal vol-targeting (no filter) | 0.43 | 0.20 | −23.2% |
| 3. **+ contango filter (headline)** | **0.72** | **0.53** | **−15.4%** |
| &nbsp;&nbsp;&nbsp;alt: continuous roll-yield sizing | 0.61 | 0.36 | −32.4% |
| 4. + extra signal gates (gamma/vvix/vix_z/liq) | 0.42 | 0.24 | −14.4% |

A constant short collects the premium (Sharpe 0.55) at a −32.0% drawdown. Causal vol-targeting alone lowers Sharpe to 0.43 because VIXY's payoff depends on curve slope more than trailing realized vol. Adding the binary contango filter raises Calmar from 0.22 to 0.53 and cuts maxDD from −32.0% to −15.4% by sitting flat during backwardation. Layering extra signal gates on top (row 4) cuts Sharpe to 0.42 while shaving only 1 percentage point off maxDD.

![Construction ladder and signal attribution](../results/figures/strategy_research.png)

### 4b. Signal attribution: nothing improves on the filter

Adding any single risk overlay on top of the contango filter degrades Sharpe and Calmar (Δ vs the filter-only headline):

| Add-on | ΔSharpe | ΔCalmar | verdict |
|---|---|---|---|
| + dealer gamma (reduce on neg-γ) | −0.05 | −0.07 | null, consistent with [`GAMMA.md`](GAMMA.md) |
| + vol-of-vol (VVIX z) | −0.10 | −0.13 | hurts |
| + VIX z-score | −0.09 | −0.05 | hurts (marginal maxDD help only) |
| + liquidity (Amihud) | −0.07 | −0.10 | hurts |

The gamma overlay losing 0.05 Sharpe matches the forecasting study in `GAMMA.md`: gamma's incremental signal beyond VIX is under 1% of CRPS, too small to overcome daily gating friction.

### 4c. A learned sizing layer was tested and loses to the rule

To check whether binary in/out sizing leaves return on the table, I built a walk-forward Ridge regression predicting next-day carry from term structure, vol-of-vol, realized-vol lags, and gamma, then scaled the short position to predicted magnitude. Scaling size *within* the contango gate drops Calmar to 0.24 at −18.3% maxDD (DSR 0.30). Letting the model *replace* the gate drops Calmar to 0.15 at −26.4% maxDD (DSR 0.21), compared to the binary rule's 0.53 Calmar, −15.4% maxDD, and 0.64–0.79 DSR. The model is strictly causal (expanding walk-forward, train-only scaling, expanding exposure normalizer) and passes the same future-perturbation test as the main backtest. A separate volatility-forecasting benchmark where gradient boosting does beat HAR+VIX is in [`FORECASTING.md`](FORECASTING.md); it does not feed this strategy.

### 4d. A direction sleeve was tested and is a coin flip

A walk-forward logistic classifier (expanding window, monthly refit, 5-day embargo, train-only scaling) predicting next-day SPY direction from DIX flow, dealer gamma, trend, momentum, VIX regime, and relative volume scores an out-of-sample AUC of **0.51**. The fit collapses to closet-long (69% long, 3% short, +0.76 correlated to SPY) and is excluded from the book.

### 4e. What it is, in portfolio terms

The carry sleeve correlates **+0.62** with SPY because shorting volatility loads on the same equity crash states as holding stocks. Blending it into an equity portfolio barely moves portfolio Sharpe; the only difference is a shallower drawdown path.

Regressing daily carry returns on SPY and standard factors ([`src/spyvol/carry/factor_regression.py`](../src/spyvol/carry/factor_regression.py)) pins this down: CAPM beta is **0.43** (HAC t = 6.52) with annualized alpha of **+3.0%** (t = 1.22). Adding the Fama-French five factors and momentum moves alpha to **+3.4%** (t = 1.33), with SMB at +0.07 (t = 2.68) and no other meaningful loading. Splitting beta by market state shows the short-insurance payoff: beta is **0.18** on SPY up-days, **0.42** on down-days, **0.71** while in-market, **0.00** while flat, and **+0.01** (t = 0.11) across SPY's worst decile of days. The flat worst-decile slope does not mean immunity: the book is still in-market on 81% of those days and averages **−1.2%/day** during them.

| SPY drawdown > 10% | SPY (total return) | strategy, same dates | time in-market |
|---|---|---|---|
| 2011 debt-ceiling | −18.4% | **−4.8%** | 36% |
| 2015–16 | −13.0% | −6.9% | 85% |
| Volmageddon 2018 | −10.1% | −3.8% | 60% |
| Q4 2018 | −19.4% | −11.8% | 61% |
| COVID 2020 | −33.7% | **−5.6%** | 17% |
| 2022 bear | −24.5% | −10.3% | 93% |
| 2025 | −18.8% | −3.4% | 60% |

## 5. Robustness

- **Borrow is the binding cost.** Turnover is light (~12.5 flips/yr), so bid-ask spread barely matters: moving from 5 to 30 bps shifts Sharpe by 0.09. Because the book is short on ~92% of days and VIXY is chronically hard to borrow, borrow acts as a steady drag:

  | VIXY borrow (%/yr) | 0 | 3 (headline) | 5 | 8 | 12 | 18 | 25 |
  |---|---|---|---|---|---|---|---|
  | carry Sharpe | 0.76 | 0.72 | 0.69 | 0.64 | 0.58 | 0.49 | 0.38 |
  | carry Calmar | 0.58 | 0.53 | 0.50 | 0.44 | 0.37 | 0.28 | 0.19 |

  A VIX-conditioned borrow schedule (5% base plus stress add-on, averaging ~6% on short days) yields Sharpe 0.67, Calmar 0.48, maxDD −15.6%. The drawdown gap vs SPY survives past 20%/yr borrow, while Sharpe never clears SPY's once realistic borrow is applied.

- **Execution lag.** VIX-family indices print until 4:15pm ET while VIXY closes at 4:00pm ET, making same-close fills optimistic. Repricing fills ([`src/spyvol/carry/execution_lag.py`](../src/spyvol/carry/execution_lag.py)):

  | fill | Sharpe | Calmar | maxDD | CAGR |
  |---|---|---|---|---|
  | t−1 close (headline) | 0.72 | 0.53 | −15.4% | 8.1% |
  | next open | 0.72 | 0.41 | −20.1% | 8.3% |
  | next close (+1 full day) | 0.52 | 0.20 | −28.5% | 5.7% |

  Next-open fills leave Sharpe intact at 0.72 but deepen maxDD to −20.1% because exits absorb one overnight gap on days the curve inverts. Over Feb 1–15, 2018, same-close loses −1.8% vs −8.9% under a full extra day of lag. Of ~12.5 flips per year, ~3.6 fall within 1% of the `VIX/VIX3M = 1.0` boundary.

- **Selection-aware significance.** Deflated Sharpe is **0.64–0.79** across N = 22 variants tried in this document (lower bound from empirical Sharpe dispersion across trials; upper bound from the Bailey–López-de-Prado per-trial null). Sensitivity to larger trial counts and serial correlation is in the [robustness appendix](ROBUSTNESS.md). Cross-study search across the whole repository is discussed in [`docs/CROWDING.md`](CROWDING.md) §6.

- **Block-bootstrap 95% CI on Sharpe: [+0.25, +1.16]; P(Sharpe ≤ 0) = 0.001.** This tests significance against zero with no multiple-testing adjustment.

- **Paired drawdown inference.** A paired stationary bootstrap (5,000 draws, 90-day mean blocks applied identically to carry and SPY; [`src/spyvol/carry/drawdown_inference.py`](../src/spyvol/carry/drawdown_inference.py)) puts carry maxDD shallower than SPY's in **96% of draws**, with P(carry maxDD worse than −25%) = 8.4%. The ΔCalmar 95% CI is [−0.36, +0.48], spanning zero. Block-length sensitivity is tabulated in the [appendix](ROBUSTNESS.md).

- **Gap risk.** A single-series stationary block bootstrap of carry returns keeping return and in-market regime labels paired ([`src/spyvol/carry/gap_risk_mc.py`](../src/spyvol/carry/gap_risk_mc.py); 5,000 draws, 90-day mean block) puts P(maxDD worse than −20%) at 31%, −25% at 8%, and −30% at 2%, materially wider than the single realized −15.4% path.

- **Sub-period stability.** Because the rule comes from prior literature, these splits test regime stability:

  | Sub-period | carry Sharpe (HAC t) | carry Calmar | maxDD | SPY-excess Sharpe |
  |---|---|---|---|---|
  | 2011–2018 | +0.77 (t=2.3) | 0.70 | −12.1% | 0.73 |
  | 2019–2026 | +0.66 (t=2.1) | 0.59 | −13.3% | 0.80 |
  | 2018+ (post-XIV) | +0.49 (t=1.6) | 0.35 | −15.4% | 0.68 |

  Post-2018 (after XIV terminated and 0DTE options grew), Sharpe drops to 0.49 (t = 1.6), which is the realistic forward anchor over the pooled 0.72. Across 3,036 rolling 756-day windows, Sharpe is positive in 99.9% (median 0.75), while rolling Calmar beats SPY in only 54%. By era: pre-2020 +0.77 (t = 2.44); 2020–21 +0.82 (t = 1.40, n = 505); 2022+ +0.56 (t = 1.33). Dropping the top three days pulls 2020–21 to +0.58 and 2022+ to +0.41.

- **Threshold stability and few-days fragility.** Across `VIX/VIX3M` cutoffs from 0.97 to 1.05, Sharpe stays between 0.54 and 0.75; `1.00` gives 0.72 and is not the grid maximum (1.05 gives 0.75). Dropping the single best day leaves Sharpe 0.70; minus top-5 is 0.65; minus top-10 is 0.59.

- **Forward check.** The rule was frozen and then scored on the 145 sessions after these results end (2026-06-01 to 2026-12-24). It returned −2.3% excess of cash (−1.4% at next-open fills) with a −12.8% drawdown, against −4.8% and −13.6% for SPY (`results/forward_results.json`). With a Sharpe standard error near 1.3, that sample cannot confirm or reject the rule.

- **Capacity.** Each flip trades the full 0.2x book ([`src/spyvol/carry/capacity.py`](../src/spyvol/carry/capacity.py)). VIXY's typical dollar ADV is ~$45.5M (~$80.6M recently):

  | Book size | Flip trade | % of typical ADV | % of recent ADV |
  |---|---|---|---|
  | $1M | $200K | 0.44% | 0.25% |
  | $10M | $2M | 4.39% | 2.48% |
  | $50M | $10M | 21.97% | 12.41% |

  At ~12.5 flips/yr, a $1–10M book clears easily, whereas $50M moves the tape on flip days. VIXY is an ETF with finite share liquidity and locate constraints (locates tighten right when contango returns after stress), so larger size requires direct VIX futures.

- **Data staleness and margin.** VIX3M is present on every panel day in the current vintage with zero forward-filled observations. House margin on short VIXY often reaches 100% of notional, which is easily financed at 0.2x exposure; borrow binds before margin.

More checks live in [`ROBUSTNESS.md`](ROBUSTNESS.md) (other vehicles, trial counts, block lengths) and [`FUTURES.md`](FUTURES.md) (the same rule on real VIX futures, and a sizing idea that failed out of sample).

## 6. Limitations

- **Fill convention.** No intraday execution is modeled; next-open fills deepen maxDD to −20.1% and a full day of lag cuts Sharpe to 0.52 and maxDD to −28.5%. A daily signal cannot react inside a crash day such as Feb-5-2018.
- **Borrow sensitivity.** Net of realistic borrow, the strategy keeps its drawdown gap over SPY but trails SPY on Sharpe.
- **Left-tail risk.** Skew is −1.31 and excess kurtosis is 6.1. An overnight volatility gap while the book is still short is the residual risk a daily signal cannot hedge.
- **Post-2018 decay.** Post-XIV Sharpe drops to 0.49 (VIXY) and 0.44 (−0.5x SVXY); pooled 0.72 overstates recent conditions.
- **Vehicle.** On real VIX futures the plain rule earns Sharpe 0.57 over 2014–2026 after roll costs ([`FUTURES.md`](FUTURES.md)), so avoiding stock borrow does not rescue it.

### 6a. Risk in standard vocabulary: VaR, ES, stress, beta

From [`src/spyvol/carry/risk_tearsheet.py`](../src/spyvol/carry/risk_tearsheet.py), 99% 1-day historical VaR is **2.58%** and Expected Shortfall is **3.34%** (recomputed skew −1.31, excess kurtosis 6.11). A Cornish-Fisher expansion gives a *smaller* tail: VaR **1.58%**, ES **2.37%**. Decomposing the expansion shows why: the negative-skew terms (−0.96 linear skew, −0.64 skew²) overwhelm the kurtosis term (+1.43), pulling the adjusted quantile inside plain Gaussian. That is a known breakdown of Cornish-Fisher under heavy negative skew, so sizing must anchor on historical VaR/ES.

Co-drawdown episodes formatted as stress scenarios (source: `results/factor_regression_results.json`):

| Scenario | SPY move | Strategy move | % days in-market |
|---|---|---|---|
| 2011 US debt-ceiling downgrade | −18.4% | −4.8% | 36% |
| 2015–16 China slowdown / oil crash | −13.0% | −6.9% | 85% |
| Volmageddon 2018 | −10.1% | −3.8% | 60% |
| Q4 2018 rate-shock selloff | −19.4% | −11.8% | 61% |
| COVID 2020 | −33.7% | −5.6% | 17% |
| 2022 rate-hike bear market | −24.5% | −10.3% | 93% |
| 2025 tariff-shock selloff | −18.8% | −3.4% | 60% |

A 126-day (~6-month) rolling beta against SPY spans **+0.04 to +1.42** (mean +0.63, latest +0.55), while the recomputed pooled full-sample beta matches §4e's static CAPM beta of **0.43**. The gap between the 0.63 rolling mean and 0.43 pooled ratio reflects time-varying exposure (beta peaks around 2018 and 2022 when the strategy stays in-market through selloffs) plus Jensen-style ratio averaging across windows.

![Risk tearsheet](../results/figures/risk_tearsheet.png)

Standalone one-page PDF: [`report/risk_tearsheet.pdf`](../report/risk_tearsheet.pdf).

## 7. Why development stopped here

This strategy closed on 2026-10-05 without live deployment. The factor regression (+3.0%/yr CAPM alpha, t = 1.22), post-2018 Sharpe drop (0.49 on VIXY, 0.44 on −0.5x SVXY), and small dollar payoff on a retail tail budget (~$190/yr unexplained return at 10% SVXY on $25k) leave nothing to justify further tuning on daily ETP data.

Dead ends already ruled out and documented in this repo: dealer gamma / DIX overlays (`GAMMA.md`), ETP short-interest crowding (`docs/CROWDING.md`), naive vol-targeting on VIXY, Ridge/logistic daily overlays (§4c–4d), and fixed roll-yield sizing (`carry_rollyield`).

Continuous sizing on the futures curve looked like the best remaining lead. It has since been tested on 2014–2026 data under a frozen specification, and it failed ([`FUTURES.md`](FUTURES.md)).

Two directions remain open, and both need better data or market access:

1. **Direct index options (SPX puts or strangles)** instead of hard-to-borrow ETPs, with a tail floor priced from real VIX-option quotes. The Black-76 code here uses trailing realized volatility, which understates true option IV.
2. **Implied minus forecast variance** as a sizing signal with intraday execution, if a new information source outside daily VIX becomes available.

## 8. Reproduce

```bash
# after: pip install -e ".[dev]"
python -m spyvol.ingest.deep_pull                 # fetch free inputs; sha256 manifest + VIXY split check
python -m spyvol.carry.backtest     # full backtest + tables -> results/strategy_results.json
python -m spyvol.carry.execution_lag           # fill-convention sensitivity -> results/execution_lag_results.json
python -m spyvol.carry.factor_regression       # CAPM/FF6, state betas, co-drawdowns -> results/factor_regression_results.json
python -m spyvol.carry.drawdown_inference      # paired bootstrap on drawdown edge -> results/drawdown_inference_results.json
python -m spyvol.carry.gap_risk_mc             # regime-conditional gap-risk bootstrap -> results/gap_risk_mc_results.json
python -m spyvol.carry.capacity                # flip size vs VIXY dollar ADV -> results/capacity_results.json
python -m spyvol.carry.risk_tearsheet          # VaR/ES, stress table, rolling beta -> results/risk_tearsheet_results.json
python -m spyvol.figures.tearsheet   # PNG figure + report/risk_tearsheet.pdf
python -m spyvol.figures.strategy    # hero, headline, research figures + rolling_metrics_results.json
```

Raw data is fetched locally (SqueezeMetrics' terms bar redistribution): SqueezeMetrics GEX/DIX, CBOE VIX, yfinance SPY/VIXY/VIX-family, FRED DGS3MO. The fetcher pins the window end to the vintage behind the committed results (pass `--end` to extend) and writes `data/raw/deep_manifest.json`. Window: 2011-05 to 2026-05.

## References

- Alexander, C. and D. Korovilas (2012). *Diversification of Equity with VIX Futures: Personal Views and Skewness Preference.* Working paper, ICMA Centre.
- Cheng, I.-H. (2019). *The VIX Premium.* Review of Financial Studies 32(1), 180–227.
- Cooper, T. (2013). *Easy Volatility Investing.* SSRN working paper 2255327.
- Lo, A. W. (2002). *The Statistics of Sharpe Ratios.* Financial Analysts Journal 58(4), 36–52.
- Simon, D. and J. Campasano (2014). *The VIX Futures Basis: Evidence and Trading Strategies.* Journal of Derivatives 21(3), 54–69.
- Whaley, R. (2013). *Trading Volatility: At What Cost?* Journal of Portfolio Management 40(1), 95–108.
