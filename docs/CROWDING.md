# Does Crowding in the Short-Volatility Trade Amplify Its Own Unwind?

## Abstract

The contango filter in `STRATEGY.md` cuts drawdowns by stepping out when `VIX >= VIX3M`, but it does not explain why volatility spikes accelerate once they start. This study models short-volatility unwinds as a congestion game, derives four testable predictions, and checks them against public short-interest data.

In the model, leveraged/inverse volatility ETPs must buy vega as volatility rises while margin-constrained carry traders cover into the same move. Under linear price impact `λ` and aggregate constrained exposure `K`, shocks amplify by `m(K) = 1 / (1 − λK)`. Individual traders bear their own tail loss without pricing their contribution to `λK`, pushing the Nash equilibrium 1.18x to 1.77x above the social optimum across the calibrated parameter sweep (a direct consequence of `m'(x) > 0`).

Four empirical predictions were pre-registered in [`CROWDING-PREREG.md`](CROWDING-PREREG.md) and pushed before `crowding/hypothesis_tests.py` was written. Across 2,073 post-deleverage trading days of biweekly FINRA short interest (2018-03-01 to 2026-05-29):
- **P2 (tail asymmetry)** and **P3 (premium thinning)** failed outright (P = 0.477, with crowded drawdowns shallower at −9.3% vs −13.1%; P3 HAC t = −0.20).
- **P1 (amplification)** and **P4 (sizing value)** passed on the ADV-scaled primary measure `c2` (P1 HAC t = −2.22; P4 ΔmaxDD +1.3%, ΔCalmar +0.023) but flipped sign on dollar crowding `c1` (P1 HAC t = +4.74) and net crowding `c3` (+4.57).
- Because `c2` differs from `c1`/`c3` only by the `1/ADV$` denominator, I ran a post-hoc placebo substituting `1/ADV$` with zero short-interest data. It reproduced P1 at HAC t = −2.59 (correlation 0.70 with `c2`). Per prereg §9.4, this diagnostic is excluded from the official pass/fail tally, but it shows the P1 pass is a market-depth effect, not crowding.

VIX/HAR explains only 25.1% of `c2` itself, but `c2` says little about volatility: 1.2% of log realized volatility alone, and 0.013% beyond VIX/HAR. Overall result: null.

---

## 1. The question

Other tests in this repository screen a candidate predictor against a volatility target. Here I start from a market-structure mechanism and test its empirical footprints directly.

Leveraged and inverse volatility ETPs rebalance daily to a fixed leverage target, forcing them to buy vega into rising volatility on a public schedule. Margin-constrained short-volatility traders cover into the same move. In February 2018, inverse-ETP rebalance demand overwhelmed VIX futures liquidity.

If that feedback loop is strong at typical exposure levels, high crowding should amplify equity-to-vol shocks, deepen carry drawdowns, and compress realized carry. If it is weak or unobservable in public ETP short interest, the contango filter's drawdown reduction remains an empirical observation with no crowding explanation.

## 2. The model

Two groups hold short-volatility exposure: mechanical ETP rebalancers with price-insensitive, pre-announced demand, and discretionary carry traders facing a risk budget. With linear impact `λ` on net vega demand and aggregate constrained exposure `K`, an initial shock `r₀` resolves to a fixed point:

```
r = r₀ + λK·r    =>    r = r₀ / (1 − λK)    =>    m(K) = 1 / (1 − λK)
```

Critical crowding is `K* = 1/λ`. Below `K*`, the loop converges; at `K*`, any shock becomes self-amplifying.

Because carry suppresses realized vol as more capital enters (strategic complement) while raising `m(K)` for all participants in a spike (strategic substitute), individual traders face an externality. With payoff `π = μx − (Θ/2)x² − x·m(x)·s·p` in normalized exposure `x = K/K*`, an atomistic trader solves `μ − Θx − m(x)sp = 0`, whereas a social planner solves `μ − Θx − m(x)sp − x·m'(x)sp = 0`. Since `m'(x) = m(x)² > 0`, the extra term is strictly negative and `x_opt < x_Nash` whenever exposure is positive.

Impact is calibrated from ordinary-day depth alone: `λ = 4.36 × 10⁻¹⁰` per dollar, the median of `|VIXY return| / VIXY dollar volume` over 3,650 days (excluding 193 days above the 95th absolute-return percentile so crisis days never enter). That implies `K* = $2.29bn` at baseline `κ = 1` ($1.15bn to $4.58bn across the sweep). [`src/spyvol/crowding/model.py`](../src/spyvol/crowding/model.py) never loads a crowding series, making `K*` an out-of-sample calibration.

Even inside the model, the calibrated effect is modest: `x_Nash` sits at 3% to 11% of `K*` across all parameterizations, with equilibrium amplification of 1.03 to 1.12 and roughly 50% over-exposure relative to the social optimum. Crossing into unstable feedback requires market depth to evaporate simultaneously.

## 3. Data

Biweekly FINRA consolidated short interest for VIXY, VXX, UVXY, and SVXY covering settlement dates 2017-12-29 to 2026-04-30 (free). Short interest in long-volatility ETPs represents short-vol exposure; short interest in inverse SVXY enters with the opposite sign. Leverage weights were verified by regressing daily ETP returns on VIXY before and after the 2018-02-28 ProShares deleverage: UVXY moved from +1.988 to +1.477, and SVXY moved from −0.986 to −0.501.

Two data pitfalls had to be solved before running any test:

**Publication lag.** FINRA keys reports to settlement dates but publishes them over a week later. Auditing 24 consecutive FINRA release schedules showed lags of 9 to 12 calendar days (never above 12). Observations therefore enter at settlement + 15 calendar days, snapped to the next trading day, followed by `shift(1)` at the panel join.

**Split adjustment.** FINRA reports actual historical shares outstanding, while Yahoo Finance prices are back-adjusted for relentless reverse splits (13 on UVXY, 6 on VIXY). Multiplying raw shares by split-adjusted prices overstated notional by up to 2,500x on UVXY, producing a $3.1 trillion aggregate on the first pass. Dividing out the stored split history restores contemporaneous prices (medians $21.94 for VIXY and $19.41 for UVXY). The ADV dollar-volume denominator was unaffected because split adjustments cancel in price times volume.

Three measures are tested: `c1` (leverage-weighted dollar short interest across long-vol ETPs), `c2 = c1/ADV$` (primary, proportional to model loop gain `λK`), and `c3` (`c1` net of SVXY). Inference runs strictly post-deleverage from 2018-03-01 to 2026-05-29 (`n = 2,073`) so the two leverage regimes are never pooled.

## 4. Method

All specifications were fixed in [`CROWDING-PREREG.md`](CROWDING-PREREG.md) and pushed before [`src/spyvol/crowding/hypothesis_tests.py`](../src/spyvol/crowding/hypothesis_tests.py) existed. Predictions are tested against the richer baseline from `GAMMA.md` §5b (HAR terms, VIX level and z-score, two term-structure ratios, VVIX/VIX, and lagged ΔVIX) using HAC standard errors throughout.

The VIX-echo decomposition runs first because the gamma study in `GAMMA.md` closed on 97.8% redundancy with VIX/HAR; checking whether crowding is just another VIX proxy precedes every predictive regression.

## 5. Results

### 5a. Distinct from VIX, but close to uninformative

VIX/HAR explains 25.1% of `c2`, so short-interest crowding is not a disguised VIX series. But `c2` explains only 1.2% of log realized volatility alone and 0.013% beyond the baseline. By the measure used for dealer gamma, 98.9% of that small explanatory power is already in VIX/HAR, against 97.8% for gamma. Gamma starts with a large R² (0.307) and is redundant; crowding has little to begin with.

### 5b. Two predictions falsified, two sign-flip across measures

| | Prediction | Primary statistic | Outcome |
|---|---|---|---|
| P1 | Amplification | interaction HAC t = −2.22 | passes as pre-registered, flips sign on `c1`/`c3` |
| P2 | Tail asymmetry | P(deeper) = 0.477 | falsified |
| P3 | Premium thinning | HAC t = −0.20 | falsified |
| P4 | Signal value | ΔmaxDD +0.0130, ΔCalmar +0.0229 | passes on primary only, economically small |

P2 moves opposite to the model: high-crowding maxDD is −9.3% vs −13.1% in low-crowding periods. P3 is indistinguishable from zero across all three measures.

P1 and P4 pass only on `c2`. On `c1` and `c3`, the amplification interaction flips sign to +1.005 (t = +4.74) and +0.976 (t = +4.57), and P4 conditioning worsens both maxDD and Calmar. Even on `c2`, P4 moves maxDD from −15.4% to −14.1% and Calmar from 0.390 to 0.413 by halving exposure on 319 of 2,021 days. Three definitions of the same construct pointing in opposite directions indicates specification dependence.

### 5c. Post-hoc diagnostic: the `1/ADV$` denominator

Because `c2` differs from `c1` and `c3` only by dividing by `ADV$`, I substituted `1/ADV$` directly into the P1 interaction slot with zero short-interest data. That placebo reproduced the amplification effect at HAC t = −2.59 (stronger than `c2`'s −2.22), and `1/ADV$` correlates 0.70 with `c2`.

Under prereg §9.4, this check is labelled post hoc and excluded from the recorded pass/fail count, leaving P1's formal table row intact. Practically, it explains why `c2` disagreed with `c1` and `c3`: the interaction was picking up thin market depth, not short-interest crowding.

### 5d. Model vs data

Observed median loop gain is 0.0168, below the model's Nash equilibrium range of 0.0271 to 0.1085 and implying amplification of just 1.017. Both theory and data point to a weak effect at observed ETP short-interest levels.

### 5e. February 2018 case study

The composite aggregate starts on 2018-02-16 because relaunched VXX has no history before 2018-01-25, so February 2018 is descriptive on VIXY alone.

VIXY short interest did jump 64.7% from 568,058 shares to 935,475 by the Jan-31 settlement, but FINRA did not release that report until Feb-15, ten days after Volmageddon. The publication lag makes public short interest useless as a live crash indicator even when a real buildup occurs. Over Feb 5–9, VIXY jumped +51.6% while the contango-filtered carry sleeve lost −0.02% because the term-structure gate was already flat.

## 6. Cross-study search across this repository

Each study in this repo reports its own Deflated Sharpe or Diebold-Mariano p-value, but none adjusts for testing multiple signal families on overlapping SPY/VIX data: dealer gamma (six formulations), dark-pool flow (DIX), put-call skew (two formulations), walk-forward Ridge sizing, a logistic direction sleeve, four construction overlays (gamma, VVIX, VIX-z, liquidity), vol-targeting, continuous roll-yield sizing, term-structure PCA sizing, three crowding measures across four predictions, and three pilots whose code is not in this repository (reinforcement-learning sizing, a cross-index test, and intraday gamma).

The true selection set is the union of all families tested. Any per-study statistic therefore understates multiple-testing risk. In particular, the 0.93 DSR printed for P4 is degenerate because three trials cannot estimate cross-variant dispersion cleanly. This caveat applies retroactively to `GAMMA.md` and `STRATEGY.md` §4b–4d.

## 7. Conclusion

Inside the model, the congestion externality (`x_Nash > x_opt`) follows directly from `m'(x) > 0` across 135 parameter combinations, but observed ETP crowding sits at a few percent of critical `K*`, where predicted amplification is negligible.

Empirically, public FINRA short interest does not explain `STRATEGY.md`'s drawdown profile. The test rules out publicly observable ETP short interest as a predictor of vol amplification, drawdown depth, or carry thinning on 2018–2026. It does not rule out unobserved crowding in VIX futures, options, or OTC swaps, nor does it alter the fact that FINRA's two-week reporting lag misses fast unwinds like February 2018.

## 8. Reproduce

```bash
# free data, no licensed feeds
python -m spyvol.ingest.short_interest_pull          # FINRA short interest + splits -> data/raw/short_interest/
python -m spyvol.ingest.short_interest_pull --check  # validate coverage and publication-lag rule
python -m spyvol.crowding.model             # -> results/crowding_model_results.json
python -m spyvol.crowding.hypothesis_tests              # -> results/crowding_test_results.json
pytest tests/test_crowding.py -q                     # no-lookahead, publication-lag, and model gates
```

Every statistic above traces to `results/crowding_model_results.json` or `results/crowding_test_results.json`.

## 9. References

Brunnermeier, M. and Pedersen, L. (2009). Market Liquidity and Funding Liquidity. *Review of Financial Studies* 22(6).

Kyle, A. (1985). Continuous Auctions and Insider Trading. *Econometrica* 53(6).

Politis, D. and Romano, J. (1994). The Stationary Bootstrap. *Journal of the American Statistical Association* 89(428).

Bailey, D. and Lopez de Prado, M. (2014). The Deflated Sharpe Ratio. *Journal of Portfolio Management* 40(5).

Simon, D. and Campasano, J. (2014). The VIX Futures Basis: Evidence and Trading Strategies. *Journal of Derivatives* 21(3).
