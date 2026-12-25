# Pre-registration: PCA slope sizing out of sample, and a forward check of the carry rule

Written 2026-12-25, before the post-2013 VIX futures data was fetched. Frozen: the sha256 is in
`docs/TERM-PCA-PREREG.sha256`, and later corrections go in the results write-up, not here.

## Why

On 2010-2013 VIX futures, scaling the contango short by a walk-forward PCA slope score raised
Sharpe from 1.09 to 1.63 (931 days, one untuned specification). The project treated that as a
proof of concept because the free futures archive it used ends its clean coverage in 2013. CBOE
publishes current per-contract files at another address, so 2014 onward can be tested for free.

## What had already been seen

- Short VIXY with the same contango gate over 2011-2026 (Sharpe 0.72, 0.49 after 2018). The
  binary-gate arm on futures should land near those numbers and is not a discovery.
- The first and last rows of nine contract files, read to check that the files exist.
- Not seen: any PCA score, size, or strategy return after 2013.

The re-run of the old window also gave a paired bootstrap for the original gap: +0.54 Sharpe,
95% interval -0.04 to +1.03. So the original result was not significant on its own terms.

## Part A: the test

**Hypothesis.** PCA slope sizing has a higher Sharpe than the binary gate, net of costs, on
2014-01-02 to 2026-05-29.

**Signal.** `futures/term_pca.py` exactly as it stands: tenors 30 to 180 days, 504-day initial
train, 21-day refit, 5-day embargo, cap 2.0, notional 0.20, gate `VIX < VIX3M` at the prior
close. The expanding window still starts in 2008. Nothing is tuned.

**Data.** The 2008-2013 archive before 2014-01-01, CBOE's current monthly contracts after it.
Stop without reading returns if any check fails:
1. at least 99% of overlapping 2013 settles agree to within 0.05 points;
2. held contracts lack a settle on no more than 0.5% of contract-days;
3. the median ratio of final settlement to that day's VIX open is within 3% of 1;
4. no gap between consecutive rows exceeds 7 calendar days.

**Costs.** Every contract traded pays per side: size changes, gate flips, and the daily roll,
which the earlier study did not charge. Base is half the outright tick (0.025 points) plus the
CFE customer fee of $1.51 per contract (0.0015 points). Stress is a full tick plus the fee.
Sources, read 2026-12-25:
- fee: <https://res.cboe.com/us/futures/membership/fee_schedule/cfe>, which excludes the CFE
  regulatory fee;
- $1,000 multiplier and 0.05-point tick:
  <https://www.cboe.com/tradable_products/vix/vix_futures/specifications/>.

Broker commission is not included, because no commission page could be read to cite. The stress
case is meant to cover it.

**Decision.** One primary statistic: the Sharpe difference, PCA minus binary, at base cost, with
a paired stationary bootstrap (5,000 draws, 90-day mean block, seed 7). It passes only if the
lower end of the 95% interval is above zero. Scaling the old window's bootstrap error to this
sample gives a standard error near 0.15, so a true gap of about 0.41 would be found 80% of the
time. A smaller real effect could be missed.

**Reported but not decisive.** Calmar and drawdown differences, HAC t-statistics, four eras
(2014-17, 2018-19, 2020-21, 2022-26), and Sharpe at zero, base and stress cost.

## Part B: forward check of the headline rule

Short 0.20x VIXY when `VIX < VIX3M` at the prior close, 10 bps turnover, 3% borrow, on
2026-06-01 to 2026-12-24, the sessions after the committed results end. Report return, Sharpe,
drawdown and time in market, for same-close and next-open fills, next to SPY.

There is no pass or fail. About seven months gives a Sharpe standard error near 1.3, which
cannot confirm or reject anything. VIX, VIX3M and VIXY closes for 11 of these sessions are
already in `results/paper_log.csv`.
