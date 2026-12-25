# The Same Trade on Real VIX Futures

Two questions. Does the contango rule work better on VIX futures, where there is no stock to borrow? And can the shape of the futures curve set a better position size than on or off?

No to both. The second one looked like a yes for a while: on 2010–2013 data, sizing by curve slope lifted Sharpe from 1.09 to 1.63. I froze the specification, fetched twelve more years of data, and it scored **0.03 against 0.49** for the plain rule.

![PCA sizing against the plain gate, before and after the test](../results/figures/term_pca_oos.png)

## Futures instead of an ETF

[`curve.py`](../src/spyvol/futures/curve.py) holds a constant 30-day maturity across the front two VX contracts and shorts it under the usual rule. This table covers 2008–2013 and charges 10 bps on size changes and rebalancing, but not the cost of rolling contracts:

| | Window | Sharpe | Calmar | maxDD |
|---|---|---|---|---|
| VX futures short | 2008–2013 | 1.09 | 1.04 | −11.9% |
| VIXY short | 2011–2013 | 1.13 | 1.46 | −9.0% |
| VX futures short, same dates as VIXY | 2011–2013 | 0.85 | 0.95 | −11.1% |

Daily returns correlate 0.96 with VIXY. On matching dates the futures version trails even though it pays no borrow, probably because this weighting is coarser than VIXY's own roll schedule.

## Sizing by the curve's slope

[`term_pca.py`](../src/spyvol/futures/term_pca.py) runs a walk-forward principal component analysis on six points of the futures curve, from 30 to 180 days. The second component tracks slope, and the short is scaled by it. On 2010–2013 (931 days, one untuned specification):

| | Sharpe | Calmar | maxDD |
|---|---|---|---|
| Plain gate | 1.09 | 1.11 | −12.3% |
| PCA-sized gate | 1.63 | 2.21 | −8.9% |

### The out-of-sample test

I had assumed that extending this needed a paid data feed. It does not: CBOE publishes every listed contract from 2013 on, at a different address from the archive I first used. Before fetching those files I fixed the signal, the costs and the pass rule in [`TERM-PCA-PREREG.md`](TERM-PCA-PREREG.md). The test charges for every contract traded, including the daily roll.

Results for 2014-01-02 to 2026-05-29, 2,976 days ([`term_pca_oos.py`](../src/spyvol/futures/term_pca_oos.py)):

| | Sharpe | Calmar | maxDD |
|---|---|---|---|
| Plain gate | 0.49 | 0.33 | −16.7% |
| PCA-sized gate | 0.03 | −0.00 | −24.5% |

The Sharpe difference is −0.46, with a 95% interval of −0.87 to +0.05. The rule for passing was an interval entirely above zero, so **it fails**.

| Sharpe by era | 2014–17 | 2018–19 | 2020–21 | 2022–26 |
|---|---|---|---|---|
| Plain gate | 0.58 | −0.07 | 0.92 | 0.42 |
| PCA-sized gate | −0.18 | 0.08 | 0.07 | 0.03 |

Costs are not the reason. With zero cost the PCA version still scores 0.08 against 0.57, and at a full tick per side it scores −0.02 against 0.41.

### Why it broke

This part is after the fact and was not in the specification. The score is standardized against all history since 2008, so it asks whether today's curve is steep compared with the years after the 2008 crisis. After 2013 the answer was usually no. The sleeve held a position on 34% of the days the plain rule was in the market, and on none at all in 2014, 2015 or 2018.

The original gap was weak too. A paired bootstrap on 2010–2013 gives a 95% interval of −0.04 to +1.03 for the Sharpe gain, a check I should have run the first time.

### Limits

- The specification and the results reached this repository in the same commit. The record of which came first is my own log: the test was entered in [`ledger.jsonl`](../ledger.jsonl) at 2026-12-25T11:19:32Z, and the data was fetched at 2026-12-25T11:19:49Z.
- The method needs contracts on both sides of the 30-day point, so it skips 144 days for both versions. On all days the plain gate scores 0.57 instead of 0.49.
- Costs assume half a tick plus the $1.51 exchange fee per contract per side. Broker commission is left out of the base case.

## Black-76 groundwork for a tail floor

[`src/spyvol/futures/black76.py`](../src/spyvol/futures/black76.py) implements European futures-option pricing, verified against put-call parity and zero-vol / deep-ITM / deep-OTM boundary limits (`tests/test_black76.py`). [`src/spyvol/futures/tail_floor_demo.py`](../src/spyvol/futures/tail_floor_demo.py) evaluates a 30-day, 20%-OTM VIX call across 2008–2013: average cost 1.9% of forward (median 1.3%, range 0.2–6.8%).

These figures are lower bounds, not live quotes: the repo has no VIX-options tape, so sigma uses trailing 60-day realized vol, which persistently sits below true VIX-option implied vol. The realized-vol proxy priced protection *cheaper* than average the day before both Lehman (0.99% of forward) and the 2010 flash crash (0.79%) against the 1.9% mean, illustrating why a realized-vol proxy is blind right before sudden spikes.

