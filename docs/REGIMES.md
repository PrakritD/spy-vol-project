# Looking for a Trade That Pays

The short-VIXY rule is a risk premium: it earns in calm markets and loses in shocks. This study looks for trades against someone who has to deal at a bad price, and asks whether any pays after costs, ideally when the short-VIXY rule does not.

**Seven tried, one still alive.** Buying municipal closed-end funds that tax sellers dump in late December passed its frozen holdout. It is promising, not proven, and small in dollars.

| | Who is on the other side | Development, net | Verdict |
|---|---|---|---|
| R1 | 60/40 funds that must sell what has risen | Sharpe 0.79, t = 3.11 | Failed holdout: Sharpe 0.26, t = 0.54 |
| V1 | Buyers of overnight volatility protection | Sharpe −0.04 | Dropped: costs equal the gain |
| V2 | Leveraged VIX funds that must chase the close | Sharpe 0.68, t = 1.82 | Dropped: below t = 2 |
| V3 | Hedgers ahead of Fed, inflation and jobs days | Sharpe 0.57, t = 1.65 | Dropped: below t = 2 |
| V4 | Funds that can only hold the front two VIX futures | Sharpe −1.41 | Dropped: loses before costs |
| V5 | Hedgers still paying crisis prices after a shock | Sharpe 0.75, t = 2.31 | Dropped: worse than the plain rule (0.81) |
| **T1** | **Individuals selling losing funds before year-end** | **+2.35% a trade, t = 2.09** | **Passed holdout: +1.04%, t = 2.01** |

Rules were fixed in [`REGIME-LOOP-PREREG.md`](REGIME-LOOP-PREREG.md) and [`TAX-LOSS-PREREG.md`](TAX-LOSS-PREREG.md), and each attempt was logged in [`ledger.jsonl`](../ledger.jsonl) before its result was read. The holdouts of V1 to V5 were never opened.

## R1: a good stress trade that has faded

Harvey, Mazzoleni and Melone (2025) show that 60/40 funds sell stocks after stocks beat bonds, which lowers the next day's return. Their rule, copied exactly onto SPY and IEF, earned 13.2% a year when VIX was above its one-year median and 2.3% when below, with a skew of +4.4. That is the mirror image of short volatility.

On the 947 days after the paper's sample ends it earned 1.4% a year (t = 0.54). Net returns by year were +4.6%, +2.7%, +0.8% and −2.6%. The test had less than an even chance of confirming the original effect, so this is "not confirmed", not "disproved". Combining it with the short-VIXY rule gave a Sharpe of 0.53 over that period, against 0.55 for short-VIXY alone.

## T1: buying what tax sellers dump

Municipal closed-end funds are held mostly by US individuals. In late December they sell funds showing a loss to claim it that year, which pushes prices below the value of the bonds inside. Starks, Yong and Zheng (2006) documented the January rebound, and Carrion and Zhang (2024) found it had strengthened.

**Rule.** At the fourth-last close of December, buy every fund priced below its level a year earlier. Sell at the end of January.

| Net per trade, after 0.35% cost and 1.5 times a municipal bond fund | Trades | Mean | t | Positive |
|---|---|---|---|---|
| Development, winters 1991–2009 | 12 | +2.35% | 2.09 | 92% |
| Holdout, winters 2010–2025 | 12 | +1.04% | 2.01 | 75% |

The better evidence came afterwards, from comparing price with each fund's own asset value ([`discounts.py`](../src/spyvol/regimes/discounts.py)). This needs no hedge, so bond returns cannot explain it:

| Change in price over asset value, late December to end of January | December | Other months |
|---|---|---|
| All funds | +1.98% (t = 3.9, 28 winters) | +0.14% |
| Funds with a one-year loss | +2.62% (t = 5.1) | +0.23% |
| Funds with a loss minus the rest | +0.91% (t = 6.2) | +0.35% |

### Why it is not proven

An independent review tried to break the result. It found no look-ahead error, and these weaknesses:

- **It misses the bar for eight logged attempts.** That needs t = 2.73. The holdout has 2.01.
- **The cause is only partly shown.** Funds also rebounded in winters when almost none had losses (+1.20%, t = 1.0, 7 winters). Some of this is a general January effect.
- **A fairer hedge shrinks it.** The funds move about 1.9 times as much as the bond fund lately, not 1.5. With each winter's measured figure the holdout falls to +0.67% (t = 1.62).
- **It leans on two winters.** Without 2018 and 2022 the holdout mean is +0.54% (t = 1.14).
- **Costs are assumed.** Above 0.46% a trade the holdout no longer passes. No spread data was available.
- **Closed funds are missing.** Yahoo has no history for most merged funds.
- **The holdout is not fresh.** It overlaps the 2024 paper's sample.

### What it is worth

About 1% on the money used, once a year, for five weeks. On US$15,000 that is roughly US$150 a winter hedged, or US$310 on average without the hedge, which also carries bond risk: the worst unhedged holdout winter lost 5.0%.

### This winter

On 2026-12-24, 61 of 64 funds showed a one-year loss, after a bond sell-off in September. A six-fund paper trade is fixed in [`TAX-LOSS-FORWARD-PREREG.md`](TAX-LOSS-FORWARD-PREREG.md), entered on 2026-12-28 and closed on 2027-01-29. Its main job is to measure real spreads.

## Reproduce

```bash
python -m spyvol.ingest.regimes_pull         # free data; V2 and V4 also need `make futures-data`
python -m spyvol.regimes.screen dev          # the six candidates
python -m spyvol.regimes.screen holdout      # R1 only
python -m spyvol.regimes.tax_loss dev
python -m spyvol.regimes.tax_loss holdout
python -m spyvol.regimes.tax_loss review      # the checks listed above
python -m spyvol.regimes.discounts           # price against asset value
```

## References

- Carrion, A. and Zhang (2024). Journal of Financial Research 47(4), 1207–1227. Read in abstract only.
- Harvey, C., M. Mazzoleni and A. Melone (2025). *The Unintended Consequences of Rebalancing.* NBER Working Paper 33554.
- Muravyev, D. and X. Ni (2020). Journal of Financial Economics 136(1), 219–238. The overnight premium behind V1; read in summary only.
- Starks, L., L. Yong and L. Zheng (2006). Journal of Finance 61(6), 3049–3067. Read in abstract only.
