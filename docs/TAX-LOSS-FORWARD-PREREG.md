# Tax-loss trade, winter 2026: paper trade fixed in advance

Written 2026-12-25, before the entry date. Frozen by `TAX-LOSS-FORWARD-PREREG.sha256`. No real money.

**Why.** The historical test buys every losing fund, which needs US$22,000 to US$160,000. This version fits an account under US$25,000 and measures the one thing the history cannot show: real spreads and fills.

**Picks.** From the close of 2026-12-24: the six funds with the largest one-year price loss among those trading at least US$500,000 a day (63-day median). Output of `python -m spyvol.regimes.tax_loss signal`:

```
2026-12-24: 61 of 64 funds show a one-year loss
        close  loss_1y  dollars_a_day
ticker                               
NAC      9.22  -0.2153   1.434596e+07
NAD      9.57  -0.2032   1.810357e+07
NAN      9.00  -0.1979   1.970676e+06
NZF     10.04  -0.1968   1.410413e+07
NMZ      8.18  -0.1933   1.621024e+07
NEA      9.33  -0.1929   2.318382e+07
```

All six are run by Nuveen, so they will move together. The rule is kept as written.

**Trade.** Buy US$2,500 of each at the close of Monday 2026-12-28. Sell at the close of Friday 2027-01-29. Fees: US$0.99 an order (moomoo AU US-share schedule, checked 2026-11-16).

**Record.** Bid, ask and last at about 15:50 New York time on both dates. Fund asset value on both dates.

**Report.**
1. Quoted round-trip spread plus fees, against the 0.35% assumed. If the average is above 0.70%, half the historical edge before costs, the idea is dropped.
2. Return net of measured costs; return minus 1.5 times VWITX; change in price over asset value.

One winter cannot confirm or reject the return. Only item 1 carries a decision.
