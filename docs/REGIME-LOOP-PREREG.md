# Regime loop: rules fixed before any result is read

Written 2026-12-25. Frozen by `REGIME-LOOP-PREREG.sha256`. Code: `src/spyvol/regimes/screen.py`.

## Question

Is there a trade against a named forced or constrained counterparty that makes money after costs, and does it pay in a different volatility regime from the short-VIXY rule?

## Candidates

All are single specifications with no fitted parameters. Signals use data up to the stated close.

| ID | Who is on the other side | Rule | Regime it should pay in |
|---|---|---|---|
| R1 | 60/40 funds forced to sell what has risen | Harvey, Mazzoleni and Melone (2025), section 4 and appendix B exactly, on SPY and IEF. Weight = average of -Threshold/1.5% and the month-end Calendar sign. Threshold averages deltas 0% to 2.5% in steps of 0.1%. | Stress |
| V1 | Hedgers paying to hold protection overnight | Short 0.2x VIXY from close to next open when the previous close had VIX < VIX3M | Calm |
| V2 | Leveraged VIX funds forced to buy after rises and sell after falls | Forced flow = fund assets(t-1) x L(L-1) x VIXY return(t), over 21-day average front-two VX dollar volume. If its absolute size exceeds the trailing 252-day 90th percentile, take 0.2x VIXY against it for one day. | Stress |
| V3 | Hedgers paying up before scheduled news | Short 0.2x VIXY from the close before to the close of each FOMC, CPI and jobs-report day | Any |
| V4 | Funds that can only hold the front two VX contracts | Short 30-day, long 120-day constant-maturity VX, hedge ratio = trailing 252-day beta, when VIX < VIX3M. 0.2x on the short leg. | Calm |
| V5 | Hedgers still paying crisis prices after the crisis | Short 0.2x VIXY when VIX < VIX3M and the curve was inverted at any close in the previous 21 days | After stress |

## Costs, per side of notional traded

SPY 1.1 bp, IEF 1.6 bp, VIXY 4 bp (US$0.99 an order on a US$10k clip, moomoo AU schedule checked 2026-11-16, plus half of a one-cent spread). VX: half a tick (0.025 points) plus US$1.51 a contract. VIXY borrow 3% a year while short.

## Samples

| | Development | Holdout |
|---|---|---|
| R1 | 2003-01 to 2023-03-17 (inside the paper's own sample) | 2023-03-18 to 2026-12-24 |
| V1, V3, V5 | 2011-02 to 2018-12-31 | 2019-01-01 to 2026-12-24 |
| V2, V4 | 2014-07 to 2018-12-31 | 2019-01-01 to 2026-12-24 |

The VIXY holdout is only partly clean. The full-day short was already studied through 2026-12, so its holdout sign is known. The overnight split, the flow signal, the event days, the calendar spread and the post-stress subset have not been read.

## Decisions

1. **Development pass:** net mean above zero with HAC t of at least 2.0, and gross return at least twice cost. Anything else is dropped and its holdout is not read.
2. **V1 and V5 must also beat the full-day short** on net Sharpe in development, since they are subsets of it.
3. **Holdout pass:** net mean above zero, with a one-sided HAC p-value below 0.05 divided by the number of candidates that reach the holdout.
4. **R1 fills at the same close that sets the signal**, as in the paper. A version filled at the next open must also have a positive net mean in the holdout, or R1 fails.
5. **Combined book, only if R1 passes development.** 50/50 by trailing 126-day volatility between R1 and the existing full-day rule, each scaled to 10% a year and capped at 3x. Reported on R1's holdout against each part alone. Descriptive, no pass mark.
6. A holdout that is positive but misses its bar is reported as "not confirmed", not as a pass.
