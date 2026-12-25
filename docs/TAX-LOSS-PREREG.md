# Tax-loss selling in municipal closed-end funds: rules fixed before any result is read

Written 2026-12-25. Frozen by `TAX-LOSS-PREREG.sha256`. Code: `src/spyvol/regimes/tax_loss.py`. Second round of the regime loop.

**Who is on the other side.** Municipal bond closed-end funds are held mostly by US individuals who hold them for tax reasons. In late December they sell funds showing a loss, whatever the price, to claim it that year. Starks, Yong and Zheng (2006) documented the January rebound. Carrion and Zhang (2024) report it grew stronger over 19 more years. The funds are too small for most institutions.

**Rule, one specification, no fitted parameters.**
- Universe: the 64 municipal closed-end funds listed in the code, each needing 253 earlier daily prices.
- Signal, read at the close of the fifth-last trading day of December: the fund's price, without distributions, is below its price 252 trading days earlier. Holders of a year or less then show a loss.
- Buy every such fund in equal amounts at the close of the fourth-last trading day of December. Sell at the close of the last trading day of January. No trade in a winter with fewer than five such funds.
- Winter result: average total return across funds, minus 0.35% cost, minus 1.5 times the total return of VWITX (an unleveraged municipal bond fund) over the same days. The 1.5 stands in for the funds' usual leverage.
- Cost: US$0.99 an order on US$2,500 a fund (0.08% a round trip), a one-cent spread on a US$10 price (0.10%), and 0.17% for slippage and tax on distributions.

**Samples.** Development is winters starting 1991 to 2009. Holdout is winters starting 2010 to 2025. The holdout overlaps the 2024 paper's sample, so it is a check on this rule and not fresh evidence for the effect.

**Decisions.**
1. Development passes if the mean winter result is positive with t of at least 2.0 across winters, and the mean before costs is at least twice the cost.
2. Placebo: the same rule at the end of the other eleven months. The December mean must be higher than every other month's in development.
3. Only if both hold is the holdout read. It passes with a positive mean and one-sided p below 0.05 (Student t across winters), and a positive mean without the VWITX adjustment.
4. Positive but short of the bar is "not confirmed".

**Known bias.** Yahoo drops funds that merged or closed, so 56 of 122 tickers tried are missing. Closed-end funds usually merge into a sister fund at asset value, which should not inflate a five-week trade, but this cannot be checked with free data.
