# Short Volatility on SPY: What Survives Testing

[![ci](https://github.com/PrakritD/spy-vol-project/actions/workflows/ci.yml/badge.svg)](https://github.com/PrakritD/spy-vol-project/actions/workflows/ci.yml)

A side project on one trade and the ideas meant to improve it. The trade shorts VIXY, a fund that tracks VIX futures, whenever the VIX is below its three-month counterpart. That rule comes from Simon and Campasano (2014). I added signals, models and better instruments, and tested whether any of them helped.

**None of them improved it.** The plain rule cut the worst drawdown to less than half of SPY's, but its Sharpe ratio is slightly lower and its alpha is not statistically distinguishable from zero. I treat it as a fairly priced risk premium and do not trade it.

![Equity and drawdown, short-volatility carry against buy-and-hold SPY](results/figures/strategy_hero.png)

| 2011–2026, net of costs, excess of cash | Short-vol rule | SPY |
|---|---|---|
| Return per year | 8.1% | 12.3% |
| Sharpe | 0.72 (0.49 since 2018) | 0.76 (0.68 since 2018) |
| Worst drawdown | −15.4% (−20.1% if filled at the next open) | −33.8% |
| Alpha against SPY | +3.0% per year, t = 1.22 | |

## The studies

| Question | Answer | Write-up |
|---|---|---|
| Does the basic trade work? | It earns a premium with shallower drawdowns, but no measurable alpha. | [Strategy](docs/STRATEGY.md) |
| Does dealer gamma predict volatility? | Yes, but 97.8% of what it knows is already in the VIX and recent volatility. | [Gamma](docs/GAMMA.md) |
| Can machine learning forecast volatility better? | No. Gradient boosting only ties the standard model, and a small neural network is 4.2% worse. | [Forecasting](docs/FORECASTING.md) |
| Does the futures curve give a better position size? | It looked excellent on 2010–2013 data, then failed a pre-registered test on 2014–2026: Sharpe 0.03 against 0.49. | [Futures](docs/FUTURES.md) |
| Does crowding in the trade cause the blowups? | Not that public short-interest data can show. Two of four pre-registered predictions failed, and a placebo explained a third. | [Crowding](docs/CROWDING.md) |
| Is there a trade that pays because someone is forced to sell? | Seven tried. One passed its holdout: buying municipal bond funds dumped for tax reasons in late December, about +1% a trade. Promising, not proven. | [Regimes](docs/REGIMES.md) |

The regimes study is the newest. The futures study is the one I would read first. The [robustness checks](docs/ROBUSTNESS.md) cover other funds, trial counts and bootstrap settings.

![Curve-based sizing before and after its out-of-sample test](results/figures/term_pca_oos.png)

## How results are kept honest

- **Look-ahead tests.** The suite changes future data and checks that past positions do not move. It also plants a deliberate leak and checks that the test catches it.
- **Specifications before data.** The crowding, futures-sizing and regime tests were written down before their results existed ([crowding](docs/CROWDING-PREREG.md), [futures](docs/TERM-PCA-PREREG.md), [regimes](docs/REGIME-LOOP-PREREG.md), [tax-loss](docs/TAX-LOSS-PREREG.md)).
- **Real costs.** Results include spread, stock borrow and rebalancing. The 2014–2026 futures test also charges for rolling contracts.
- **Traceable numbers.** The write-ups quote JSON files in [`results/`](results).

## Run it

Python 3.12 or later. The tests and the [walkthrough notebook](notebooks/strategy_walkthrough.ipynb) run without downloading any data.

```bash
make install    # package and dev tools
make test       # look-ahead gates and unit tests on synthetic data
make deep       # download the free inputs
make strategy   # rebuild the backtest
make help       # everything else
```

Raw data is downloaded, not committed, because SqueezeMetrics does not allow redistribution. Everything is free except one $95 options dataset, used for the 21-month gamma sample. The code layout is described in [Architecture](docs/ARCHITECTURE.md).

## What is next

- Paper-trade the tax-loss idea from 28 December 2026 to 29 January 2027, to measure real spreads.
- Sell SPX options directly instead of using a fund, which needs real option quotes.
- Test dealer gamma on intraday data, where the hedging happens.

## License

MIT. This is research, not investment advice.
