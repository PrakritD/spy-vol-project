PY ?= python

.DEFAULT_GOAL := help

.PHONY: help install test lint strategy robustness gamma forecast futures crowding regimes forward figures \
        notebook all clean deep futures-data regimes-data short-interest quote sample data

help:                            ## list targets (spyvol's uniform entry point)
	@grep -E '^[a-zA-Z_-]+:.*## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*## "}; {printf "  %-16s %s\n", $$1, $$2}'

# ---------------------------------------------------------------- studies ----
install:                        ## editable install + dev tools (pytest, ruff)
	pip install -e ".[dev]"

test:                           ## data-free test suite (the no-lookahead gate runs on synthetic panels)
	$(PY) -m pytest -q

lint:                           ## ruff over src and tests
	$(PY) -m ruff check src tests

strategy:                       ## STRATEGY.md: VRP-carry backtest + robustness -> results/strategy_results.json
	$(PY) -m spyvol.carry.backtest

robustness:                     ## docs/ROBUSTNESS.md and STRATEGY.md section 5 (needs `make strategy` first)
	$(PY) -m spyvol.carry.execution_lag
	$(PY) -m spyvol.carry.factor_regression
	$(PY) -m spyvol.carry.drawdown_inference
	$(PY) -m spyvol.carry.gap_risk_mc
	$(PY) -m spyvol.carry.capacity
	$(PY) -m spyvol.carry.cross_vehicle
	$(PY) -m spyvol.carry.risk_tearsheet

gamma:                          ## docs/GAMMA.md: does dealer gamma add to VIX?
	$(PY) -m spyvol.gamma.deep_history
	$(PY) -m spyvol.gamma.deep_robustness

futures:                        ## docs/FUTURES.md: the rule on VIX futures + the pre-registered sizing test
	$(PY) -m spyvol.futures.curve
	$(PY) -m spyvol.futures.term_pca
	$(PY) -m spyvol.futures.term_pca_oos
	$(PY) -m spyvol.futures.tail_floor_demo

forward:                        ## score the frozen rule on 2026-06-01..2026-12-24
	$(PY) -m spyvol.carry.forward

forecast:                       ## docs/FORECASTING.md: ML benchmark -> results/forecast_bench_results.json
	$(PY) -m spyvol.forecasting.benchmark

regimes:                        ## docs/REGIMES.md: trades against forced sellers
	$(PY) -m spyvol.regimes.screen dev
	$(PY) -m spyvol.regimes.screen holdout
	$(PY) -m spyvol.regimes.tax_loss dev
	$(PY) -m spyvol.regimes.tax_loss holdout
	$(PY) -m spyvol.regimes.tax_loss review
	$(PY) -m spyvol.regimes.discounts

regimes-data:                   ## free inputs for docs/REGIMES.md
	$(PY) -m spyvol.ingest.regimes_pull

crowding:                       ## docs/CROWDING.md: closed-form crowding model + the pre-registered P1-P4 tests
	$(PY) -m spyvol.crowding.model
	$(PY) -m spyvol.crowding.hypothesis_tests

figures:                        ## regenerate committed figures
	$(PY) -m spyvol.figures.deep_history
	$(PY) -m spyvol.figures.strategy
	$(PY) -m spyvol.figures.forecast
	$(PY) -m spyvol.figures.tearsheet
	$(PY) -m spyvol.figures.term_pca

notebook:                       ## execute the narrative walkthrough in-place (embeds outputs)
	$(PY) -m nbconvert --to notebook --execute --inplace notebooks/strategy_walkthrough.ipynb


all: strategy robustness gamma forecast futures crowding regimes figures notebook test   ## regenerate everything (after the data targets)


# ---------------------------------------------------------------- data ingest ----
# (free data is fetched, not committed; the 21-month OPRA sub-study used the Databento flow below)
deep:                           ## free deep-history inputs behind STRATEGY.md, GAMMA.md and FORECASTING.md (no charge)
	$(PY) -m spyvol.ingest.deep_pull
	$(PY) -m spyvol.ingest.deep_pull --check

futures-data:                   ## free CBOE VIX futures behind docs/FUTURES.md (no charge)
	$(PY) -m spyvol.ingest.vix_futures_pull
	$(PY) -m spyvol.ingest.vix_futures_modern

short-interest:                 ## free FINRA short interest + ETP splits behind docs/CROWDING.md (no charge)
	$(PY) -m spyvol.ingest.short_interest_pull
	$(PY) -m spyvol.ingest.short_interest_pull --check

quote:                        ## dry-run Databento cost estimate (no charge)
	$(PY) -m spyvol.ingest.databento_pull --quote configs/databento_pulls.yaml

sample:                         ## small sample pull (small charge — verify quote first)
	$(PY) -m spyvol.ingest.databento_pull --sample configs/databento_pulls.yaml
	$(PY) -m spyvol.ingest.yfinance_pull configs/free_pulls.yaml
	$(PY) -m spyvol.ingest.fred_pull configs/free_pulls.yaml

data:                           ## full pull (real charge — verify quote first)
	$(PY) -m spyvol.ingest.databento_pull --confirm configs/databento_pulls.yaml
	$(PY) -m spyvol.ingest.yfinance_pull configs/free_pulls.yaml
	$(PY) -m spyvol.ingest.fred_pull configs/free_pulls.yaml

clean:
	rm -rf data/interim/* __pycache__ src/spyvol/__pycache__ src/spyvol/*/__pycache__ tests/__pycache__ .pytest_cache .ruff_cache
