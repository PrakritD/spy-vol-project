# Architecture

Each study is a small package of standalone scripts. A script reads fetched data, writes one JSON file to `results/`, and the docs quote that file.

## Layout

```
src/spyvol/
  _stats.py       CRPS, Newey-West, Diebold-Mariano, Clark-West, walk-forward and bootstrap helpers
  carry/          the strategy: backtest.py is the engine; the rest are robustness checks and forward.py
  gamma/          does dealer gamma add to VIX? deep_* use 15 years of free data, opra_* the 21-month options sample
  forecasting/    HAR and HAR+VIX against gradient boosting and a small neural network
  futures/        the same rule on real VIX futures; term_pca_oos.py is the pre-registered test
  crowding/       congestion model and its pre-registered tests
  regimes/        trades against forced sellers: screen.py (six candidates), tax_loss.py, discounts.py
  figures/        one script per figure
  features/       options decode, implied vol, GEX, skew, crowding
  ingest/         data fetchers; only databento_pull.py can cost money
results/          committed JSON, curves and figures
tests/            runs without data; includes the look-ahead gates
ledger.jsonl      ideas logged before their results were read, from 2026-12-25 on
```

The 21-month OPRA options sub-study uses `src/spyvol/features/`, `src/spyvol/ingest/`, and `configs/`. The deep-history gamma and strategy scripts read free-data pulls directly.

## No-lookahead invariants

Every predictor at `t` uses only information available at or before the close of `t`: same-day series (VIX close, GEX) enter with `shift(1)`, gamma is lagged for OCC's T-1 open interest, and FINRA short interest enters at settlement + 15 calendar days plus `shift(1)`.

Enforcement is executable in CI (`tests/test_strategy.py`, `tests/test_forecast_bench.py`, `tests/test_crowding.py`, `tests/test_vix_futures_curve.py`, `tests/test_vix_futures_term_pca.py`, `tests/test_term_pca_oos.py`, `tests/test_regimes.py`, `tests/test_tax_loss.py`): raw inputs are perturbed strictly in the future tail and all earlier positions/predictions must not change, paired with injected-peek positive controls confirming the gate fires when look-ahead is introduced.

## GEX dealer convention

`src/spyvol/features/gex.py` uses the standard practitioner convention (dealers long calls, short puts): `gex_net = gex_calls - gex_puts`.

## Data ingest

Raw data lives outside git under `data/`:

- **Deep-history inputs** (`STRATEGY.md`, `GAMMA.md`): `make deep` / `python -m spyvol.ingest.deep_pull` downloads yfinance SPY/VIXY/VXX/SVXY/UVXY and VIX3M/VIX9D/VVIX (with CBOE CDN fallback) into `data/raw/deep/`, FRED `DGS3MO` into `data/raw/fred/dgs3mo_deep.parquet`, CBOE `VIX_History.csv` into `data/raw/cboe_vix.csv`, and SqueezeMetrics DIX/GEX into `data/raw/squeeze_dix.csv`. File row counts, date spans, and sha256 hashes are written to `data/raw/deep_manifest.json`. Default `--end` pins the vintage behind committed results; `--check` cross-validates VIXY splits against VXX.
- **FINRA short interest** (`docs/CROWDING.md`): `make short-interest` / `python -m spyvol.ingest.short_interest_pull` writes biweekly short interest and split history to `data/raw/short_interest/`.
- **VIX futures** (`docs/FUTURES.md`): `make futures-data` runs `ingest/vix_futures_pull.py` (2008–2013 archive) and `ingest/vix_futures_modern.py` (CBOE files from 2013 on).
- **21-month OPRA sub-study**: `src/spyvol/ingest/yfinance_pull.py` and `src/spyvol/ingest/fred_pull.py` read `configs/free_pulls.yaml`.

### Two-stage Databento OPRA pull

Pulling full `OPRA.PILLAR/statistics` for `SPY.OPT` directly is prohibitively expensive, so the pipeline filters contracts first:

1. **Stage 1** (`make data` / `python -m spyvol.ingest.databento_pull --confirm`): pull `OPRA.PILLAR/definition` for `SPY.OPT` and `ARCX.PILLAR/tbbo` for SPY equity.
2. **Build id list** (`python -m spyvol.ingest.build_id_list configs/databento_pulls.yaml`): join definitions to daily SPY spot and keep monthly (3rd-Friday) contracts within ±20% moneyness and DTE in `[7, 60]`, writing monthly chunks to `data/interim/id_list_chunks/*.json`.
3. **Stage 2** (`--quote-stage2` then `--confirm-stage2`): submit filtered `statistics` jobs by `instrument_id`. Total spend: ~$94.74 for 2024-08 to 2026-04.

`data/raw/manifest.json` logs every batch job (`job_id`, sha256, dates); in-flight jobs resume via `--resume <JOB_ID> --name <hint>`.

## Design principles

- **De-risk the cheapest kill-switch first.** Check free baselines before paying for options data or building complex models.
- **Validate the signal before the strategy.** Establish out-of-sample forecast skill with proper inference before testing portfolio rules.
- **Spend complexity on inference at small N.** On ~3,700 daily observations, inductive bias and statistical tests matter more than model count.
- **Reconcile every quoted number to a committed artifact.** Docs quote `results/*_results.json` directly.
