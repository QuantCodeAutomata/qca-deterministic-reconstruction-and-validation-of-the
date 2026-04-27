# Repository Knowledge — S&P 500 Market Rotator Index Reconstruction

## Project Overview
This repository implements a deterministic reconstruction and validation of the
S&P 500 Market Rotator Index Total Return series (SPXMRTUT) from the January 2026
published methodology.

## Module Structure
- `src/calendar_utils.py` — NYSE trading calendar utilities (pandas_market_calendars)
- `src/data_ingestion.py` — Data ingestion via massive API (SPXT, SP5LVIT, SPXEWTR, SPXMRTUT)
- `src/signal_engine.py` — Monthly ranking signal computation and winner selection
- `src/index_constructor.py` — Daily chain-linking and index construction
- `src/diagnostics.py` — QC checks (no look-ahead, switch-day attribution, etc.)
- `src/visualization.py` — Matplotlib/seaborn plots
- `src/exp1_reconstruction.py` — Experiment 1: full reconstruction pipeline
- `src/exp2_regime_validation.py` — Experiment 2: regime/signal chronology validation
- `main.py` — Entry point; runs both experiments and saves results

## Key Methodology Points
1. **Component universe**: SPXT, SP5LVIT, SPXEWTR (Total Return indices)
2. **Ranking score**: arithmetic average of 1m, 3m, 6m, 9m, 12m simple returns
3. **Lookback anchors**: exact business month-end dates (not fixed-day approximations)
4. **Regime A** (through 2026-01-30): reference_date == rebalance_date == last bday of month
5. **Regime B** (after 2026-01-30): reference_date = prior month-end, rebalance_date = first bday of month
6. **After-close rule**: new component active from next trading day after rebalance close
7. **Base**: 100.0 on 1991-12-31

## Data Availability Notes
- The massive API provides SPXT data from ~2015-09-24 onwards
- SP5LVIT, SPXEWTR, and SPXMRTUT are not available via the massive API
- Full reconstruction from 1991-12-31 requires official S&P data vendor access
- The code handles missing data gracefully with warnings and partial reconstruction

## Running the Project
```bash
pip install -r requirements.txt
python main.py          # Run both experiments
pytest tests/ -v        # Run all 105 tests
```

## Environment Variables
- `MASSIVE_TOKEN` — API key for massive data client

## Test Coverage
- 105 tests across 5 test files
- Tests cover: calendar utilities, signal engine, index constructor, diagnostics, exp2 validation
- All tests use synthetic data (no API calls required)

## Libraries Used
- `pandas_market_calendars` — NYSE trading calendar (Context7 confirmed)
- `pandas` — Data manipulation
- `numpy` — Numerical computation
- `matplotlib` / `seaborn` — Visualization
- `massive` — Financial data API
