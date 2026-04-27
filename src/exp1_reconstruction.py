"""
Experiment 1: Deterministic reconstruction and validation of the S&P 500
Market Rotator Index Total Return series.

Reconstructs the SPXMRTUT series from official component Total Return levels
(SPXT, SP5LVIT, SPXEWTR) using the January 2026 methodology, then validates
against the official published series.

Methodology reference:
  - Base date: 1991-12-31, base value: 100
  - Ranking score: arithmetic average of 1-, 3-, 6-, 9-, 12-month simple returns
  - Regime A (through 2026-01-30): reference = last bday of month, rebalance = same
  - Regime B (after 2026-01-30): reference = prior month-end, rebalance = first bday of month
  - After-close implementation: new component active from next trading day
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .calendar_utils import build_monthly_schedule, build_trading_calendar, get_nyse_trading_days
from .data_ingestion import (
    COMPONENT_TICKERS,
    ROTATOR_TICKER,
    fetch_all_tickers,
    load_data_from_csv,
    save_data_to_csv,
    validate_data_completeness,
)
from .diagnostics import (
    diagnose_launch_boundary,
    diagnose_regime_transition,
    run_all_qc_checks,
)
from .index_constructor import (
    BASE_DATE,
    BASE_VALUE,
    compute_validation_metrics,
    construct_rotator_index,
    summarize_validation,
)
from .signal_engine import build_daily_active_component, build_winner_ledger
from .visualization import (
    plot_active_component_timeline,
    plot_index_levels,
    plot_regime_transition_diagnostics,
    plot_return_differences,
    plot_scores_over_time,
    plot_winner_distribution,
)

logger = logging.getLogger(__name__)

# Study parameters
STUDY_START = "1990-12-31"   # Need 12+ months before first ranking date
STUDY_END = "2026-04-30"     # Through current date
FIRST_VALUE_DATE = "1991-12-31"
REGIME_CHANGE_DATE = "2026-01-30"
LAUNCH_DATE = "2025-10-24"


def load_or_fetch_data(
    data_dir: Path,
    api_key: Optional[str] = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Load data from cache or fetch from massive API.

    Parameters
    ----------
    data_dir : Path
        Directory for cached data.
    api_key : str, optional
    force_refresh : bool
        If True, re-fetch even if cache exists.

    Returns
    -------
    pd.DataFrame
        Daily Total Return levels for all tickers.
    """
    cache_path = data_dir / "raw_levels.csv"

    if cache_path.exists() and not force_refresh:
        logger.info("Loading data from cache: %s", cache_path)
        return load_data_from_csv(str(cache_path))

    logger.info("Fetching data from massive API...")
    data = fetch_all_tickers(
        from_date=STUDY_START,
        to_date=STUDY_END,
        api_key=api_key,
    )
    data_dir.mkdir(parents=True, exist_ok=True)
    save_data_to_csv(data, str(cache_path))
    return data


def run_experiment_1(
    data_dir: Optional[str] = None,
    results_dir: Optional[str] = None,
    api_key: Optional[str] = None,
    force_refresh: bool = False,
) -> Dict:
    """Run Experiment 1: Full reconstruction and validation of SPXMRTUT.

    Parameters
    ----------
    data_dir : str, optional
        Directory for data cache. Defaults to 'data/'.
    results_dir : str, optional
        Directory for output files. Defaults to 'results/'.
    api_key : str, optional
        Massive API key.
    force_refresh : bool
        Force re-fetch of data.

    Returns
    -------
    dict
        Results summary including validation metrics and QC report.
    """
    # Setup directories
    base_dir = Path(__file__).parent.parent
    data_path = Path(data_dir) if data_dir else base_dir / "data"
    results_path = Path(results_dir) if results_dir else base_dir / "results"
    results_path.mkdir(parents=True, exist_ok=True)
    data_path.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("EXPERIMENT 1: S&P 500 Market Rotator Index Reconstruction")
    logger.info("=" * 60)

    # Step 1: Load data
    logger.info("Step 1: Loading data...")
    levels = load_or_fetch_data(data_path, api_key=api_key, force_refresh=force_refresh)
    logger.info("Data shape: %s, columns: %s", levels.shape, list(levels.columns))
    logger.info("Date range: %s to %s", levels.index.min().date(), levels.index.max().date())

    # Step 2: Build trading calendar
    logger.info("Step 2: Building trading calendar...")
    trading_days = get_nyse_trading_days(STUDY_START, STUDY_END)
    logger.info("Trading days: %d from %s to %s",
                len(trading_days), trading_days[0].date(), trading_days[-1].date())

    # Validate data completeness
    missing = validate_data_completeness(levels, trading_days, COMPONENT_TICKERS)
    if any(len(v) > 0 for v in missing.values()):
        logger.warning("Missing data detected: %s", {k: len(v) for k, v in missing.items()})

    # Step 3: Build monthly schedule
    logger.info("Step 3: Building monthly schedule...")
    # Start schedule from first month where 12-month lookback is available
    # First ranking date: end of 1992-12 (needs data back to 1991-12)
    schedule_start = "1992-12-01"
    schedule = build_monthly_schedule(
        start_date=schedule_start,
        end_date=STUDY_END,
        trading_days=trading_days,
        regime_change_date=REGIME_CHANGE_DATE,
    )
    logger.info("Schedule: %d monthly cycles from %s to %s",
                len(schedule), schedule["year_month"].iloc[0], schedule["year_month"].iloc[-1])

    # Count regime distribution
    regime_counts = schedule["regime"].value_counts()
    logger.info("Regime distribution: %s", regime_counts.to_dict())

    # Step 4: Build winner ledger
    logger.info("Step 4: Computing ranking scores and selecting winners...")
    ledger = build_winner_ledger(levels, schedule, trading_days, COMPONENT_TICKERS)

    n_valid = ledger["winner"].notna().sum()
    n_ties = ledger["tie_flag"].sum() if "tie_flag" in ledger.columns else 0
    logger.info("Winner ledger: %d cycles, %d with valid winner, %d ties",
                len(ledger), n_valid, n_ties)

    # Winner distribution
    if "winner" in ledger.columns:
        winner_dist = ledger["winner"].value_counts()
        logger.info("Winner distribution: %s", winner_dist.to_dict())

    # Step 5: Build daily active-component timeline
    logger.info("Step 5: Building daily active-component timeline...")
    # Filter to trading days from first activation date onward
    valid_ledger = ledger.dropna(subset=["winner", "activation_date"])
    if len(valid_ledger) == 0:
        logger.error("No valid cycles with winners found!")
        return {"error": "No valid cycles"}

    first_activation = valid_ledger["activation_date"].min()
    study_trading_days = trading_days[trading_days >= pd.Timestamp(FIRST_VALUE_DATE)]

    active_timeline = build_daily_active_component(
        schedule=valid_ledger,
        trading_days=study_trading_days,
        initial_component=valid_ledger.iloc[0]["winner"],
    )
    logger.info("Active timeline: %d days from %s to %s",
                len(active_timeline),
                active_timeline.index.min().date(),
                active_timeline.index.max().date())

    # Step 6: Construct synthetic rotator index
    logger.info("Step 6: Constructing synthetic rotator index...")
    # Align levels to study trading days
    levels_aligned = levels.reindex(study_trading_days)

    reconstructed_df = construct_rotator_index(
        levels=levels_aligned,
        active_timeline=active_timeline,
        base_date=pd.Timestamp(FIRST_VALUE_DATE),
        base_value=BASE_VALUE,
    )

    # Merge active timeline info
    reconstructed_df = reconstructed_df.join(
        active_timeline[["is_rebalance_date", "is_first_day_new_winner"]],
        how="left",
    )

    logger.info("Reconstructed index: %d days, base=%.2f on %s, final=%.4f on %s",
                len(reconstructed_df),
                BASE_VALUE,
                FIRST_VALUE_DATE,
                reconstructed_df["synthetic_level"].dropna().iloc[-1] if len(reconstructed_df) > 0 else np.nan,
                reconstructed_df.index[-1].date() if len(reconstructed_df) > 0 else "N/A")

    # Step 7: Validate against official series
    logger.info("Step 7: Validating against official SPXMRTUT...")
    validation_metrics = {}
    validation_df = None

    if ROTATOR_TICKER in levels.columns:
        official = levels[ROTATOR_TICKER].reindex(study_trading_days).dropna()
        reconstructed_levels = reconstructed_df["synthetic_level"].dropna()

        if len(official) > 0 and len(reconstructed_levels) > 0:
            validation_df = compute_validation_metrics(reconstructed_levels, official, ROTATOR_TICKER)
            validation_metrics = summarize_validation(validation_df)
            logger.info("Validation summary: %s", validation_metrics)
        else:
            logger.warning("Insufficient data for validation (official: %d, reconstructed: %d)",
                           len(official), len(reconstructed_levels))
    else:
        logger.warning("Official series %s not available for validation", ROTATOR_TICKER)

    # Step 8: QC checks
    logger.info("Step 8: Running QC checks...")
    qc_report = run_all_qc_checks(
        trading_days=study_trading_days,
        levels=levels_aligned,
        ledger=ledger,
        reconstructed=reconstructed_df,
    )

    for check_name, check_result in qc_report.items():
        status = "PASS" if check_result.get("pass", False) else "FAIL"
        logger.info("QC [%s]: %s", check_name, status)

    # Step 9: Regime transition diagnostics
    logger.info("Step 9: Regime transition diagnostics...")
    regime_diag = diagnose_regime_transition(
        ledger=ledger,
        reconstructed=reconstructed_df,
        levels=levels_aligned,
        regime_change_date=pd.Timestamp(REGIME_CHANGE_DATE),
    )

    launch_diag = diagnose_launch_boundary(
        ledger=ledger,
        reconstructed=reconstructed_df,
        launch_date=pd.Timestamp(LAUNCH_DATE),
    )

    # Step 10: Save outputs
    logger.info("Step 10: Saving outputs...")

    # Daily reconstructed levels
    reconstructed_df.to_csv(results_path / "exp1_reconstructed_daily.csv")

    # Monthly winner ledger
    ledger.to_csv(results_path / "exp1_winner_ledger.csv", index=False)

    # Active component timeline
    active_timeline.to_csv(results_path / "exp1_active_component_timeline.csv")

    # Validation table
    if validation_df is not None:
        validation_df.to_csv(results_path / "exp1_validation_table.csv")

    # Regime diagnostics
    regime_diag.to_csv(results_path / "exp1_regime_transition_diagnostics.csv", index=False)
    launch_diag.to_csv(results_path / "exp1_launch_boundary_diagnostics.csv", index=False)

    # Exception log
    exception_log = []
    for check_name, check_result in qc_report.items():
        if not check_result.get("pass", True):
            exception_log.append({"check": check_name, "details": str(check_result)})

    with open(results_path / "exp1_exception_log.json", "w") as f:
        json.dump(exception_log, f, indent=2, default=str)

    # Step 11: Visualizations
    logger.info("Step 11: Generating visualizations...")

    reconstructed_series = reconstructed_df["synthetic_level"].dropna()
    official_series = levels[ROTATOR_TICKER].reindex(study_trading_days) if ROTATOR_TICKER in levels.columns else None

    plot_index_levels(
        reconstructed=reconstructed_series,
        official=official_series,
        components=levels[COMPONENT_TICKERS].reindex(study_trading_days) if all(t in levels.columns for t in COMPONENT_TICKERS) else None,
        title="S&P 500 Market Rotator Index Total Return — Reconstructed vs Official",
        output_path=str(results_path / "exp1_index_levels.png"),
    )
    plt_close_all()

    if validation_df is not None:
        plot_return_differences(
            validation_df=validation_df,
            title="Daily Return Differences: Reconstructed vs SPXMRTUT (bps)",
            output_path=str(results_path / "exp1_return_differences.png"),
        )
        plt_close_all()

    plot_winner_distribution(
        ledger=ledger,
        title="Monthly Winner Distribution — S&P 500 Market Rotator Index",
        output_path=str(results_path / "exp1_winner_distribution.png"),
    )
    plt_close_all()

    plot_active_component_timeline(
        active_timeline=active_timeline,
        title="Daily Active Component Timeline",
        output_path=str(results_path / "exp1_active_component_timeline.png"),
    )
    plt_close_all()

    plot_scores_over_time(
        ledger=ledger,
        title="Monthly Ranking Scores Over Time",
        output_path=str(results_path / "exp1_scores_over_time.png"),
    )
    plt_close_all()

    if len(regime_diag) > 0:
        plot_regime_transition_diagnostics(
            transition_df=regime_diag,
            title="Regime Transition Diagnostics (around 2026-01-30)",
            output_path=str(results_path / "exp1_regime_transition.png"),
        )
        plt_close_all()

    # Compile results
    results = {
        "experiment": "exp_1",
        "title": "S&P 500 Market Rotator Index Reconstruction",
        "data_range": {
            "start": str(levels.index.min().date()),
            "end": str(levels.index.max().date()),
        },
        "schedule_summary": {
            "n_cycles": len(schedule),
            "regime_a_cycles": int(regime_counts.get("A", 0)),
            "regime_b_cycles": int(regime_counts.get("B", 0)),
        },
        "winner_ledger_summary": {
            "n_cycles": len(ledger),
            "n_valid_winners": int(n_valid),
            "n_ties": int(n_ties),
            "winner_distribution": winner_dist.to_dict() if "winner" in ledger.columns else {},
        },
        "validation_metrics": validation_metrics,
        "qc_report": {k: {"pass": v.get("pass", False)} for k, v in qc_report.items()},
        "regime_transition_diagnostics": regime_diag.to_dict(orient="records") if len(regime_diag) > 0 else [],
        "launch_boundary_diagnostics": launch_diag.to_dict(orient="records") if len(launch_diag) > 0 else [],
    }

    logger.info("Experiment 1 complete.")
    return results


def plt_close_all() -> None:
    """Close all matplotlib figures to free memory."""
    import matplotlib.pyplot as plt
    plt.close("all")
