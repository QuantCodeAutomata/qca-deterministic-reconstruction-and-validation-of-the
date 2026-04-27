"""
Experiment 2: Independent validation of regime change, signal chronology,
and active-component transitions in the S&P 500 Market Rotator Index methodology.

Focuses on:
  - Monthly signal-generation schedule construction
  - Old vs new rebalance regime validation
  - After-close implementation rule verification
  - Active-component timeline quality checks
  - Targeted diagnostics around 2026-01-30 and 2025-10-24

# Custom — Context7 found no library equivalent (paper methodology)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .calendar_utils import (
    build_monthly_schedule,
    build_trading_calendar,
    get_nyse_trading_days,
)
from .data_ingestion import (
    COMPONENT_TICKERS,
    ROTATOR_TICKER,
    load_data_from_csv,
)
from .diagnostics import (
    check_calendar_monotonicity,
    check_missing_data,
    check_no_lookahead,
    check_tie_detection,
    diagnose_launch_boundary,
    diagnose_regime_transition,
    infer_active_component_from_official,
    run_all_qc_checks,
)
from .signal_engine import (
    HORIZONS,
    build_daily_active_component,
    build_winner_ledger,
    compute_ranking_score,
)
from .visualization import (
    plot_active_component_timeline,
    plot_regime_transition_diagnostics,
    plot_scores_over_time,
    plot_winner_distribution,
)

logger = logging.getLogger(__name__)

STUDY_START = "1990-12-31"
STUDY_END = "2026-04-30"
FIRST_VALUE_DATE = "1991-12-31"
REGIME_CHANGE_DATE = "2026-01-30"
LAUNCH_DATE = "2025-10-24"


def validate_schedule_chronology(
    schedule: pd.DataFrame,
    regime_change_date: pd.Timestamp,
) -> Dict:
    """Validate that the schedule correctly implements both regimes.

    Checks:
    1. All Regime A cycles have reference_date == rebalance_date == last bday of month
    2. All Regime B cycles have reference_date = prior month-end, rebalance_date = first bday
    3. Regime boundary is correctly placed at regime_change_date

    Parameters
    ----------
    schedule : pd.DataFrame
    regime_change_date : pd.Timestamp

    Returns
    -------
    dict
        Validation results.
    """
    errors = []
    warnings = []

    regime_a = schedule[schedule["regime"] == "A"]
    regime_b = schedule[schedule["regime"] == "B"]

    # Check Regime A: reference_date == rebalance_date
    for _, row in regime_a.iterrows():
        if row["reference_date"] != row["rebalance_date"]:
            errors.append(
                f"Regime A cycle {row['cycle_id']} ({row['year_month']}): "
                f"reference_date {row['reference_date']} != rebalance_date {row['rebalance_date']}"
            )
        # Rebalance date must be <= regime_change_date
        if row["rebalance_date"] > regime_change_date:
            errors.append(
                f"Regime A cycle {row['cycle_id']}: rebalance_date {row['rebalance_date']} "
                f"exceeds regime_change_date {regime_change_date}"
            )

    # Check Regime B: rebalance_date > regime_change_date
    for _, row in regime_b.iterrows():
        if row["rebalance_date"] <= regime_change_date:
            errors.append(
                f"Regime B cycle {row['cycle_id']} ({row['year_month']}): "
                f"rebalance_date {row['rebalance_date']} should be after {regime_change_date}"
            )
        # Reference date should be prior month-end (before rebalance_date)
        if pd.notna(row["reference_date"]) and row["reference_date"] >= row["rebalance_date"]:
            errors.append(
                f"Regime B cycle {row['cycle_id']}: reference_date {row['reference_date']} "
                f">= rebalance_date {row['rebalance_date']}"
            )

    # Check activation_date > rebalance_date for all cycles
    for _, row in schedule.iterrows():
        if pd.notna(row["activation_date"]) and pd.notna(row["rebalance_date"]):
            if row["activation_date"] <= row["rebalance_date"]:
                errors.append(
                    f"Cycle {row['cycle_id']}: activation_date {row['activation_date']} "
                    f"<= rebalance_date {row['rebalance_date']} (violates after-close rule)"
                )

    return {
        "n_regime_a": len(regime_a),
        "n_regime_b": len(regime_b),
        "errors": errors,
        "warnings": warnings,
        "pass": len(errors) == 0,
    }


def validate_signal_no_lookahead(
    ledger: pd.DataFrame,
    levels: pd.DataFrame,
) -> Dict:
    """Verify no look-ahead bias in signal computation.

    For each cycle, all horizon return inputs must use data dated <= reference_date.
    Missing reference dates in the levels index are flagged as data-quality warnings,
    not look-ahead violations.

    Parameters
    ----------
    ledger : pd.DataFrame
    levels : pd.DataFrame

    Returns
    -------
    dict
        errors: list of actual look-ahead violations
        data_quality_warnings: list of missing reference dates (data not available)
        n_data_quality_warnings: count of data quality warnings
        pass: True if no look-ahead violations found
    """
    # Delegate to the diagnostics module's check_no_lookahead
    from src.diagnostics import check_no_lookahead
    return check_no_lookahead(ledger, levels)


def validate_after_close_rule(
    ledger: pd.DataFrame,
    active_timeline: pd.DataFrame,
) -> Dict:
    """Verify the after-close implementation rule.

    For each cycle:
    - On rebalance_date: active component should be the PREVIOUS winner
    - On activation_date: active component should be the NEW winner

    Parameters
    ----------
    ledger : pd.DataFrame
    active_timeline : pd.DataFrame

    Returns
    -------
    dict
    """
    errors = []
    checks = []

    valid_cycles = ledger.dropna(subset=["winner", "rebalance_date", "activation_date"])

    for i, (_, row) in enumerate(valid_cycles.iterrows()):
        reb_date = row["rebalance_date"]
        act_date = row["activation_date"]
        new_winner = row["winner"]

        # Get previous winner
        prev_winner = None
        if i > 0:
            prev_row = valid_cycles.iloc[i - 1]
            prev_winner = prev_row["winner"]

        # Check rebalance date: should still be previous winner
        reb_active = None
        if reb_date in active_timeline.index:
            reb_active = active_timeline.loc[reb_date, "active_component"]

        # Check activation date: should be new winner
        act_active = None
        if act_date is not None and act_date in active_timeline.index:
            act_active = active_timeline.loc[act_date, "active_component"]

        check = {
            "cycle_id": row["cycle_id"],
            "year_month": row["year_month"],
            "rebalance_date": reb_date,
            "activation_date": act_date,
            "new_winner": new_winner,
            "prev_winner": prev_winner,
            "active_on_rebalance_date": reb_active,
            "active_on_activation_date": act_active,
            "rebalance_correct": reb_active == prev_winner if prev_winner else True,
            "activation_correct": act_active == new_winner,
        }
        checks.append(check)

        if act_active != new_winner:
            errors.append(
                f"Cycle {row['cycle_id']} ({row['year_month']}): "
                f"activation_date {act_date} has active={act_active}, expected {new_winner}"
            )

    checks_df = pd.DataFrame(checks)
    n_activation_correct = checks_df["activation_correct"].sum() if len(checks_df) > 0 else 0
    n_rebalance_correct = checks_df["rebalance_correct"].sum() if len(checks_df) > 0 else 0

    return {
        "n_cycles_checked": len(checks),
        "n_activation_correct": int(n_activation_correct),
        "n_rebalance_correct": int(n_rebalance_correct),
        "errors": errors[:10],
        "pass": len(errors) == 0,
        "checks_df": checks_df,
    }


def compare_inferred_vs_constructed(
    active_timeline: pd.DataFrame,
    inferred_active: pd.Series,
    ledger: pd.DataFrame,
    window_days: int = 5,
) -> pd.DataFrame:
    """Compare constructed active-component timeline to inferred from official returns.

    Focuses on windows around rebalance dates.

    Parameters
    ----------
    active_timeline : pd.DataFrame
    inferred_active : pd.Series
    ledger : pd.DataFrame
    window_days : int
        Days before/after rebalance to examine.

    Returns
    -------
    pd.DataFrame
        Comparison around each rebalance window.
    """
    rows = []
    valid_cycles = ledger.dropna(subset=["rebalance_date"])

    for _, cycle in valid_cycles.iterrows():
        reb_date = cycle["rebalance_date"]
        act_date = cycle["activation_date"]

        # Get dates in window
        all_dates = active_timeline.index
        window_mask = (all_dates >= reb_date - pd.Timedelta(days=window_days * 2)) & \
                      (all_dates <= reb_date + pd.Timedelta(days=window_days * 2))
        window_dates = all_dates[window_mask]

        for date in window_dates:
            constructed = active_timeline.loc[date, "active_component"] if date in active_timeline.index else None
            inferred = inferred_active.loc[date] if date in inferred_active.index else None

            rows.append({
                "cycle_id": cycle["cycle_id"],
                "year_month": cycle["year_month"],
                "rebalance_date": reb_date,
                "date": date,
                "days_from_rebalance": (date - reb_date).days,
                "constructed_active": constructed,
                "inferred_active": inferred,
                "match": constructed == inferred if (constructed and inferred) else None,
                "is_rebalance_date": date == reb_date,
                "is_activation_date": date == act_date,
            })

    return pd.DataFrame(rows)


def run_experiment_2(
    data_dir: Optional[str] = None,
    results_dir: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict:
    """Run Experiment 2: Regime change and signal chronology validation.

    Parameters
    ----------
    data_dir : str, optional
    results_dir : str, optional
    api_key : str, optional

    Returns
    -------
    dict
        Results summary.
    """
    base_dir = Path(__file__).parent.parent
    data_path = Path(data_dir) if data_dir else base_dir / "data"
    results_path = Path(results_dir) if results_dir else base_dir / "results"
    results_path.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("EXPERIMENT 2: Regime Change and Signal Chronology Validation")
    logger.info("=" * 60)

    # Step 1: Load data
    logger.info("Step 1: Loading data...")
    cache_path = data_path / "raw_levels.csv"
    if cache_path.exists():
        levels = load_data_from_csv(str(cache_path))
    else:
        logger.warning("No cached data found at %s. Run Experiment 1 first or provide data.", cache_path)
        from .data_ingestion import fetch_all_tickers
        levels = fetch_all_tickers(STUDY_START, STUDY_END, api_key=api_key)

    logger.info("Data shape: %s", levels.shape)

    # Step 2: Build trading calendar
    logger.info("Step 2: Building trading calendar...")
    trading_days = get_nyse_trading_days(STUDY_START, STUDY_END)
    cal_errors = check_calendar_monotonicity(trading_days)
    if cal_errors:
        logger.error("Calendar errors: %s", cal_errors)

    # Step 3: Build monthly schedule
    logger.info("Step 3: Building monthly schedule...")
    schedule = build_monthly_schedule(
        start_date="1992-12-01",
        end_date=STUDY_END,
        trading_days=trading_days,
        regime_change_date=REGIME_CHANGE_DATE,
    )
    logger.info("Schedule: %d cycles", len(schedule))

    # Step 4: Validate schedule chronology
    logger.info("Step 4: Validating schedule chronology...")
    schedule_validation = validate_schedule_chronology(
        schedule=schedule,
        regime_change_date=pd.Timestamp(REGIME_CHANGE_DATE),
    )
    logger.info("Schedule validation: %s", "PASS" if schedule_validation["pass"] else "FAIL")
    if not schedule_validation["pass"]:
        for err in schedule_validation["errors"]:
            logger.error("  %s", err)

    # Step 5: Build winner ledger
    logger.info("Step 5: Building winner ledger...")
    study_trading_days = trading_days[trading_days >= pd.Timestamp(FIRST_VALUE_DATE)]
    levels_aligned = levels.reindex(study_trading_days)

    ledger = build_winner_ledger(levels, schedule, trading_days, COMPONENT_TICKERS)
    logger.info("Ledger: %d cycles, %d with winners", len(ledger), ledger["winner"].notna().sum())

    # Step 6: Validate no look-ahead bias
    logger.info("Step 6: Validating no look-ahead bias...")
    la_validation = validate_signal_no_lookahead(ledger, levels)
    logger.info("No look-ahead: %s (data quality warnings: %d)",
                "PASS" if la_validation["pass"] else "FAIL",
                la_validation.get("n_data_quality_warnings", 0))

    # Step 7: Build daily active-component timeline
    logger.info("Step 7: Building daily active-component timeline...")
    valid_ledger = ledger.dropna(subset=["winner", "activation_date"])
    active_timeline = build_daily_active_component(
        schedule=valid_ledger,
        trading_days=study_trading_days,
        initial_component=valid_ledger.iloc[0]["winner"] if len(valid_ledger) > 0 else None,
    )

    # Step 8: Validate after-close rule
    logger.info("Step 8: Validating after-close implementation rule...")
    after_close_validation = validate_after_close_rule(ledger, active_timeline)
    logger.info("After-close rule: %s (activation correct: %d/%d)",
                "PASS" if after_close_validation["pass"] else "FAIL",
                after_close_validation["n_activation_correct"],
                after_close_validation["n_cycles_checked"])

    # Step 9: Infer active component from official series (if available)
    logger.info("Step 9: Inferring active component from official series...")
    inferred_comparison = None
    if ROTATOR_TICKER in levels.columns:
        official = levels[ROTATOR_TICKER].reindex(study_trading_days).dropna()
        if len(official) > 0:
            inferred_active = infer_active_component_from_official(
                official=official,
                levels=levels_aligned,
                tickers=COMPONENT_TICKERS,
            )
            inferred_comparison = compare_inferred_vs_constructed(
                active_timeline=active_timeline,
                inferred_active=inferred_active,
                ledger=valid_ledger,
                window_days=5,
            )
            if len(inferred_comparison) > 0:
                match_rate = inferred_comparison["match"].mean() if "match" in inferred_comparison.columns else None
                logger.info("Inferred vs constructed match rate: %.1f%%",
                            (match_rate * 100) if match_rate is not None else 0)

    # Step 10: Regime transition diagnostics
    logger.info("Step 10: Regime transition diagnostics...")
    # Build a minimal reconstructed_df for diagnostics
    from .index_constructor import construct_rotator_index
    reconstructed_df = construct_rotator_index(
        levels=levels_aligned,
        active_timeline=active_timeline,
        base_date=pd.Timestamp(FIRST_VALUE_DATE),
        base_value=100.0,
    )
    reconstructed_df = reconstructed_df.join(
        active_timeline[["is_rebalance_date", "is_first_day_new_winner"]],
        how="left",
    )

    regime_diag = diagnose_regime_transition(
        ledger=ledger,
        reconstructed=reconstructed_df,
        levels=levels_aligned,
        regime_change_date=pd.Timestamp(REGIME_CHANGE_DATE),
        window=3,
    )

    launch_diag = diagnose_launch_boundary(
        ledger=ledger,
        reconstructed=reconstructed_df,
        launch_date=pd.Timestamp(LAUNCH_DATE),
        window=3,
    )

    logger.info("Regime transition diagnostics (%d rows):", len(regime_diag))
    if len(regime_diag) > 0:
        cols = ["year_month", "regime", "reference_date", "rebalance_date", "activation_date", "winner"]
        cols = [c for c in cols if c in regime_diag.columns]
        logger.info("\n%s", regime_diag[cols].to_string())

    logger.info("Launch boundary diagnostics (%d rows):", len(launch_diag))
    if len(launch_diag) > 0:
        cols = ["year_month", "regime", "reference_date", "rebalance_date", "winner"]
        cols = [c for c in cols if c in launch_diag.columns]
        logger.info("\n%s", launch_diag[cols].to_string())

    # Step 11: Tie detection
    logger.info("Step 11: Checking for ties...")
    ties = check_tie_detection(ledger)
    logger.info("Ties detected: %d", len(ties))

    # Step 12: Save outputs
    logger.info("Step 12: Saving outputs...")

    ledger.to_csv(results_path / "exp2_winner_ledger.csv", index=False)
    active_timeline.to_csv(results_path / "exp2_active_component_timeline.csv")
    regime_diag.to_csv(results_path / "exp2_regime_transition_diagnostics.csv", index=False)
    launch_diag.to_csv(results_path / "exp2_launch_boundary_diagnostics.csv", index=False)

    if inferred_comparison is not None:
        inferred_comparison.to_csv(results_path / "exp2_inferred_vs_constructed.csv", index=False)

    if len(ties) > 0:
        ties.to_csv(results_path / "exp2_ties.csv", index=False)

    after_close_validation["checks_df"].to_csv(
        results_path / "exp2_after_close_checks.csv", index=False
    )

    # Step 13: Visualizations
    logger.info("Step 13: Generating visualizations...")

    plot_winner_distribution(
        ledger=ledger,
        title="Monthly Winner Distribution — Exp 2 Validation",
        output_path=str(results_path / "exp2_winner_distribution.png"),
    )
    _plt_close()

    plot_active_component_timeline(
        active_timeline=active_timeline,
        title="Daily Active Component Timeline — Exp 2 Validation",
        output_path=str(results_path / "exp2_active_component_timeline.png"),
    )
    _plt_close()

    plot_scores_over_time(
        ledger=ledger,
        title="Monthly Ranking Scores — Exp 2 Validation",
        output_path=str(results_path / "exp2_scores_over_time.png"),
    )
    _plt_close()

    if len(regime_diag) > 0:
        plot_regime_transition_diagnostics(
            transition_df=regime_diag,
            title="Regime Transition Diagnostics — Exp 2",
            output_path=str(results_path / "exp2_regime_transition.png"),
        )
        _plt_close()

    # Compile results
    results = {
        "experiment": "exp_2",
        "title": "Regime Change and Signal Chronology Validation",
        "calendar_validation": {
            "n_trading_days": len(trading_days),
            "errors": cal_errors,
            "pass": len(cal_errors) == 0,
        },
        "schedule_validation": {
            "n_cycles": len(schedule),
            "n_regime_a": schedule_validation["n_regime_a"],
            "n_regime_b": schedule_validation["n_regime_b"],
            "pass": schedule_validation["pass"],
            "errors": schedule_validation["errors"][:5],
        },
        "no_lookahead_validation": la_validation,
        "after_close_validation": {
            "n_cycles_checked": after_close_validation["n_cycles_checked"],
            "n_activation_correct": after_close_validation["n_activation_correct"],
            "pass": after_close_validation["pass"],
            "errors": after_close_validation["errors"][:5],
        },
        "tie_detection": {
            "n_ties": len(ties),
            "pass": len(ties) == 0,
        },
        "winner_distribution": ledger["winner"].value_counts().to_dict() if "winner" in ledger.columns else {},
        "regime_transition_diagnostics": regime_diag.to_dict(orient="records") if len(regime_diag) > 0 else [],
        "launch_boundary_diagnostics": launch_diag.to_dict(orient="records") if len(launch_diag) > 0 else [],
    }

    logger.info("Experiment 2 complete.")
    return results


def _plt_close() -> None:
    import matplotlib.pyplot as plt
    plt.close("all")
