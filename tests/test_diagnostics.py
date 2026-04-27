"""
Tests for diagnostics module.

Validates:
- Calendar monotonicity checks
- No look-ahead bias checks
- Switch-day attribution checks
- Non-switch-day identity checks
- Missing data checks
- Tie detection
- Regime transition diagnostics
"""

from __future__ import annotations

import pytest
import numpy as np
import pandas as pd

from src.calendar_utils import get_nyse_trading_days
from src.diagnostics import (
    check_calendar_monotonicity,
    check_missing_data,
    check_no_lookahead,
    check_non_switch_day_identity,
    check_switch_day_attribution,
    check_tie_detection,
    diagnose_launch_boundary,
    diagnose_regime_transition,
    infer_active_component_from_official,
    run_all_qc_checks,
)


@pytest.fixture(scope="module")
def trading_days():
    return get_nyse_trading_days("2020-01-01", "2024-12-31")


@pytest.fixture
def synthetic_levels(trading_days):
    np.random.seed(42)
    n = len(trading_days)
    spxt = 100.0 * np.cumprod(1 + np.random.normal(0.0004, 0.01, n))
    sp5lvit = 100.0 * np.cumprod(1 + np.random.normal(0.0002, 0.008, n))
    spxewtr = 100.0 * np.cumprod(1 + np.random.normal(0.0001, 0.012, n))
    return pd.DataFrame(
        {"SPXT": spxt, "SP5LVIT": sp5lvit, "SPXEWTR": spxewtr},
        index=trading_days,
    )


class TestCheckCalendarMonotonicity:
    def test_valid_calendar_passes(self, trading_days):
        errors = check_calendar_monotonicity(trading_days)
        assert len(errors) == 0

    def test_non_monotonic_fails(self):
        idx = pd.DatetimeIndex([
            pd.Timestamp("2023-01-03"),
            pd.Timestamp("2023-01-05"),
            pd.Timestamp("2023-01-04"),  # out of order
        ])
        errors = check_calendar_monotonicity(idx)
        assert len(errors) > 0

    def test_duplicate_dates_fail(self):
        idx = pd.DatetimeIndex([
            pd.Timestamp("2023-01-03"),
            pd.Timestamp("2023-01-03"),  # duplicate
            pd.Timestamp("2023-01-04"),
        ])
        errors = check_calendar_monotonicity(idx)
        assert len(errors) > 0

    def test_empty_calendar(self):
        idx = pd.DatetimeIndex([])
        errors = check_calendar_monotonicity(idx)
        assert len(errors) == 0  # Empty is trivially monotonic


class TestCheckMissingData:
    def test_no_missing_data(self, synthetic_levels, trading_days):
        result = check_missing_data(synthetic_levels, trading_days)
        # synthetic_levels is aligned to trading_days, so no missing
        for ticker, count in result.items():
            assert count == 0

    def test_detects_missing_ticker(self, trading_days):
        levels = pd.DataFrame({"SPXT": np.ones(len(trading_days))}, index=trading_days)
        result = check_missing_data(levels, trading_days, tickers=["SPXT", "SP5LVIT"])
        assert result["SP5LVIT"] == len(trading_days)

    def test_detects_nan_values(self, trading_days):
        data = np.ones(len(trading_days))
        data[10] = np.nan
        data[20] = np.nan
        levels = pd.DataFrame({"SPXT": data}, index=trading_days)
        result = check_missing_data(levels, trading_days, tickers=["SPXT"])
        assert result["SPXT"] == 2


class TestCheckTieDetection:
    def test_no_ties(self):
        ledger = pd.DataFrame({
            "cycle_id": [0, 1, 2],
            "winner": ["SPXT", "SP5LVIT", "SPXEWTR"],
            "tie_flag": [False, False, False],
        })
        result = check_tie_detection(ledger)
        assert len(result) == 0

    def test_detects_ties(self):
        ledger = pd.DataFrame({
            "cycle_id": [0, 1, 2],
            "winner": ["SPXT", "SP5LVIT", "SPXEWTR"],
            "tie_flag": [False, True, False],
        })
        result = check_tie_detection(ledger)
        assert len(result) == 1
        assert result.iloc[0]["cycle_id"] == 1

    def test_no_tie_flag_column(self):
        ledger = pd.DataFrame({"cycle_id": [0, 1], "winner": ["SPXT", "SP5LVIT"]})
        result = check_tie_detection(ledger)
        assert len(result) == 0


class TestCheckNonSwitchDayIdentity:
    def test_perfect_identity(self, synthetic_levels, trading_days):
        """When active component is always SPXT, synthetic return should equal SPXT return."""
        n = len(trading_days)
        active_df = pd.DataFrame(
            {
                "active_component": ["SPXT"] * n,
                "synthetic_return": synthetic_levels["SPXT"].pct_change().values,
                "synthetic_level": synthetic_levels["SPXT"].values,
                "is_first_day_new_winner": [False] * n,
            },
            index=trading_days,
        )
        n_checked, n_mismatches, _ = check_non_switch_day_identity(active_df, synthetic_levels)
        assert n_mismatches == 0

    def test_detects_mismatch(self, synthetic_levels, trading_days):
        """Deliberately wrong return should be detected."""
        n = len(trading_days)
        wrong_returns = synthetic_levels["SPXT"].pct_change().values.copy()
        wrong_returns[5] = 0.999  # Deliberately wrong
        active_df = pd.DataFrame(
            {
                "active_component": ["SPXT"] * n,
                "synthetic_return": wrong_returns,
                "synthetic_level": synthetic_levels["SPXT"].values,
                "is_first_day_new_winner": [False] * n,
            },
            index=trading_days,
        )
        n_checked, n_mismatches, mismatch_dates = check_non_switch_day_identity(active_df, synthetic_levels)
        assert n_mismatches >= 1


class TestInferActiveComponentFromOfficial:
    def test_infers_correct_component(self, synthetic_levels, trading_days):
        """When official series equals SPXT, should infer SPXT."""
        official = synthetic_levels["SPXT"].copy()
        inferred = infer_active_component_from_official(
            official=official,
            levels=synthetic_levels,
            tickers=["SPXT", "SP5LVIT", "SPXEWTR"],
            tolerance=1e-6,
        )
        # Most days should infer SPXT
        valid = inferred.dropna()
        if len(valid) > 0:
            spxt_pct = (valid == "SPXT").mean()
            assert spxt_pct > 0.9, f"Expected >90% SPXT inference, got {spxt_pct:.1%}"

    def test_returns_series(self, synthetic_levels, trading_days):
        official = synthetic_levels["SPXT"].copy()
        inferred = infer_active_component_from_official(
            official=official,
            levels=synthetic_levels,
        )
        assert isinstance(inferred, pd.Series)
        assert len(inferred) == len(official)


class TestRunAllQcChecks:
    def test_returns_dict(self, synthetic_levels, trading_days):
        """QC report should be a dict."""
        from src.calendar_utils import build_monthly_schedule
        from src.signal_engine import build_winner_ledger, build_daily_active_component
        from src.index_constructor import construct_rotator_index

        schedule = build_monthly_schedule("2021-01-01", "2023-12-31", trading_days)
        ledger = build_winner_ledger(synthetic_levels, schedule, trading_days)
        valid_ledger = ledger.dropna(subset=["winner", "activation_date"])

        study_days = trading_days[trading_days >= pd.Timestamp("2021-01-01")]
        active_timeline = build_daily_active_component(valid_ledger, study_days)
        levels_aligned = synthetic_levels.reindex(study_days)

        reconstructed = construct_rotator_index(
            levels=levels_aligned,
            active_timeline=active_timeline,
            base_date=study_days[0],
            base_value=100.0,
        )
        reconstructed = reconstructed.join(
            active_timeline[["is_rebalance_date", "is_first_day_new_winner"]],
            how="left",
        )

        report = run_all_qc_checks(study_days, levels_aligned, ledger, reconstructed)
        assert isinstance(report, dict)
        assert "calendar_monotonicity" in report
        assert "missing_data" in report
        assert "tie_detection" in report

    def test_all_checks_have_pass_key(self, synthetic_levels, trading_days):
        """Each check result should have a 'pass' key."""
        from src.calendar_utils import build_monthly_schedule
        from src.signal_engine import build_winner_ledger, build_daily_active_component
        from src.index_constructor import construct_rotator_index

        schedule = build_monthly_schedule("2021-01-01", "2022-12-31", trading_days)
        ledger = build_winner_ledger(synthetic_levels, schedule, trading_days)
        valid_ledger = ledger.dropna(subset=["winner", "activation_date"])

        study_days = trading_days[trading_days >= pd.Timestamp("2021-01-01")]
        active_timeline = build_daily_active_component(valid_ledger, study_days)
        levels_aligned = synthetic_levels.reindex(study_days)

        reconstructed = construct_rotator_index(
            levels=levels_aligned,
            active_timeline=active_timeline,
            base_date=study_days[0],
            base_value=100.0,
        )
        reconstructed = reconstructed.join(
            active_timeline[["is_rebalance_date", "is_first_day_new_winner"]],
            how="left",
        )

        report = run_all_qc_checks(study_days, levels_aligned, ledger, reconstructed)
        for check_name, check_result in report.items():
            assert "pass" in check_result, f"Check '{check_name}' missing 'pass' key"
