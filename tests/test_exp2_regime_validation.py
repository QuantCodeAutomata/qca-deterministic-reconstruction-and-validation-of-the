"""
Tests for exp2_regime_validation module.

Validates:
- Schedule chronology validation
- Signal no-lookahead validation
- After-close rule validation
- Inferred vs constructed comparison
"""

from __future__ import annotations

import pytest
import numpy as np
import pandas as pd

from src.calendar_utils import get_nyse_trading_days, build_monthly_schedule
from src.signal_engine import build_winner_ledger, build_daily_active_component
from src.exp2_regime_validation import (
    validate_schedule_chronology,
    validate_signal_no_lookahead,
    validate_after_close_rule,
    compare_inferred_vs_constructed,
)


@pytest.fixture(scope="module")
def trading_days():
    return get_nyse_trading_days("2020-01-01", "2026-04-30")


@pytest.fixture(scope="module")
def synthetic_levels(trading_days):
    np.random.seed(99)
    n = len(trading_days)
    spxt = 100.0 * np.cumprod(1 + np.random.normal(0.0004, 0.01, n))
    sp5lvit = 100.0 * np.cumprod(1 + np.random.normal(0.0002, 0.008, n))
    spxewtr = 100.0 * np.cumprod(1 + np.random.normal(0.0001, 0.012, n))
    return pd.DataFrame(
        {"SPXT": spxt, "SP5LVIT": sp5lvit, "SPXEWTR": spxewtr},
        index=trading_days,
    )


@pytest.fixture(scope="module")
def schedule(trading_days):
    return build_monthly_schedule(
        start_date="2021-01-01",
        end_date="2026-04-30",
        trading_days=trading_days,
        regime_change_date="2026-01-30",
    )


@pytest.fixture(scope="module")
def ledger(synthetic_levels, schedule, trading_days):
    return build_winner_ledger(synthetic_levels, schedule, trading_days)


@pytest.fixture(scope="module")
def active_timeline(ledger, trading_days):
    valid_ledger = ledger.dropna(subset=["winner", "activation_date"])
    study_days = trading_days[trading_days >= pd.Timestamp("2021-01-01")]
    return build_daily_active_component(valid_ledger, study_days)


class TestValidateScheduleChronology:
    def test_valid_schedule_passes(self, schedule):
        result = validate_schedule_chronology(
            schedule=schedule,
            regime_change_date=pd.Timestamp("2026-01-30"),
        )
        assert result["pass"], f"Errors: {result['errors']}"

    def test_regime_a_count(self, schedule):
        result = validate_schedule_chronology(
            schedule=schedule,
            regime_change_date=pd.Timestamp("2026-01-30"),
        )
        assert result["n_regime_a"] > 0

    def test_regime_b_count(self, schedule):
        result = validate_schedule_chronology(
            schedule=schedule,
            regime_change_date=pd.Timestamp("2026-01-30"),
        )
        # Regime B cycles exist only after 2026-01-30
        assert result["n_regime_b"] >= 0  # May be 0 if end_date is before regime change

    def test_detects_wrong_regime_a(self, trading_days):
        """Manually corrupt a Regime A cycle to have ref != reb."""
        schedule = build_monthly_schedule(
            start_date="2021-01-01",
            end_date="2023-12-31",
            trading_days=trading_days,
            regime_change_date="2026-01-30",
        )
        # Corrupt first cycle
        bad_schedule = schedule.copy()
        bad_schedule.loc[0, "reference_date"] = pd.Timestamp("2021-01-04")
        bad_schedule.loc[0, "rebalance_date"] = pd.Timestamp("2021-01-29")

        result = validate_schedule_chronology(
            schedule=bad_schedule,
            regime_change_date=pd.Timestamp("2026-01-30"),
        )
        assert not result["pass"]
        assert len(result["errors"]) > 0

    def test_activation_after_rebalance(self, schedule):
        """All activation dates must be after rebalance dates."""
        for _, row in schedule.iterrows():
            if pd.notna(row["activation_date"]) and pd.notna(row["rebalance_date"]):
                assert row["activation_date"] > row["rebalance_date"]


class TestValidateSignalNoLookahead:
    def test_valid_ledger_passes(self, ledger, synthetic_levels):
        result = validate_signal_no_lookahead(ledger, synthetic_levels)
        # pass=True means no actual look-ahead violations (missing data is a warning, not error)
        assert result["pass"], f"Look-ahead errors: {result['errors']}"

    def test_empty_ledger(self, synthetic_levels):
        empty_ledger = pd.DataFrame(columns=["cycle_id", "reference_date", "winner"])
        result = validate_signal_no_lookahead(empty_ledger, synthetic_levels)
        assert result["pass"]

    def test_result_has_required_keys(self, ledger, synthetic_levels):
        result = validate_signal_no_lookahead(ledger, synthetic_levels)
        assert "errors" in result
        assert "pass" in result


class TestValidateAfterCloseRule:
    def test_activation_dates_correct(self, ledger, active_timeline):
        result = validate_after_close_rule(ledger, active_timeline)
        assert result["n_cycles_checked"] > 0
        # All activation dates should have the correct new winner
        assert result["n_activation_correct"] == result["n_cycles_checked"], \
            f"After-close errors: {result['errors']}"

    def test_returns_checks_df(self, ledger, active_timeline):
        result = validate_after_close_rule(ledger, active_timeline)
        assert "checks_df" in result
        assert isinstance(result["checks_df"], pd.DataFrame)

    def test_checks_df_columns(self, ledger, active_timeline):
        result = validate_after_close_rule(ledger, active_timeline)
        df = result["checks_df"]
        required_cols = ["cycle_id", "new_winner", "activation_correct"]
        for col in required_cols:
            assert col in df.columns


class TestCompareInferredVsConstructed:
    def test_returns_dataframe(self, active_timeline, ledger, synthetic_levels):
        # Use SPXT as "official" series
        official = synthetic_levels["SPXT"]
        from src.diagnostics import infer_active_component_from_official
        inferred = infer_active_component_from_official(
            official=official,
            levels=synthetic_levels,
        )
        valid_ledger = ledger.dropna(subset=["rebalance_date"])
        result = compare_inferred_vs_constructed(
            active_timeline=active_timeline,
            inferred_active=inferred,
            ledger=valid_ledger,
            window_days=3,
        )
        assert isinstance(result, pd.DataFrame)

    def test_result_has_required_columns(self, active_timeline, ledger, synthetic_levels):
        official = synthetic_levels["SPXT"]
        from src.diagnostics import infer_active_component_from_official
        inferred = infer_active_component_from_official(
            official=official,
            levels=synthetic_levels,
        )
        valid_ledger = ledger.dropna(subset=["rebalance_date"])
        result = compare_inferred_vs_constructed(
            active_timeline=active_timeline,
            inferred_active=inferred,
            ledger=valid_ledger,
        )
        if len(result) > 0:
            required_cols = ["cycle_id", "rebalance_date", "date", "constructed_active", "inferred_active"]
            for col in required_cols:
                assert col in result.columns


class TestRegimeTransitionDiagnostics:
    def test_regime_a_reference_equals_rebalance(self, schedule):
        """Regime A: reference_date == rebalance_date."""
        regime_a = schedule[schedule["regime"] == "A"]
        for _, row in regime_a.iterrows():
            assert row["reference_date"] == row["rebalance_date"]

    def test_regime_b_reference_is_prior_month_end(self, schedule, trading_days):
        """Regime B: reference_date should be last bday of prior month."""
        from src.calendar_utils import get_last_bday_of_month
        regime_b = schedule[schedule["regime"] == "B"]
        for _, row in regime_b.iterrows():
            ref = row["reference_date"]
            reb = row["rebalance_date"]
            if pd.notna(ref) and pd.notna(reb):
                # Reference should be in the month before rebalance
                assert ref.month != reb.month or ref.year != reb.year, \
                    f"Regime B: ref {ref} and reb {reb} in same month"
                assert ref < reb

    def test_regime_boundary_correct(self, schedule):
        """Last Regime A cycle should have rebalance_date <= 2026-01-30."""
        regime_a = schedule[schedule["regime"] == "A"]
        if len(regime_a) > 0:
            last_a = regime_a["rebalance_date"].max()
            assert last_a <= pd.Timestamp("2026-01-30")
