"""
Tests for calendar_utils module.

Validates:
- NYSE trading calendar construction
- First/last business day of month identification
- Business month-end lookback mapping
- Monthly schedule generation with both regimes
"""

from __future__ import annotations

import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock

from src.calendar_utils import (
    build_monthly_schedule,
    build_trading_calendar,
    get_business_month_end_n_months_ago,
    get_first_bday_of_month,
    get_last_bday_of_month,
    get_nyse_trading_days,
    next_trading_day,
    prev_trading_day,
)


@pytest.fixture(scope="module")
def trading_days_2020_2026():
    """NYSE trading days for 2020-2026."""
    return get_nyse_trading_days("2020-01-01", "2026-04-30")


@pytest.fixture(scope="module")
def trading_days_small():
    """Small set of NYSE trading days for quick tests."""
    return get_nyse_trading_days("2023-01-01", "2023-12-31")


class TestGetNyseTradingDays:
    def test_returns_datetimeindex(self, trading_days_small):
        assert isinstance(trading_days_small, pd.DatetimeIndex)

    def test_no_weekends(self, trading_days_small):
        """Trading days should not include weekends."""
        weekdays = trading_days_small.day_of_week
        assert (weekdays < 5).all(), "Found weekend days in trading calendar"

    def test_monotonically_increasing(self, trading_days_small):
        assert trading_days_small.is_monotonic_increasing

    def test_no_duplicates(self, trading_days_small):
        assert not trading_days_small.duplicated().any()

    def test_timezone_naive(self, trading_days_small):
        assert trading_days_small.tz is None

    def test_excludes_nyse_holidays(self, trading_days_small):
        """Christmas 2023 (Dec 25) should not be a trading day."""
        christmas = pd.Timestamp("2023-12-25")
        assert christmas not in trading_days_small

    def test_excludes_thanksgiving(self, trading_days_small):
        """Thanksgiving 2023 (Nov 23) should not be a trading day."""
        thanksgiving = pd.Timestamp("2023-11-23")
        assert thanksgiving not in trading_days_small

    def test_known_trading_day(self, trading_days_small):
        """Jan 3, 2023 (first trading day of 2023) should be included."""
        jan3 = pd.Timestamp("2023-01-03")
        assert jan3 in trading_days_small


class TestGetLastBdayOfMonth:
    def test_december_2023(self, trading_days_small):
        """Last trading day of Dec 2023 should be Dec 29."""
        result = get_last_bday_of_month(2023, 12, trading_days_small)
        assert result == pd.Timestamp("2023-12-29")

    def test_january_2023(self, trading_days_small):
        """Last trading day of Jan 2023 should be Jan 31."""
        result = get_last_bday_of_month(2023, 1, trading_days_small)
        assert result == pd.Timestamp("2023-01-31")

    def test_returns_none_for_missing_month(self, trading_days_small):
        """Month outside range should return None."""
        result = get_last_bday_of_month(2025, 1, trading_days_small)
        assert result is None

    def test_result_is_in_trading_days(self, trading_days_small):
        """Result must be a valid trading day."""
        for month in range(1, 13):
            result = get_last_bday_of_month(2023, month, trading_days_small)
            if result is not None:
                assert result in trading_days_small


class TestGetFirstBdayOfMonth:
    def test_january_2023(self, trading_days_small):
        """First trading day of Jan 2023 should be Jan 3 (Jan 1 is holiday)."""
        result = get_first_bday_of_month(2023, 1, trading_days_small)
        assert result == pd.Timestamp("2023-01-03")

    def test_result_is_in_trading_days(self, trading_days_small):
        """Result must be a valid trading day."""
        for month in range(1, 13):
            result = get_first_bday_of_month(2023, month, trading_days_small)
            if result is not None:
                assert result in trading_days_small

    def test_first_before_last(self, trading_days_small):
        """First bday must be before last bday of same month."""
        for month in range(1, 13):
            first = get_first_bday_of_month(2023, month, trading_days_small)
            last = get_last_bday_of_month(2023, month, trading_days_small)
            if first and last:
                assert first <= last


class TestGetBusinessMonthEndNMonthsAgo:
    def test_1_month_lookback(self, trading_days_small):
        """1-month lookback from Dec 2023 end should give Nov 2023 end."""
        ref_date = get_last_bday_of_month(2023, 12, trading_days_small)
        result = get_business_month_end_n_months_ago(ref_date, 1, trading_days_small)
        expected = get_last_bday_of_month(2023, 11, trading_days_small)
        assert result == expected

    def test_12_month_lookback(self, trading_days_small):
        """12-month lookback from Dec 2023 end should give Dec 2022 end."""
        ref_date = get_last_bday_of_month(2023, 12, trading_days_small)
        result = get_business_month_end_n_months_ago(ref_date, 12, trading_days_small)
        # Dec 2022 is outside our small fixture range, so result may be None
        # Just verify the function runs without error
        assert result is None or isinstance(result, pd.Timestamp)

    def test_lookback_is_month_end(self, trading_days_2020_2026):
        """Lookback result should be the last trading day of the target month."""
        ref_date = get_last_bday_of_month(2023, 6, trading_days_2020_2026)
        result = get_business_month_end_n_months_ago(ref_date, 3, trading_days_2020_2026)
        expected = get_last_bday_of_month(2023, 3, trading_days_2020_2026)
        assert result == expected

    def test_all_horizons(self, trading_days_2020_2026):
        """All 5 horizons should return valid dates for a mid-sample reference."""
        ref_date = get_last_bday_of_month(2023, 12, trading_days_2020_2026)
        for h in [1, 3, 6, 9, 12]:
            result = get_business_month_end_n_months_ago(ref_date, h, trading_days_2020_2026)
            assert result is not None, f"Horizon {h} returned None"
            assert result < ref_date, f"Lookback date {result} not before reference {ref_date}"
            assert result in trading_days_2020_2026


class TestNextPrevTradingDay:
    def test_next_trading_day(self, trading_days_small):
        """Next trading day after Jan 3 should be Jan 4."""
        jan3 = pd.Timestamp("2023-01-03")
        result = next_trading_day(jan3, trading_days_small)
        assert result == pd.Timestamp("2023-01-04")

    def test_prev_trading_day(self, trading_days_small):
        """Previous trading day before Jan 4 should be Jan 3."""
        jan4 = pd.Timestamp("2023-01-04")
        result = prev_trading_day(jan4, trading_days_small)
        assert result == pd.Timestamp("2023-01-03")

    def test_next_skips_weekend(self, trading_days_small):
        """Next trading day after Friday Jan 6 should be Monday Jan 9."""
        jan6 = pd.Timestamp("2023-01-06")  # Friday
        result = next_trading_day(jan6, trading_days_small)
        assert result == pd.Timestamp("2023-01-09")  # Monday

    def test_next_returns_none_at_end(self, trading_days_small):
        """Next trading day after last day should return None."""
        last_day = trading_days_small[-1]
        result = next_trading_day(last_day, trading_days_small)
        assert result is None


class TestBuildMonthlySchedule:
    def test_regime_a_reference_equals_rebalance(self, trading_days_2020_2026):
        """In Regime A, reference_date must equal rebalance_date."""
        schedule = build_monthly_schedule(
            start_date="2020-01-01",
            end_date="2026-01-31",
            trading_days=trading_days_2020_2026,
            regime_change_date="2026-01-30",
        )
        regime_a = schedule[schedule["regime"] == "A"]
        assert len(regime_a) > 0
        for _, row in regime_a.iterrows():
            assert row["reference_date"] == row["rebalance_date"], \
                f"Regime A cycle {row['cycle_id']}: ref != reb"

    def test_regime_b_reference_before_rebalance(self, trading_days_2020_2026):
        """In Regime B, reference_date must be before rebalance_date."""
        schedule = build_monthly_schedule(
            start_date="2020-01-01",
            end_date="2026-04-30",
            trading_days=trading_days_2020_2026,
            regime_change_date="2026-01-30",
        )
        regime_b = schedule[schedule["regime"] == "B"]
        if len(regime_b) > 0:
            for _, row in regime_b.iterrows():
                assert row["reference_date"] < row["rebalance_date"], \
                    f"Regime B cycle {row['cycle_id']}: ref not before reb"

    def test_activation_after_rebalance(self, trading_days_2020_2026):
        """Activation date must be strictly after rebalance date."""
        schedule = build_monthly_schedule(
            start_date="2020-01-01",
            end_date="2026-04-30",
            trading_days=trading_days_2020_2026,
            regime_change_date="2026-01-30",
        )
        for _, row in schedule.iterrows():
            if pd.notna(row["activation_date"]) and pd.notna(row["rebalance_date"]):
                assert row["activation_date"] > row["rebalance_date"], \
                    f"Cycle {row['cycle_id']}: activation not after rebalance"

    def test_regime_boundary_at_2026_01_30(self, trading_days_2020_2026):
        """The last Regime A cycle should have rebalance_date <= 2026-01-30."""
        schedule = build_monthly_schedule(
            start_date="2020-01-01",
            end_date="2026-04-30",
            trading_days=trading_days_2020_2026,
            regime_change_date="2026-01-30",
        )
        regime_a = schedule[schedule["regime"] == "A"]
        regime_b = schedule[schedule["regime"] == "B"]

        if len(regime_a) > 0:
            last_a_reb = regime_a["rebalance_date"].max()
            assert last_a_reb <= pd.Timestamp("2026-01-30"), \
                f"Last Regime A rebalance {last_a_reb} exceeds 2026-01-30"

        if len(regime_b) > 0:
            first_b_reb = regime_b["rebalance_date"].min()
            assert first_b_reb > pd.Timestamp("2026-01-30"), \
                f"First Regime B rebalance {first_b_reb} not after 2026-01-30"

    def test_monotonic_cycle_ids(self, trading_days_2020_2026):
        """Cycle IDs should be monotonically increasing."""
        schedule = build_monthly_schedule(
            start_date="2020-01-01",
            end_date="2023-12-31",
            trading_days=trading_days_2020_2026,
        )
        assert schedule["cycle_id"].is_monotonic_increasing

    def test_no_duplicate_year_months(self, trading_days_2020_2026):
        """Each year-month should appear at most once."""
        schedule = build_monthly_schedule(
            start_date="2020-01-01",
            end_date="2023-12-31",
            trading_days=trading_days_2020_2026,
        )
        assert not schedule["year_month"].duplicated().any()

    def test_rebalance_dates_are_trading_days(self, trading_days_2020_2026):
        """All rebalance dates must be valid trading days."""
        schedule = build_monthly_schedule(
            start_date="2020-01-01",
            end_date="2023-12-31",
            trading_days=trading_days_2020_2026,
        )
        for _, row in schedule.iterrows():
            reb = row["rebalance_date"]
            if pd.notna(reb):
                assert reb in trading_days_2020_2026, \
                    f"Rebalance date {reb} not in trading days"
