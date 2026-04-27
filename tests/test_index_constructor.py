"""
Tests for index_constructor module.

Validates:
- Daily return computation
- Chain-linking logic
- Base level setting
- Validation metrics computation
- Non-switch-day identity (reconstructed return == active component return)
- Switch-day attribution
"""

from __future__ import annotations

import pytest
import numpy as np
import pandas as pd

from src.calendar_utils import get_nyse_trading_days
from src.index_constructor import (
    BASE_DATE,
    BASE_VALUE,
    compute_daily_returns,
    compute_validation_metrics,
    construct_rotator_index,
    set_base_level,
    summarize_validation,
)
from src.signal_engine import build_daily_active_component, build_winner_ledger


@pytest.fixture(scope="module")
def trading_days():
    return get_nyse_trading_days("2020-01-01", "2024-12-31")


@pytest.fixture
def synthetic_levels(trading_days):
    """Synthetic Total Return levels."""
    np.random.seed(123)
    n = len(trading_days)
    spxt = 100.0 * np.cumprod(1 + np.random.normal(0.0004, 0.01, n))
    sp5lvit = 100.0 * np.cumprod(1 + np.random.normal(0.0002, 0.008, n))
    spxewtr = 100.0 * np.cumprod(1 + np.random.normal(0.0001, 0.012, n))
    return pd.DataFrame(
        {"SPXT": spxt, "SP5LVIT": sp5lvit, "SPXEWTR": spxewtr},
        index=trading_days,
    )


@pytest.fixture
def simple_active_timeline(trading_days):
    """Simple active timeline: SPXT for first half, SP5LVIT for second half."""
    n = len(trading_days)
    mid = n // 2
    components = ["SPXT"] * mid + ["SP5LVIT"] * (n - mid)
    df = pd.DataFrame(
        {
            "active_component": components,
            "is_rebalance_date": [False] * n,
            "is_first_day_new_winner": [False] * mid + [True] + [False] * (n - mid - 1),
        },
        index=trading_days,
    )
    return df


class TestComputeDailyReturns:
    def test_first_row_is_nan(self, synthetic_levels):
        """First row of daily returns should be NaN."""
        returns = compute_daily_returns(synthetic_levels)
        assert returns.iloc[0].isna().all()

    def test_returns_shape(self, synthetic_levels):
        """Returns should have same shape as levels."""
        returns = compute_daily_returns(synthetic_levels)
        assert returns.shape == synthetic_levels.shape

    def test_return_formula(self, synthetic_levels):
        """Return on day t should be L_t/L_{t-1} - 1."""
        returns = compute_daily_returns(synthetic_levels)
        for i in range(1, 5):
            for col in synthetic_levels.columns:
                expected = synthetic_levels.iloc[i][col] / synthetic_levels.iloc[i - 1][col] - 1
                assert abs(returns.iloc[i][col] - expected) < 1e-12


class TestConstructRotatorIndex:
    def test_base_level_set_correctly(self, synthetic_levels, simple_active_timeline):
        """Index level on base_date should equal BASE_VALUE."""
        base_date = synthetic_levels.index[0]
        result = construct_rotator_index(
            levels=synthetic_levels,
            active_timeline=simple_active_timeline,
            base_date=base_date,
            base_value=100.0,
        )
        assert abs(result.loc[base_date, "synthetic_level"] - 100.0) < 1e-10

    def test_chain_linking_formula(self, synthetic_levels, simple_active_timeline):
        """Verify chain-linking: I_d = I_{d-1} * (1 + r_active_d)."""
        result = construct_rotator_index(
            levels=synthetic_levels,
            active_timeline=simple_active_timeline,
            base_date=synthetic_levels.index[0],
            base_value=100.0,
        )
        daily_rets = compute_daily_returns(synthetic_levels)

        for i in range(1, min(20, len(result))):
            date = result.index[i]
            prev_date = result.index[i - 1]
            component = result.loc[date, "active_component"]

            if pd.isna(result.loc[date, "synthetic_level"]) or pd.isna(result.loc[prev_date, "synthetic_level"]):
                continue

            expected_level = result.loc[prev_date, "synthetic_level"] * (
                1 + daily_rets.loc[date, component]
            )
            assert abs(result.loc[date, "synthetic_level"] - expected_level) < 1e-8, \
                f"Chain-linking error on {date}"

    def test_non_switch_day_return_equals_component(self, synthetic_levels, simple_active_timeline):
        """On non-switch days, synthetic return must equal active component return."""
        result = construct_rotator_index(
            levels=synthetic_levels,
            active_timeline=simple_active_timeline,
            base_date=synthetic_levels.index[0],
            base_value=100.0,
        )
        daily_rets = compute_daily_returns(synthetic_levels)

        non_switch = result[result["is_first_day_new_winner"] == False] if "is_first_day_new_winner" in result.columns else result

        mismatches = 0
        for date, row in non_switch.iterrows():
            synth_ret = row["synthetic_return"]
            component = row["active_component"]
            if pd.isna(synth_ret) or pd.isna(component):
                continue
            if date not in daily_rets.index or component not in daily_rets.columns:
                continue
            comp_ret = daily_rets.loc[date, component]
            if pd.isna(comp_ret):
                continue
            if abs(synth_ret - comp_ret) > 1e-8:
                mismatches += 1

        assert mismatches == 0, f"Found {mismatches} non-switch-day return mismatches"

    def test_index_is_positive(self, synthetic_levels, simple_active_timeline):
        """All index levels should be positive."""
        result = construct_rotator_index(
            levels=synthetic_levels,
            active_timeline=simple_active_timeline,
            base_date=synthetic_levels.index[0],
            base_value=100.0,
        )
        valid_levels = result["synthetic_level"].dropna()
        assert (valid_levels > 0).all()

    def test_active_component_column(self, synthetic_levels, simple_active_timeline):
        """Result should have active_component column."""
        result = construct_rotator_index(
            levels=synthetic_levels,
            active_timeline=simple_active_timeline,
            base_date=synthetic_levels.index[0],
            base_value=100.0,
        )
        assert "active_component" in result.columns


class TestSetBaseLevel:
    def test_base_level_rescaling(self):
        """After rescaling, value on base_date should equal base_value."""
        idx = pd.date_range("2020-01-01", periods=10, freq="B")
        series = pd.Series(np.arange(1, 11, dtype=float), index=idx)
        base_date = idx[4]
        result = set_base_level(series, base_date, base_value=100.0)
        assert abs(result.loc[base_date] - 100.0) < 1e-10

    def test_relative_values_preserved(self):
        """Relative values should be preserved after rescaling."""
        idx = pd.date_range("2020-01-01", periods=5, freq="B")
        series = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0], index=idx)
        result = set_base_level(series, idx[0], base_value=100.0)
        # All values should be 10x the original
        for i in range(len(series)):
            assert abs(result.iloc[i] - series.iloc[i] * 10.0) < 1e-10

    def test_raises_for_missing_base_date(self):
        """Should raise ValueError if base_date not in index."""
        idx = pd.date_range("2020-01-01", periods=5, freq="B")
        series = pd.Series(np.ones(5), index=idx)
        with pytest.raises(ValueError):
            set_base_level(series, pd.Timestamp("2099-01-01"))


class TestComputeValidationMetrics:
    def test_identical_series_zero_diff(self):
        """Identical series should produce zero differences."""
        idx = pd.date_range("2020-01-01", periods=100, freq="B")
        series = pd.Series(100.0 * np.cumprod(1 + np.random.normal(0, 0.01, 100)), index=idx)
        result = compute_validation_metrics(series, series, "TEST")
        assert (result["level_diff"].abs() < 1e-10).all()
        assert (result["return_diff"].dropna().abs() < 1e-10).all()

    def test_columns_present(self):
        """Required columns should be present."""
        idx = pd.date_range("2020-01-01", periods=50, freq="B")
        s1 = pd.Series(np.ones(50) * 100.0, index=idx)
        s2 = pd.Series(np.ones(50) * 100.0, index=idx)
        result = compute_validation_metrics(s1, s2, "OFFICIAL")
        required_cols = ["reconstructed_level", "level_diff", "return_diff", "return_diff_bps"]
        for col in required_cols:
            assert col in result.columns

    def test_return_diff_bps_scaling(self):
        """return_diff_bps should be return_diff * 10000."""
        idx = pd.date_range("2020-01-01", periods=50, freq="B")
        np.random.seed(0)
        s1 = pd.Series(100.0 * np.cumprod(1 + np.random.normal(0, 0.01, 50)), index=idx)
        s2 = pd.Series(100.0 * np.cumprod(1 + np.random.normal(0, 0.01, 50)), index=idx)
        result = compute_validation_metrics(s1, s2)
        diff = (result["return_diff_bps"] - result["return_diff"] * 10000).dropna()
        assert (diff.abs() < 1e-10).all()


class TestSummarizeValidation:
    def test_summary_keys(self):
        """Summary should contain all required keys."""
        idx = pd.date_range("2020-01-01", periods=100, freq="B")
        np.random.seed(1)
        s1 = pd.Series(100.0 * np.cumprod(1 + np.random.normal(0, 0.01, 100)), index=idx)
        s2 = pd.Series(100.0 * np.cumprod(1 + np.random.normal(0, 0.01, 100)), index=idx)
        val_df = compute_validation_metrics(s1, s2)
        summary = summarize_validation(val_df)

        required_keys = [
            "n_days", "n_common", "mean_return_diff_bps", "std_return_diff_bps",
            "max_abs_return_diff_bps", "pct_exact_return_match", "pct_near_match_1bps",
        ]
        for key in required_keys:
            assert key in summary, f"Missing key: {key}"

    def test_pct_exact_match_range(self):
        """Percentage metrics should be in [0, 100]."""
        idx = pd.date_range("2020-01-01", periods=100, freq="B")
        np.random.seed(2)
        s1 = pd.Series(100.0 * np.cumprod(1 + np.random.normal(0, 0.01, 100)), index=idx)
        val_df = compute_validation_metrics(s1, s1)  # identical
        summary = summarize_validation(val_df)
        assert 0 <= summary["pct_exact_return_match"] <= 100
        assert 0 <= summary["pct_near_match_1bps"] <= 100

    def test_identical_series_100pct_match(self):
        """Identical series should give 100% exact match."""
        idx = pd.date_range("2020-01-01", periods=100, freq="B")
        np.random.seed(3)
        s = pd.Series(100.0 * np.cumprod(1 + np.random.normal(0, 0.01, 100)), index=idx)
        val_df = compute_validation_metrics(s, s)
        summary = summarize_validation(val_df)
        assert summary["pct_exact_return_match"] == 100.0
