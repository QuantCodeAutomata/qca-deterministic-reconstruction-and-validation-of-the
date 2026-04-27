"""
Tests for signal_engine module.

Validates:
- Simple return computation
- Ranking score computation (arithmetic average of 5 horizons)
- Winner selection and tie detection
- Winner ledger construction
- Daily active-component timeline
- After-close implementation rule
"""

from __future__ import annotations

import pytest
import numpy as np
import pandas as pd

from src.calendar_utils import get_nyse_trading_days, get_last_bday_of_month
from src.signal_engine import (
    COMPONENT_TICKERS,
    HORIZONS,
    build_daily_active_component,
    build_winner_ledger,
    compute_ranking_score,
    compute_simple_return,
    select_winner,
)


@pytest.fixture(scope="module")
def trading_days():
    return get_nyse_trading_days("2020-01-01", "2024-12-31")


@pytest.fixture
def synthetic_levels(trading_days):
    """Create synthetic Total Return levels for testing."""
    np.random.seed(42)
    n = len(trading_days)
    # SPXT: strong uptrend
    spxt = 100.0 * np.cumprod(1 + np.random.normal(0.0004, 0.01, n))
    # SP5LVIT: moderate uptrend
    sp5lvit = 100.0 * np.cumprod(1 + np.random.normal(0.0002, 0.008, n))
    # SPXEWTR: flat/slight uptrend
    spxewtr = 100.0 * np.cumprod(1 + np.random.normal(0.0001, 0.012, n))

    df = pd.DataFrame(
        {"SPXT": spxt, "SP5LVIT": sp5lvit, "SPXEWTR": spxewtr},
        index=trading_days,
    )
    return df


@pytest.fixture
def simple_schedule(trading_days):
    """Build a small monthly schedule for testing."""
    from src.calendar_utils import build_monthly_schedule
    return build_monthly_schedule(
        start_date="2021-01-01",
        end_date="2023-12-31",
        trading_days=trading_days,
        regime_change_date="2026-01-30",
    )


class TestComputeSimpleReturn:
    def test_basic_return(self, synthetic_levels):
        """Simple return should be L_end/L_start - 1."""
        dates = synthetic_levels.index
        date_start = dates[0]
        date_end = dates[10]
        result = compute_simple_return(synthetic_levels, "SPXT", date_end, date_start)
        expected = synthetic_levels.loc[date_end, "SPXT"] / synthetic_levels.loc[date_start, "SPXT"] - 1
        assert result is not None
        assert abs(result - expected) < 1e-12

    def test_missing_ticker(self, synthetic_levels):
        """Missing ticker should return None."""
        dates = synthetic_levels.index
        result = compute_simple_return(synthetic_levels, "NONEXISTENT", dates[10], dates[0])
        assert result is None

    def test_missing_date(self, synthetic_levels):
        """Missing date should return None."""
        result = compute_simple_return(
            synthetic_levels, "SPXT",
            pd.Timestamp("2099-01-01"),
            synthetic_levels.index[0]
        )
        assert result is None

    def test_zero_start_level(self):
        """Zero start level should return None."""
        idx = pd.DatetimeIndex([pd.Timestamp("2023-01-01"), pd.Timestamp("2023-02-01")])
        levels = pd.DataFrame({"SPXT": [0.0, 100.0]}, index=idx)
        result = compute_simple_return(levels, "SPXT", idx[1], idx[0])
        assert result is None

    def test_positive_return(self, synthetic_levels):
        """Return should be positive when end > start."""
        dates = synthetic_levels.index
        # Find a date pair where SPXT increased
        for i in range(1, 50):
            if synthetic_levels.iloc[i]["SPXT"] > synthetic_levels.iloc[0]["SPXT"]:
                result = compute_simple_return(
                    synthetic_levels, "SPXT", dates[i], dates[0]
                )
                assert result is not None
                assert result > 0
                break


class TestComputeRankingScore:
    def test_score_is_average_of_five_horizons(self, synthetic_levels, trading_days):
        """Score must equal arithmetic average of 5 horizon returns."""
        ref_date = get_last_bday_of_month(2023, 6, trading_days)
        score, horizon_rets = compute_ranking_score(
            synthetic_levels, "SPXT", ref_date, trading_days
        )
        if score is not None:
            values = [v for v in horizon_rets.values() if v is not None]
            expected_score = np.mean(values)
            assert abs(score - expected_score) < 1e-12

    def test_returns_none_for_missing_data(self, trading_days):
        """Score should be None if any horizon return is missing."""
        # Create levels with only 2 months of data (can't compute 12-month return)
        short_days = trading_days[:40]
        levels = pd.DataFrame(
            {"SPXT": np.ones(len(short_days)) * 100.0},
            index=short_days,
        )
        ref_date = short_days[-1]
        score, _ = compute_ranking_score(levels, "SPXT", ref_date, trading_days)
        assert score is None

    def test_all_horizons_present(self, synthetic_levels, trading_days):
        """All 5 horizons should be computed for a mid-sample reference date."""
        ref_date = get_last_bday_of_month(2023, 6, trading_days)
        score, horizon_rets = compute_ranking_score(
            synthetic_levels, "SPXT", ref_date, trading_days
        )
        assert set(horizon_rets.keys()) == set(HORIZONS)

    def test_score_range(self, synthetic_levels, trading_days):
        """Score should be a reasonable return value (not extreme)."""
        ref_date = get_last_bday_of_month(2023, 6, trading_days)
        score, _ = compute_ranking_score(
            synthetic_levels, "SPXT", ref_date, trading_days
        )
        if score is not None:
            # Score is an average of annual-ish returns; should be in [-1, 5] range
            assert -1.0 <= score <= 5.0


class TestSelectWinner:
    def test_selects_highest_score(self):
        """Winner should be the component with the highest score."""
        scores = {"SPXT": 0.05, "SP5LVIT": 0.03, "SPXEWTR": 0.01}
        winner, tie_flag, tied = select_winner(scores)
        assert winner == "SPXT"
        assert not tie_flag
        assert len(tied) == 0

    def test_tie_detection(self):
        """Tie should be detected when two components have equal scores."""
        scores = {"SPXT": 0.05, "SP5LVIT": 0.05, "SPXEWTR": 0.01}
        winner, tie_flag, tied = select_winner(scores)
        assert tie_flag
        assert len(tied) == 2
        assert "SPXT" in tied
        assert "SP5LVIT" in tied

    def test_tie_break_by_order(self):
        """Tie-break should use order in tickers list."""
        scores = {"SPXT": 0.05, "SP5LVIT": 0.05, "SPXEWTR": 0.01}
        tickers = ["SPXT", "SP5LVIT", "SPXEWTR"]
        winner, tie_flag, tied = select_winner(scores, tickers)
        assert winner == "SPXT"  # First in list wins tie

    def test_all_none_scores(self):
        """All None scores should return None winner."""
        scores = {"SPXT": None, "SP5LVIT": None, "SPXEWTR": None}
        winner, tie_flag, tied = select_winner(scores)
        assert winner is None

    def test_single_valid_score(self):
        """Single valid score should win."""
        scores = {"SPXT": 0.05, "SP5LVIT": None, "SPXEWTR": None}
        winner, tie_flag, tied = select_winner(scores)
        assert winner == "SPXT"
        assert not tie_flag

    def test_negative_scores(self):
        """Winner should be least negative when all scores are negative."""
        scores = {"SPXT": -0.01, "SP5LVIT": -0.05, "SPXEWTR": -0.10}
        winner, tie_flag, _ = select_winner(scores)
        assert winner == "SPXT"


class TestBuildWinnerLedger:
    def test_one_row_per_cycle(self, synthetic_levels, simple_schedule, trading_days):
        """Ledger should have one row per cycle."""
        ledger = build_winner_ledger(synthetic_levels, simple_schedule, trading_days)
        assert len(ledger) == len(simple_schedule)

    def test_winner_column_present(self, synthetic_levels, simple_schedule, trading_days):
        """Ledger must have a 'winner' column."""
        ledger = build_winner_ledger(synthetic_levels, simple_schedule, trading_days)
        assert "winner" in ledger.columns

    def test_winner_is_valid_ticker(self, synthetic_levels, simple_schedule, trading_days):
        """All non-null winners must be valid component tickers."""
        ledger = build_winner_ledger(synthetic_levels, simple_schedule, trading_days)
        valid_winners = ledger["winner"].dropna()
        for w in valid_winners:
            assert w in COMPONENT_TICKERS, f"Invalid winner: {w}"

    def test_score_columns_present(self, synthetic_levels, simple_schedule, trading_days):
        """Score columns for each ticker must be present."""
        ledger = build_winner_ledger(synthetic_levels, simple_schedule, trading_days)
        for ticker in COMPONENT_TICKERS:
            assert f"{ticker}_score" in ledger.columns

    def test_horizon_return_columns_present(self, synthetic_levels, simple_schedule, trading_days):
        """Horizon return columns must be present."""
        ledger = build_winner_ledger(synthetic_levels, simple_schedule, trading_days)
        for ticker in COMPONENT_TICKERS:
            for h in HORIZONS:
                assert f"{ticker}_r{h}m" in ledger.columns

    def test_tie_flag_column(self, synthetic_levels, simple_schedule, trading_days):
        """Tie flag column must be present."""
        ledger = build_winner_ledger(synthetic_levels, simple_schedule, trading_days)
        assert "tie_flag" in ledger.columns

    def test_score_equals_average_of_horizons(self, synthetic_levels, simple_schedule, trading_days):
        """Score must equal arithmetic average of 5 horizon returns."""
        ledger = build_winner_ledger(synthetic_levels, simple_schedule, trading_days)
        for _, row in ledger.iterrows():
            for ticker in COMPONENT_TICKERS:
                score = row[f"{ticker}_score"]
                if pd.isna(score):
                    continue
                horizon_vals = [row[f"{ticker}_r{h}m"] for h in HORIZONS]
                if all(pd.notna(v) for v in horizon_vals):
                    expected = np.mean(horizon_vals)
                    assert abs(score - expected) < 1e-12, \
                        f"Score mismatch for {ticker} in cycle {row['cycle_id']}"


class TestBuildDailyActiveComponent:
    def test_activation_date_has_new_winner(self, synthetic_levels, simple_schedule, trading_days):
        """On activation_date, the active component should be the new winner."""
        ledger = build_winner_ledger(synthetic_levels, simple_schedule, trading_days)
        valid_ledger = ledger.dropna(subset=["winner", "activation_date"])

        study_days = trading_days[trading_days >= pd.Timestamp("2021-01-01")]
        active_timeline = build_daily_active_component(
            schedule=valid_ledger,
            trading_days=study_days,
        )

        for _, row in valid_ledger.iterrows():
            act_date = row["activation_date"]
            winner = row["winner"]
            if act_date in active_timeline.index:
                assert active_timeline.loc[act_date, "active_component"] == winner, \
                    f"Activation date {act_date}: expected {winner}, got {active_timeline.loc[act_date, 'active_component']}"

    def test_rebalance_date_has_old_winner(self, synthetic_levels, simple_schedule, trading_days):
        """On rebalance_date, the active component should be the PREVIOUS winner."""
        ledger = build_winner_ledger(synthetic_levels, simple_schedule, trading_days)
        valid_ledger = ledger.dropna(subset=["winner", "rebalance_date", "activation_date"])

        study_days = trading_days[trading_days >= pd.Timestamp("2021-01-01")]
        active_timeline = build_daily_active_component(
            schedule=valid_ledger,
            trading_days=study_days,
        )

        for i in range(1, len(valid_ledger)):
            row = valid_ledger.iloc[i]
            prev_row = valid_ledger.iloc[i - 1]
            reb_date = row["rebalance_date"]
            prev_winner = prev_row["winner"]

            if reb_date in active_timeline.index:
                active_on_reb = active_timeline.loc[reb_date, "active_component"]
                assert active_on_reb == prev_winner, \
                    f"Rebalance date {reb_date}: expected prev winner {prev_winner}, got {active_on_reb}"

    def test_no_gaps_in_active_component(self, synthetic_levels, simple_schedule, trading_days):
        """Every trading day should have an active component."""
        ledger = build_winner_ledger(synthetic_levels, simple_schedule, trading_days)
        valid_ledger = ledger.dropna(subset=["winner", "activation_date"])

        study_days = trading_days[trading_days >= pd.Timestamp("2021-06-01")]
        active_timeline = build_daily_active_component(
            schedule=valid_ledger,
            trading_days=study_days,
        )

        # After the first activation, all days should have a component
        first_activation = valid_ledger["activation_date"].min()
        post_activation = active_timeline[active_timeline.index >= first_activation]
        assert post_activation["active_component"].notna().all(), \
            "Found days with no active component after first activation"

    def test_is_first_day_new_winner_flag(self, synthetic_levels, simple_schedule, trading_days):
        """is_first_day_new_winner should be True only on activation dates."""
        ledger = build_winner_ledger(synthetic_levels, simple_schedule, trading_days)
        valid_ledger = ledger.dropna(subset=["winner", "activation_date"])

        study_days = trading_days[trading_days >= pd.Timestamp("2021-01-01")]
        active_timeline = build_daily_active_component(
            schedule=valid_ledger,
            trading_days=study_days,
        )

        activation_dates = set(valid_ledger["activation_date"].dropna())
        first_day_flags = active_timeline[active_timeline["is_first_day_new_winner"] == True].index

        for date in first_day_flags:
            assert date in activation_dates, \
                f"is_first_day_new_winner=True on {date} which is not an activation date"
