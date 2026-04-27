"""
Calendar utilities for U.S. equity trading days.

Uses pandas_market_calendars (NYSE) to build a clean trading calendar
and derive first/last business day of month markers required by the
S&P 500 Market Rotator Index methodology.

# Using pandas_market_calendars NYSE calendar — Context7 confirmed
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Optional

import pandas as pd
import pandas_market_calendars as mcal

logger = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def get_nyse_trading_days(start: str, end: str) -> pd.DatetimeIndex:
    """Return a DatetimeIndex of NYSE trading days in [start, end].

    Parameters
    ----------
    start : str
        Start date in 'YYYY-MM-DD' format.
    end : str
        End date in 'YYYY-MM-DD' format.

    Returns
    -------
    pd.DatetimeIndex
        Sorted, timezone-naive DatetimeIndex of valid NYSE trading days.
    """
    nyse = mcal.get_calendar("NYSE")
    valid = nyse.valid_days(start_date=start, end_date=end)
    # valid_days returns tz-aware (UTC); strip timezone for consistency
    return pd.DatetimeIndex(valid.normalize().tz_localize(None))


def build_trading_calendar(start: str, end: str) -> pd.DataFrame:
    """Build a DataFrame of trading days with month-boundary markers.

    Parameters
    ----------
    start : str
        Start date in 'YYYY-MM-DD' format.
    end : str
        End date in 'YYYY-MM-DD' format.

    Returns
    -------
    pd.DataFrame
        Columns: date, year_month, is_last_bday_of_month, is_first_bday_of_month.
    """
    trading_days = get_nyse_trading_days(start, end)
    df = pd.DataFrame({"date": trading_days})
    df["year_month"] = df["date"].dt.to_period("M")

    # Last business day of each month: last trading day within each month group
    last_bday = df.groupby("year_month")["date"].transform("last")
    df["is_last_bday_of_month"] = df["date"] == last_bday

    # First business day of each month
    first_bday = df.groupby("year_month")["date"].transform("first")
    df["is_first_bday_of_month"] = df["date"] == first_bday

    df = df.set_index("date")
    return df


def get_last_bday_of_month(year: int, month: int, trading_days: pd.DatetimeIndex) -> Optional[pd.Timestamp]:
    """Return the last NYSE trading day in the given year/month.

    Parameters
    ----------
    year : int
    month : int
    trading_days : pd.DatetimeIndex
        Full set of valid trading days.

    Returns
    -------
    pd.Timestamp or None
    """
    mask = (trading_days.year == year) & (trading_days.month == month)
    days_in_month = trading_days[mask]
    if len(days_in_month) == 0:
        return None
    return days_in_month[-1]


def get_first_bday_of_month(year: int, month: int, trading_days: pd.DatetimeIndex) -> Optional[pd.Timestamp]:
    """Return the first NYSE trading day in the given year/month.

    Parameters
    ----------
    year : int
    month : int
    trading_days : pd.DatetimeIndex
        Full set of valid trading days.

    Returns
    -------
    pd.Timestamp or None
    """
    mask = (trading_days.year == year) & (trading_days.month == month)
    days_in_month = trading_days[mask]
    if len(days_in_month) == 0:
        return None
    return days_in_month[0]


def get_business_month_end_n_months_ago(
    reference_date: pd.Timestamp,
    n_months: int,
    trading_days: pd.DatetimeIndex,
) -> Optional[pd.Timestamp]:
    """Return the last NYSE trading day exactly n calendar months before reference_date's month.

    This implements the exact business month-end lookback required by the
    S&P 500 Market Rotator Index methodology (not a rolling day-count approximation).

    Parameters
    ----------
    reference_date : pd.Timestamp
        The reference date (itself a business month-end).
    n_months : int
        Number of calendar months to look back (1, 3, 6, 9, or 12).
    trading_days : pd.DatetimeIndex
        Full set of valid trading days.

    Returns
    -------
    pd.Timestamp or None
        Last trading day of the month that is n_months before reference_date's month.
    """
    # Subtract n months from the reference date's year/month
    ref_period = pd.Period(reference_date, freq="M")
    target_period = ref_period - n_months
    return get_last_bday_of_month(target_period.year, target_period.month, trading_days)


def next_trading_day(date: pd.Timestamp, trading_days: pd.DatetimeIndex) -> Optional[pd.Timestamp]:
    """Return the first trading day strictly after `date`.

    Parameters
    ----------
    date : pd.Timestamp
    trading_days : pd.DatetimeIndex

    Returns
    -------
    pd.Timestamp or None
    """
    future = trading_days[trading_days > date]
    if len(future) == 0:
        return None
    return future[0]


def prev_trading_day(date: pd.Timestamp, trading_days: pd.DatetimeIndex) -> Optional[pd.Timestamp]:
    """Return the last trading day strictly before `date`.

    Parameters
    ----------
    date : pd.Timestamp
    trading_days : pd.DatetimeIndex

    Returns
    -------
    pd.Timestamp or None
    """
    past = trading_days[trading_days < date]
    if len(past) == 0:
        return None
    return past[-1]


def build_monthly_schedule(
    start_date: str,
    end_date: str,
    trading_days: pd.DatetimeIndex,
    regime_change_date: str = "2026-01-30",
) -> pd.DataFrame:
    """Build the complete monthly reference-date / rebalance-date schedule.

    Regime A (old): through the close of regime_change_date.
        - reference_date = last business day of current month
        - rebalance_date = last business day of current month (same as reference)

    Regime B (new): effective after the close of regime_change_date.
        - reference_date = last business day of prior month
        - rebalance_date = first business day of current month

    Parameters
    ----------
    start_date : str
        First month to include (YYYY-MM-DD).
    end_date : str
        Last month to include (YYYY-MM-DD).
    trading_days : pd.DatetimeIndex
        Full set of valid trading days.
    regime_change_date : str
        The last date under Regime A (inclusive). Default '2026-01-30'.

    Returns
    -------
    pd.DataFrame
        Columns: cycle_id, year_month, regime, reference_date, rebalance_date,
                 activation_date (first trading day after rebalance_date).
    """
    regime_change_ts = pd.Timestamp(regime_change_date)

    # Enumerate all year-month periods in range
    start_period = pd.Period(start_date, freq="M")
    end_period = pd.Period(end_date, freq="M")

    records = []
    period = start_period
    cycle_id = 0

    while period <= end_period:
        y, m = period.year, period.month

        last_bday = get_last_bday_of_month(y, m, trading_days)
        first_bday = get_first_bday_of_month(y, m, trading_days)

        if last_bday is None or first_bday is None:
            period += 1
            continue

        # Determine regime: Regime A if last_bday <= regime_change_ts
        if last_bday <= regime_change_ts:
            regime = "A"
            reference_date = last_bday
            rebalance_date = last_bday
        else:
            regime = "B"
            # Prior month's last business day
            prior_period = period - 1
            prior_last = get_last_bday_of_month(prior_period.year, prior_period.month, trading_days)
            reference_date = prior_last
            rebalance_date = first_bday

        activation_date = next_trading_day(rebalance_date, trading_days)

        records.append(
            {
                "cycle_id": cycle_id,
                "year_month": str(period),
                "regime": regime,
                "reference_date": reference_date,
                "rebalance_date": rebalance_date,
                "activation_date": activation_date,
            }
        )
        cycle_id += 1
        period += 1

    return pd.DataFrame(records)
