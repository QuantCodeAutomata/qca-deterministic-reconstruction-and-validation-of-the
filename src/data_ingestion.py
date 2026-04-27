"""
Data ingestion module for S&P 500 Market Rotator Index reconstruction.

Downloads daily Total Return index levels for:
  - SPXT   : S&P 500 Total Return Index
  - SP5LVIT: S&P 500 Low Volatility Index Total Return
  - SPXEWTR: S&P 500 Equal Weight Total Return Index
  - SPXMRTUT: S&P 500 Market Rotator Index Total Return (validation target)

Uses the massive RESTClient for data retrieval.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

# Component tickers as defined in the methodology
COMPONENT_TICKERS: List[str] = ["SPXT", "SP5LVIT", "SPXEWTR"]
ROTATOR_TICKER: str = "SPXMRTUT"
ALL_TICKERS: List[str] = COMPONENT_TICKERS + [ROTATOR_TICKER]


def _fetch_ticker_daily(
    ticker: str,
    from_date: str,
    to_date: str,
    api_key: Optional[str] = None,
) -> pd.Series:
    """Fetch daily closing Total Return levels for a single ticker via massive API.

    Parameters
    ----------
    ticker : str
        Index ticker symbol.
    from_date : str
        Start date 'YYYY-MM-DD'.
    to_date : str
        End date 'YYYY-MM-DD'.
    api_key : str, optional
        Massive API key. Falls back to MASSIVE_TOKEN env var.

    Returns
    -------
    pd.Series
        Daily closing levels indexed by date (timezone-naive).
    """
    from massive import RESTClient  # type: ignore

    key = api_key or os.getenv("MASSIVE_TOKEN") or os.getenv("MASSIVE_API_KEY")
    if not key:
        raise EnvironmentError(
            "Massive API key not found. Set MASSIVE_TOKEN or MASSIVE_API_KEY environment variable."
        )

    client = RESTClient(api_key=key)
    aggs = []
    for a in client.list_aggs(
        ticker=ticker,
        multiplier=1,
        timespan="day",
        from_=from_date,
        to=to_date,
        limit=50000,
    ):
        aggs.append(a)

    if not aggs:
        logger.warning("No data returned for ticker %s in [%s, %s]", ticker, from_date, to_date)
        return pd.Series(dtype=float, name=ticker)

    records = []
    for a in aggs:
        # massive Agg objects expose .timestamp (ms epoch) and .close
        ts = pd.Timestamp(a.timestamp, unit="ms", tz="UTC").normalize().tz_localize(None)
        records.append({"date": ts, "close": float(a.close)})

    df = pd.DataFrame(records).drop_duplicates("date").sort_values("date")
    series = df.set_index("date")["close"].rename(ticker)
    return series


def fetch_all_tickers(
    from_date: str,
    to_date: str,
    api_key: Optional[str] = None,
    tickers: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Fetch daily closing levels for all required tickers and align to a common index.

    Parameters
    ----------
    from_date : str
        Start date 'YYYY-MM-DD'.
    to_date : str
        End date 'YYYY-MM-DD'.
    api_key : str, optional
        Massive API key.
    tickers : list of str, optional
        Override default ticker list.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns = tickers, index = trading dates (timezone-naive).
        Missing values are left as NaN (not imputed).
    """
    if tickers is None:
        tickers = ALL_TICKERS

    series_list = []
    for ticker in tickers:
        logger.info("Fetching %s from %s to %s", ticker, from_date, to_date)
        try:
            s = _fetch_ticker_daily(ticker, from_date, to_date, api_key)
            series_list.append(s)
        except Exception as exc:
            logger.error("Failed to fetch %s: %s", ticker, exc)
            series_list.append(pd.Series(dtype=float, name=ticker))

    df = pd.concat(series_list, axis=1)
    df.index.name = "date"
    df = df.sort_index()

    # Log missing data summary
    for col in df.columns:
        n_missing = df[col].isna().sum()
        if n_missing > 0:
            logger.warning("Ticker %s has %d missing values", col, n_missing)

    return df


def validate_data_completeness(
    data: pd.DataFrame,
    trading_days: pd.DatetimeIndex,
    required_tickers: Optional[List[str]] = None,
) -> Dict[str, List[pd.Timestamp]]:
    """Check for missing values on required trading days.

    Parameters
    ----------
    data : pd.DataFrame
        Price data with date index.
    trading_days : pd.DatetimeIndex
        Expected trading days.
    required_tickers : list of str, optional
        Tickers to check. Defaults to COMPONENT_TICKERS.

    Returns
    -------
    dict
        Maps ticker -> list of dates with missing data.
    """
    if required_tickers is None:
        required_tickers = COMPONENT_TICKERS

    missing: Dict[str, List[pd.Timestamp]] = {}
    for ticker in required_tickers:
        if ticker not in data.columns:
            missing[ticker] = list(trading_days)
            continue
        aligned = data[ticker].reindex(trading_days)
        missing_dates = list(aligned[aligned.isna()].index)
        if missing_dates:
            missing[ticker] = missing_dates
            logger.warning(
                "Ticker %s missing on %d trading days (first: %s, last: %s)",
                ticker,
                len(missing_dates),
                missing_dates[0].date(),
                missing_dates[-1].date(),
            )

    return missing


def load_data_from_csv(filepath: str) -> pd.DataFrame:
    """Load pre-saved price data from a CSV file.

    Parameters
    ----------
    filepath : str
        Path to CSV with 'date' column and ticker columns.

    Returns
    -------
    pd.DataFrame
    """
    df = pd.read_csv(filepath, parse_dates=["date"], index_col="date")
    df.index = pd.DatetimeIndex(df.index).normalize()
    df = df.sort_index()
    return df


def save_data_to_csv(data: pd.DataFrame, filepath: str) -> None:
    """Save price data to CSV.

    Parameters
    ----------
    data : pd.DataFrame
    filepath : str
    """
    data.to_csv(filepath, index=True)
    logger.info("Saved data to %s", filepath)
