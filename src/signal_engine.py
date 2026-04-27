"""
Signal engine for the S&P 500 Market Rotator Index.

Implements the monthly ranking rule exactly as described in the January 2026
methodology:
  - Ranking score = arithmetic average of 1-, 3-, 6-, 9-, 12-month simple
    periodic returns measured at business month-end reference dates.
  - Winner = component with highest average score.
  - Tie detection and logging.

# Custom — Context7 found no library equivalent (paper methodology)
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .calendar_utils import get_business_month_end_n_months_ago

logger = logging.getLogger(__name__)

HORIZONS: List[int] = [1, 3, 6, 9, 12]
COMPONENT_TICKERS: List[str] = ["SPXT", "SP5LVIT", "SPXEWTR"]


def compute_simple_return(
    levels: pd.DataFrame,
    ticker: str,
    date_end: pd.Timestamp,
    date_start: pd.Timestamp,
) -> Optional[float]:
    """Compute simple periodic return: L(end)/L(start) - 1.

    Parameters
    ----------
    levels : pd.DataFrame
        Daily Total Return levels, columns = tickers.
    ticker : str
        Component ticker.
    date_end : pd.Timestamp
        End date (reference date tau_k).
    date_start : pd.Timestamp
        Start date (tau_k minus h months).

    Returns
    -------
    float or None
        Simple return, or None if either level is missing.
    """
    if ticker not in levels.columns:
        return None
    if date_end not in levels.index or date_start not in levels.index:
        return None
    l_end = levels.loc[date_end, ticker]
    l_start = levels.loc[date_start, ticker]
    if pd.isna(l_end) or pd.isna(l_start) or l_start == 0:
        return None
    return float(l_end / l_start - 1.0)


def compute_ranking_score(
    levels: pd.DataFrame,
    ticker: str,
    reference_date: pd.Timestamp,
    trading_days: pd.DatetimeIndex,
) -> Tuple[Optional[float], Dict[int, Optional[float]]]:
    """Compute the ranking score for one component at one reference date.

    Score = arithmetic average of 1-, 3-, 6-, 9-, 12-month simple returns.
    Uses exact business month-end lookback dates (not day-count approximations).

    Parameters
    ----------
    levels : pd.DataFrame
        Daily Total Return levels.
    ticker : str
        Component ticker.
    reference_date : pd.Timestamp
        The reference date tau_k (business month-end).
    trading_days : pd.DatetimeIndex
        Full set of valid trading days.

    Returns
    -------
    (score, horizon_returns)
        score : float or None (None if any horizon return is missing)
        horizon_returns : dict mapping horizon -> return value (or None)
    """
    horizon_returns: Dict[int, Optional[float]] = {}

    for h in HORIZONS:
        lookback_date = get_business_month_end_n_months_ago(reference_date, h, trading_days)
        if lookback_date is None:
            horizon_returns[h] = None
            continue
        ret = compute_simple_return(levels, ticker, reference_date, lookback_date)
        horizon_returns[h] = ret

    # Score is valid only if all five horizon returns are available
    values = [v for v in horizon_returns.values() if v is not None]
    if len(values) < len(HORIZONS):
        return None, horizon_returns

    score = float(np.mean(values))
    return score, horizon_returns


def select_winner(
    scores: Dict[str, Optional[float]],
    tickers: Optional[List[str]] = None,
) -> Tuple[Optional[str], bool, List[str]]:
    """Select the top-ranked component by score.

    Parameters
    ----------
    scores : dict
        Maps ticker -> score (float or None).
    tickers : list of str, optional
        Ordered list of tickers (used for deterministic tie-break by order).

    Returns
    -------
    (winner, tie_flag, tied_tickers)
        winner : str or None
        tie_flag : bool
        tied_tickers : list of str (empty if no tie)
    """
    if tickers is None:
        tickers = COMPONENT_TICKERS

    valid_scores = {t: s for t, s in scores.items() if s is not None}
    if not valid_scores:
        return None, False, []

    max_score = max(valid_scores.values())
    # Use full floating-point precision; no rounding before ranking
    tied = [t for t, s in valid_scores.items() if s == max_score]

    if len(tied) > 1:
        logger.warning("Tie detected among %s with score %.10f", tied, max_score)
        # Deterministic tie-break: use order in tickers list (first occurrence wins)
        for t in tickers:
            if t in tied:
                return t, True, tied
        return tied[0], True, tied

    return tied[0], False, []


def build_winner_ledger(
    levels: pd.DataFrame,
    schedule: pd.DataFrame,
    trading_days: pd.DatetimeIndex,
    tickers: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Build the complete monthly winner ledger.

    For each cycle in the schedule, compute horizon returns and scores for all
    components, select the winner, and record all intermediate values.

    Parameters
    ----------
    levels : pd.DataFrame
        Daily Total Return levels (columns = tickers).
    schedule : pd.DataFrame
        Monthly schedule from build_monthly_schedule().
    trading_days : pd.DatetimeIndex
        Full set of valid trading days.
    tickers : list of str, optional
        Component tickers to rank.

    Returns
    -------
    pd.DataFrame
        One row per cycle with all horizon returns, scores, winner, tie flag,
        and data-quality flags.
    """
    if tickers is None:
        tickers = COMPONENT_TICKERS

    rows = []
    for _, cycle in schedule.iterrows():
        ref_date = cycle["reference_date"]
        reb_date = cycle["rebalance_date"]
        act_date = cycle["activation_date"]

        row: Dict = {
            "cycle_id": cycle["cycle_id"],
            "year_month": cycle["year_month"],
            "regime": cycle["regime"],
            "reference_date": ref_date,
            "rebalance_date": reb_date,
            "activation_date": act_date,
        }

        scores: Dict[str, Optional[float]] = {}
        data_quality_flag = False

        for ticker in tickers:
            score, horizon_rets = compute_ranking_score(
                levels, ticker, ref_date, trading_days
            )
            scores[ticker] = score

            for h in HORIZONS:
                row[f"{ticker}_r{h}m"] = horizon_rets.get(h)

            row[f"{ticker}_score"] = score

            if score is None:
                data_quality_flag = True
                logger.warning(
                    "Cycle %s: missing score for %s at ref_date %s",
                    cycle["cycle_id"],
                    ticker,
                    ref_date,
                )

        winner, tie_flag, tied_tickers = select_winner(scores, tickers)
        row["winner"] = winner
        row["tie_flag"] = tie_flag
        row["tied_tickers"] = ",".join(tied_tickers) if tied_tickers else ""
        row["data_quality_flag"] = data_quality_flag

        rows.append(row)

    ledger = pd.DataFrame(rows)
    return ledger


def build_daily_active_component(
    schedule: pd.DataFrame,
    trading_days: pd.DatetimeIndex,
    initial_component: Optional[str] = None,
) -> pd.DataFrame:
    """Convert the monthly winner ledger into a daily active-component timeline.

    After-close implementation rule:
      - The rebalance-date close-to-close return belongs to the PREVIOUS component.
      - The new component becomes active starting on the NEXT trading day after
        the rebalance date (activation_date).

    Parameters
    ----------
    schedule : pd.DataFrame
        Winner ledger (must contain activation_date and winner columns).
    trading_days : pd.DatetimeIndex
        Full set of valid trading days.
    initial_component : str, optional
        Component active before the first activation date. If None, uses the
        winner of the first cycle.

    Returns
    -------
    pd.DataFrame
        Columns: date, active_component, is_rebalance_date, is_first_day_new_winner.
    """
    # Build a mapping: activation_date -> new winner
    valid_cycles = schedule.dropna(subset=["winner", "activation_date"])
    activation_map = dict(zip(valid_cycles["activation_date"], valid_cycles["winner"]))
    rebalance_dates = set(valid_cycles["rebalance_date"].dropna())

    # Determine initial component
    if initial_component is None and len(valid_cycles) > 0:
        initial_component = valid_cycles.iloc[0]["winner"]

    active_component = initial_component
    rows = []

    for date in trading_days:
        # Check if a new winner activates today
        is_first_day_new = date in activation_map
        if is_first_day_new:
            active_component = activation_map[date]

        rows.append(
            {
                "date": date,
                "active_component": active_component,
                "is_rebalance_date": date in rebalance_dates,
                "is_first_day_new_winner": is_first_day_new,
            }
        )

    return pd.DataFrame(rows).set_index("date")
