"""
Index constructor for the S&P 500 Market Rotator Index Total Return series.

Implements daily chain-linking of the active component's Total Return levels
to produce the synthetic rotator index, with base value 100 on 1991-12-31.

# Custom — Context7 found no library equivalent (paper methodology)
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

BASE_DATE = pd.Timestamp("1991-12-31")
BASE_VALUE = 100.0


def compute_daily_returns(levels: pd.DataFrame) -> pd.DataFrame:
    """Compute daily close-to-close simple returns from Total Return levels.

    Parameters
    ----------
    levels : pd.DataFrame
        Daily Total Return levels, columns = tickers.

    Returns
    -------
    pd.DataFrame
        Daily simple returns (NaN on first date).
    """
    return levels.pct_change(fill_method=None)


def construct_rotator_index(
    levels: pd.DataFrame,
    active_timeline: pd.DataFrame,
    base_date: pd.Timestamp = BASE_DATE,
    base_value: float = BASE_VALUE,
) -> pd.DataFrame:
    """Construct the synthetic rotator Total Return index by chain-linking.

    For each trading day d with previous trading day d^-:
        I_d = I_{d^-} * L(active_d, d) / L(active_d, d^-)

    The active component over interval (d^-, d] is determined by active_timeline.
    Base level is set to base_value on base_date.

    Parameters
    ----------
    levels : pd.DataFrame
        Daily Total Return levels for all component tickers.
    active_timeline : pd.DataFrame
        Daily active-component map (from build_daily_active_component).
        Must have 'active_component' column indexed by date.
    base_date : pd.Timestamp
        Date at which the index is set to base_value.
    base_value : float
        Base index level (default 100.0).

    Returns
    -------
    pd.DataFrame
        Columns: date, active_component, synthetic_return, synthetic_level.
    """
    # Align active timeline to levels index
    common_dates = active_timeline.index.intersection(levels.index)
    active = active_timeline.loc[common_dates, "active_component"]

    # Compute daily returns for each component
    daily_returns = compute_daily_returns(levels)

    rows = []
    prev_level = None
    prev_date = None

    for date in common_dates:
        component = active.loc[date]

        if component is None or pd.isna(component):
            logger.warning("No active component on %s; skipping", date)
            rows.append(
                {
                    "date": date,
                    "active_component": None,
                    "synthetic_return": np.nan,
                    "synthetic_level": np.nan,
                }
            )
            continue

        if prev_date is None:
            # First date: set base level
            if date == base_date:
                level = base_value
                ret = np.nan
            else:
                # If base_date is not in common_dates, start from first available
                level = base_value
                ret = np.nan
        else:
            # Chain-link: use the active component's return over (prev_date, date]
            if component in daily_returns.columns and date in daily_returns.index:
                comp_ret = daily_returns.loc[date, component]
            else:
                comp_ret = np.nan
                logger.warning(
                    "Missing return for %s on %s", component, date
                )

            if pd.isna(comp_ret):
                # Fallback: compute directly from levels
                if (
                    component in levels.columns
                    and date in levels.index
                    and prev_date in levels.index
                ):
                    l_curr = levels.loc[date, component]
                    l_prev = levels.loc[prev_date, component]
                    if not pd.isna(l_curr) and not pd.isna(l_prev) and l_prev != 0:
                        comp_ret = float(l_curr / l_prev - 1.0)
                    else:
                        comp_ret = np.nan
                else:
                    comp_ret = np.nan

            ret = comp_ret
            if prev_level is not None and not pd.isna(ret):
                level = prev_level * (1.0 + ret)
            else:
                level = np.nan

        rows.append(
            {
                "date": date,
                "active_component": component,
                "synthetic_return": ret,
                "synthetic_level": level,
            }
        )

        if not pd.isna(level):
            prev_level = level
        prev_date = date

    result = pd.DataFrame(rows).set_index("date")
    return result


def set_base_level(
    index_series: pd.Series,
    base_date: pd.Timestamp,
    base_value: float = BASE_VALUE,
) -> pd.Series:
    """Rescale an index series so that its value on base_date equals base_value.

    Parameters
    ----------
    index_series : pd.Series
        Raw index levels.
    base_date : pd.Timestamp
        Date to anchor.
    base_value : float
        Target value on base_date.

    Returns
    -------
    pd.Series
        Rescaled index levels.
    """
    if base_date not in index_series.index:
        raise ValueError(f"Base date {base_date} not found in index series.")
    base_level = index_series.loc[base_date]
    if pd.isna(base_level) or base_level == 0:
        raise ValueError(f"Base level on {base_date} is invalid: {base_level}")
    return index_series * (base_value / base_level)


def compute_validation_metrics(
    reconstructed: pd.Series,
    official: pd.Series,
    label: str = "SPXMRTUT",
) -> pd.DataFrame:
    """Compute validation metrics comparing reconstructed vs official series.

    Parameters
    ----------
    reconstructed : pd.Series
        Reconstructed daily index levels.
    official : pd.Series
        Official daily index levels (SPXMRTUT).
    label : str
        Label for the official series.

    Returns
    -------
    pd.DataFrame
        Daily comparison table with level difference and return difference.
    """
    # Align on common dates
    common = reconstructed.index.intersection(official.index)
    rec = reconstructed.loc[common]
    off = official.loc[common]

    rec_ret = rec.pct_change()
    off_ret = off.pct_change()

    df = pd.DataFrame(
        {
            "reconstructed_level": rec,
            f"{label}_level": off,
            "level_diff": rec - off,
            "level_diff_pct": (rec - off) / off * 100,
            "reconstructed_return": rec_ret,
            f"{label}_return": off_ret,
            "return_diff": rec_ret - off_ret,
            "return_diff_bps": (rec_ret - off_ret) * 10000,
        }
    )
    return df


def summarize_validation(validation_df: pd.DataFrame) -> dict:
    """Summarize validation metrics.

    Parameters
    ----------
    validation_df : pd.DataFrame
        Output of compute_validation_metrics().

    Returns
    -------
    dict
        Summary statistics.
    """
    ret_diff = validation_df["return_diff"].dropna()
    level_diff = validation_df["level_diff"].dropna()

    return {
        "n_days": len(validation_df),
        "n_common": len(ret_diff),
        "mean_return_diff_bps": float(ret_diff.mean() * 10000),
        "std_return_diff_bps": float(ret_diff.std() * 10000),
        "max_abs_return_diff_bps": float(ret_diff.abs().max() * 10000),
        "pct_exact_return_match": float((ret_diff.abs() < 1e-10).mean() * 100),
        "pct_near_match_1bps": float((ret_diff.abs() < 1e-4).mean() * 100),
        "mean_level_diff": float(level_diff.mean()),
        "max_abs_level_diff": float(level_diff.abs().max()),
        "final_reconstructed_level": float(validation_df["reconstructed_level"].iloc[-1]),
        "final_official_level": float(validation_df.filter(like="_level").iloc[:, 1].iloc[-1]),
    }
