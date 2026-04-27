"""
Visualization module for S&P 500 Market Rotator Index reconstruction results.

Produces all required plots using matplotlib and seaborn.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)

# Use seaborn style for cleaner plots
sns.set_theme(style="whitegrid", palette="colorblind")
FIGURE_DPI = 150


def plot_index_levels(
    reconstructed: pd.Series,
    official: Optional[pd.Series] = None,
    components: Optional[pd.DataFrame] = None,
    title: str = "S&P 500 Market Rotator Index Total Return",
    output_path: Optional[str] = None,
) -> plt.Figure:
    """Plot reconstructed vs official index levels, optionally with components.

    Parameters
    ----------
    reconstructed : pd.Series
        Reconstructed daily index levels.
    official : pd.Series, optional
        Official SPXMRTUT levels.
    components : pd.DataFrame, optional
        Component index levels (SPXT, SP5LVIT, SPXEWTR).
    title : str
    output_path : str, optional

    Returns
    -------
    plt.Figure
    """
    fig, ax = plt.subplots(figsize=(14, 7))

    ax.plot(reconstructed.index, reconstructed.values, label="Reconstructed", linewidth=2, color="steelblue")

    if official is not None:
        common = reconstructed.index.intersection(official.index)
        ax.plot(official.loc[common].index, official.loc[common].values,
                label="Official (SPXMRTUT)", linewidth=1.5, linestyle="--", color="darkorange", alpha=0.8)

    if components is not None:
        colors = ["green", "purple", "brown"]
        for i, col in enumerate(components.columns):
            # Normalize to same base as reconstructed
            if len(reconstructed) > 0 and reconstructed.index[0] in components.index:
                base_val = reconstructed.iloc[0]
                comp_base = components.loc[reconstructed.index[0], col] if reconstructed.index[0] in components.index else None
                if comp_base and comp_base != 0:
                    normalized = components[col] * (base_val / comp_base)
                    ax.plot(normalized.index, normalized.values, label=col,
                            linewidth=1, linestyle=":", color=colors[i % len(colors)], alpha=0.6)

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Index Level")
    ax.legend(loc="upper left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    plt.xticks(rotation=45)
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
        logger.info("Saved plot to %s", output_path)

    return fig


def plot_return_differences(
    validation_df: pd.DataFrame,
    title: str = "Daily Return Differences: Reconstructed vs Official (bps)",
    output_path: Optional[str] = None,
) -> plt.Figure:
    """Plot daily return differences in basis points.

    Parameters
    ----------
    validation_df : pd.DataFrame
        Output of compute_validation_metrics().
    title : str
    output_path : str, optional

    Returns
    -------
    plt.Figure
    """
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    # Top: return differences
    diff_bps = validation_df["return_diff_bps"].dropna()
    axes[0].plot(diff_bps.index, diff_bps.values, color="steelblue", linewidth=0.8, alpha=0.8)
    axes[0].axhline(0, color="red", linewidth=1, linestyle="--")
    axes[0].set_title(title, fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Return Difference (bps)")
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[0].xaxis.set_major_locator(mdates.YearLocator(5))

    # Bottom: level differences
    level_diff = validation_df["level_diff"].dropna()
    axes[1].plot(level_diff.index, level_diff.values, color="darkorange", linewidth=0.8, alpha=0.8)
    axes[1].axhline(0, color="red", linewidth=1, linestyle="--")
    axes[1].set_title("Daily Level Differences: Reconstructed - Official", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("Level Difference")
    axes[1].set_xlabel("Date")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[1].xaxis.set_major_locator(mdates.YearLocator(5))

    plt.xticks(rotation=45)
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
        logger.info("Saved plot to %s", output_path)

    return fig


def plot_winner_distribution(
    ledger: pd.DataFrame,
    title: str = "Monthly Winner Distribution",
    output_path: Optional[str] = None,
) -> plt.Figure:
    """Bar chart of how often each component was selected as winner.

    Parameters
    ----------
    ledger : pd.DataFrame
        Monthly winner ledger.
    title : str
    output_path : str, optional

    Returns
    -------
    plt.Figure
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    if "winner" not in ledger.columns or ledger["winner"].isna().all():
        ax.text(0.5, 0.5, "No winner data available", ha="center", va="center")
        return fig

    counts = ledger["winner"].value_counts()
    colors = sns.color_palette("colorblind", len(counts))
    bars = ax.bar(counts.index, counts.values, color=colors)

    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                str(val), ha="center", va="bottom", fontsize=11)

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Component")
    ax.set_ylabel("Number of Months Selected")
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
        logger.info("Saved plot to %s", output_path)

    return fig


def plot_active_component_timeline(
    active_timeline: pd.DataFrame,
    title: str = "Daily Active Component Timeline",
    output_path: Optional[str] = None,
) -> plt.Figure:
    """Visualize which component is active over time.

    Parameters
    ----------
    active_timeline : pd.DataFrame
        Daily active-component map.
    title : str
    output_path : str, optional

    Returns
    -------
    plt.Figure
    """
    fig, ax = plt.subplots(figsize=(14, 4))

    tickers = ["SPXT", "SP5LVIT", "SPXEWTR"]
    colors = {"SPXT": "steelblue", "SP5LVIT": "darkorange", "SPXEWTR": "green"}
    y_pos = {"SPXT": 2, "SP5LVIT": 1, "SPXEWTR": 0}

    if "active_component" not in active_timeline.columns:
        ax.text(0.5, 0.5, "No active component data", ha="center", va="center")
        return fig

    for ticker in tickers:
        mask = active_timeline["active_component"] == ticker
        dates = active_timeline.index[mask]
        if len(dates) > 0:
            ax.scatter(dates, [y_pos[ticker]] * len(dates),
                       c=colors[ticker], s=2, label=ticker, alpha=0.7)

    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["SPXEWTR", "SP5LVIT", "SPXT"])
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Date")
    ax.legend(loc="upper right", markerscale=5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    plt.xticks(rotation=45)
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
        logger.info("Saved plot to %s", output_path)

    return fig


def plot_scores_over_time(
    ledger: pd.DataFrame,
    tickers: Optional[List[str]] = None,
    title: str = "Monthly Ranking Scores Over Time",
    output_path: Optional[str] = None,
) -> plt.Figure:
    """Plot the monthly ranking scores for all components over time.

    Parameters
    ----------
    ledger : pd.DataFrame
    tickers : list of str, optional
    title : str
    output_path : str, optional

    Returns
    -------
    plt.Figure
    """
    if tickers is None:
        tickers = ["SPXT", "SP5LVIT", "SPXEWTR"]

    fig, ax = plt.subplots(figsize=(14, 6))

    colors = {"SPXT": "steelblue", "SP5LVIT": "darkorange", "SPXEWTR": "green"}

    for ticker in tickers:
        score_col = f"{ticker}_score"
        if score_col in ledger.columns:
            valid = ledger.dropna(subset=["reference_date", score_col])
            ax.plot(valid["reference_date"], valid[score_col],
                    label=ticker, color=colors.get(ticker), linewidth=1.5, alpha=0.8)

    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Reference Date")
    ax.set_ylabel("Average Score (5-horizon average return)")
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    plt.xticks(rotation=45)
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
        logger.info("Saved plot to %s", output_path)

    return fig


def plot_regime_transition_diagnostics(
    transition_df: pd.DataFrame,
    title: str = "Regime Transition Diagnostics (around 2026-01-30)",
    output_path: Optional[str] = None,
) -> plt.Figure:
    """Table-style plot of regime transition diagnostics.

    Parameters
    ----------
    transition_df : pd.DataFrame
    title : str
    output_path : str, optional

    Returns
    -------
    plt.Figure
    """
    fig, ax = plt.subplots(figsize=(16, max(4, len(transition_df) * 0.8 + 2)))
    ax.axis("off")

    cols_to_show = [c for c in [
        "cycle_id", "year_month", "regime", "reference_date", "rebalance_date",
        "activation_date", "winner", "active_on_rebalance_date", "active_on_activation_date"
    ] if c in transition_df.columns]

    if not cols_to_show:
        ax.text(0.5, 0.5, "No transition data available", ha="center", va="center")
        return fig

    display_df = transition_df[cols_to_show].copy()
    for col in ["reference_date", "rebalance_date", "activation_date"]:
        if col in display_df.columns:
            display_df[col] = display_df[col].apply(
                lambda x: x.strftime("%Y-%m-%d") if pd.notna(x) else "N/A"
            )

    table = ax.table(
        cellText=display_df.values,
        colLabels=display_df.columns,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.5)

    ax.set_title(title, fontsize=12, fontweight="bold", pad=20)
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
        logger.info("Saved plot to %s", output_path)

    return fig
