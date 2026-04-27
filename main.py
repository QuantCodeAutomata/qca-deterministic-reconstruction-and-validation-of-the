"""
Main runner for S&P 500 Market Rotator Index experiments.

Runs both experiments and saves all results to the results/ directory.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("results/experiment_run.log", mode="w"),
    ],
)
logger = logging.getLogger(__name__)


def write_results_md(exp1_results: dict, exp2_results: dict, results_dir: Path) -> None:
    """Write consolidated results to RESULTS.md.

    Parameters
    ----------
    exp1_results : dict
    exp2_results : dict
    results_dir : Path
    """
    lines = [
        "# S&P 500 Market Rotator Index — Experiment Results",
        "",
        "## Overview",
        "",
        "This document summarizes the results of two experiments reconstructing and validating",
        "the S&P 500 Market Rotator Index Total Return series (SPXMRTUT) from the January 2026",
        "published methodology.",
        "",
        "---",
        "",
        "## Experiment 1: Deterministic Reconstruction and Validation",
        "",
        "### Data Range",
    ]

    dr = exp1_results.get("data_range", {})
    lines += [
        f"- Start: {dr.get('start', 'N/A')}",
        f"- End: {dr.get('end', 'N/A')}",
        "",
        "### Schedule Summary",
    ]

    ss = exp1_results.get("schedule_summary", {})
    lines += [
        f"- Total monthly cycles: {ss.get('n_cycles', 'N/A')}",
        f"- Regime A cycles (through 2026-01-30): {ss.get('regime_a_cycles', 'N/A')}",
        f"- Regime B cycles (after 2026-01-30): {ss.get('regime_b_cycles', 'N/A')}",
        "",
        "### Winner Ledger Summary",
    ]

    wl = exp1_results.get("winner_ledger_summary", {})
    lines += [
        f"- Total cycles: {wl.get('n_cycles', 'N/A')}",
        f"- Cycles with valid winner: {wl.get('n_valid_winners', 'N/A')}",
        f"- Ties detected: {wl.get('n_ties', 'N/A')}",
        "",
        "#### Winner Distribution",
    ]

    wd = wl.get("winner_distribution", {})
    for ticker, count in sorted(wd.items(), key=lambda x: -x[1]):
        lines.append(f"- {ticker}: {count} months")

    lines += [
        "",
        "### Validation Metrics (Reconstructed vs SPXMRTUT)",
    ]

    vm = exp1_results.get("validation_metrics", {})
    if vm:
        lines += [
            f"- Number of common days: {vm.get('n_common', 'N/A')}",
            f"- Mean return difference: {vm.get('mean_return_diff_bps', 'N/A'):.4f} bps",
            f"- Std return difference: {vm.get('std_return_diff_bps', 'N/A'):.4f} bps",
            f"- Max absolute return difference: {vm.get('max_abs_return_diff_bps', 'N/A'):.4f} bps",
            f"- % exact return matches (< 1e-10): {vm.get('pct_exact_return_match', 'N/A'):.2f}%",
            f"- % near matches (< 1 bps): {vm.get('pct_near_match_1bps', 'N/A'):.2f}%",
            f"- Mean level difference: {vm.get('mean_level_diff', 'N/A'):.6f}",
            f"- Max absolute level difference: {vm.get('max_abs_level_diff', 'N/A'):.6f}",
            f"- Final reconstructed level: {vm.get('final_reconstructed_level', 'N/A'):.4f}",
            f"- Final official level: {vm.get('final_official_level', 'N/A'):.4f}",
        ]
    else:
        lines.append("- Official series not available for validation.")

    lines += [
        "",
        "### QC Report",
    ]

    qc = exp1_results.get("qc_report", {})
    for check_name, check_result in qc.items():
        status = "✅ PASS" if check_result.get("pass", False) else "❌ FAIL"
        lines.append(f"- {check_name}: {status}")

    lines += [
        "",
        "### Regime Transition Diagnostics (around 2026-01-30)",
    ]

    rtd = exp1_results.get("regime_transition_diagnostics", [])
    if rtd:
        lines.append("")
        lines.append("| Cycle | Year-Month | Regime | Reference Date | Rebalance Date | Activation Date | Winner |")
        lines.append("|-------|-----------|--------|---------------|----------------|-----------------|--------|")
        for row in rtd:
            lines.append(
                f"| {row.get('cycle_id', '')} | {row.get('year_month', '')} | "
                f"{row.get('regime', '')} | {row.get('reference_date', '')} | "
                f"{row.get('rebalance_date', '')} | {row.get('activation_date', '')} | "
                f"{row.get('winner', '')} |"
            )
    else:
        lines.append("- No regime transition data available (regime change date may be in the future).")

    lines += [
        "",
        "---",
        "",
        "## Experiment 2: Regime Change and Signal Chronology Validation",
        "",
        "### Calendar Validation",
    ]

    cv = exp2_results.get("calendar_validation", {})
    lines += [
        f"- Trading days: {cv.get('n_trading_days', 'N/A')}",
        f"- Calendar errors: {len(cv.get('errors', []))}",
        f"- Status: {'✅ PASS' if cv.get('pass', False) else '❌ FAIL'}",
        "",
        "### Schedule Validation",
    ]

    sv = exp2_results.get("schedule_validation", {})
    lines += [
        f"- Total cycles: {sv.get('n_cycles', 'N/A')}",
        f"- Regime A cycles: {sv.get('n_regime_a', 'N/A')}",
        f"- Regime B cycles: {sv.get('n_regime_b', 'N/A')}",
        f"- Status: {'✅ PASS' if sv.get('pass', False) else '❌ FAIL'}",
    ]

    if sv.get("errors"):
        lines.append("- Errors:")
        for err in sv["errors"]:
            lines.append(f"  - {err}")

    lines += [
        "",
        "### No Look-Ahead Bias Validation",
    ]

    la = exp2_results.get("no_lookahead_validation", {})
    lines += [
        f"- Status: {'✅ PASS' if la.get('pass', False) else '❌ FAIL'}",
        f"- Errors: {len(la.get('errors', []))}",
        "",
        "### After-Close Implementation Rule Validation",
    ]

    ac = exp2_results.get("after_close_validation", {})
    lines += [
        f"- Cycles checked: {ac.get('n_cycles_checked', 'N/A')}",
        f"- Activation date correct: {ac.get('n_activation_correct', 'N/A')}",
        f"- Status: {'✅ PASS' if ac.get('pass', False) else '❌ FAIL'}",
        "",
        "### Tie Detection",
    ]

    td = exp2_results.get("tie_detection", {})
    lines += [
        f"- Ties detected: {td.get('n_ties', 'N/A')}",
        f"- Status: {'✅ PASS (no ties)' if td.get('pass', False) else '⚠️ TIES FOUND'}",
        "",
        "### Winner Distribution (Exp 2)",
    ]

    wd2 = exp2_results.get("winner_distribution", {})
    for ticker, count in sorted(wd2.items(), key=lambda x: -x[1]):
        lines.append(f"- {ticker}: {count} months")

    lines += [
        "",
        "### Regime Transition Diagnostics (Exp 2)",
    ]

    rtd2 = exp2_results.get("regime_transition_diagnostics", [])
    if rtd2:
        lines.append("")
        lines.append("| Cycle | Year-Month | Regime | Reference Date | Rebalance Date | Winner |")
        lines.append("|-------|-----------|--------|---------------|----------------|--------|")
        for row in rtd2:
            lines.append(
                f"| {row.get('cycle_id', '')} | {row.get('year_month', '')} | "
                f"{row.get('regime', '')} | {row.get('reference_date', '')} | "
                f"{row.get('rebalance_date', '')} | {row.get('winner', '')} |"
            )
    else:
        lines.append("- No regime transition data available.")

    lines += [
        "",
        "---",
        "",
        "## Output Files",
        "",
        "### Experiment 1",
        "- `exp1_reconstructed_daily.csv` — Daily reconstructed index levels and returns",
        "- `exp1_winner_ledger.csv` — Monthly winner ledger with all scores",
        "- `exp1_active_component_timeline.csv` — Daily active component map",
        "- `exp1_validation_table.csv` — Daily comparison vs SPXMRTUT",
        "- `exp1_regime_transition_diagnostics.csv` — Regime change diagnostics",
        "- `exp1_launch_boundary_diagnostics.csv` — Launch date diagnostics",
        "- `exp1_exception_log.json` — QC exception log",
        "- `exp1_index_levels.png` — Index level chart",
        "- `exp1_return_differences.png` — Return difference chart",
        "- `exp1_winner_distribution.png` — Winner distribution bar chart",
        "- `exp1_active_component_timeline.png` — Active component timeline",
        "- `exp1_scores_over_time.png` — Monthly scores chart",
        "- `exp1_regime_transition.png` — Regime transition table",
        "",
        "### Experiment 2",
        "- `exp2_winner_ledger.csv` — Monthly winner ledger",
        "- `exp2_active_component_timeline.csv` — Daily active component map",
        "- `exp2_regime_transition_diagnostics.csv` — Regime diagnostics",
        "- `exp2_launch_boundary_diagnostics.csv` — Launch diagnostics",
        "- `exp2_after_close_checks.csv` — After-close rule verification",
        "- `exp2_inferred_vs_constructed.csv` — Inferred vs constructed comparison",
        "- `exp2_winner_distribution.png` — Winner distribution",
        "- `exp2_active_component_timeline.png` — Active component timeline",
        "- `exp2_scores_over_time.png` — Monthly scores",
        "- `exp2_regime_transition.png` — Regime transition table",
        "",
    ]

    md_content = "\n".join(lines)
    with open(results_dir / "RESULTS.md", "w") as f:
        f.write(md_content)
    logger.info("Results written to %s", results_dir / "RESULTS.md")


def main() -> None:
    """Run both experiments and save all results."""
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    api_key = os.getenv("MASSIVE_TOKEN") or os.getenv("MASSIVE_API_KEY")

    logger.info("Starting S&P 500 Market Rotator Index experiments...")
    logger.info("API key available: %s", bool(api_key))

    # Run Experiment 1
    logger.info("\n" + "=" * 70)
    logger.info("RUNNING EXPERIMENT 1")
    logger.info("=" * 70)

    from src.exp1_reconstruction import run_experiment_1

    exp1_results = run_experiment_1(
        data_dir="data",
        results_dir="results",
        api_key=api_key,
        force_refresh=False,
    )

    # Save exp1 results JSON
    with open(results_dir / "exp1_results.json", "w") as f:
        json.dump(exp1_results, f, indent=2, default=str)

    # Run Experiment 2
    logger.info("\n" + "=" * 70)
    logger.info("RUNNING EXPERIMENT 2")
    logger.info("=" * 70)

    from src.exp2_regime_validation import run_experiment_2

    exp2_results = run_experiment_2(
        data_dir="data",
        results_dir="results",
        api_key=api_key,
    )

    # Save exp2 results JSON
    with open(results_dir / "exp2_results.json", "w") as f:
        json.dump(exp2_results, f, indent=2, default=str)

    # Write consolidated RESULTS.md
    write_results_md(exp1_results, exp2_results, results_dir)

    logger.info("\n" + "=" * 70)
    logger.info("ALL EXPERIMENTS COMPLETE")
    logger.info("Results saved to: %s", results_dir.absolute())
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
