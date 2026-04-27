# S&P 500 Market Rotator Index — Experiment Results

## Overview

This document summarizes the results of two experiments reconstructing and validating
the S&P 500 Market Rotator Index Total Return series (SPXMRTUT) from the January 2026
published methodology.

---

## Experiment 1: Deterministic Reconstruction and Validation

### Data Range
- Start: 2015-09-24
- End: 2026-04-27

### Schedule Summary
- Total monthly cycles: 401
- Regime A cycles (through 2026-01-30): 398
- Regime B cycles (after 2026-01-30): 3

### Winner Ledger Summary
- Total cycles: 401
- Cycles with valid winner: 78
- Ties detected: 0

#### Winner Distribution
- SPXT: 78 months

### Validation Metrics (Reconstructed vs SPXMRTUT)
- Official series not available for validation.

### QC Report
- calendar_monotonicity: ✅ PASS
- no_lookahead: ✅ PASS
- missing_data: ❌ FAIL
- tie_detection: ✅ PASS
- non_switch_identity: ✅ PASS
- switch_day_attribution: ✅ PASS
- one_winner_per_cycle: ❌ FAIL

### Regime Transition Diagnostics (around 2026-01-30)

| Cycle | Year-Month | Regime | Reference Date | Rebalance Date | Activation Date | Winner |
|-------|-----------|--------|---------------|----------------|-----------------|--------|
| 395 | 2025-11 | A | 2025-11-28 00:00:00 | 2025-11-28 00:00:00 | 2025-12-01 00:00:00 | SPXT |
| 396 | 2025-12 | A | 2025-12-31 00:00:00 | 2025-12-31 00:00:00 | 2026-01-02 00:00:00 | SPXT |
| 397 | 2026-01 | A | 2026-01-30 00:00:00 | 2026-01-30 00:00:00 | 2026-02-02 00:00:00 | SPXT |
| 398 | 2026-02 | B | 2026-01-30 00:00:00 | 2026-02-02 00:00:00 | 2026-02-03 00:00:00 | SPXT |
| 399 | 2026-03 | B | 2026-02-27 00:00:00 | 2026-03-02 00:00:00 | 2026-03-03 00:00:00 | SPXT |
| 400 | 2026-04 | B | 2026-03-31 00:00:00 | 2026-04-01 00:00:00 | 2026-04-02 00:00:00 | SPXT |

---

## Experiment 2: Regime Change and Signal Chronology Validation

### Calendar Validation
- Trading days: 8897
- Calendar errors: 0
- Status: ✅ PASS

### Schedule Validation
- Total cycles: 401
- Regime A cycles: 398
- Regime B cycles: 3
- Status: ✅ PASS

### No Look-Ahead Bias Validation
- Status: ✅ PASS
- Errors: 0

### After-Close Implementation Rule Validation
- Cycles checked: 78
- Activation date correct: 78
- Status: ✅ PASS

### Tie Detection
- Ties detected: 0
- Status: ✅ PASS (no ties)

### Winner Distribution (Exp 2)
- SPXT: 78 months

### Regime Transition Diagnostics (Exp 2)

| Cycle | Year-Month | Regime | Reference Date | Rebalance Date | Winner |
|-------|-----------|--------|---------------|----------------|--------|
| 395 | 2025-11 | A | 2025-11-28 00:00:00 | 2025-11-28 00:00:00 | SPXT |
| 396 | 2025-12 | A | 2025-12-31 00:00:00 | 2025-12-31 00:00:00 | SPXT |
| 397 | 2026-01 | A | 2026-01-30 00:00:00 | 2026-01-30 00:00:00 | SPXT |
| 398 | 2026-02 | B | 2026-01-30 00:00:00 | 2026-02-02 00:00:00 | SPXT |
| 399 | 2026-03 | B | 2026-02-27 00:00:00 | 2026-03-02 00:00:00 | SPXT |
| 400 | 2026-04 | B | 2026-03-31 00:00:00 | 2026-04-01 00:00:00 | SPXT |

---

## Output Files

### Experiment 1
- `exp1_reconstructed_daily.csv` — Daily reconstructed index levels and returns
- `exp1_winner_ledger.csv` — Monthly winner ledger with all scores
- `exp1_active_component_timeline.csv` — Daily active component map
- `exp1_validation_table.csv` — Daily comparison vs SPXMRTUT
- `exp1_regime_transition_diagnostics.csv` — Regime change diagnostics
- `exp1_launch_boundary_diagnostics.csv` — Launch date diagnostics
- `exp1_exception_log.json` — QC exception log
- `exp1_index_levels.png` — Index level chart
- `exp1_return_differences.png` — Return difference chart
- `exp1_winner_distribution.png` — Winner distribution bar chart
- `exp1_active_component_timeline.png` — Active component timeline
- `exp1_scores_over_time.png` — Monthly scores chart
- `exp1_regime_transition.png` — Regime transition table

### Experiment 2
- `exp2_winner_ledger.csv` — Monthly winner ledger
- `exp2_active_component_timeline.csv` — Daily active component map
- `exp2_regime_transition_diagnostics.csv` — Regime diagnostics
- `exp2_launch_boundary_diagnostics.csv` — Launch diagnostics
- `exp2_after_close_checks.csv` — After-close rule verification
- `exp2_inferred_vs_constructed.csv` — Inferred vs constructed comparison
- `exp2_winner_distribution.png` — Winner distribution
- `exp2_active_component_timeline.png` — Active component timeline
- `exp2_scores_over_time.png` — Monthly scores
- `exp2_regime_transition.png` — Regime transition table
