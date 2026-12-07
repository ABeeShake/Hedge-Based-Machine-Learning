#!/bin/bash
# reproduce.sh — Reproduce HBML Engine v2.3 evaluation, post-review tables, and LaTeX macros.
#
# Usage:
#   bash reproduce.sh --tables-only          # Rebuild post-review tables/macros from locked CSVs + run tests & macro lint
#   bash reproduce.sh --skip-sim             # Re-run analysis scripts on existing Outputs/ + rebuild tables & macros
#   bash reproduce.sh                        # Full Engine v2.3 simulations (dev + external) + analysis + tables & macros
#
# Note: Adjust SLURM scripts under slurm/ for parallel HPC execution across all cohorts.

set -euo pipefail

MODE="full"
for arg in "$@"; do
    case "$arg" in
        --tables-only) MODE="tables" ;;
        --skip-sim)    MODE="analysis" ;;
        --skip-process) MODE="tables" ;;
    esac
done

PY="./hedge-env/bin/python3"
[ -x "$PY" ] || PY="python3"

echo "=== Running synthetic unit tests ==="
"$PY" tests/test_post_review_synthetic.py

if [ "$MODE" = "full" ]; then
    echo "=== Stage 1: Engine v2.3 simulations (run_simulation_chunk.py) ==="
    for ds in weinstock cgmacros hall dubosson azt1d ohiot1dm brist1d brist1d_15min; do
        if [ -d "$ds" ]; then
            echo "--- Simulating $ds ---"
            "$PY" run_simulation_chunk.py --dataset "$ds"
        else
            echo "[Skipping $ds: directory ./$ds not found]"
        fi
    done
fi

if [ "$MODE" = "full" ] || [ "$MODE" = "analysis" ]; then
    echo "=== Stage 2: Statistics, baselines, clinical evaluation, and post-review analyses ==="
    "$PY" calculate_statistics.py
    "$PY" calculate_baselines.py
    "$PY" evaluate_clinical_and_weights.py
    "$PY" analyze_pool_mechanism.py --full-only
    "$PY" analyze_transported_weights.py
    for ext_ds in hall dubosson azt1d ohiot1dm brist1d; do
        if [ -d "./Outputs/$ext_ds" ]; then
            "$PY" evaluate_external_cohort.py --dataset "$ext_ds"
        fi
    done
    "$PY" pool_external_cohorts.py
    "$PY" plot_main_figures.py
    "$PY" generate_new_figures.py
    if [ -d ./Outputs/regime_analysis ]; then
        for ds in weinstock cgmacros; do
            "$PY" plot_regime_analysis.py --results_dir ./Outputs/regime_analysis --tag "${ds}_h0.5_cfull" --out_dir /tmp/regime_plots
            cp "/tmp/regime_plots/fig3_stacked_freq_${ds}_h0.5_cfull.pdf" "overleaf/images/regimes/fig3_stacked_freq_${ds}_hhalf_cfull.pdf"
        done
    fi
    "$PY" post_review_devmix.py
    "$PY" post_review_comparisons.py
    "$PY" post_review_coverage.py
    "$PY" post_review_detector.py --descriptive-fallback DevRef=70
    "$PY" post_review_windows_gaps.py
    "$PY" post_review_errors_cost.py
    if [ -f azt1d/AZT1D.zip ]; then
        "$PY" post_review_provenance.py --cohort azt1d --source azt1d/AZT1D.zip
    fi
    if [ -f ohiot1dm/OhioT1DM.zip ] && [ -n "${OHIOT1DM_ZIP_PASSWORD:-}" ]; then
        "$PY" post_review_provenance.py --cohort ohiot1dm --source ohiot1dm/OhioT1DM.zip
    fi
    if [ -f brist1d/BrisT1D.zip ]; then
        "$PY" post_review_provenance.py --cohort brist1d --source brist1d/BrisT1D.zip
    fi
fi

echo "=== Stage 3: Generating LaTeX tables, macros, and verifying manuscript ==="
if [ -d overleaf/sections ]; then
    "$PY" generate_results_macros.py
    "$PY" generate_post_review_outputs.py --no-figure
    "$PY" check_macros.py
else
    echo "[Note: overleaf/ is a separate manuscript repository; skipping LaTeX macro verification]"
fi

echo "Reproduction ($MODE) complete."
