#!/bin/bash
# run_on_vm.sh -- the steps that need the full simulation outputs (Outputs/ on the VM).
#
# Run from the HedgeProject root on the VM after pulling this commit:
#     bash run_on_vm.sh            # everything
#     bash run_on_vm.sh --no-push  # do not commit/push the overleaf folder
#
# Prerequisite: the engine-v2 simulations are finished:
#     python3 -m simulation.run_simulation_chunk --list_conditions   -> every condition DONE
# Order matters: every table must exist before manuscript/generate_results_macros.py reads it.
#  0. engine checks (tests/test_engine.py), completeness check, 5-minute grid summary (analysis/analyze_segments.py)
#  1. analysis/process_results.py   re-aggregates every condition (adds HBML-FS, writes rmse.csv / ceg.csv)
#  2. analysis/compare_fixed_share.py   Fixed-Share vs current algorithm on ALL 24 conditions
#  3. manuscript/generate_figures.py --rmse_only (median, then mean)  -> rmse_pivot_*, rmse_participant.csv
#  4. analysis/calculate_statistics.py   (now reads raw participant RMSE, not rounded tables)
#  5. analysis/calculate_baselines.py    (persistence, running mean, uniform; no hard-coded values)
#  6. manuscript/generate_figures.py       (Clarke tables, subgroup tables, figures)
#  7. analysis/summarize_engine_timings.py (timings table from the simulation metadata)
#     secondary analyses: evaluate stages, if their simulations exist
#  8. manuscript/generate_results_macros.py + manuscript/check_macros.py
set -euo pipefail
# Deterministic CPU execution, exactly as for the locked runs (same settings as the Makefile and slurm/run_on_vm.slurm).
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" FAST_ENGINE_DEVICE=cpu
PUSH=true
for a in "$@"; do [ "$a" = "--no-push" ] && PUSH=false; done

if   [ -x ./hedge-env/bin/python3 ]; then PY=./hedge-env/bin/python3
elif [ -n "${VIRTUAL_ENV:-}" ];      then PY="$VIRTUAL_ENV/bin/python"
else PY=$(command -v python3); fi
echo "Python: $PY"
mkdir -p output_logs

echo "== 0 engine checks =="
"${PY}" tests/test_engine.py
if "${PY}" -m simulation.run_simulation_chunk --list_conditions | grep -q "PENDING\|IN PROGRESS"; then
    "${PY}" -m simulation.run_simulation_chunk --list_conditions | tail -30
    echo "Some conditions are not finished with the current engine; finish the simulations." >&2
    exit 1
fi

echo "== 0b 5-minute grid: gaps, segments, forecast coverage =="
"${PY}" -m analysis.analyze_segments | tee output_logs/segments.log

echo "== 1 post-processing all conditions =="
"${PY}" -m simulation.run_postprocess_chunk --all 2>&1 | tee output_logs/postprocess.log

echo "== 2 RMSE tables =="
"${PY}" -m manuscript.generate_figures --rmse_only --median
"${PY}" -m manuscript.generate_figures --rmse_only

echo "== 3 Aggregator and Fixed-Share comparison =="
"${PY}" -m analysis.compare_fixed_share --overwrite --drop-mismatched 2>&1 | tee output_logs/fs_comparison.log

echo "== 4 paired statistics =="
"${PY}" -m analysis.calculate_statistics

echo "== 5 baselines =="
"${PY}" -m analysis.calculate_baselines

echo "== 6 Clarke tables, subgroup tables, figures =="
"${PY}" -m manuscript.generate_figures
[ -f plot_subgroups.py ] && "${PY}" plot_subgroups.py || true
[ -f scripts/copy_overleaf_images.sh ] && bash scripts/copy_overleaf_images.sh || true

echo "== 6b Clinical hypoglycemia events, weight diagnostics, and regime tables =="
"${PY}" -m analysis.evaluate_clinical_and_weights
"${PY}" -m analysis.analyze_pool_mechanism --datasets weinstock,cgmacros --n_boot 5000 || true   # leave-one-expert-out, fixed convex weights (review point 7); same command as the Makefile and the locked results
"${PY}" -m analysis.analyze_transported_weights || true   # fixed weights transported across cohorts and frozen per participant (round 5)
"${PY}" -m analysis.analyze_gamma_sensitivity || true
if [ -f analysis/compute_regimes.py ] && [ -f analysis/analyze_regimes.py ] && [ -f manuscript/plot_regime_analysis.py ]; then
    "${PY}" -m analysis.compute_regimes --cgmacros_dir ./cgmacros --weinstock_dir ./weinstock --out_dir ./Outputs/regimes
    for ds in weinstock cgmacros; do
        for h in 0.5 2 5; do
            "${PY}" -m analysis.analyze_regimes --dataset "$ds" --data_dir "./$ds" --regimes_dir "./Outputs/regimes/$ds" \
                --forecast_root "./Outputs/$ds" --horizon "$h" --context full --out_dir ./Outputs/regime_analysis
            "${PY}" -m manuscript.plot_regime_analysis --results_dir ./Outputs/regime_analysis --tag "${ds}_h${h}_cfull" \
                --out_dir ./overleaf/images/regimes
            # Keep hhalf alias updated for LaTeX figures
            if [ "$h" = "0.5" ] && [ -f "./overleaf/images/regimes/fig3_stacked_freq_${ds}_h0.5_cfull.pdf" ]; then
                cp "./overleaf/images/regimes/fig3_stacked_freq_${ds}_h0.5_cfull.pdf" \
                   "./overleaf/images/regimes/fig3_stacked_freq_${ds}_hhalf_cfull.pdf"
            fi
        done
    done
fi

echo "== 7 timings, secondary analyses, and runtime environment =="
"${PY}" -m analysis.summarize_engine_timings
"${PY}" -m analysis.record_runtime_env    # package versions + CPU/GPU/RAM -> runtime_env.csv -> \EnvHardware
[ -d Outputs/secondary/population ] && "${PY}" -m analysis.secondary population_models --stage evaluate || echo "(no population-model outputs yet)"
[ -d Outputs/secondary/cadence ] && "${PY}" -m analysis.secondary retrain_cadence --stage evaluate || echo "(no refit-cadence outputs yet)"
[ -d Outputs/secondary/seeds ] && "${PY}" -m analysis.secondary seed_stability --stage evaluate || echo "(no seed-stability outputs yet)"

"${PY}" -m manuscript.plot_main_figures   # main-text figures replacing the dense results tables

echo "== 8 macros =="
"${PY}" -m manuscript.generate_results_macros
"${PY}" -m manuscript.check_macros || echo ">>> manuscript/check_macros.py reported problems (see above). Fix them before submitting."

if $PUSH && [ -d overleaf/.git ]; then
    git -C overleaf add tables/ sections/generated_macros.tex images/ 2>/dev/null || true
    git -C overleaf commit -m "Regenerate tables and macros [$(date '+%Y-%m-%d %H:%M')]" || true
    git -C overleaf push origin main || echo "Push failed; push overleaf/ manually."
fi
echo "Done. Fixed-Share report: fs_comparison/REPORT.md"
