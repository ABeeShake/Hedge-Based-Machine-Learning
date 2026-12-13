#!/bin/bash
#SBATCH --job-name=hbml_post_review
#SBATCH --partition=LocalQ
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=slurm_logs/post_review_%j.out
#SBATCH --error=slurm_logs/post_review_%j.err

# ==============================================================================
# Post-review analyses, plan Sections 1-7
# (analysis_plans/post_review_analysis_plan_2026-11-28.md; OSF preregistration submitted 29 Nov 2026).
#
# Run ONLY after the OSF registration is approved. Each analysis is run once (plan: no optional
# stopping). If the job fails for a technical reason, resubmit unchanged.
#
#   1. checks inputs: development participant table, locked per-cohort outputs, and cached
#      Engine v2.3 forecasts for every cohort x horizon x context used by DevMix
#   2. synthetic-data checks (tests/test_post_review_synthetic.py; no study data)
#   3. analysis/post_review_devmix.py        -> external_results/post_review/devmix_{weights,participant}.csv
#   4. analysis/post_review_comparisons.py   -> external_results/post_review/s1_ ... s6_ CSVs (Sections 1-6.1)
#   5. analysis/post_review_coverage.py      -> s6_coverage_simulation.csv, s6_coverage_headline.csv (6.2)
#   6. analysis/post_review_detector.py      -> s7_*.csv (Section 7: thresholds locked on Weinstock, then
#                                      applied unchanged to the external cohorts)
#
# Does not touch overleaf/ or any locked output. No git commit or push.
#
# Submit from the HedgeProject root:
#   sbatch slurm/run_post_review.slurm
# ==============================================================================

set -euo pipefail
mkdir -p slurm_logs
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
export FAST_ENGINE_DEVICE="cpu"

PY="./hedge-env/bin/python3"
[ -x "$PY" ] || PY="python3"
N_BOOT=10000
OUT=external_results/post_review

echo "=============================================================================="
echo "SLURM Job ID:       ${SLURM_JOB_ID:-}"
echo "Git commit:         $(git rev-parse HEAD 2>/dev/null || echo unknown)"
echo "Plan SHA-256:       $(sha256sum analysis_plans/post_review_analysis_plan_2026-11-28.md | cut -d' ' -f1)"
echo "Bootstrap resamples: $N_BOOT"
echo "Python interpreter: $PY"
echo "Start time:         $(date)"
echo "=============================================================================="

echo "=== [1/6] Checking inputs ==="
missing=0
[ -s overleaf/tables/rmse_participant.csv ] || { echo "MISSING overleaf/tables/rmse_participant.csv"; missing=1; }
for ds in hall dubosson azt1d ohiot1dm brist1d brist1d_15min; do
    [ -s "external_results/$ds/rmse_participant.csv" ] || { echo "MISSING external_results/$ds/rmse_participant.csv"; missing=1; }
done
[ -s external_results/pooled_t1d/pooled_statistical_tests.csv ] || { echo "MISSING pooled_statistical_tests.csv"; missing=1; }
for ds in weinstock cgmacros hall dubosson azt1d ohiot1dm brist1d brist1d_15min; do
    for h in half 2 5; do
        for c in 6 12 24 full; do
            d="Outputs/$ds/h-${h}hr/context-${c}hr/forecasts"
            n=$(ls -1 "$d" 2>/dev/null | grep -c "^[0-9][0-9][0-9]_forecasts.csv$" || true)
            if [ "$n" -eq 0 ]; then
                echo "MISSING forecasts: $d"
                missing=1
            fi
        done
    done
done
if [ "$missing" -eq 1 ]; then
    echo "ERROR: inputs missing (see above). Sync or recompute them before running this job." >&2
    exit 1
fi
echo "All inputs present."

echo "=== [2/6] Synthetic-data checks ($(date)) ==="
"$PY" tests/test_post_review_synthetic.py

echo "=== [3/6] analysis/post_review_devmix.py ($(date)) ==="
"$PY" -m analysis.post_review_devmix --out "$OUT"
for f in "$OUT/devmix_weights.csv" "$OUT/devmix_participant.csv"; do
    [ -s "$f" ] || { echo "ERROR: $f was not written." >&2; exit 1; }
done

echo "=== [4/6] analysis/post_review_comparisons.py ($(date)) ==="
"$PY" -m analysis.post_review_comparisons --n-boot "$N_BOOT" --out "$OUT"
for f in s1_replication_comparators s2_devmix_comparison s2_devmix_abstract_rule s3_devref_selection \
         s3_devref_comparison s4a_reselection_bootstrap s4b_simultaneous_experts s4b_simultaneous_summary \
         s5_pooled_sensitivity s6_participant_distributions; do
    [ -s "$OUT/$f.csv" ] || { echo "ERROR: $OUT/$f.csv was not written." >&2; exit 1; }
done

echo "=== [5/6] analysis/post_review_coverage.py ($(date)) ==="
"$PY" -m analysis.post_review_coverage --out "$OUT"
for f in s6_coverage_simulation s6_coverage_headline; do
    [ -s "$OUT/$f.csv" ] || { echo "ERROR: $OUT/$f.csv was not written." >&2; exit 1; }
done

echo "=== [6/6] analysis/post_review_detector.py ($(date)) ==="
"$PY" -m analysis.post_review_detector --out "$OUT" --descriptive-fallback DevRef=70
for f in s7_threshold_curve s7_locked_thresholds s7_participant s7_cohort_metrics s7_paired_differences s7_episode_flow; do
    [ -s "$OUT/$f.csv" ] || { echo "ERROR: $OUT/$f.csv was not written." >&2; exit 1; }
done

echo "=============================================================================="
echo "Post-review Sections 1-7 completed at $(date)"
echo "Copy back: $OUT/"
echo "=============================================================================="
