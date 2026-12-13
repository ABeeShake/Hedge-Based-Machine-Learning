#!/bin/bash
#SBATCH --job-name=hbml_post_review_8_11
#SBATCH --partition=LocalQ
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/post_review_8_11_%j.out
#SBATCH --error=slurm_logs/post_review_8_11_%j.err

# ==============================================================================
# Post-review plan Sections 8, 9, 10.3, 10.4 and 11 (exploratory; plan Section 12 records the
# implementation details). Sections 10.1-10.2 need the original source files and run separately.
#
#   1. checks inputs (full-history forecasts for all cohorts, devmix_weights.csv, BrisT1D.parquet)
#   2. synthetic-data checks
#   3. analysis/post_review/windows_gaps.py   -> s8_windows, s8_truncation, s9_gap_rmse, s9_reset_variant, s9_gap_counts
#   4. analysis/post_review/errors_cost.py    -> s10_bristol_unclipped, s10_range_errors, s10_availability,
#                                       s11_compute_cost, s11_hardware.txt
#
# Writes a copy of this job's stdout header to external_results/post_review/RUN_8_11.txt so the run
# can be identified without SLURM logs. No git commit or push.
#
# Submit from the HedgeProject root:
#   sbatch slurm/run_post_review_8_11.slurm
# ==============================================================================

set -euo pipefail
mkdir -p slurm_logs
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" FAST_ENGINE_DEVICE="cpu"
PY="./hedge-env/bin/python3"
[ -x "$PY" ] || PY="python3"
OUT=external_results/post_review
mkdir -p "$OUT"

{
echo "job: ${SLURM_JOB_ID:-none}  host: $(hostname)  submit_dir: $(pwd)"
echo "git commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)  dirty: $(git status --porcelain 2>/dev/null | grep -v '^??' | wc -l) tracked files modified"
echo "plan sha256: $(sha256sum analysis_plans/post_review_analysis_plan_2026-11-28.md | cut -d' ' -f1)"
echo "start: $(date -Is)"
} | tee "$OUT/RUN_8_11.txt"

echo "=== [1/4] Checking inputs ==="
missing=0
for ds in weinstock cgmacros hall dubosson azt1d ohiot1dm brist1d; do
    for h in half 2 5; do
        d="Outputs/$ds/h-${h}hr/context-fullhr/forecasts"
        n=$(ls -1 "$d" 2>/dev/null | grep -c "^[0-9][0-9][0-9]_forecasts.csv$" || true)
        [ "$n" -gt 0 ] || { echo "MISSING forecasts: $d"; missing=1; }
    done
done
for c in 6 12 24 full; do for h in half 2 5; do
    d="Outputs/brist1d/h-${h}hr/context-${c}hr/forecasts"
    [ -d "$d" ] || { echo "MISSING forecasts: $d"; missing=1; }
done; done
[ -s "$OUT/devmix_weights.csv" ] || { echo "MISSING $OUT/devmix_weights.csv"; missing=1; }
[ -s BrisT1D.parquet ] || { echo "MISSING BrisT1D.parquet"; missing=1; }
[ "$missing" -eq 0 ] || { echo "ERROR: inputs missing." >&2; exit 1; }

echo "=== [2/4] Synthetic-data checks ($(date)) ==="
"$PY" tests/test_post_review_synthetic.py

echo "=== [3/4] analysis/post_review/windows_gaps.py ($(date)) ==="
"$PY" -m analysis.post_review windows_gaps --out "$OUT"

echo "=== [4/4] analysis/post_review/errors_cost.py ($(date)) ==="
"$PY" -m analysis.post_review errors_cost --out "$OUT"

for f in s8_windows s8_truncation s9_gap_rmse s9_reset_variant s9_gap_counts s10_bristol_unclipped \
         s10_range_errors s10_availability s11_compute_cost; do
    [ -s "$OUT/$f.csv" ] || { echo "ERROR: $OUT/$f.csv was not written." >&2; exit 1; }
done
echo "end: $(date -Is)" | tee -a "$OUT/RUN_8_11.txt"
