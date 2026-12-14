#!/bin/bash
#SBATCH --job-name=hbml_amendment_a3_a6
#SBATCH --partition=LocalQ
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/amendment_a3_a6_%j.out
#SBATCH --error=slurm_logs/amendment_a3_a6_%j.err

# ==============================================================================
# Amendment of 14 December 2026, Sections A3-A6 (registered on OSF as an update to
# doi:10.17605/OSF.IO/E4FQM before any of them was run). A2 needs no forecasts and ran separately.
#
#   1. checks inputs (forecasts for all cohorts and configurations, locked post-review CSVs)
#   2. synthetic-data checks (no study data)
#   3. A3 devmix_robust      -> a3_devmix_weights, a3_devmix_participant, a3_devmix_comparison
#                               (stops if the DevMix refit does not reproduce devmix_weights.csv)
#   4. A4 windows_anchored   -> a4_windows, a4_truncation
#   5. A5 detector_variants  -> a5_participant, a5_cohort_metrics, a5_paired_differences, a5_episode_flow
#                               (stops if the 'registered' variant does not reproduce s7_participant.csv)
#   6. A6 compact_pool       -> a6_pool, a6_participant, a6_comparison, a6_cost
#
# Writes the run header to external_results/post_review/RUN_AMENDMENT.txt. No git commit or push:
# copy the a3_* to a6_* CSVs and RUN_AMENDMENT.txt back (scripts/ or scp) for the manuscript tables.
#
# Submit from the HedgeProject root:
#   sbatch slurm/run_post_review_amendment.slurm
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
echo "amendment sha256: $(sha256sum analysis_plans/post_review_amendment_2026-12-14.md | cut -d' ' -f1)"
echo "start: $(date -Is)"
} | tee "$OUT/RUN_AMENDMENT.txt"

echo "=== [1/6] Checking inputs ==="
missing=0
for ds in weinstock cgmacros hall dubosson azt1d ohiot1dm brist1d brist1d_15min; do
    for h in half 2 5; do for c in 6 12 24 full; do
        d="Outputs/$ds/h-${h}hr/context-${c}hr/forecasts"
        n=$(ls -1 "$d" 2>/dev/null | grep -c "^[0-9][0-9][0-9]_forecasts.csv$" || true)
        [ "$n" -gt 0 ] || { echo "MISSING forecasts: $d"; missing=1; }
    done; done
done
# Manuscript tables: ExpMethods/paths.py (overleaf/ or $HBML_OVERLEAF_DIR)
TABLES=$("$PY" -c 'from ExpMethods import paths; print(paths.TABLES_DIR)')
echo "manuscript tables: $TABLES"
for f in "$OUT/devmix_weights.csv" "$OUT/s7_locked_thresholds.csv" "$OUT/s7_participant.csv" \
         "$OUT/s11_compute_cost.csv" "$TABLES/pool_mechanism_summary.csv" "$TABLES/rmse_participant.csv"; do
    [ -s "$f" ] || { echo "MISSING $f"; missing=1; }
done
[ -s "$TABLES/rmse_participant.csv" ] || echo "  -> clone or pull the manuscript repository into overleaf/, or set HBML_OVERLEAF_DIR"
[ "$missing" -eq 0 ] || { echo "ERROR: inputs missing." >&2; exit 1; }

echo "=== [2/6] Synthetic-data checks ($(date)) ==="
"$PY" tests/test_amendment_synthetic.py

echo "=== [3/6] A3 devmix_robust ($(date)) ==="
"$PY" -m analysis.post_review devmix_robust --out "$OUT"

echo "=== [4/6] A4 windows_anchored ($(date)) ==="
"$PY" -m analysis.post_review windows_anchored --out "$OUT"

echo "=== [5/6] A5 detector_variants ($(date)) ==="
"$PY" -m analysis.post_review detector_variants --out "$OUT"

echo "=== [6/6] A6 compact_pool ($(date)) ==="
"$PY" -m analysis.post_review compact_pool --out "$OUT"

for f in a3_devmix_weights a3_devmix_participant a3_devmix_comparison a4_windows a4_truncation \
         a5_participant a5_cohort_metrics a5_paired_differences a5_episode_flow \
         a6_pool a6_participant a6_comparison a6_cost; do
    [ -s "$OUT/$f.csv" ] || { echo "ERROR: $OUT/$f.csv was not written." >&2; exit 1; }
done
echo "end: $(date -Is)" | tee -a "$OUT/RUN_AMENDMENT.txt"
