#!/bin/bash
#SBATCH --job-name=hbml_post_review_s7
#SBATCH --partition=LocalQ
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/post_review_s7_%j.out
#SBATCH --error=slurm_logs/post_review_s7_%j.err

# ==============================================================================
# Post-review plan Section 7 only (chronological hypoglycaemia detector), rerun after the
# 30 Nov 2026 deviation (plan Section 12): on Weinstock, DevRef had no admissible threshold, so
# HBML and Persistence are locked under the registered rule and DevRef is run at the fixed fallback
# theta = 70 mg/dL, descriptively only (no paired differences, never interpreted).
#
# The Weinstock threshold step is deterministic and reproduces the first run exactly.
# Sections 1-6 outputs from the first run are not touched.
#
# Submit from the HedgeProject root (after the OSF update for this deviation):
#   sbatch slurm/run_post_review_s7.slurm
# ==============================================================================

set -euo pipefail
mkdir -p slurm_logs
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" FAST_ENGINE_DEVICE="cpu"
PY="./hedge-env/bin/python3"
[ -x "$PY" ] || PY="python3"
OUT=external_results/post_review

echo "SLURM Job ID: ${SLURM_JOB_ID:-}   Git commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
echo "Plan SHA-256: $(sha256sum analysis_plans/post_review_analysis_plan_2026-11-28.md | cut -d' ' -f1)"
echo "Start: $(date)"

"$PY" tests/test_post_review_synthetic.py
"$PY" -m analysis.post_review_detector --out "$OUT" --descriptive-fallback DevRef=70
for f in s7_threshold_curve s7_locked_thresholds s7_participant s7_cohort_metrics s7_paired_differences s7_episode_flow; do
    [ -s "$OUT/$f.csv" ] || { echo "ERROR: $OUT/$f.csv was not written." >&2; exit 1; }
done
echo "Section 7 completed at $(date)"
